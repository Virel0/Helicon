//! Whisper's input: a recording as a log-mel spectrogram, exactly as OpenAI's
//! `log_mel_spectrogram` makes it. A 400-sample periodic Hann window every 160 samples, centred
//! (the start padded by reflection), each frame's one-sided power, 80 Slaney mel bands, the
//! logarithm floored 8 below its highest value, then shifted and scaled. The transform is two
//! matrix products, so it runs on whatever device the model does.

use burn::tensor::{Device, Tensor, TensorData};

/// Samples a second Whisper reads.
pub const SAMPLE_RATE: u32 = 16_000;

/// Samples in the 30 seconds Whisper reads at once.
pub const SAMPLES: usize = 480_000;

/// Spectrogram frames in 30 seconds.
pub const FRAMES: usize = 3_000;

/// The window's length.
pub const WINDOW: usize = 400;

/// Samples between frames.
pub const HOP: usize = 160;

/// Frequency bins of one window: half of it, plus one.
pub const BINS: usize = WINDOW / 2 + 1;

/// The frames of `samples` (16 kHz, from -1 to 1; only the first 30 seconds are read, and a
/// shorter recording is followed by silence), each multiplied by the window: `FRAMES × WINDOW`
/// values, row by row.
pub fn frames(samples: &[f32]) -> Vec<f32> {
    let heard = samples.get(..SAMPLES).unwrap_or(samples);
    let half = WINDOW / 2;
    // Centred frames: the start is padded by reflection, the end only ever meets silence.
    let at = |i: usize| -> f32 {
        let i = half.abs_diff(i);
        heard.get(i).copied().unwrap_or(0.0)
    };
    let window = hann();
    let mut out = Vec::with_capacity(FRAMES * WINDOW);
    for frame in 0..FRAMES {
        let start = frame * HOP;
        out.extend((0..WINDOW).map(|k| at(start + k) * window.get(k).copied().unwrap_or(0.0)));
    }
    out
}

/// The periodic Hann window, as `torch.hann_window(400)` gives it.
fn hann() -> Vec<f32> {
    #[allow(clippy::cast_precision_loss, reason = "a few hundred")]
    (0..WINDOW)
        .map(|n| {
            let phase = std::f64::consts::TAU * n as f64 / WINDOW as f64;
            #[allow(clippy::cast_possible_truncation, reason = "a window weight")]
            let w = (0.5 * (1.0 - phase.cos())) as f32;
            w
        })
        .collect()
}

/// The discrete Fourier transform of a window as two `WINDOW × BINS` matrices, its cosines
/// and its sines, row by row.
pub fn fourier() -> (Vec<f32>, Vec<f32>) {
    let mut cosines = Vec::with_capacity(WINDOW * BINS);
    let mut sines = Vec::with_capacity(WINDOW * BINS);
    for n in 0..WINDOW {
        for k in 0..BINS {
            // Reduced first, so large products keep their precision.
            let turn = (n * k) % WINDOW;
            #[allow(clippy::cast_precision_loss, reason = "under 400")]
            let phase = std::f64::consts::TAU * turn as f64 / WINDOW as f64;
            #[allow(clippy::cast_possible_truncation, reason = "a transform weight")]
            {
                cosines.push(phase.cos() as f32);
                sines.push(phase.sin() as f32);
            }
        }
    }
    (cosines, sines)
}

/// Slaney-style mel filters, normalised to equal area, as `librosa.filters.mel(sr=16000,
/// n_fft=400, n_mels=bands)` gives them and OpenAI ships: `bands × BINS` values, row by row.
pub fn filters(bands: usize) -> Vec<f32> {
    let nyquist = f64::from(SAMPLE_RATE) / 2.0;
    #[allow(clippy::cast_precision_loss, reason = "a few hundred")]
    let bin_hz: Vec<f64> = (0..BINS)
        .map(|k| nyquist * k as f64 / (BINS - 1) as f64)
        .collect();
    let top = to_mel(nyquist);
    #[allow(clippy::cast_precision_loss, reason = "a few hundred")]
    let edges: Vec<f64> = (0..bands + 2)
        .map(|i| to_hz(top * i as f64 / (bands + 1) as f64))
        .collect();
    let mut out = Vec::with_capacity(bands * BINS);
    for corners in edges.windows(3) {
        let &[low, centre, high] = corners else {
            continue;
        };
        let area = 2.0 / (high - low);
        for &hz in &bin_hz {
            let rising = (hz - low) / (centre - low);
            let falling = (high - hz) / (high - centre);
            #[allow(clippy::cast_possible_truncation, reason = "a filter weight")]
            out.push((rising.min(falling).max(0.0) * area) as f32);
        }
    }
    out
}

/// Hertz on Slaney's mel scale: linear below 1 kHz, logarithmic above.
pub(crate) fn to_mel(hz: f64) -> f64 {
    if hz < 1000.0 {
        hz * 3.0 / 200.0
    } else {
        15.0 + (hz / 1000.0).ln() * 27.0 / 6.4_f64.ln()
    }
}

/// The inverse of [`to_mel`].
pub(crate) fn to_hz(mel: f64) -> f64 {
    if mel < 15.0 {
        mel * 200.0 / 3.0
    } else {
        1000.0 * ((mel - 15.0) * 6.4_f64.ln() / 27.0).exp()
    }
}

/// The front end's fixed matrices on a device.
#[derive(Debug, Clone)]
pub struct Front {
    cosines: Tensor<2>,
    sines: Tensor<2>,
    filters: Tensor<2>,
}

impl Front {
    /// The matrices for `bands` mel bands.
    pub fn new(bands: usize, device: &Device) -> Self {
        let (cosines, sines) = fourier();
        let matrix = |values: Vec<f32>, rows: usize, columns: usize| {
            Tensor::<2>::from_data(TensorData::new(values, [rows, columns]), device)
        };
        Self {
            cosines: matrix(cosines, WINDOW, BINS),
            sines: matrix(sines, WINDOW, BINS),
            filters: matrix(filters(bands), bands, BINS).transpose(),
        }
    }

    /// The log-mel spectrogram of `samples`, `[1, bands, FRAMES]`.
    pub fn spectrogram(&self, samples: &[f32], device: &Device) -> Tensor<3> {
        let frames =
            Tensor::<2>::from_data(TensorData::new(frames(samples), [FRAMES, WINDOW]), device);
        let real = frames.clone().matmul(self.cosines.clone());
        let imaginary = frames.matmul(self.sines.clone());
        let power = real.powi_scalar(2) + imaginary.powi_scalar(2);
        let mel =
            power.matmul(self.filters.clone()).clamp_min(1.0e-10).log() / std::f32::consts::LN_10;
        let floor = mel.clone().max().into_scalar::<f32>() - 8.0;
        let mel = mel.clamp_min(floor).add_scalar(4.0).div_scalar(4.0);
        mel.transpose().unsqueeze_dim::<3>(0)
    }
}
