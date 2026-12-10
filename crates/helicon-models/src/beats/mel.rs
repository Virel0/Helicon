//! The beat tracker's input: a recording as a log-mel spectrogram, exactly as the publisher's
//! `LogMelSpect` makes it with torchaudio. A 1,024-sample periodic Hann window every 441 samples
//! (50 frames a second at 22,050 Hz), centred (both ends padded by reflection), each frame's
//! one-sided magnitude divided by the square root of the window's length, 128 Slaney mel bands
//! from 30 Hz to 11 kHz (triangles of height one, not normalised), then `ln(1 + 1000 x)`. The
//! transform is matrix products, run a block of frames at a time so a long recording doesn't
//! need them all at once.

use burn::tensor::{Device, Tensor, TensorData};

use crate::Error;
use crate::whisper::mel::{to_hz, to_mel};

/// Samples a second the beat tracker reads.
pub const SAMPLE_RATE: u32 = 22_050;

/// The window's length.
pub const WINDOW: usize = 1024;

/// Samples between frames.
pub const HOP: usize = 441;

/// Frequency bins of one window: half of it, plus one.
pub const BINS: usize = WINDOW / 2 + 1;

/// Mel bands.
pub const BANDS: usize = 128;

/// The lowest and highest frequencies the bands cover.
const LOWEST_HZ: f64 = 30.0;
const HIGHEST_HZ: f64 = 11_000.0;

/// Frames transformed together.
const BLOCK: usize = 1500;

/// The number of frames in a recording of `samples` samples.
pub fn frame_count(samples: usize) -> usize {
    1 + samples / HOP
}

/// The periodic Hann window, as `torch.hann_window(1024)` gives it.
fn hann() -> Vec<f32> {
    #[allow(clippy::cast_precision_loss, reason = "about a thousand")]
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
fn fourier() -> (Vec<f32>, Vec<f32>) {
    let mut cosines = Vec::with_capacity(WINDOW * BINS);
    let mut sines = Vec::with_capacity(WINDOW * BINS);
    for n in 0..WINDOW {
        for k in 0..BINS {
            // Reduced first, so large products keep their precision.
            let turn = (n * k) % WINDOW;
            #[allow(clippy::cast_precision_loss, reason = "under 1,024")]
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

/// The mel filters, as torchaudio's `melscale_fbanks` makes them with no normalisation:
/// `BINS × BANDS` values, row by row.
pub fn filters() -> Vec<f32> {
    let nyquist = f64::from(SAMPLE_RATE / 2);
    #[allow(clippy::cast_precision_loss, reason = "a few hundred")]
    let bin_hz: Vec<f64> = (0..BINS)
        .map(|k| nyquist * k as f64 / (BINS - 1) as f64)
        .collect();
    let (low, high) = (to_mel(LOWEST_HZ), to_mel(HIGHEST_HZ));
    #[allow(clippy::cast_precision_loss, reason = "a few hundred")]
    let edges: Vec<f64> = (0..BANDS + 2)
        .map(|i| to_hz(low + (high - low) * i as f64 / (BANDS + 1) as f64))
        .collect();
    let mut out = vec![0.0; BINS * BANDS];
    for (band, corners) in edges.windows(3).enumerate() {
        let &[low, centre, high] = corners else {
            continue;
        };
        for (bin, &hz) in bin_hz.iter().enumerate() {
            let rising = (hz - low) / (centre - low);
            let falling = (high - hz) / (high - centre);
            if let Some(slot) = out.get_mut(bin * BANDS + band) {
                #[allow(clippy::cast_possible_truncation, reason = "a filter weight")]
                {
                    *slot = rising.min(falling).max(0.0) as f32;
                }
            }
        }
    }
    out
}

/// The front end's fixed matrices on a device.
#[derive(Debug, Clone)]
pub struct Front {
    cosines: Tensor<2>,
    sines: Tensor<2>,
    filters: Tensor<2>,
    window: Vec<f32>,
}

impl Front {
    /// The matrices, made on `device`.
    pub fn new(device: &Device) -> Self {
        let (cosines, sines) = fourier();
        let matrix = |values: Vec<f32>, rows: usize, columns: usize| {
            Tensor::<2>::from_data(TensorData::new(values, [rows, columns]), device)
        };
        Self {
            cosines: matrix(cosines, WINDOW, BINS),
            sines: matrix(sines, WINDOW, BINS),
            filters: matrix(filters(), BINS, BANDS),
            window: hann(),
        }
    }

    /// The log-mel spectrogram of `samples` (22,050 Hz mono, from -1 to 1),
    /// `[frames, BANDS]`.
    ///
    /// # Errors
    ///
    /// The recording is no longer than half a window (the publisher's padding by reflection
    /// needs more).
    pub fn spectrogram(&self, samples: &[f32], device: &Device) -> Result<Tensor<2>, Error> {
        let length = samples.len();
        if length <= WINDOW / 2 {
            return Err(Error::Input(format!(
                "a recording of {length} samples; more than {} are read",
                WINDOW / 2
            )));
        }
        let half = WINDOW / 2;
        // The sample at `i` of the recording padded by `half` on each side by reflection.
        let at = |i: usize| -> f32 {
            let i = if i < half {
                half - i
            } else if i - half >= length {
                2 * (length - 1) - (i - half)
            } else {
                i - half
            };
            samples.get(i).copied().unwrap_or(0.0)
        };
        let frames = frame_count(length);
        let mut blocks = Vec::with_capacity(frames.div_ceil(BLOCK));
        for first in (0..frames).step_by(BLOCK) {
            let count = BLOCK.min(frames - first);
            let mut windowed = Vec::with_capacity(count * WINDOW);
            for frame in first..first + count {
                let start = frame * HOP;
                windowed.extend(
                    (0..WINDOW).map(|k| at(start + k) * self.window.get(k).copied().unwrap_or(0.0)),
                );
            }
            let windowed =
                Tensor::<2>::from_data(TensorData::new(windowed, [count, WINDOW]), device);
            let real = windowed.clone().matmul(self.cosines.clone());
            let imaginary = windowed.matmul(self.sines.clone());
            #[allow(clippy::cast_precision_loss, reason = "the window's length")]
            let magnitude = (real.powi_scalar(2) + imaginary.powi_scalar(2))
                .sqrt()
                .div_scalar((WINDOW as f64).sqrt());
            blocks.push(
                magnitude
                    .matmul(self.filters.clone())
                    .mul_scalar(1000.0)
                    .log1p(),
            );
        }
        Ok(Tensor::cat(blocks, 0))
    }
}
