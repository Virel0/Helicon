//! The speaker encoder's input: a recording as a log-mel spectrogram, exactly as the
//! publisher's `mel_spectrogram` makes it for `extract_speaker_embedding`. Both ends padded by
//! reflection by 384 samples, then a 1,024-sample periodic Hann window every 256 samples
//! (93.75 frames a second at 24 kHz, the last part shorter than a hop left out), each frame's
//! one-sided magnitude, 128 Slaney mel bands up to 12 kHz (librosa's, each normalised to unit
//! area), and the natural logarithm with a floor of 1e-5. Transforms run at 64 bits.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

use crate::Error;
use crate::whisper::mel::{to_hz, to_mel};

/// Samples a second the speaker encoder reads.
pub const SAMPLE_RATE: u32 = 24_000;

/// The window's length.
pub const WINDOW: usize = 1024;

/// Samples between frames.
pub const HOP: usize = 256;

/// Frequency bins of one window: half of it, plus one.
pub const BINS: usize = WINDOW / 2 + 1;

/// Mel bands.
pub const BANDS: usize = 128;

/// Samples added at each end by reflection.
const PAD: usize = (WINDOW - HOP) / 2;

/// The highest frequency the bands cover; the lowest is 0 Hz.
const HIGHEST_HZ: f64 = 12_000.0;

/// The smallest band energy counted.
const FLOOR: f64 = 1.0e-5;

/// Added to each bin's power before its root, as the publisher does.
const POWER_FLOOR: f64 = 1.0e-9;

/// The frames a recording of `samples` makes.
pub fn frame_count(samples: usize) -> usize {
    samples / HOP
}

/// The mel filters, Slaney's scale with each triangle normalised to unit area, as librosa's
/// `filters.mel(sr=24000, n_fft=1024, n_mels=128, fmin=0, fmax=12000)` makes them: `BINS ×
/// BANDS` values, row by row.
pub fn filters() -> Vec<f64> {
    let nyquist = f64::from(SAMPLE_RATE / 2);
    #[allow(clippy::cast_precision_loss, reason = "a few hundred")]
    let bin_hz: Vec<f64> = (0..BINS)
        .map(|k| nyquist * k as f64 / (BINS - 1) as f64)
        .collect();
    let high = to_mel(HIGHEST_HZ);
    #[allow(clippy::cast_precision_loss, reason = "a few hundred")]
    let edges: Vec<f64> = (0..BANDS + 2)
        .map(|i| to_hz(high * i as f64 / (BANDS + 1) as f64))
        .collect();
    let mut out = vec![0.0; BINS * BANDS];
    for (band, corners) in edges.windows(3).enumerate() {
        let &[low, centre, high] = corners else {
            continue;
        };
        let area = 2.0 / (high - low);
        for (bin, &hz) in bin_hz.iter().enumerate() {
            let rising = (hz - low) / (centre - low);
            let falling = (high - hz) / (high - centre);
            if let Some(slot) = out.get_mut(bin * BANDS + band) {
                *slot = rising.min(falling).max(0.0) * area;
            }
        }
    }
    out
}

/// The periodic Hann window.
fn hann() -> Vec<f64> {
    #[allow(clippy::cast_precision_loss, reason = "about a thousand")]
    (0..WINDOW)
        .map(|n| 0.5 * (1.0 - (std::f64::consts::TAU * n as f64 / WINDOW as f64).cos()))
        .collect()
}

/// The index `i` of a recording `length` long padded by `PAD` at each end, reflected into the
/// recording, as padding by reflection reads it.
fn reflect(i: usize, length: usize) -> usize {
    let last = length.saturating_sub(1);
    let i = PAD.abs_diff(i);
    if i > last {
        (2 * last).saturating_sub(i)
    } else {
        i
    }
}

/// The log-mel spectrogram of mono sound at 24 kHz, from -1 to 1: `frames × BANDS` values,
/// frame by frame, as the speaker encoder reads them.
///
/// # Errors
///
/// The recording is too short to pad by reflection (385 samples or fewer).
pub fn spectrogram(samples: &[f32]) -> Result<Vec<f32>, Error> {
    if samples.len() <= PAD {
        return Err(Error::Input(format!(
            "the speaker encoder reads more than {PAD} samples, not {}",
            samples.len()
        )));
    }
    let filters = filters();
    let window = hann();
    let fft = FftPlanner::new().plan_fft_forward(WINDOW);
    let mut buffer = vec![Complex::new(0.0, 0.0); WINDOW];
    let mut magnitude = vec![0.0_f64; BINS];
    let frames = frame_count(samples.len());
    let mut out = Vec::with_capacity(frames * BANDS);
    for frame in 0..frames {
        let start = frame * HOP;
        for (k, slot) in buffer.iter_mut().enumerate() {
            let at = reflect(start + k, samples.len());
            let sample = samples.get(at).copied().map_or(0.0, f64::from);
            *slot = Complex::new(sample * window.get(k).copied().unwrap_or(0.0), 0.0);
        }
        fft.process(&mut buffer);
        for (slot, value) in magnitude.iter_mut().zip(&buffer) {
            *slot = (value.re * value.re + value.im * value.im + POWER_FLOOR).sqrt();
        }
        for band in 0..BANDS {
            let energy: f64 = magnitude
                .iter()
                .enumerate()
                .map(|(bin, m)| m * filters.get(bin * BANDS + band).copied().unwrap_or(0.0))
                .sum();
            #[allow(clippy::cast_possible_truncation, reason = "the model reads 32 bits")]
            out.push(energy.max(FLOOR).ln() as f32);
        }
    }
    Ok(out)
}
