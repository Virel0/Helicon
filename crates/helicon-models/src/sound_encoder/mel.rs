//! The sound encoder's input: ten seconds of sound as a log-mel spectrogram, exactly as the
//! reference feature extractor (`ClapFeatureExtractor` in Hugging Face `transformers`) makes it
//! for this model. A shorter recording is repeated as many whole times as fit in ten seconds and
//! the rest is silence. Then a 1,024-sample periodic Hann window every 480 samples (100 frames a
//! second at 48 kHz), centred (both ends padded by reflection), each frame's one-sided power, 64
//! Slaney mel bands from 50 Hz to 14 kHz (each normalised to unit area), and decibels with a
//! floor of −100 dB. Transforms run at 64 bits; like the reference, each frame's spectrum is
//! rounded to 32 bits before its power is taken.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

use crate::Error;
use crate::whisper::mel::{to_hz, to_mel};

/// Samples a second the sound encoder reads.
pub const SAMPLE_RATE: u32 = 48_000;

/// Samples the encoder reads at once: ten seconds.
pub const LENGTH: usize = 480_000;

/// The window's length.
pub const WINDOW: usize = 1024;

/// Samples between frames.
pub const HOP: usize = 480;

/// Frequency bins of one window: half of it, plus one.
pub const BINS: usize = WINDOW / 2 + 1;

/// Mel bands.
pub const BANDS: usize = 64;

/// Frames of ten seconds.
pub const FRAMES: usize = 1 + LENGTH / HOP;

/// The lowest and highest frequencies the bands cover.
const LOWEST_HZ: f64 = 50.0;
const HIGHEST_HZ: f64 = 14_000.0;

/// The smallest power counted, −100 dB.
const FLOOR: f64 = 1.0e-10;

/// The recording repeated to fill ten seconds, then padded with silence: as many whole copies
/// as fit, as the reference's `repeatpad` does.
///
/// # Errors
///
/// The recording is empty or longer than ten seconds.
pub fn filled(samples: &[f32]) -> Result<Vec<f64>, Error> {
    if samples.is_empty() || samples.len() > LENGTH {
        return Err(Error::Input(format!(
            "the sound encoder reads 1 to {LENGTH} samples, not {}",
            samples.len()
        )));
    }
    let copies = LENGTH / samples.len();
    let mut out = Vec::with_capacity(LENGTH);
    for _ in 0..copies {
        out.extend(samples.iter().copied().map(f64::from));
    }
    out.resize(LENGTH, 0.0);
    Ok(out)
}

/// The mel filters, Slaney's scale with each triangle normalised to unit area, as the
/// reference's `mel_filter_bank(norm="slaney", mel_scale="slaney")` makes them: `BINS × BANDS`
/// values, row by row.
pub fn filters() -> Vec<f64> {
    let nyquist = f64::from(SAMPLE_RATE / 2);
    #[allow(clippy::cast_precision_loss, reason = "a few hundred")]
    let bin_hz: Vec<f64> = (0..BINS)
        .map(|k| nyquist * k as f64 / (BINS - 1) as f64)
        .collect();
    let (low, high) = (to_mel(LOWEST_HZ), to_mel(HIGHEST_HZ));
    #[allow(clippy::cast_precision_loss, reason = "a few dozen")]
    let edges: Vec<f64> = (0..BANDS + 2)
        .map(|i| to_hz(low + (high - low) * i as f64 / (BANDS + 1) as f64))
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

/// The index `i` of a recording `length` long padded by `pad` at each end, reflected into the
/// recording, as padding by reflection reads it.
fn reflect(i: usize, pad: usize, length: usize) -> usize {
    let last = length.saturating_sub(1);
    let i = pad.abs_diff(i);
    if i > last {
        (2 * last).saturating_sub(i)
    } else {
        i
    }
}

/// The log-mel spectrogram of up to ten seconds of mono sound at 48 kHz: `FRAMES × BANDS`
/// values in decibels, frame by frame.
///
/// # Errors
///
/// The recording is empty or longer than ten seconds.
pub fn spectrogram(samples: &[f32]) -> Result<Vec<f32>, Error> {
    let sound = filled(samples)?;
    let filters = filters();
    let window = hann();
    let fft = FftPlanner::new().plan_fft_forward(WINDOW);
    let half = WINDOW / 2;
    let mut buffer = vec![Complex::new(0.0, 0.0); WINDOW];
    let mut power = vec![0.0_f64; BINS];
    let mut out = Vec::with_capacity(FRAMES * BANDS);
    for frame in 0..FRAMES {
        let start = frame * HOP;
        for (k, slot) in buffer.iter_mut().enumerate() {
            let at = reflect(start + k, half, LENGTH);
            let sample = sound.get(at).copied().unwrap_or(0.0);
            *slot = Complex::new(sample * window.get(k).copied().unwrap_or(0.0), 0.0);
        }
        fft.process(&mut buffer);
        for (slot, value) in power.iter_mut().zip(&buffer) {
            // The reference keeps the spectrum at 32 bits.
            #[allow(
                clippy::cast_possible_truncation,
                reason = "rounded as the reference does"
            )]
            let (re, im) = (f64::from(value.re as f32), f64::from(value.im as f32));
            *slot = re * re + im * im;
        }
        for band in 0..BANDS {
            let energy: f64 = power
                .iter()
                .enumerate()
                .map(|(bin, p)| p * filters.get(bin * BANDS + band).copied().unwrap_or(0.0))
                .sum();
            #[allow(clippy::cast_possible_truncation, reason = "the model reads 32 bits")]
            out.push((10.0 * energy.max(FLOOR).log10()) as f32);
        }
    }
    Ok(out)
}
