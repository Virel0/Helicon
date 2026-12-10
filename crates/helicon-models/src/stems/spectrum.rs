//! The spectrogram HT-Demucs reads and the inverse that turns its output back into sound,
//! exactly as the publisher's `_spec` and `_ispec` make them with `torch.stft` and
//! `torch.istft`: a 4,096-sample periodic Hann window every 1,024 samples, the recording padded
//! by reflection (by a frame and a half at each end, more at the end to fill the last frame, then
//! by half a window for centring), each frame normalised by the square root of the window's
//! length, the highest frequency bin and the two frames at each end left out. The inverse puts
//! them back as zeros, overlaps and adds the windowed frames, and divides by the sum of the
//! squared windows. Transforms run at 64 bits.

use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::Error;

/// The window's length.
pub const WINDOW: usize = 4096;

/// Samples between frames.
pub const HOP: usize = WINDOW / 4;

/// Frequency bins kept: half the window (the highest, at half the sample rate, is left out).
pub const BINS: usize = WINDOW / 2;

/// The padding by reflection before the transform's own: a frame and a half.
const OUTER: usize = HOP / 2 * 3;

/// The frames of a recording `samples` long: one for every hop begun.
pub fn frame_count(samples: usize) -> usize {
    samples.div_ceil(HOP)
}

/// The index `i` (counted from `-before`) reflected into `0..length`, as padding by reflection
/// reads it.
fn reflect(i: isize, length: usize) -> usize {
    let last = isize::try_from(length).unwrap_or(isize::MAX) - 1;
    let i = if i < 0 { -i } else { i };
    let i = if i > last { 2 * last - i } else { i };
    usize::try_from(i).unwrap_or(0)
}

/// The periodic Hann window, as `torch.hann_window(4096)` gives it.
fn hann() -> Vec<f64> {
    #[allow(clippy::cast_precision_loss, reason = "a few thousand")]
    (0..WINDOW)
        .map(|n| 0.5 * (1.0 - (std::f64::consts::TAU * n as f64 / WINDOW as f64).cos()))
        .collect()
}

/// Forward and inverse transforms of the window's length.
pub struct Transforms {
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
    window: Vec<f64>,
}

impl std::fmt::Debug for Transforms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Transforms")
    }
}

impl Default for Transforms {
    fn default() -> Self {
        Self::new()
    }
}

impl Transforms {
    /// Plans the transforms.
    pub fn new() -> Self {
        let mut planner = FftPlanner::new();
        Self {
            forward: planner.plan_fft_forward(WINDOW),
            inverse: planner.plan_fft_inverse(WINDOW),
            window: hann(),
        }
    }

    /// The spectrogram of one channel: `(real, imaginary)`, each `BINS × frames` values, bin by
    /// bin, with `frames` as [`frame_count`] gives it.
    ///
    /// # Errors
    ///
    /// The recording is no longer than the padding by reflection (1,612 samples at most).
    pub fn spectrogram(&self, samples: &[f32]) -> Result<(Vec<f32>, Vec<f32>), Error> {
        let length = samples.len();
        let frames = frame_count(length);
        let right = OUTER + frames * HOP - length;
        if length <= OUTER.max(right) {
            return Err(Error::Input(format!(
                "a recording of {length} samples is too short to pad by reflection"
            )));
        }
        let padded = length + OUTER + right;
        let half = isize::try_from(WINDOW / 2).unwrap_or(0);
        let outer = isize::try_from(OUTER).unwrap_or(0);
        // The sample at `p` of the recording padded twice by reflection.
        let at = |p: usize| -> f64 {
            let j = reflect(isize::try_from(p).unwrap_or(0) - half, padded);
            let i = reflect(isize::try_from(j).unwrap_or(0) - outer, length);
            samples.get(i).copied().map_or(0.0, f64::from)
        };
        #[allow(clippy::cast_precision_loss, reason = "the window's length")]
        let norm = (WINDOW as f64).sqrt();
        let mut real = vec![0.0; BINS * frames];
        let mut imaginary = vec![0.0; BINS * frames];
        let mut buffer = vec![Complex::new(0.0, 0.0); WINDOW];
        for frame in 0..frames {
            // The first two of the transform's frames are left out.
            let start = (frame + 2) * HOP;
            for (k, slot) in buffer.iter_mut().enumerate() {
                let w = self.window.get(k).copied().unwrap_or(0.0);
                *slot = Complex::new(at(start + k) * w, 0.0);
            }
            self.forward.process(&mut buffer);
            for (bin, value) in buffer.iter().take(BINS).enumerate() {
                let at = bin * frames + frame;
                #[allow(clippy::cast_possible_truncation, reason = "the model reads 32 bits")]
                if let (Some(re), Some(im)) = (real.get_mut(at), imaginary.get_mut(at)) {
                    *re = (value.re / norm) as f32;
                    *im = (value.im / norm) as f32;
                }
            }
        }
        Ok((real, imaginary))
    }

    /// The sound `length` samples long whose spectrogram is `(real, imaginary)`, each `BINS ×
    /// frames` values bin by bin with `frames` as [`frame_count`] gives it for `length`.
    ///
    /// # Errors
    ///
    /// The spectrogram doesn't have that many values.
    pub fn sound(&self, real: &[f32], imaginary: &[f32], length: usize) -> Result<Vec<f32>, Error> {
        let frames = frame_count(length);
        if real.len() != BINS * frames || imaginary.len() != BINS * frames {
            return Err(Error::Input(format!(
                "a spectrogram of {} and {} values for {length} samples; {} each are read",
                real.len(),
                imaginary.len(),
                BINS * frames
            )));
        }
        #[allow(clippy::cast_precision_loss, reason = "the window's length")]
        let norm = (WINDOW as f64).sqrt();
        // The transform's frames are the given ones with two silent frames at each end; the
        // output of the inverse is read from half a window plus a frame and a half in.
        let all_frames = frames + 4;
        let offset = WINDOW / 2 + OUTER;
        let mut sum = vec![0.0_f64; length];
        let mut envelope = vec![0.0_f64; length];
        let mut buffer = vec![Complex::new(0.0, 0.0); WINDOW];
        for frame in 0..all_frames {
            let start = frame * HOP;
            let given = frame.checked_sub(2).filter(|&f| f < frames);
            if let Some(f) = given {
                // The full spectrum: the bins kept, the highest one silent, then the mirror
                // images; the lowest bin is read as real, as the inverse of a real transform does.
                for (bin, slot) in buffer.iter_mut().enumerate() {
                    let (source, conjugate) = if bin <= BINS {
                        (bin, false)
                    } else {
                        (WINDOW - bin, true)
                    };
                    let value = if source == 0 {
                        Complex::new(f64::from(real.get(f).copied().unwrap_or(0.0)), 0.0)
                    } else if source == BINS {
                        Complex::new(0.0, 0.0)
                    } else {
                        let at = source * frames + f;
                        Complex::new(
                            f64::from(real.get(at).copied().unwrap_or(0.0)),
                            f64::from(imaginary.get(at).copied().unwrap_or(0.0)),
                        )
                    };
                    *slot = if conjugate { value.conj() } else { value };
                }
                self.inverse.process(&mut buffer);
            }
            for k in 0..WINDOW {
                let Some(out) = (start + k).checked_sub(offset).filter(|&o| o < length) else {
                    continue;
                };
                let w = self.window.get(k).copied().unwrap_or(0.0);
                if given.is_some()
                    && let (Some(slot), Some(value)) = (sum.get_mut(out), buffer.get(k))
                {
                    // The inverse transform's own scale (1/WINDOW), undoing the forward's
                    // normalisation (×√WINDOW).
                    #[allow(clippy::cast_precision_loss, reason = "the window's length")]
                    let scale = norm / WINDOW as f64;
                    *slot += value.re * scale * w;
                }
                if let Some(slot) = envelope.get_mut(out) {
                    *slot += w * w;
                }
            }
        }
        Ok(sum
            .iter()
            .zip(&envelope)
            .map(|(s, e)| {
                #[allow(clippy::cast_possible_truncation, reason = "sound at 32 bits")]
                let v = if *e > 1.0e-11 { (s / e) as f32 } else { 0.0 };
                v
            })
            .collect())
    }
}
