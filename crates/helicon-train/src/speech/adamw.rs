//! AdamW for weights kept in bfloat16: the moments are kept at 32 bits, and each new weight is
//! worked out at 32 bits and rounded to bfloat16 stochastically, up or down with the odds of
//! its distance to each, so a change smaller than a bfloat16 step still moves the weight on
//! average. Rounded to the nearest instead, a step of about the learning rate (2e-6) is lost
//! for most weights, whose bfloat16 step is a few hundred times larger.
//!
//! The moments of a 1.7B model are 13 GB at 32 bits, which don't fit on a GPU beside the model
//! and its training; they're kept in the computer's memory, and the step is worked out there,
//! on every core.

use super::mix;

/// AdamW's settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The learning rate.
    pub rate: f32,
    /// The first moment's decay.
    pub beta1: f32,
    /// The second moment's decay.
    pub beta2: f32,
    /// Added to the second moment's root.
    pub epsilon: f32,
    /// Weight decay, decoupled from the gradient.
    pub weight_decay: f32,
}

/// One weight tensor's state: its bfloat16 values, as the GPU holds them, and its moments.
#[derive(Debug, Clone, PartialEq)]
pub struct Slot {
    /// The values' bfloat16 bits.
    pub bits: Vec<u16>,
    first: Vec<f32>,
    second: Vec<f32>,
}

impl Slot {
    /// A slot for weights whose bfloat16 bits are `bits`, with both moments at zero.
    pub fn new(bits: Vec<u16>) -> Self {
        let n = bits.len();
        Self {
            bits,
            first: vec![0.0; n],
            second: vec![0.0; n],
        }
    }
}

/// The 32-bit value of bfloat16 `bits`.
pub fn widen(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// `value` rounded to bfloat16 up or down with the odds of its distance to each, `noise`
/// (16 random bits) deciding: added to the 16 bits bfloat16 drops, it carries into the kept
/// bits as often as those bits are near the next step.
pub fn round_stochastically(value: f32, noise: u16) -> u16 {
    let bits = value.to_bits().wrapping_add(u32::from(noise));
    #[allow(clippy::cast_possible_truncation, reason = "the top 16 bits")]
    let top = (bits >> 16) as u16;
    top
}

/// One AdamW step for `slot` at `step` (from 1) with gradient `grad`, already scaled for
/// clipping; `seed` (the step's and the slot's) and each weight's place make its rounding
/// noise its own,
/// the same on every run. Weights past the gradient's end are left as they are.
pub fn update(slot: &mut Slot, grad: &[f32], step: u32, settings: &Settings, seed: u64) {
    let step_i32 = i32::try_from(step).unwrap_or(i32::MAX);
    let first_fix = 1.0 - settings.beta1.powi(step_i32);
    let second_fix = 1.0 - settings.beta2.powi(step_i32);
    let decay = 1.0 - settings.rate * settings.weight_decay;
    let size = settings.rate / first_fix;
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(16);
    let chunk = slot.bits.len().div_ceil(threads).max(1 << 14);
    std::thread::scope(|scope| {
        for (part, (((bits, first), second), grad)) in slot
            .bits
            .chunks_mut(chunk)
            .zip(slot.first.chunks_mut(chunk))
            .zip(slot.second.chunks_mut(chunk))
            .zip(grad.chunks(chunk))
            .enumerate()
        {
            scope.spawn(move || {
                let start = (part * chunk) as u64;
                for (i, (((w, m), v), &g)) in bits
                    .iter_mut()
                    .zip(first.iter_mut())
                    .zip(second.iter_mut())
                    .zip(grad)
                    .enumerate()
                {
                    *m = settings.beta1 * *m + (1.0 - settings.beta1) * g;
                    *v = settings.beta2 * *v + (1.0 - settings.beta2) * g * g;
                    let value = widen(*w) * decay
                        - size * *m / ((*v / second_fix).sqrt() + settings.epsilon);
                    let noise = mix(seed ^ (start + i as u64));
                    #[allow(clippy::cast_possible_truncation, reason = "16 random bits")]
                    let noise = noise as u16;
                    *w = round_stochastically(value, noise);
                }
            });
        }
    });
}

#[cfg(test)]
mod tests;
