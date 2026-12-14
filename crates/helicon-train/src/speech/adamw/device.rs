//! AdamW with its moments on the GPU beside the weights, the same step as on the host
//! ([`super::update`]) worked out with tensor operations.
//!
//! The weights that train are gathered into groups of whole tensors, at most [`GROUP`] numbers
//! each, and each group's moments are two flat 32-bit tensors. A step works out a whole group in
//! a few dozen operations, so stepping 400 tensors takes about a thousand, not tens of
//! thousands, and nothing crosses between the GPU and the computer's memory.
//!
//! Each new weight is rounded to bfloat16 stochastically, as on the host, with float operations
//! alone ([`round_stochastically`]); its noise comes from the device's random numbers, seeded
//! once for the run.

use std::collections::HashMap;

use burn::module::ParamId;
use burn::tensor::{Device, Distribution, FloatDType, Tensor};

use super::Settings;

/// The most numbers in a group: 128 MB of each moment.
pub const GROUP: usize = 1 << 25;

/// A weight tensor's place in its group.
#[derive(Debug, Clone)]
struct Member {
    id: ParamId,
    start: usize,
    len: usize,
}

/// Weight tensors stepped together, and their moments.
#[derive(Debug)]
struct Group {
    members: Vec<Member>,
    len: usize,
    first: Tensor<1>,
    second: Tensor<1>,
}

/// AdamW's state for every weight that trains, on the device.
#[derive(Debug)]
pub struct Moments {
    groups: Vec<Group>,
    device: Device,
}

impl Moments {
    /// Moments at zero for weights with `sizes` (each weight's id and count of numbers, in the
    /// order the model visits them), on `device`.
    pub fn new(sizes: &[(ParamId, usize)], device: &Device) -> Self {
        let mut groups: Vec<Vec<Member>> = Vec::new();
        let mut filled = GROUP;
        for &(id, len) in sizes {
            if filled + len > GROUP {
                groups.push(Vec::new());
                filled = 0;
            }
            if let Some(group) = groups.last_mut() {
                group.push(Member {
                    id,
                    start: filled,
                    len,
                });
            }
            filled += len;
        }
        let groups = groups
            .into_iter()
            .map(|members| {
                let len = members.iter().map(|m| m.len).sum();
                Group {
                    members,
                    len,
                    first: Tensor::zeros([len], device),
                    second: Tensor::zeros([len], device),
                }
            })
            .collect();
        Self {
            groups,
            device: device.clone(),
        }
    }

    /// The numbers that train.
    pub fn count(&self) -> usize {
        self.groups.iter().map(|g| g.len).sum()
    }

    /// Each group's gradient, flat, from each weight's (`sums`, taken out of it).
    ///
    /// # Errors
    ///
    /// A weight that trains has no gradient.
    pub fn gather(&self, sums: &mut HashMap<ParamId, Tensor<1>>) -> Result<Vec<Tensor<1>>, String> {
        self.groups
            .iter()
            .map(|group| {
                let parts = group
                    .members
                    .iter()
                    .map(|m| sums.remove(&m.id))
                    .collect::<Option<Vec<_>>>()
                    .ok_or("a weight that trains has no gradient")?;
                Ok(Tensor::cat(parts, 0))
            })
            .collect()
    }

    /// One AdamW step at `step` (from 1) for every group, with its gradient (`grads`, from
    /// [`Self::gather`]) times `scale` and its current bfloat16 weights from `weights` (each flat).
    /// Returns each weight's new values, flat, in bfloat16.
    ///
    /// # Errors
    ///
    /// The gradients aren't one per group, or a weight that trains is missing.
    pub fn step(
        &mut self,
        grads: Vec<Tensor<1>>,
        weights: &mut HashMap<ParamId, Tensor<1>>,
        (scale, step): (f32, u32),
        settings: &Settings,
    ) -> Result<HashMap<ParamId, Tensor<1>>, String> {
        if grads.len() != self.groups.len() {
            return Err("not one gradient for each group".to_owned());
        }
        let step_i32 = i32::try_from(step).unwrap_or(i32::MAX);
        let first_fix = 1.0 - settings.beta1.powi(step_i32);
        let second_fix = 1.0 - settings.beta2.powi(step_i32);
        let decay = 1.0 - settings.rate * settings.weight_decay;
        let size = settings.rate / first_fix;
        let mut out = HashMap::new();
        for (group, grad) in self.groups.iter_mut().zip(grads) {
            let parts = group
                .members
                .iter()
                .map(|m| weights.remove(&m.id))
                .collect::<Option<Vec<_>>>()
                .ok_or("a weight that trains is missing")?;
            let weight = Tensor::cat(parts, 0).cast(FloatDType::F32);
            let grad = grad.cast(FloatDType::F32);
            // Taken out of the group, the moments are worked out in their own memory.
            let empty = || Tensor::<1>::empty([0], &self.device);
            let first = std::mem::replace(&mut group.first, empty()).mul_scalar(settings.beta1)
                + grad.clone().mul_scalar((1.0 - settings.beta1) * scale);
            let second = std::mem::replace(&mut group.second, empty()).mul_scalar(settings.beta2)
                + grad
                    .square()
                    .mul_scalar((1.0 - settings.beta2) * scale * scale);
            let value = weight.mul_scalar(decay)
                - first.clone().mul_scalar(size)
                    / second
                        .clone()
                        .div_scalar(second_fix)
                        .sqrt()
                        .add_scalar(settings.epsilon);
            group.first = first;
            group.second = second;
            let noise = Tensor::<1>::random([group.len], Distribution::Default, &self.device);
            let new = round_stochastically(value, noise);
            for m in &group.members {
                out.insert(m.id, new.clone().slice(m.start..m.start + m.len));
            }
        }
        Ok(out)
    }
}

/// `value` (32-bit) rounded to bfloat16 up or down with the odds of its distance to each, by
/// `noise` (uniform from 0 to 1, one for each number), as [`super::round_stochastically`]
/// does with bits.
///
/// The nearest bfloat16 is a cast. The neighbour on `value`'s other side is the nearest
/// bfloat16 to a point between 0.625 and 1.25 of a bfloat16 step away from it, a step being
/// 2^-7 of the power of two at or below it: nearer that neighbour than any other, even where it
/// lies across a power of two, where steps halve. Every sum here is exact at 32 bits, so the
/// odds are those of the true distances.
pub fn round_stochastically(value: Tensor<1>, noise: Tensor<1>) -> Tensor<1> {
    let near = value.clone().cast(FloatDType::BF16).cast(FloatDType::F32);
    let off = value - near.clone();
    let toward = near.clone() + off.clone().sign() * near.clone().abs().mul_scalar(1.25 / 256.0);
    let other = toward.cast(FloatDType::BF16).cast(FloatDType::F32);
    let gap = (other.clone() - near.clone()).abs();
    let away = (noise * gap).lower(off.abs());
    near.mask_where(away, other).cast(FloatDType::BF16)
}

#[cfg(test)]
mod tests;
