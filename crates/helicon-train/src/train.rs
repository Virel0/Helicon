//! Fine-tuning a text encoder on search and title pairs: each search is pulled towards its
//! title and away from the other titles in its batch, and each title towards its search.

use burn::grad_clipping::GradientClippingConfig;
use burn::module::Module;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Tensor};
use helicon_models::TextEncoder;

use crate::check;
use crate::data::{self, Split};

/// Searches in a batch: each one's other titles are what it learns not to find.
pub const BATCH: usize = 64;

/// Passes over the training searches: the held-back searches did best after three of two,
/// three and two at half the learning rate.
pub const ROUNDS: u64 = 3;

/// The highest learning rate, reached after the warm-up: small, as the layers start out
/// trained and should only be nudged.
pub const PEAK_RATE: f64 = 2.0e-5;

/// The share of steps the learning rate climbs from zero over; it falls back to zero over the
/// rest.
pub const WARM_UP: f64 = 0.1;

/// How sharply the loss tells the right title from the rest: the published encoders train
/// at about this.
pub const TEMPERATURE: f64 = 0.05;

/// Weight decay, as is usual for fine-tuning.
pub const WEIGHT_DECAY: f32 = 0.01;

/// Gradients longer than this are shortened to it, so one odd batch can't throw the model.
pub const CLIP: f32 = 1.0;

/// `model` fine-tuned on `split`'s training searches, reporting on the held-back ones before
/// and after each round.
pub fn run(model: TextEncoder, split: &Split, device: &Device) -> Result<TextEncoder, String> {
    let mut model = model.freeze_token_table().train();
    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(WEIGHT_DECAY)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(CLIP)))
        .init();
    let per_round: Vec<Vec<Vec<usize>>> = (0..ROUNDS)
        .map(|round| data::batches(&split.train.searches, BATCH, round))
        .collect();
    let steps: usize = per_round.iter().map(Vec::len).sum();
    println!(
        "{} titles and {} searches to train on, {} held back; {steps} steps",
        split.train.titles.len(),
        split.train.searches.len(),
        split.held_back.searches.len()
    );
    println!(
        "before\n{}",
        check::held_back(&model.valid(), &split.held_back, device)?
    );
    let mut step = 0;
    for (round, batches) in per_round.iter().enumerate() {
        let mut losses = Vec::new();
        for batch in batches {
            step += 1;
            let Some(loss) = loss(&model, split, batch, device) else {
                continue;
            };
            losses.push(loss.clone().into_scalar::<f32>());
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(rate(step, steps), model, grads);
            if step.is_multiple_of(100) {
                let recent = losses
                    .get(losses.len().saturating_sub(100)..)
                    .unwrap_or(&[]);
                #[allow(clippy::cast_precision_loss, reason = "at most 100 losses")]
                let mean = recent.iter().sum::<f32>() / recent.len().max(1) as f32;
                println!("step {step} of {steps}: loss {mean:.4}");
            }
        }
        let report = check::held_back(&model.valid(), &split.held_back, device)?;
        println!("after round {}\n{report}", round + 1);
    }
    Ok(model.valid())
}

/// The batch's loss: for each search, how far its title is from first among the batch's
/// titles, and for each title, how far its search is from first among the batch's searches.
/// None for a batch too small to compare anything.
fn loss(model: &TextEncoder, split: &Split, batch: &[usize], device: &Device) -> Option<Tensor<1>> {
    if batch.len() < 2 {
        return None;
    }
    let searches = &split.train.searches;
    let queries: Vec<Vec<u32>> = batch
        .iter()
        .filter_map(|&i| searches.get(i).map(|s| s.0.clone()))
        .collect();
    let titles: Vec<Vec<u32>> = batch
        .iter()
        .filter_map(|&i| {
            searches
                .get(i)
                .and_then(|s| split.train.titles.get(s.1))
                .cloned()
        })
        .collect();
    let q = model.forward_texts(&queries, device)?;
    let t = model.forward_texts(&titles, device)?;
    let scores = q.matmul(t.transpose()).div_scalar(TEMPERATURE);
    let right = Tensor::<2>::eye(batch.len(), device);
    let each_way = |scores: Tensor<2>| {
        let picked = log_softmax(scores, 1) * right.clone();
        picked.sum().neg().div_scalar(batch.len() as f64)
    };
    Some((each_way(scores.clone()) + each_way(scores.transpose())).div_scalar(2.0))
}

/// The learning rate at `step` of `steps`: rising evenly over the warm-up, then falling evenly
/// to zero.
pub fn rate(step: usize, steps: usize) -> f64 {
    #[allow(clippy::cast_precision_loss, reason = "steps number thousands")]
    let (step, steps) = (step as f64, steps.max(1) as f64);
    let warm = (steps * WARM_UP).max(1.0);
    if step <= warm {
        PEAK_RATE * step / warm
    } else {
        PEAK_RATE * ((steps - step) / (steps - warm).max(1.0)).max(0.0)
    }
}

#[cfg(test)]
mod tests;
