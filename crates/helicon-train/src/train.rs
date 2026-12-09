//! Fine-tuning a text encoder on search and title pairs: each search is pulled towards its
//! title and away from the other titles in its batch, and each title towards its search.

use burn::grad_clipping::GradientClippingConfig;
use burn::module::Module;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::activation::softmax;
use burn::tensor::{Device, Tensor, TensorData};
use helicon_models::TextEncoder;

use crate::check;
use crate::data::{self, Linked, Links, Split};

/// Searches in a batch: each one's other titles are what it learns not to find.
pub const BATCH: usize = 64;

/// Passes over the training searches: the held-back searches did best after eight of three,
/// five and eight, still gaining a little each round from the fifth on.
pub const ROUNDS: u64 = 8;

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

/// The most titles judged not to suit a search that join a batch: a quarter of its own
/// titles, a few for each of the few moods in a batch.
pub const HARD_NEGATIVES: usize = BATCH / 4;

/// Taken from a score to leave a title out of a search's comparison: far below any real one.
const LEFT_OUT: f32 = 1.0e4;

/// `model` fine-tuned on `split`'s training searches, with their links in `linked`, reporting
/// on the held-back ones before and after each round.
pub fn run(
    model: TextEncoder,
    split: &Split,
    linked: &Linked,
    device: &Device,
) -> Result<TextEncoder, String> {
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
        check::held_back(&model.valid(), &split.held_back, &linked.held_back, device)?
    );
    let mut step = 0;
    for (round, batches) in per_round.iter().enumerate() {
        let mut losses = Vec::new();
        for batch in batches {
            step += 1;
            let Some(loss) = loss_with(&model, split, &linked.train, batch, device) else {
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
        let report = check::held_back(&model.valid(), &split.held_back, &linked.held_back, device)?;
        println!("after round {}\n{report}", round + 1);
    }
    Ok(model.valid())
}

/// The batch's loss, every search finding only its own title.
#[cfg(test)]
fn loss(model: &TextEncoder, split: &Split, batch: &[usize], device: &Device) -> Option<Tensor<1>> {
    loss_with(model, split, &[], batch, device)
}

/// The batch's loss: for each search, how far the titles it suits are from first among the
/// batch's titles, and for each title, how far the searches it suits are from first among the
/// batch's searches. A search suits its own title and, by `links` (one per training search;
/// none for a search past its end), the others it finds; titles neither right nor wrong for it
/// are left out of its comparison, and those judged not to suit a search in the batch join the
/// batch's titles. None for a batch too small to compare anything.
fn loss_with(
    model: &TextEncoder,
    split: &Split,
    links: &[Links],
    batch: &[usize],
    device: &Device,
) -> Option<Tensor<1>> {
    let picked: Vec<(usize, &data::Search)> = batch
        .iter()
        .filter_map(|&i| split.train.searches.get(i).map(|s| (i, s)))
        .collect();
    let rows = picked.len();
    if rows < 2 {
        return None;
    }
    let none = Links::default();
    let link = |i: usize| links.get(i).unwrap_or(&none);
    let own: Vec<usize> = picked.iter().map(|(_, s)| s.1).collect();
    let nots: Vec<&[usize]> = picked
        .iter()
        .map(|(i, _)| link(*i).not.as_slice())
        .collect();
    let columns = columns(&own, &nots, HARD_NEGATIVES);
    let width = columns.len();
    let mut right = vec![0.0_f32; rows * width];
    let mut out = vec![0.0_f32; rows * width];
    for (row, (i, search)) in picked.iter().enumerate() {
        let l = link(*i);
        for (col, &t) in columns.iter().enumerate() {
            let at = row * width + col;
            if t == search.1 || l.also.contains(&t) {
                if let Some(r) = right.get_mut(at) {
                    *r = 1.0;
                }
            } else if l.unsure.contains(&t)
                && let Some(o) = out.get_mut(at)
            {
                *o = 1.0;
            }
        }
    }
    let queries: Vec<Vec<u32>> = picked.iter().map(|(_, s)| s.0.clone()).collect();
    let tokens = |columns: &[usize]| -> Vec<Vec<u32>> {
        columns
            .iter()
            .filter_map(|&t| split.train.titles.get(t).cloned())
            .collect()
    };
    let (own_columns, wrong_columns) = columns.split_at(rows.min(columns.len()));
    let q = model.forward_texts(&queries, device)?;
    let mut t = model.forward_texts(&tokens(own_columns), device)?;
    if !wrong_columns.is_empty() {
        // The titles judged not to suit are encoded as they stand: the searches move away
        // from them, but they don't move, so training keeps nothing of how they were worked
        // out. Kept for learning, a few with long descriptions ran out of memory.
        let wrong = model
            .valid()
            .forward_texts(&tokens(wrong_columns), device)?;
        let wrong = Tensor::<2>::from_data(wrong.into_data(), device);
        t = Tensor::cat(vec![t, wrong], 0);
    }
    let scores = q.matmul(t.transpose()).div_scalar(TEMPERATURE);
    let right = Tensor::<2>::from_data(TensorData::new(right, [rows, width]), device);
    let out = Tensor::<2>::from_data(TensorData::new(out, [rows, width]), device);
    // How unlikely the right ones are, against every other one left in, row by row.
    let each_way = |scores: Tensor<2>, right: Tensor<2>, out: Tensor<2>| {
        let p = softmax(scores - out.mul_scalar(LEFT_OUT), 1);
        (p * right)
            .sum_dim(1)
            .clamp_min(1.0e-12)
            .log()
            .sum()
            .neg()
            .div_scalar(rows as f64)
    };
    // Titles against searches: only the batch's own titles, as the others have no search.
    let square = |m: Tensor<2>| m.slice([0..rows, 0..rows]).transpose();
    let searches_way = each_way(scores.clone(), right.clone(), out.clone());
    let titles_way = each_way(square(scores), square(right), square(out));
    Some((searches_way + titles_way).div_scalar(2.0))
}

/// A batch's titles: each search's own, then up to `most` of the titles judged not to suit
/// one, each once, taken a search at a time (every search's first, then every second…) so
/// each search keeps some.
fn columns(own: &[usize], nots: &[&[usize]], most: usize) -> Vec<usize> {
    let mut columns = own.to_vec();
    let deepest = nots.iter().map(|n| n.len()).max().unwrap_or(0);
    let mut added = 0;
    for depth in 0..deepest {
        for t in nots.iter().filter_map(|n| n.get(depth)) {
            if added == most {
                return columns;
            }
            if !columns.contains(t) {
                columns.push(*t);
                added += 1;
            }
        }
    }
    columns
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
