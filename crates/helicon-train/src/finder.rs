//! `helicon-train text-finder`: fine-tunes the text finder on made-up signs (`helicon-signs`)
//! with the publisher's objective for PP-OCRv6 small's detector (`PP-OCRv6_small_det.yml`):
//! differentiable binarisation with `DBLoss`, its main loss `DiceFocalLoss` (focal α 0.25,
//! γ 2.5).
//!
//! A second head like the finder's, from random weights, reads the same features into a
//! threshold map T; the binary map is `1 / (1 + e^(−50 (P − T)))` from it and the finder's
//! probabilities P. The loss is `5 × (dice + focal)(P) + 10 × L1(T) + (dice + focal)(B)` over
//! the maps `maps.rs` makes, with the shrink ratio of 0.6 the publisher's rising ratio ends at.
//! For the first 300 steps (at most a tenth of the run) only the new head learns, and the
//! finder never learns from T: the new head's errors would pull the finder's features about.
//! The whole finder learns: keeping its backbone fixed (`TextFinder::with_backbone_fixed`)
//! made its boxes worse.
//!
//! Each picture is scaled by 0.7 to 1.5, mirrored half the time as the publisher's are, and
//! cropped to 640 × 640 (black where the picture doesn't reach); lines cut by the crop are
//! ignored. One picture in twenty is held back and its loss reported after every pass. The
//! finder is written after every pass, without the threshold head, as `finder-<pass>.bpk`
//! for `helicon-eval finder-score`.

mod maps;

use std::path::{Path, PathBuf};

use burn::module::Module;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, Tensor, TensorData};
use helicon_models::TextFinder;
use helicon_models::text_finder::Head;
use helicon_signs::files::read_png;
use helicon_signs::picture::Picture;
use helicon_signs::shape::{Rng, mix};
use serde::Deserialize;

use maps::{Maps, Point, maps};

/// The crop each picture is trained at.
const SIDE: usize = 640;

/// Pictures a step.
const BATCH: usize = 8;

/// The highest learning rate, reached after the warm-up and then lowered along a cosine.
const RATE: f64 = 1.0e-6;

/// Steps the learning rate rises over.
const WARM_UP: usize = 200;

/// Steps only the threshold head learns for, at most a tenth of the run.
const HEAD_ONLY: usize = 300;

/// Decoupled weight decay, near the publisher's L2 of 1e-5.
const WEIGHT_DECAY: f32 = 1.0e-5;

/// The steepness of the binarisation (`k`).
const STEEPNESS: f64 = 50.0;

/// The weights of the shrink map's and the threshold map's losses (`alpha`, `beta`).
const WEIGHTS: [f64; 2] = [5.0, 10.0];

/// The focal loss's α and γ.
const FOCAL: [f64; 2] = [0.25, 2.5];

/// Keeps the losses' divisions and logarithms finite.
const EPSILON: f64 = 1.0e-6;

/// The shrink ratio: where the publisher's, rising from 0.4, ends, and what the finder's boxes,
/// widened by 1.4 when read, fit.
const SHRINK: f64 = 0.6;

/// The random numbers' seed when none is given: the threshold head's start and the order and
/// crops of the pictures follow from it.
pub const SEED: u64 = 0x7E47_F1DE;

/// The finder and the threshold head trained beside it.
#[derive(Module, Debug)]
struct Trainee {
    finder: TextFinder,
    threshold: Head,
}

/// A label file, as `helicon-train signs` writes it.
#[derive(Deserialize)]
struct Labels {
    boxes: Vec<Label>,
}

/// One line.
#[derive(Deserialize)]
struct Label {
    quad: [Point; 4],
    kind: String,
}

/// One crop ready for the model: its pixels, red, green and blue row by row, and its maps.
struct Example {
    pixels: Vec<u8>,
    maps: Maps,
}

/// Fine-tunes the finder in `finder` on the set in `set` for `passes` passes from `seed`,
/// writing each pass's finder and a log line into `out`, which mustn't exist.
pub fn run(
    set: &Path,
    finder: &Path,
    out: &Path,
    passes: usize,
    seed: u64,
    device: &Device,
) -> Result<(), String> {
    if out.exists() {
        return Err(format!("{} already exists", out.display()));
    }
    let pictures = pictures(set)?;
    let (held_back, training): (Vec<_>, Vec<_>) = pictures
        .into_iter()
        .enumerate()
        .partition(|(i, _)| i % 20 == 0);
    let held_back: Vec<PathBuf> = held_back.into_iter().map(|(_, p)| p).collect();
    let training: Vec<PathBuf> = training.into_iter().map(|(_, p)| p).collect();
    if training.len() < BATCH {
        return Err(format!(
            "{} pictures to train on, fewer than a step's {BATCH}",
            training.len()
        ));
    }
    std::fs::create_dir_all(out).map_err(|e| format!("{} can't be made: {e}", out.display()))?;
    let bytes =
        std::fs::read(finder).map_err(|e| format!("{} can't be read: {e}", finder.display()))?;
    device.seed(seed);
    let finder = TextFinder::load(bytes, device).map_err(|e| e.to_string())?;
    let mut model = Trainee {
        finder,
        threshold: Head::init(device),
    }
    .train();
    let mut optimizer = AdamWConfig::new().with_weight_decay(WEIGHT_DECAY).init();
    let steps_per_pass = training.len() / BATCH;
    let steps = steps_per_pass * passes;
    let head_only = HEAD_ONLY.min(steps / 10);
    let mut rng = Rng::new(seed);
    let mut step = 0;
    println!(
        "{} pictures to train on, {} held back; {steps_per_pass} steps a pass",
        training.len(),
        held_back.len()
    );
    for pass in 1..=passes {
        let mut order: Vec<usize> = (0..training.len()).collect();
        shuffle(&mut rng, &mut order);
        let mut total = 0.0;
        for chunk in order.as_chunks::<BATCH>().0 {
            let paths: Vec<&Path> = chunk
                .iter()
                .filter_map(|&i| training.get(i))
                .map(PathBuf::as_path)
                .collect();
            let seeds: Vec<u64> = paths.iter().map(|_| rng.bits()).collect();
            let batch = examples(&paths, &seeds, SHRINK)?;
            let loss = loss(&model, batch, step < head_only, device)?;
            let value: f32 = loss.clone().into_scalar();
            total += f64::from(value);
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(rate(step, steps), model, grads);
            step += 1;
            if step % 50 == 0 {
                println!("step {step}: loss {value:.4}");
            }
        }
        let held = held_back_loss(&model.valid(), &held_back, device)?;
        #[allow(clippy::cast_precision_loss, reason = "step counts")]
        let mean = total / steps_per_pass.max(1) as f64;
        println!("pass {pass}: training loss {mean:.4}, held back {held:.4}");
        let file = out.join(format!("finder-{pass}.bpk"));
        model
            .valid()
            .finder
            .save(&file)
            .map_err(|e| e.to_string())?;
        let line = format!(
            "{{\"pass\":{pass},\"steps\":{step},\"training\":{mean},\"held_back\":{held}}}\n"
        );
        append(&out.join("log.jsonl"), &line)?;
    }
    Ok(())
}

/// The learning rate at `step` of `steps`: rising over the warm-up, then down a cosine.
fn rate(step: usize, steps: usize) -> f64 {
    #[allow(clippy::cast_precision_loss, reason = "step counts")]
    let (s, n, w) = (step as f64, steps.max(1) as f64, WARM_UP as f64);
    if s < w {
        RATE * (s + 1.0) / w
    } else {
        RATE * 0.5 * (1.0 + (std::f64::consts::PI * (s - w) / (n - w).max(1.0)).cos())
    }
}

/// Shuffles `items` (Fisher and Yates).
fn shuffle(rng: &mut Rng, items: &mut [usize]) {
    for i in (1..items.len()).rev() {
        items.swap(i, rng.below(i + 1));
    }
}

/// The pictures of the set, in name order.
fn pictures(set: &Path) -> Result<Vec<PathBuf>, String> {
    let entries =
        std::fs::read_dir(set).map_err(|e| format!("{} can't be read: {e}", set.display()))?;
    let mut out: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "png") && p.with_extension("json").exists())
        .collect();
    out.sort();
    Ok(out)
}

/// Appends a line to a file.
fn append(path: &Path, line: &str) -> Result<(), String> {
    use std::io::Write;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut f| f.write_all(line.as_bytes()))
        .map_err(|e| format!("{} can't be written: {e}", path.display()))
}

/// The crops for a batch, made on as many threads as pictures, each from its own seed.
fn examples(paths: &[&Path], seeds: &[u64], ratio: f64) -> Result<Vec<Example>, String> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = paths
            .iter()
            .zip(seeds)
            .map(|(&path, &seed)| scope.spawn(move || example(path, Some(seed), ratio)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().map_err(|_| "a crop's thread failed".to_owned())?)
            .collect()
    })
}

/// One picture's crop: scaled, mirrored and placed at random from `seed`, or, with none, at
/// its own size from the top left, as held-back pictures are read.
fn example(path: &Path, seed: Option<u64>, ratio: f64) -> Result<Example, String> {
    let (rgb, width, height) = read_png(path)?;
    let text = std::fs::read_to_string(path.with_extension("json")).map_err(|e| {
        format!(
            "{} can't be read: {e}",
            path.with_extension("json").display()
        )
    })?;
    let labels: Labels =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    #[allow(clippy::cast_precision_loss, reason = "picture sides")]
    let (w, h) = (width as f64, height as f64);
    let (scale, mirror, left, top) = match seed {
        Some(seed) => {
            let mut rng = Rng::new(mix(seed));
            let scale = rng.range(0.7, 1.5);
            let mirror = rng.chance(0.5);
            #[allow(clippy::cast_precision_loss, reason = "picture sides")]
            let side = SIDE as f64;
            let left = rng.range(0.0, (w * scale - side).max(0.0));
            let top = rng.range(0.0, (h * scale - side).max(0.0));
            (scale, mirror, left.floor(), top.floor())
        }
        None => (1.0, false, 0.0, 0.0),
    };
    let picture = Picture::from_rgb(&rgb, width, height);
    #[allow(clippy::cast_possible_truncation, reason = "a scale near one")]
    let window = picture.window(
        scale as f32,
        [left as f32, top as f32],
        [SIDE, SIDE],
        mirror,
    );
    let mut pixels = window.to_rgb();
    // Black where the scaled picture doesn't reach.
    #[allow(clippy::cast_precision_loss, reason = "picture sides")]
    let reach = |i: usize, size: f64, start: f64| (i as f64 + start) < size;
    for y in 0..SIDE {
        for x in 0..SIDE {
            let xs = if mirror { SIDE - 1 - x } else { x };
            if !(reach(xs, w * scale, left) && reach(y, h * scale, top))
                && let Some(p) = pixels.get_mut((y * SIDE + x) * 3..(y * SIDE + x) * 3 + 3)
            {
                p.fill(0);
            }
        }
    }
    #[allow(clippy::cast_precision_loss, reason = "picture sides")]
    let side = SIDE as f64;
    let lines: Vec<([Point; 4], bool)> = labels
        .boxes
        .iter()
        .filter_map(|label| {
            let quad = label.quad.map(|[x, y]| {
                let (sx, sy) = (x * scale - left, y * scale - top);
                [if mirror { side - sx } else { sx }, sy]
            });
            // Mirroring turns the corners anticlockwise; put them back clockwise.
            let quad = if mirror {
                [quad[1], quad[0], quad[3], quad[2]]
            } else {
                quad
            };
            let outside = quad.iter().all(|p| p[0] < 0.0)
                || quad.iter().all(|p| p[0] > side)
                || quad.iter().all(|p| p[1] < 0.0)
                || quad.iter().all(|p| p[1] > side);
            let cut = quad
                .iter()
                .any(|p| p[0] < 0.0 || p[1] < 0.0 || p[0] > side || p[1] > side);
            (!outside).then_some((quad, label.kind == "text" && !cut))
        })
        .collect();
    Ok(Example {
        pixels,
        maps: maps(SIDE, SIDE, &lines, ratio),
    })
}

/// A batch of one map from every example, `[pictures, 1, side, side]`.
fn stacked(batch: &[Example], pick: fn(&Maps) -> &Vec<f32>, device: &Device) -> Tensor<4> {
    let values: Vec<f32> = batch
        .iter()
        .flat_map(|e| pick(&e.maps).iter().copied())
        .collect();
    Tensor::from_data(
        TensorData::new(values, [batch.len(), 1, SIDE, SIDE]),
        device,
    )
}

/// Dice plus focal loss of probabilities `p` against `truth` where `mask` is set, as the
/// publisher's `DiceFocalLoss`.
fn dice_focal(p: Tensor<4>, truth: Tensor<4>, mask: Tensor<4>) -> Tensor<1> {
    let intersection = (p.clone() * truth.clone() * mask.clone()).sum();
    let union = (p.clone() * mask.clone()).sum() + (truth.clone() * mask.clone()).sum() + EPSILON;
    let dice = intersection.mul_scalar(-2.0).div(union).add_scalar(1.0);
    let p = p.clamp(EPSILON, 1.0 - EPSILON);
    let miss = truth.clone().neg().add_scalar(1.0);
    let cross = (truth.clone() * p.clone().log()
        + miss.clone() * p.clone().neg().add_scalar(1.0).log())
    .neg();
    let p_true = p.clone() * truth.clone() + p.neg().add_scalar(1.0) * miss.clone();
    let alpha = truth.mul_scalar(FOCAL[0]) + miss.mul_scalar(1.0 - FOCAL[0]);
    let focal = alpha * p_true.neg().add_scalar(1.0).powf_scalar(FOCAL[1]) * cross;
    let focal = (focal * mask.clone())
        .sum()
        .div(mask.sum().add_scalar(EPSILON));
    dice + focal
}

/// The publisher's `DBLoss` for a batch, T read from features the finder's gradients don't
/// reach; with `head_only`, only the threshold map's L1.
fn loss(
    model: &Trainee,
    batch: Vec<Example>,
    head_only: bool,
    device: &Device,
) -> Result<Tensor<1>, String> {
    let shrink = stacked(&batch, |m| &m.shrink, device);
    let shrink_mask = stacked(&batch, |m| &m.shrink_mask, device);
    let threshold = stacked(&batch, |m| &m.threshold, device);
    let threshold_mask = stacked(&batch, |m| &m.threshold_mask, device);
    let inputs = batch
        .iter()
        .map(|e| TextFinder::prepare(&e.pixels, SIDE, SIDE, device).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let input = Tensor::cat(inputs, 0);
    let l1 = |t: Tensor<4>| {
        ((t - threshold.clone()).abs() * threshold_mask.clone())
            .sum()
            .div(threshold_mask.clone().sum().add_scalar(EPSILON))
            .mul_scalar(WEIGHTS[1])
    };
    if head_only {
        // The finder read without recording its graph: a recorded one no backward pass goes
        // through is never freed.
        let features = Tensor::from_inner(model.finder.valid().features(input.inner()));
        return Ok(l1(sigmoid(model.threshold.logits(features))));
    }
    let features = model.finder.features(input);
    let p = sigmoid(model.finder.logits(features.clone()));
    // T from features the finder's gradients don't reach: the new head's errors stay its own.
    let t = sigmoid(model.threshold.logits(features.detach()));
    let b = sigmoid((p.clone() - t.clone()).mul_scalar(STEEPNESS));
    Ok(
        dice_focal(p, shrink.clone(), shrink_mask.clone()).mul_scalar(WEIGHTS[0])
            + l1(t)
            + dice_focal(b, shrink, shrink_mask),
    )
}

/// The mean loss over the held-back pictures, each at its own size from the top left.
fn held_back_loss(model: &Trainee, pictures: &[PathBuf], device: &Device) -> Result<f64, String> {
    let mut total = 0.0;
    for path in pictures {
        let example = example(path, None, SHRINK)?;
        let value: f32 = loss(model, vec![example], false, device)?.into_scalar();
        total += f64::from(value);
    }
    #[allow(clippy::cast_precision_loss, reason = "picture counts")]
    let mean = total / pictures.len().max(1) as f64;
    Ok(mean)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How many of the finder's weights a backward pass reaches.
    fn reached(finder: TextFinder) -> usize {
        let finder = finder.train();
        let pictures = Tensor::<4>::ones([1, 3, 64, 64], &Device::flex());
        let loss = finder.probabilities(pictures).sum();
        GradientsParams::from_grads(loss.backward(), &finder).len()
    }

    #[test]
    fn only_the_pyramid_and_the_head_learn() {
        let device = Device::flex();
        let all = reached(TextFinder::init(&device));
        let fixed = reached(TextFinder::init(&device).with_backbone_fixed());
        assert!(fixed > 0, "nothing learns");
        assert!(fixed < all, "the backbone still learns");
    }
}
