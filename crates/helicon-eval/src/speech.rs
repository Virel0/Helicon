//! `helicon-eval check qwen3-tts-12hz-1.7b-base`: Helicon's speech model against the
//! publisher's `qwen_tts` code.
//!
//! There's no Rust implementation to compare with, so the reference is fixtures made once with
//! the publisher's code at full precision (`fixtures/qwen3-tts/make.py`): a batch of two lines
//! of different lengths laid out as the publisher's fine-tuning lays them out, with codes and a
//! speaker's vector from formulas both sides follow. For every position of each line the best
//! first code and the scores' log-sum-exp are checked, with every score at three positions
//! (the codec's start, five frames on, and the last frame, which should score the end); for
//! every frame the best code and log-sum-exp of codebooks 1 to 15, with every score of
//! codebooks 1, 8 and 15 for the first frame; and the batch's two losses.

use std::collections::BTreeMap;
use std::path::Path;

use burn::tensor::{Device, Tensor, TensorData};
use helicon_models::speech::{self, Batch, Line, Losses, Precision, Speech, SpeechConfig};
use serde::Deserialize;

use crate::beats::widest;

/// The most a score, or a log-sum-exp of scores, may differ from the reference's. Both sides
/// work at 32 bits, summing in different orders; the largest gaps seen were 1.0e-3 in a
/// log-sum-exp and 8e-5 in a score, on the CPU and through Vulkan, for scores of about 10.
const TOLERANCE: f32 = 2.0e-3;

/// The most a loss may differ from the reference's; the largest gap seen was 4e-6.
const LOSS_TOLERANCE: f64 = 1.0e-4;

/// The fixtures.
#[derive(Deserialize)]
struct Fixtures {
    talker_loss: f64,
    residual_loss: f64,
    cases: Vec<Case>,
}

/// One line, and what the reference made of it.
#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
    frames: usize,
    argmax: Vec<i64>,
    logsumexp: Vec<f32>,
    scores: BTreeMap<String, Vec<f32>>,
    residual_argmax: Vec<Vec<i64>>,
    residual_logsumexp: Vec<Vec<f32>>,
    residual_scores: BTreeMap<String, Vec<f32>>,
}

/// A frame's code in one codebook, as `make.py` makes it.
fn code(line: u32, frame: u32, group: u32) -> u32 {
    (frame * 131 + group * 577 + line * 997 + (frame * group) % 17) % 2048
}

/// The speaker's vector, as `make.py` makes it.
fn speaker(width: usize, device: &Device) -> Tensor<1> {
    #[allow(clippy::cast_precision_loss, reason = "a few thousand")]
    let values: Vec<f32> = (0..width)
        .map(|i| {
            let i = i as f64;
            #[allow(clippy::cast_possible_truncation, reason = "compared at 32 bits")]
            let v = (0.04 * (0.37 * i + 1.3).sin() + 0.01 * (0.11 * i).cos()) as f32;
            v
        })
        .collect();
    Tensor::from_data(TensorData::new(values, [width]), device)
}

/// The values of `t`.
fn values<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>, String> {
    t.into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("{e:?}"))
}

/// The best index of each row of `rows` (each `width` long).
fn best(rows: &[f32], width: usize) -> Vec<i64> {
    rows.chunks(width)
        .map(|row| {
            let mut top = 0;
            for (i, v) in row.iter().enumerate() {
                if row.get(top).is_some_and(|t| v > t) {
                    top = i;
                }
            }
            i64::try_from(top).unwrap_or(-1)
        })
        .collect()
}

/// The log-sum-exp of each row of `rows` (each `width` long).
fn logsumexp(rows: &[f32], width: usize) -> Vec<f32> {
    rows.chunks(width)
        .map(|row| {
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = row.iter().map(|&v| f64::from(v - top).exp()).sum();
            #[allow(clippy::cast_possible_truncation, reason = "compared at 32 bits")]
            let lse = top + sum.ln() as f32;
            lse
        })
        .collect()
}

/// How one line compares: the best codes that differ, and the largest gaps.
#[derive(Default)]
struct Gaps {
    best_differ: usize,
    lse: f32,
    scores: f32,
    residual_best_differ: usize,
    residual_lse: f32,
    residual_scores: f32,
}

impl Gaps {
    fn ok(&self) -> bool {
        self.best_differ == 0
            && self.residual_best_differ == 0
            && self.lse <= TOLERANCE
            && self.scores <= TOLERANCE
            && self.residual_lse <= TOLERANCE
            && self.residual_scores <= TOLERANCE
    }
}

/// Compares one line's scores (`scores`, its positions' rows) and residual scores (its
/// frames' rows) with `case`.
fn compare(
    case: &Case,
    scores: &[f32],
    residual: &[f32],
    vocab: usize,
    codes: usize,
) -> Result<Gaps, String> {
    let named = |e: String| format!("{:?}: {e}", case.text);
    let mut gaps = Gaps::default();
    let positions = case.argmax.len();
    let scores = scores
        .get(..positions * vocab)
        .ok_or_else(|| named("too few positions".into()))?;
    gaps.best_differ = best(scores, vocab)
        .iter()
        .zip(&case.argmax)
        .filter(|(a, b)| a != b)
        .count();
    gaps.lse = widest(&logsumexp(scores, vocab), &case.logsumexp).map_err(named)?;
    for (position, theirs) in &case.scores {
        let p: usize = position
            .parse()
            .map_err(|_| named(format!("position {position}")))?;
        let ours = scores
            .get(p * vocab..(p + 1) * vocab)
            .ok_or_else(|| named(format!("no position {p}")))?;
        gaps.scores = gaps.scores.max(widest(ours, theirs).map_err(named)?);
    }
    let groups = speech::GROUPS - 1;
    let ours_best = best(residual, codes);
    let ours_lse = logsumexp(residual, codes);
    for (frame, (theirs_best, theirs_lse)) in case
        .residual_argmax
        .iter()
        .zip(&case.residual_logsumexp)
        .enumerate()
    {
        let rows = frame * groups..(frame + 1) * groups;
        let b = ours_best
            .get(rows.clone())
            .ok_or_else(|| named(format!("no frame {frame}")))?;
        gaps.residual_best_differ += b.iter().zip(theirs_best).filter(|(a, t)| a != t).count();
        let l = ours_lse
            .get(rows)
            .ok_or_else(|| named(format!("no frame {frame}")))?;
        gaps.residual_lse = gaps.residual_lse.max(widest(l, theirs_lse).map_err(named)?);
    }
    for (group, theirs) in &case.residual_scores {
        let g: usize = group
            .parse()
            .map_err(|_| named(format!("codebook {group}")))?;
        let row = g.checked_sub(1).ok_or_else(|| named("codebook 0".into()))?;
        let ours = residual
            .get(row * codes..(row + 1) * codes)
            .ok_or_else(|| named(format!("no codebook {g}")))?;
        gaps.residual_scores = gaps
            .residual_scores
            .max(widest(ours, theirs).map_err(named)?);
    }
    Ok(gaps)
}

/// Checks the converted `file` against the fixtures, on `device`.
pub fn run(file: &Path, fixtures: &Path, device: &Device) -> Result<(), String> {
    let read = |path: &Path| {
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let fixtures: Fixtures =
        serde_json::from_slice(&read(fixtures)?).map_err(|e| format!("the fixtures: {e}"))?;
    let config = SpeechConfig::qwen3_tts_1_7b();
    let model = config
        .load(read(file)?, device, Precision::Full)
        .map_err(|e| e.to_string())?;
    let mut lines = Vec::new();
    for (i, case) in (0_u32..).zip(&fixtures.cases) {
        let frames = u32::try_from(case.frames).map_err(|e| e.to_string())?;
        let codes = (0..frames)
            .map(|f| std::array::from_fn(|g| code(i, f, u32::try_from(g).unwrap_or(0))))
            .collect();
        lines.push(Line {
            ids: case.ids.clone(),
            codes,
        });
    }
    let batch = Batch::new(&config, &lines).map_err(|e| e.to_string())?;
    let started = std::time::Instant::now();
    let speaker = speaker(config.talker.width, device);
    let read = model.read(&batch, speaker, device);
    let Losses { talker, residual } = Speech::losses(&read, &batch, device);
    let talker = f64::from(talker.into_scalar::<f32>());
    let residual_loss = f64::from(residual.into_scalar::<f32>());
    let scores = values(read.scores)?;
    let residual = values(read.residual)?;
    let seconds = started.elapsed().as_secs_f64();
    let row = batch.length * config.codec_vocab;
    let frame = (speech::GROUPS - 1) * config.code_vocab;
    let mut failures = Vec::new();
    let mut first_frame = 0;
    for (i, case) in fixtures.cases.iter().enumerate() {
        let ours = scores
            .get(i * row..(i + 1) * row)
            .ok_or("too few lines read")?;
        let ours_residual = residual
            .get(first_frame * frame..(first_frame + case.frames) * frame)
            .ok_or("too few frames read")?;
        first_frame += case.frames;
        let gaps = compare(
            case,
            ours,
            ours_residual,
            config.codec_vocab,
            config.code_vocab,
        )?;
        println!(
            "line {i}: best codes differ at {} of {} positions, log-sum-exp {:.2e}, scores {:.2e}; codebooks 1-15: best differ {} of {}, log-sum-exp {:.2e}, scores {:.2e}  {}",
            gaps.best_differ,
            case.argmax.len(),
            gaps.lse,
            gaps.scores,
            gaps.residual_best_differ,
            case.frames * (speech::GROUPS - 1),
            gaps.residual_lse,
            gaps.residual_scores,
            if gaps.ok() { "agrees" } else { "DIFFERS" }
        );
        if !gaps.ok() {
            failures.push(format!("line {i}"));
        }
    }
    let losses_ok = (talker - fixtures.talker_loss).abs() <= LOSS_TOLERANCE
        && (residual_loss - fixtures.residual_loss).abs() <= LOSS_TOLERANCE;
    println!(
        "losses: talker {talker:.6} (reference {:.6}), code predictor {residual_loss:.6} (reference {:.6})  {}  {seconds:.1} s",
        fixtures.talker_loss,
        fixtures.residual_loss,
        if losses_ok { "agree" } else { "DIFFER" }
    );
    if !losses_ok {
        failures.push("the losses".to_owned());
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "differs from the reference on {}",
            failures.join(", ")
        ))
    }
}
