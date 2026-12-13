//! Fine-tuning a narrator's voice into the speech model, from lines read in that voice: each
//! line's text and its frames' codec codes, and the voice's speaker vector.
//!
//! The steps are those of the publisher's fine-tuning with its alignment bugs fixed: the text
//! passes through `text_projection` as at reading time, the talker's loss shifts its labels
//! once so the end of a line is learned, and the code predictor reads the talker's state before
//! each frame and learns each codebook without a shift between them
//! ([`helicon_models::speech`]). The weights stay in bfloat16 on the GPU, widened where
//! they're used, and AdamW keeps 32-bit moments in the computer's memory and rounds each new
//! weight to bfloat16 stochastically ([`adamw`]). The text's embedding table is frozen.
//!
//! After each pass the voice is written as `epoch-<n>.bpk`, its speaker vector as codec token
//! [`SPEAKER_ROW`], and each step's losses go to `metrics.jsonl`.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::optim::GradientsParams;
use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData, bf16};
use helicon_models::Bpe;
use helicon_models::speech::speaker::mel;
use helicon_models::speech::{Batch, GROUPS, Line, Precision, Speech, SpeechConfig};
use serde::Deserialize;

use crate::data::mix;

pub mod adamw;

use adamw::{Settings, Slot};

/// AdamW's settings: the publisher's recommended learning rate, with weight decay as usual.
pub const SETTINGS: Settings = Settings {
    rate: 2.0e-6,
    beta1: 0.9,
    beta2: 0.999,
    epsilon: 1.0e-8,
    weight_decay: 0.01,
};

/// Passes over the lines.
pub const EPOCHS: usize = 10;

/// Lines read together.
pub const BATCH: usize = 2;

/// Batches whose gradients are added before a step.
pub const ACCUMULATE: usize = 4;

/// The longest the gradient of all weights together may be; a longer one is shortened.
pub const CLIP: f32 = 1.0;

/// The code predictor's loss counts this much beside the talker's.
pub const RESIDUAL_WEIGHT: f32 = 0.3;

/// The codec token the voice's speaker vector is written as.
pub const SPEAKER_ROW: usize = 3000;

/// Seeds the order of the lines and the rounding.
const SEED: u64 = 0x5eed_0fa1_0ce5;

/// A line of the training file, as the publisher's `prepare_data.py` writes it; other fields
/// are ignored.
#[derive(Deserialize)]
struct Record {
    text: String,
    audio_codes: Vec<Vec<u32>>,
}

/// The lines in the JSON Lines file `path`, each prompt's ids made with `bpe` as the
/// publisher's processor makes them: `<|im_start|>`, then `assistant\n` and the text.
///
/// # Errors
///
/// The file can't be read, a line isn't a record, or a frame hasn't 16 codes.
pub fn read_lines(path: &Path, bpe: &Bpe) -> Result<Vec<Line>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("{} can't be read: {e}", path.display()))?;
    let start = bpe
        .special("<|im_start|>")
        .ok_or("the tokenizer has no <|im_start|>")?;
    let mut lines = Vec::new();
    for (n, row) in text
        .lines()
        .enumerate()
        .filter(|(_, r)| !r.trim().is_empty())
    {
        let record: Record =
            serde_json::from_str(row).map_err(|e| format!("line {}: {e}", n + 1))?;
        let mut ids = vec![start];
        ids.extend(
            bpe.ids(&format!("assistant\n{}", record.text))
                .map_err(|e| format!("line {}: {e}", n + 1))?,
        );
        let codes = record
            .audio_codes
            .iter()
            .map(|frame| <[u32; GROUPS]>::try_from(frame.as_slice()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| format!("line {}: a frame hasn't {GROUPS} codes", n + 1))?;
        lines.push(Line { ids, codes });
    }
    Ok(lines)
}

/// The order lines are read in on pass `epoch`: shuffled, the same on every run.
pub fn order(count: usize, epoch: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..count).collect();
    let mut state = SEED ^ (epoch as u64).wrapping_mul(0x9e37_79b9);
    for i in (1..order.len()).rev() {
        state = mix(state);
        let j = usize::try_from(state % (i as u64 + 1)).unwrap_or(0);
        order.swap(i, j);
    }
    order
}

/// The state of each weight that trains, with its place in the order the model visits them.
struct Trainable {
    slots: HashMap<ParamId, (usize, Slot)>,
}

/// Collects every weight that trains, as bfloat16 bits.
struct Collect {
    slots: HashMap<ParamId, (usize, Slot)>,
    error: Option<String>,
}

impl ModuleVisitor for Collect {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let value = param.val();
        if !value.is_require_grad() || self.error.is_some() {
            return;
        }
        if value.dtype() != DType::BF16 {
            self.error = Some(format!("a weight is {:?}, not bfloat16", value.dtype()));
            return;
        }
        match value.into_data().try_to_vec::<bf16>() {
            Ok(values) => {
                let place = self.slots.len();
                let bits = values.iter().map(|v| v.to_bits()).collect();
                self.slots.insert(param.id, (place, Slot::new(bits)));
            }
            Err(e) => self.error = Some(format!("{e:?}")),
        }
    }
}

/// Adds each weight's gradient to its sum, at 32 bits.
struct Accumulate<'a> {
    grads: GradientsParams,
    sums: &'a mut HashMap<ParamId, Tensor<1>>,
}

impl ModuleVisitor for Accumulate<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(grad) = self.grads.remove::<D>(param.id) {
            let count = grad.shape().num_elements();
            let grad = grad.cast(FloatDType::F32).reshape([count]);
            let sum = match self.sums.remove(&param.id) {
                Some(sum) => sum + grad,
                None => grad,
            };
            self.sums.insert(param.id, sum);
        }
    }
}

/// Takes an AdamW step for every weight with a gradient sum and puts the new weights in place.
struct Step<'a> {
    trainable: &'a mut Trainable,
    sums: HashMap<ParamId, Tensor<1>>,
    scale: f32,
    step: u32,
    settings: Settings,
    device: Device,
    error: Option<String>,
}

impl ModuleMapper for Step<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let Some(sum) = self.sums.remove(&param.id) else {
            return param;
        };
        let Some((place, slot)) = self.trainable.slots.get_mut(&param.id) else {
            self.error = Some("a gradient for a weight that doesn't train".to_owned());
            return param;
        };
        let grad = match sum.cast(FloatDType::BF16).into_data().try_to_vec::<bf16>() {
            Ok(values) => values,
            Err(e) => {
                self.error = Some(format!("{e:?}"));
                return param;
            }
        };
        let grad: Vec<f32> = grad.iter().map(|g| g.to_f32() * self.scale).collect();
        let seed = mix(SEED ^ (u64::from(self.step) << 24) ^ *place as u64);
        adamw::update(slot, &grad, self.step, &self.settings, seed);
        let values: Vec<bf16> = slot.bits.iter().map(|&b| bf16::from_bits(b)).collect();
        let shape = param.shape();
        let device = &self.device;
        param.map(|_| {
            Tensor::<D>::from_data(TensorData::new(values, shape), (device, DType::BF16))
                .autodiff()
                .require_grad()
        })
    }
}

/// What a step's batches came to.
#[derive(Default)]
struct Tally {
    loss: f64,
    talker: f64,
    residual: f64,
    batches: usize,
}

/// Fine-tunes the model of shape `config` in `model_file` on `lines` with `speaker`'s vector,
/// on `device`, writing each pass's voice and the metrics into the folder `out`.
pub fn run(
    config: &SpeechConfig,
    lines: &[Line],
    speaker: &[f32],
    model_file: &Path,
    out: &Path,
    device: &Device,
) -> Result<(), String> {
    if speaker.len() != config.talker.width {
        return Err(format!(
            "the speaker vector has {} numbers, not {}",
            speaker.len(),
            config.talker.width
        ));
    }
    if lines.is_empty() {
        return Err("no lines to train on".to_owned());
    }
    let bytes = std::fs::read(model_file)
        .map_err(|e| format!("{} can't be read: {e}", model_file.display()))?;
    let model = config
        .load(bytes, device, Precision::Stored)
        .map_err(|e| e.to_string())?;
    let (mut model, mut trainable) = prepare(model)?;
    let weights: usize = trainable.slots.values().map(|(_, s)| s.bits.len()).sum();
    println!(
        "{} lines, {} weights train; {EPOCHS} passes of batches of {BATCH}, {ACCUMULATE} added before each step",
        lines.len(),
        weights
    );
    let speaker =
        Tensor::<1>::from_data(TensorData::new(speaker.to_vec(), [speaker.len()]), device);
    let mut metrics = std::fs::File::create(out.join("metrics.jsonl"))
        .map_err(|e| format!("metrics.jsonl: {e}"))?;
    let started = Instant::now();
    let mut step = 0_u32;
    for epoch in 0..EPOCHS {
        let order = order(lines.len(), epoch);
        let picked: Vec<Line> = order
            .iter()
            .filter_map(|&i| lines.get(i).cloned())
            .collect();
        let batches: Vec<Batch> = picked
            .chunks(BATCH)
            .map(|chunk| Batch::new(config, chunk))
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;
        let mut epoch_tally = Tally::default();
        for group in batches.chunks(ACCUMULATE) {
            step += 1;
            let t = Instant::now();
            let (next, tally, norm) = train_step(
                model,
                &mut trainable,
                group,
                &speaker,
                (step, &SETTINGS),
                device,
            )?;
            model = next;
            let line = serde_json::json!({
                "epoch": epoch, "step": step, "loss": tally.loss / tally.batches as f64,
                "talker": tally.talker / tally.batches as f64,
                "residual": tally.residual / tally.batches as f64, "norm": norm,
                "seconds": t.elapsed().as_secs_f64(), "elapsed": started.elapsed().as_secs_f64(),
            });
            writeln!(metrics, "{line}").map_err(|e| format!("metrics.jsonl: {e}"))?;
            epoch_tally.loss += tally.loss;
            epoch_tally.talker += tally.talker;
            epoch_tally.residual += tally.residual;
            epoch_tally.batches += tally.batches;
        }
        let n = epoch_tally.batches.max(1) as f64;
        println!(
            "pass {epoch}: loss {:.4}, talker {:.4}, code predictor {:.4}; {:.0} s in all",
            epoch_tally.loss / n,
            epoch_tally.talker / n,
            epoch_tally.residual / n,
            started.elapsed().as_secs_f64()
        );
        let path = out.join(format!("epoch-{epoch}.bpk"));
        model
            .valid()
            .with_codec_row(SPEAKER_ROW, speaker.clone())
            .and_then(|m| m.save(&path))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// `model` ready to train, its text table frozen, with the state of each weight that trains.
fn prepare(model: Speech) -> Result<(Speech, Trainable), String> {
    let model = model.freeze_text_table().train();
    let mut collect = Collect {
        slots: HashMap::new(),
        error: None,
    };
    model.visit(&mut collect);
    match collect.error {
        Some(why) => Err(why),
        None => Ok((
            model,
            Trainable {
                slots: collect.slots,
            },
        )),
    }
}

/// One step, the `step`th, with `settings`: the gradients of `group`'s batches added, then
/// AdamW. Returns the model, the batches' losses and the gradient's length before clipping.
fn train_step(
    mut model: Speech,
    trainable: &mut Trainable,
    group: &[Batch],
    speaker: &Tensor<1>,
    (step, settings): (u32, &Settings),
    device: &Device,
) -> Result<(Speech, Tally, f32), String> {
    let mut sums = HashMap::new();
    let mut tally = Tally::default();
    for batch in group {
        let read = model.read(batch, speaker.clone(), device);
        let losses = Speech::losses(&read, batch, device);
        let loss = losses.talker.clone() + losses.residual.clone().mul_scalar(RESIDUAL_WEIGHT);
        let talker = f64::from(losses.talker.into_scalar::<f32>());
        let residual = f64::from(losses.residual.into_scalar::<f32>());
        tally.talker += talker;
        tally.residual += residual;
        tally.loss += talker + f64::from(RESIDUAL_WEIGHT) * residual;
        tally.batches += 1;
        // The publisher's trainer divides each batch's loss by the batches added, even for a
        // pass's last, shorter group.
        #[allow(clippy::cast_precision_loss, reason = "4")]
        let grads = loss.div_scalar(ACCUMULATE as f32).backward();
        let mut accumulate = Accumulate {
            grads: GradientsParams::from_grads(grads, &model),
            sums: &mut sums,
        };
        model.visit(&mut accumulate);
    }
    let squares = sums
        .values()
        .map(|g| g.clone().square().sum())
        .reduce(|a, b| a + b)
        .ok_or("no weight has a gradient")?;
    let norm = squares.into_scalar::<f32>().sqrt();
    let scale = (CLIP / (norm + 1.0e-6)).min(1.0);
    let mut mapper = Step {
        trainable,
        sums,
        scale,
        step,
        settings: *settings,
        device: device.clone(),
        error: None,
    };
    model = model.map(&mut mapper);
    match mapper.error {
        Some(why) => Err(why),
        None => Ok((model, tally, norm)),
    }
}

/// Reads the speaker vector: a JSON list of numbers.
///
/// # Errors
///
/// The file can't be read or isn't a list of numbers.
pub fn read_speaker(path: &Path) -> Result<Vec<f32>, String> {
    let text = std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))?;
    serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// A 24 kHz mono WAV's samples, from -1 to 1, as the speaker encoder reads them.
///
/// # Errors
///
/// The file can't be read, or isn't 24 kHz mono.
pub fn read_recording(path: &Path) -> Result<Vec<f32>, String> {
    let fail = |e: hound::Error| format!("{} can't be read: {e}", path.display());
    let mut reader = hound::WavReader::open(path).map_err(fail)?;
    let spec = reader.spec();
    if spec.sample_rate != mel::SAMPLE_RATE || spec.channels != 1 {
        return Err(format!(
            "{}: {} Hz, {} channels; {} Hz mono is needed",
            path.display(),
            spec.sample_rate,
            spec.channels,
            mel::SAMPLE_RATE
        ));
    }
    match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.map_err(fail)).collect(),
        hound::SampleFormat::Int => {
            #[allow(clippy::cast_precision_loss, reason = "samples are at most 32 bits")]
            let scale = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| {
                    s.map(|v| {
                        #[allow(clippy::cast_precision_loss, reason = "a sample")]
                        let v = v as f32;
                        v / scale
                    })
                    .map_err(fail)
                })
                .collect()
        }
    }
}

#[cfg(test)]
mod tests;
