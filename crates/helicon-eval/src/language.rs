//! Helicon's Qwen3 against candle's, both reading the publisher's weights at 32 bits (Helicon's
//! from the converted bfloat16 file, the publisher's precision): the same chat-formatted
//! prompts, in several languages and lengths, through both. Every position's last normalised
//! output and the last position's scores must point the same way, and greedy writing must
//! give the same tokens.

use std::path::Path;
use std::time::Instant;

use burn::tensor::{Device, Int, Tensor, TensorData};
use candle_transformers::models::qwen3 as reference;
use helicon_models::language::Cache;
use helicon_models::{Bpe, LanguageModelConfig};

/// The lowest cosine allowed.
const AGREEMENT: f64 = 0.999;
/// Tokens written greedily for each prompt.
const WRITTEN: usize = 48;

/// What's asked, each put in Qwen's chat format without its thinking step.
const QUESTIONS: [&str; 6] = [
    "Name three films about the sea, one line each.",
    "Donne-moi trois films sur la mer, une ligne chacun.",
    "海についての映画を三つ、一行ずつ挙げてください。",
    "Turn this into search filters as JSON: \"a funny space film from the eighties, not too long\"",
    "Wie viele Tage hat ein Schaltjahr?",
    "Summarise in one sentence: A retired lighthouse keeper on a remote northern island finds a \
     washed-up radio that picks up voices from a ship that sank forty years ago. As the storms of \
     the winter close in, he tries to warn the crew of what is coming, while his daughter, on the \
     mainland, begins to fear that the isolation has finally broken him. The film moves between \
     the keeper's lamp room, the frozen harbour and the drowned ship, and ends on a calm morning \
     when the radio falls silent.",
];

/// Checks the converted `file` against the publisher's files in `source`.
pub fn run(source: &Path, file: &Path) -> Result<(), String> {
    let read = |path: &Path| {
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let config = LanguageModelConfig::qwen3_0_6b();
    let device = Device::flex();
    let started = Instant::now();
    let ours = config
        .load(read(file)?, &device)
        .map_err(|e| e.to_string())?;
    println!("loaded ours in {:.1} s", started.elapsed().as_secs_f64());
    let tokens =
        Bpe::from_bytes(&read(&source.join("tokenizer.json"))?).map_err(|e| e.to_string())?;
    let mut theirs = Reference::load(source)?;
    let special = |name: &str| tokens.special(name).ok_or(format!("no {name} token"));
    let (start, end) = (special("<|im_start|>")?, special("<|im_end|>")?);
    let (think, thought) = (special("<think>")?, special("</think>")?);
    let stops = [end, special("<|endoftext|>")?];
    let text = |t: &str| tokens.ids(t).map_err(|e| e.to_string());

    let mut disagree = 0;
    let (mut written, mut seconds) = (0, 0.0);
    for question in QUESTIONS {
        let mut prompt = vec![start];
        prompt.extend(text(&format!("user\n{question}"))?);
        prompt.push(end);
        prompt.extend(text("\n")?);
        prompt.push(start);
        prompt.extend(text("assistant\n")?);
        prompt.push(think);
        prompt.extend(text("\n\n")?);
        prompt.push(thought);
        prompt.extend(text("\n\n")?);

        let hidden = ours.forward(ids_tensor(&prompt, &device), &mut Cache::default());
        let our_hidden = values(hidden.clone())?;
        let their_hidden = theirs.hidden(&prompt)?;
        let [_, count, width] = hidden.dims();
        let last = hidden.slice([0..1, count - 1..count, 0..width]);
        let our_scores = values(ours.scores(last))?;
        let their_scores = theirs.last_scores(&prompt)?;
        let rows = worst_rows(&our_hidden, &their_hidden, width);
        let scores = worst_rows(&our_scores, &their_scores, our_scores.len().max(1));

        let started = Instant::now();
        let our_written = ours
            .generate(&prompt, WRITTEN, &stops, &device)
            .map_err(|e| e.to_string())?;
        seconds += started.elapsed().as_secs_f64();
        written += our_written.len();
        let their_written = theirs.generate(&prompt, WRITTEN, &stops)?;
        let same = our_written == their_written;
        let ok = rows >= AGREEMENT && scores >= AGREEMENT && same;
        if !ok {
            disagree += 1;
        }
        println!(
            "{} tokens  outputs {rows:.6}  scores {scores:.6}  written {}  {:?}",
            prompt.len(),
            if same { "same" } else { "OTHER" },
            tokens.text(&our_written),
        );
        if !same {
            println!("    theirs {:?}", tokens.text(&their_written));
        }
    }
    #[allow(clippy::cast_precision_loss, reason = "a few hundred tokens")]
    let rate = written as f64 / seconds.max(1e-9);
    println!("{rate:.1} tokens a second written greedily on the CPU, prompt included in the time");
    if disagree > 0 {
        return Err(format!(
            "{disagree} of {} prompts disagree",
            QUESTIONS.len()
        ));
    }
    println!("every prompt agrees");
    Ok(())
}

/// candle's Qwen3 from the publisher's files.
struct Reference {
    model: reference::ModelForCausalLM,
    config: reference::Config,
    weights: candle_nn::VarBuilder<'static>,
}

impl Reference {
    fn load(source: &Path) -> Result<Self, String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        let json = std::fs::read(source.join("config.json")).map_err(|e| e.to_string())?;
        let config: reference::Config = serde_json::from_slice(&json).map_err(|e| e.to_string())?;
        let device = candle_core::Device::Cpu;
        let weights = candle_core::safetensors::load(source.join("model.safetensors"), &device)
            .map_err(fail)?;
        let vb = candle_nn::VarBuilder::from_tensors(weights, candle_core::DType::F32, &device);
        Ok(Self {
            model: reference::ModelForCausalLM::new(&config, vb.clone()).map_err(fail)?,
            config,
            weights: vb,
        })
    }

    /// Every position's last normalised output, from a model of its own, as candle's keeps
    /// its cache with no way to clear it.
    fn hidden(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        let input = candle_core::Tensor::new(ids, &candle_core::Device::Cpu)
            .and_then(|t| t.unsqueeze(0))
            .map_err(fail)?;
        reference::Model::new(&self.config, self.weights.clone())
            .and_then(|mut model| model.forward(&input, 0))
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1())
            .map_err(fail)
    }

    /// The last position's scores, from a fresh cache.
    fn last_scores(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        self.model.clear_kv_cache();
        let input = candle_core::Tensor::new(ids, &candle_core::Device::Cpu)
            .and_then(|t| t.unsqueeze(0))
            .map_err(fail)?;
        self.model
            .forward(&input, 0)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1())
            .map_err(fail)
    }

    /// Greedy writing after `prompt`, as Helicon's does it.
    fn generate(
        &mut self,
        prompt: &[u32],
        longest: usize,
        stops: &[u32],
    ) -> Result<Vec<u32>, String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        self.model.clear_kv_cache();
        let mut written: Vec<u32> = Vec::new();
        let mut input: Vec<u32> = prompt.to_vec();
        let mut offset = 0;
        while written.len() < longest {
            let tensor = candle_core::Tensor::new(input.as_slice(), &candle_core::Device::Cpu)
                .and_then(|t| t.unsqueeze(0))
                .map_err(fail)?;
            let scores: Vec<f32> = self
                .model
                .forward(&tensor, offset)
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1())
                .map_err(fail)?;
            offset += input.len();
            let next = scores
                .iter()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |best, (i, &s)| {
                    if s > best.1 { (i, s) } else { best }
                })
                .0;
            let next = u32::try_from(next).map_err(|e| e.to_string())?;
            written.push(next);
            if stops.contains(&next) {
                break;
            }
            input = vec![next];
        }
        Ok(written)
    }
}

/// `ids` as a batch of one.
fn ids_tensor(ids: &[u32], device: &Device) -> Tensor<2, Int> {
    let values: Vec<i64> = ids.iter().map(|&id| i64::from(id)).collect();
    Tensor::from_data(TensorData::new(values, [1, ids.len()]), device)
}

fn values(tensor: Tensor<3>) -> Result<Vec<f32>, String> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("{e:?}"))
}

/// The lowest cosine between matching rows `width` long of `ours` and `theirs`, summed at 64
/// bits; 0 when their sizes differ.
fn worst_rows(ours: &[f32], theirs: &[f32], width: usize) -> f64 {
    if ours.len() != theirs.len() || width == 0 {
        return 0.0;
    }
    ours.chunks(width)
        .zip(theirs.chunks(width))
        .map(|(a, b)| {
            let (mut dot, mut aa, mut bb) = (0.0_f64, 0.0_f64, 0.0_f64);
            for (&x, &y) in a.iter().zip(b) {
                let (x, y) = (f64::from(x), f64::from(y));
                dot += x * y;
                aa += x * x;
                bb += y * y;
            }
            dot / (aa.sqrt() * bb.sqrt()).max(1e-300)
        })
        .fold(1.0, f64::min)
}
