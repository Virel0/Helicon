//! `helicon-eval check opus-mt`: Helicon's translation model and tokenizer against the
//! publisher's own.
//!
//! The network is checked against candle's Marian (Hugging Face's Rust implementation) reading
//! the publisher's weights as they are (from `reference.safetensors`, the same weights saved by
//! the fixtures' script, when the publisher's file is an older PyTorch one candle can't read): the encoder's output for each test text, and the
//! decoder's scores at every step of the publisher's own greedy translation of it. The
//! tokenizer and the translations themselves are checked against fixtures made once with the
//! publisher's Python code (`fixtures/opus-mt/make.py`): the same source tokens, the same
//! greedy tokens and the same text. The fixed positions Helicon computes are checked against
//! the ones stored in the publisher's file.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use burn::tensor::{Device, Int, Tensor, TensorData};
use candle_transformers::models::marian as reference;
use helicon_models::translation::{self, text::Text};
use serde::Deserialize;

/// The least cosine accepted between Helicon's and candle's vectors or scores.
const AGREEMENT: f32 = 0.999;

/// The most tokens written for one text, as the fixtures were made.
const LONGEST: usize = 256;

/// The fixtures for one pair.
#[derive(Deserialize)]
struct Fixtures {
    model: String,
    revision: String,
    cases: Vec<Case>,
}

/// One test text, as the publisher's code tokenized and translated it.
#[derive(Deserialize)]
struct Case {
    text: String,
    source_ids: Vec<u32>,
    greedy_ids: Vec<u32>,
    greedy_text: String,
}

/// Checks the converted `file` against the model in `source` and the fixtures in `fixtures`.
pub fn run(source: &Path, file: &Path, fixtures: &Path) -> Result<(), String> {
    let read = |path: &Path| {
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let fixtures: Fixtures =
        serde_json::from_slice(&read(fixtures)?).map_err(|e| format!("the fixtures: {e}"))?;
    let config = crate::translation_config(&read(&source.join("config.json"))?)?;
    let text = Text::from_files(
        &read(&source.join("source.spm"))?,
        &read(&source.join("vocab.json"))?,
        config.positions,
    )
    .map_err(|e| e.to_string())?;
    let device = Device::flex();
    let ours = config
        .load(read(file)?, &device)
        .map_err(|e| e.to_string())?;
    let mut theirs = Reference::load(source)?;
    println!("{} at {}", fixtures.model, fixtures.revision);
    let positions_differ = theirs.positions_differ(config.width, &device)?;
    println!("{positions_differ:.2e} the fixed positions against the stored ones");
    let mut failed = usize::from(positions_differ > 1e-4);
    let mut seconds = 0.0;
    let mut written = 0;
    for case in &fixtures.cases {
        let ids = text.source_ids(&case.text);
        let same_ids = ids == case.source_ids;
        let encoded = ours.encode(ids_tensor(&case.source_ids, &device));
        let encoder = worst_rows(
            &values(encoded.clone())?,
            &theirs.encode(&case.source_ids)?,
            config.width,
        );
        let expected = case
            .greedy_ids
            .strip_prefix(&[config.pad])
            .unwrap_or(&case.greedy_ids);
        let expected = expected.strip_suffix(&[config.end]).unwrap_or(expected);
        let mut read_ids = vec![config.pad];
        read_ids.extend_from_slice(expected);
        let our_scores = values(ours.scores(ours.decode(ids_tensor(&read_ids, &device), encoded)))?;
        let their_scores = theirs.scores(&case.source_ids, &read_ids)?;
        let scores = worst_rows(&our_scores, &their_scores, config.vocab_size);
        let started = Instant::now();
        let greedy = ours
            .translate(&case.source_ids, LONGEST, &device)
            .map_err(|e| e.to_string())?;
        seconds += started.elapsed().as_secs_f64();
        written += greedy.len() + 1;
        let translated = text.text(&greedy);
        let same_greedy = greedy == expected;
        let same_text = translated == case.greedy_text;
        let ok =
            same_ids && encoder >= AGREEMENT && scores >= AGREEMENT && same_greedy && same_text;
        failed += usize::from(!ok);
        println!(
            "{} tokens {}  encoder {encoder:.6}  scores {scores:.6}  greedy {}  {:?} -> {:?}",
            if same_ids { "same" } else { "OTHER" },
            ids.len(),
            if same_greedy && same_text {
                "same"
            } else {
                "OTHER"
            },
            case.text,
            translated,
        );
        if !same_ids {
            println!("    ours {ids:?}\n    theirs {:?}", case.source_ids);
        }
        if !same_greedy || !same_text {
            println!(
                "    theirs {:?} {expected:?}\n    ours {greedy:?}",
                case.greedy_text
            );
        }
    }
    println!(
        "{:.0} tokens a second written greedily on the CPU",
        f64::from(u32::try_from(written).unwrap_or(u32::MAX)) / seconds.max(1e-9)
    );
    if failed == 0 {
        println!("every text agrees");
        Ok(())
    } else {
        Err(format!(
            "{failed} of {} checks disagree",
            fixtures.cases.len() + 1
        ))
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

/// The lowest cosine between matching rows `width` long of `ours` and `theirs`; 0 when their
/// sizes differ.
fn worst_rows(ours: &[f32], theirs: &[f32], width: usize) -> f32 {
    if ours.len() != theirs.len() || width == 0 {
        return 0.0;
    }
    ours.chunks(width)
        .zip(theirs.chunks(width))
        .map(|(a, b)| crate::cosine(&unit(a), &unit(b)))
        .fold(1.0, f32::min)
}

fn unit(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter().map(|x| x / norm).collect()
}

/// candle's Marian from the publisher's files.
struct Reference {
    model: reference::MTModel,
    stored_positions: Option<candle_core::Tensor>,
}

impl Reference {
    fn load(source: &Path) -> Result<Self, String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        let json = std::fs::read(source.join("config.json")).map_err(|e| e.to_string())?;
        let config: reference::Config = serde_json::from_slice(&json).map_err(|e| e.to_string())?;
        let device = candle_core::Device::Cpu;
        // A model published only as an older PyTorch file, which candle can't read, has the
        // same weights saved as `reference.safetensors` by the fixtures' script.
        let published = source.join("model.safetensors");
        let weights_path = if published.exists() {
            published
        } else {
            source.join("reference.safetensors")
        };
        let mut weights: HashMap<String, candle_core::Tensor> =
            candle_core::safetensors::load(&weights_path, &device).map_err(fail)?;
        // The token table is shared; a safetensors file keeps it under one of its names only.
        if !weights.contains_key("model.shared.weight") {
            let table = weights
                .get("model.decoder.embed_tokens.weight")
                .cloned()
                .ok_or("the publisher's file has no token table")?;
            weights.insert("model.shared.weight".to_owned(), table);
        }
        let stored_positions = weights.get("model.encoder.embed_positions.weight").cloned();
        let vb = candle_nn::VarBuilder::from_tensors(weights, candle_core::DType::F32, &device);
        let model = reference::MTModel::new(&config, vb).map_err(fail)?;
        Ok(Self {
            model,
            stored_positions,
        })
    }

    /// The largest difference between Helicon's fixed positions and the publisher's stored
    /// ones.
    fn positions_differ(&self, width: usize, device: &Device) -> Result<f32, String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        let stored = self
            .stored_positions
            .as_ref()
            .ok_or("the publisher's file has no stored positions")?;
        let count = stored.dims().first().copied().unwrap_or(0);
        let stored: Vec<f32> = stored
            .flatten_all()
            .and_then(|t| t.to_vec1())
            .map_err(fail)?;
        let ours = values(translation::positions(0, count, width, device))?;
        if ours.len() != stored.len() {
            return Ok(f32::INFINITY);
        }
        Ok(ours
            .iter()
            .zip(&stored)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max))
    }

    /// The encoder's output for `ids`, token by token.
    fn encode(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        self.model.reset_kv_cache();
        let ids = candle_core::Tensor::new(ids, &candle_core::Device::Cpu)
            .and_then(|t| t.unsqueeze(0))
            .map_err(fail)?;
        self.model
            .encoder()
            .forward(&ids, 0)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1())
            .map_err(fail)
    }

    /// The decoder's scores after each of `read`, reading `source`.
    fn scores(&mut self, source: &[u32], read: &[u32]) -> Result<Vec<f32>, String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        self.model.reset_kv_cache();
        let device = candle_core::Device::Cpu;
        let source = candle_core::Tensor::new(source, &device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(fail)?;
        let encoded = self.model.encoder().forward(&source, 0).map_err(fail)?;
        let read = candle_core::Tensor::new(read, &device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(fail)?;
        let scores = self
            .model
            .decode(&read, &encoded, 0)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1())
            .map_err(fail)?;
        self.model.reset_kv_cache();
        Ok(scores)
    }
}
