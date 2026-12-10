//! `helicon-eval check clap-music-speech` and `check clap-music-speech-text`: Helicon's sound and
//! description encoders against the reference implementation of LAION CLAP in Hugging Face `transformers`.
//!
//! There's no Rust implementation to compare with, so the reference is fixtures made once with
//! `transformers` (`fixtures/clap-music-speech/make.py`). Each clip is a drum pattern made from the
//! formula the beat tracker's fixtures use, at 48 kHz, so no audio is committed. For every clip
//! Helicon's spectrogram is checked against the reference's (each frame's sum and every band of
//! three frames), then the encoder's pooled numbers and the embedding. For every description
//! the ids Helicon's tokenizer gives must be the reference's, then RoBERTa's pooled vector and
//! the embedding are checked.

use std::collections::BTreeMap;
use std::path::Path;

use burn::tensor::{Device, Tensor, TensorData};
use helicon_models::sound_encoder::mel;
use helicon_models::{Bpe, DescriptionEncoder, SoundEncoder};
use serde::Deserialize;

use crate::beats::{drums, widest};

/// The most a spectrogram value, in decibels, may differ from the reference's.
const MEL_TOLERANCE: f32 = 1.0e-3;

/// The most a pooled number or a number of the embedding may differ from the reference's.
const TOLERANCE: f32 = 1.0e-3;

/// The fixtures.
#[derive(Deserialize)]
struct Fixtures {
    sample_rate: u32,
    clips: Vec<Clip>,
}

/// One clip, and what the reference made of it.
#[derive(Deserialize)]
struct Clip {
    name: String,
    seconds: f64,
    bpm: f64,
    metre: u64,
    seed: u64,
    samples: usize,
    frames: usize,
    frame_sums: Vec<f32>,
    full_frames: BTreeMap<String, Vec<f32>>,
    pooled: Vec<f32>,
    embedding: Vec<f32>,
}

/// The largest difference from the reference in the frames the fixtures keep whole, and the
/// largest in a frame's sum.
fn mel_gaps(spectrogram: &[f32], clip: &Clip) -> Result<(f32, f32), String> {
    let rows: Vec<&[f32]> = spectrogram.chunks(mel::BANDS).collect();
    let sums: Vec<f32> = rows
        .iter()
        .map(|row| {
            #[allow(clippy::cast_possible_truncation, reason = "compared at 32 bits")]
            let s = row.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
            s
        })
        .collect();
    let sum_gap = widest(&sums, &clip.frame_sums).map_err(|e| format!("{}: {e}", clip.name))?;
    let mut gap: f32 = 0.0;
    for (frame, theirs) in &clip.full_frames {
        let ours = frame
            .parse::<usize>()
            .ok()
            .and_then(|f| rows.get(f))
            .ok_or_else(|| format!("{}: no frame {frame}", clip.name))?;
        gap = gap.max(widest(ours, theirs).map_err(|e| format!("{}: {e}", clip.name))?);
    }
    Ok((gap, sum_gap))
}

/// Checks the converted `file` against the fixtures.
pub fn run(file: &Path, fixtures: &Path) -> Result<(), String> {
    let read = |path: &Path| {
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let fixtures: Fixtures =
        serde_json::from_slice(&read(fixtures)?).map_err(|e| format!("the fixtures: {e}"))?;
    if fixtures.sample_rate != mel::SAMPLE_RATE {
        return Err(format!(
            "the fixtures are at {} Hz, the encoder reads {}",
            fixtures.sample_rate,
            mel::SAMPLE_RATE
        ));
    }
    let device = Device::flex();
    let model = SoundEncoder::load(read(file)?, &device).map_err(|e| e.to_string())?;
    let mut failures = Vec::new();
    for clip in &fixtures.clips {
        let samples = drums(
            clip.seconds,
            clip.bpm,
            clip.metre,
            clip.seed,
            fixtures.sample_rate,
        );
        if samples.len() != clip.samples {
            return Err(format!(
                "{}: {} samples made, the fixtures have {}",
                clip.name,
                samples.len(),
                clip.samples
            ));
        }
        let spectrogram = mel::spectrogram(&samples).map_err(|e| e.to_string())?;
        let (mel_gap, sum_gap) = mel_gaps(&spectrogram, clip)?;
        let input = Tensor::<3>::from_data(
            TensorData::new(spectrogram, [1, mel::FRAMES, mel::BANDS]),
            &device,
        );
        let started = std::time::Instant::now();
        let pooled = model
            .pooled(input.clone())
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("{e:?}"))?;
        let embedding = model.embed(&samples, &device).map_err(|e| e.to_string())?;
        let seconds = started.elapsed().as_secs_f64() / 2.0;
        let pooled_gap =
            widest(&pooled, &clip.pooled).map_err(|e| format!("{}: {e}", clip.name))?;
        let embedding_gap =
            widest(&embedding, &clip.embedding).map_err(|e| format!("{}: {e}", clip.name))?;
        // A frame's sum adds 64 values, so it's allowed 64 times the difference of one.
        #[allow(clippy::cast_precision_loss, reason = "64")]
        let mel_ok = clip.frames == mel::FRAMES
            && mel_gap <= MEL_TOLERANCE
            && sum_gap <= MEL_TOLERANCE * mel::BANDS as f32;
        let ok = mel_ok && pooled_gap <= TOLERANCE && embedding_gap <= TOLERANCE;
        println!(
            "{:<15} mel {mel_gap:.2e} (sums {sum_gap:.2e})  pooled {pooled_gap:.2e}  embedding {embedding_gap:.2e}  {seconds:.2} s  {}",
            clip.name,
            if ok { "agrees" } else { "DIFFERS" }
        );
        if !ok {
            failures.push(clip.name.clone());
        }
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

/// The description fixtures.
#[derive(Deserialize)]
struct Texts {
    texts: Vec<Text>,
}

/// One description, and what the reference made of it.
#[derive(Deserialize)]
struct Text {
    text: String,
    ids: Vec<u32>,
    pooled: Vec<f32>,
    embedding: Vec<f32>,
}

/// Checks the converted description encoder `file`, with the published `tokenizer`, against
/// the fixtures.
pub fn run_texts(file: &Path, tokenizer: &Path, fixtures: &Path) -> Result<(), String> {
    let read = |path: &Path| {
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let fixtures: Texts =
        serde_json::from_slice(&read(fixtures)?).map_err(|e| format!("the fixtures: {e}"))?;
    let bpe = Bpe::from_bytes(&read(tokenizer)?).map_err(|e| e.to_string())?;
    let device = Device::flex();
    let model = DescriptionEncoder::load(read(file)?, &device).map_err(|e| e.to_string())?;
    let mut failures = Vec::new();
    for text in &fixtures.texts {
        let ids = DescriptionEncoder::ids(&bpe, &text.text).map_err(|e| e.to_string())?;
        let ids_ok = ids == text.ids;
        // The reference's ids, so a tokenizer difference doesn't hide the model's.
        let batch = [text.ids.clone()];
        let pooled = model
            .pooled(&batch, &device)
            .ok_or_else(|| format!("{:?}: no ids", text.text))?
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("{e:?}"))?;
        let embedding = model
            .encode(&batch, &device)
            .map_err(|e| e.to_string())?
            .concat();
        let pooled_gap =
            widest(&pooled, &text.pooled).map_err(|e| format!("{:?}: {e}", text.text))?;
        let embedding_gap =
            widest(&embedding, &text.embedding).map_err(|e| format!("{:?}: {e}", text.text))?;
        let ok = ids_ok && pooled_gap <= TOLERANCE && embedding_gap <= TOLERANCE;
        println!(
            "{:>3} ids {}  pooled {pooled_gap:.2e}  embedding {embedding_gap:.2e}  {}  {:?}",
            ids.len(),
            if ids_ok { "same" } else { "DIFFER" },
            if ok { "agrees" } else { "DIFFERS" },
            text.text
        );
        if !ok {
            failures.push(format!("{:?}", text.text));
        }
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
