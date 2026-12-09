//! Turns a published model's weights into the file Helicon publishes.
//!
//! ```text
//! helicon-convert <preset> <source folder> <out.bpk>
//! ```
//!
//! The source folder holds the model as its publisher released it. For a text encoder that's
//! `config.json` and `model.safetensors`: the converter checks the config against the preset
//! and saves at 16-bit precision. For `silero-vad-16k` it's `silero_vad_16k.safetensors`, saved
//! at full precision. For `whisper-tiny` it's `config.json`, `generation_config.json` and
//! `model.safetensors`: the config is checked against the preset and every language's token
//! against Helicon's list, and it's saved at 16-bit precision. Every weight is loaded by name, and the converter refuses if
//! one is missing or one it doesn't know is left over. It prints the SHA-256 and size of the
//! source and of the result, for `models.toml`. It reads and writes local files only.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its terminal"
)]

use std::path::Path;
use std::process::ExitCode;

use burn::tensor::{DType, Device};
use burn_store::{
    FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore,
};
use helicon_models::whisper::{FIRST_LANGUAGE, LANGUAGES};
use helicon_models::{Positions, TextEncoderConfig, VoiceActivity, WhisperConfig};
use sha2::{Digest, Sha256};

mod config;

/// The published names of a BERT-family encoder's weights, and the names Helicon's use.
const RENAMES: [(&str, &str); 10] = [
    (r"^embeddings\.word_embeddings\.", "embeddings.word."),
    (
        r"^embeddings\.position_embeddings\.",
        "embeddings.position.",
    ),
    (
        r"^embeddings\.token_type_embeddings\.",
        "embeddings.token_type.",
    ),
    (r"^embeddings\.LayerNorm\.", "embeddings.norm."),
    (
        r"^encoder\.layer\.(\d+)\.attention\.self\.(query|key|value)\.",
        "layers.${1}.${2}.",
    ),
    (
        r"^encoder\.layer\.(\d+)\.attention\.output\.dense\.",
        "layers.${1}.attention_out.",
    ),
    (
        r"^encoder\.layer\.(\d+)\.attention\.output\.LayerNorm\.",
        "layers.${1}.attention_norm.",
    ),
    (
        r"^encoder\.layer\.(\d+)\.intermediate\.dense\.",
        "layers.${1}.intermediate.",
    ),
    (
        r"^encoder\.layer\.(\d+)\.output\.dense\.",
        "layers.${1}.output.",
    ),
    (
        r"^encoder\.layer\.(\d+)\.output\.LayerNorm\.",
        "layers.${1}.output_norm.",
    ),
];

/// The published names of Silero VAD's weights that Helicon's differ from.
const VOICE_RENAMES: [(&str, &str); 5] = [
    (r"^stft_conv\.", "stft."),
    (r"^lstm_cell\.weight_ih$", "lstm_input.weight"),
    (r"^lstm_cell\.bias_ih$", "lstm_input.bias"),
    (r"^lstm_cell\.weight_hh$", "lstm_hidden.weight"),
    (r"^lstm_cell\.bias_hh$", "lstm_hidden.bias"),
];

/// Published weights Helicon's encoder doesn't use: the pooler head (Helicon pools without it)
/// and BERT's stored position numbers (Helicon numbers positions itself).
const UNUSED: [&str; 3] = [
    "pooler.dense.weight",
    "pooler.dense.bias",
    "embeddings.position_ids",
];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [preset, source, out] = args.as_slice() else {
        eprintln!("usage: helicon-convert <preset> <source folder> <out.bpk>");
        eprintln!(
            "presets: granite-107m-multilingual, e5-small-multilingual, silero-vad-16k, whisper-tiny"
        );
        return ExitCode::from(2);
    };
    let result = match preset.as_str() {
        "silero-vad-16k" => convert_voice_activity(Path::new(source), Path::new(out)),
        "whisper-tiny" => convert_whisper(Path::new(source), Path::new(out)),
        _ => convert(preset, Path::new(source), Path::new(out)),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("helicon-convert: {why}");
            ExitCode::FAILURE
        }
    }
}

/// The preset called `name`.
fn preset(name: &str) -> Result<TextEncoderConfig, String> {
    match name {
        "granite-107m-multilingual" => Ok(TextEncoderConfig::granite_107m_multilingual()),
        "e5-small-multilingual" => Ok(TextEncoderConfig::e5_small_multilingual()),
        other => Err(format!("no preset called {other:?}")),
    }
}

fn convert(preset_name: &str, source: &Path, out: &Path) -> Result<(), String> {
    let preset = preset(preset_name)?;
    let config_path = source.join("config.json");
    let published = std::fs::read(&config_path)
        .map_err(|e| format!("{} can't be read: {e}", config_path.display()))?;
    config::matches(&preset, &published)?;

    let weights = source.join("model.safetensors");
    let source_digest = sha256_of(&weights)?;
    let device = Device::flex();
    let mut model = preset.init(&device);
    let mut store = RENAMES
        .iter()
        .fold(
            SafetensorsStore::from_file(weights.clone()),
            |s, (from, to)| s.with_key_remapping(from, *to),
        )
        .allow_partial(true)
        .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(DType::F32)));
    let applied = model
        .load_from(&mut store)
        .map_err(|e| format!("{} can't be read: {e}", weights.display()))?;
    let unknown: Vec<&String> = applied
        .unused
        .iter()
        .filter(|name| !UNUSED.contains(&name.as_str()))
        .collect();
    if !applied.errors.is_empty() || !applied.missing.is_empty() || !unknown.is_empty() {
        return Err(format!(
            "the weights don't fit {preset_name}: {applied}\nleft over: {unknown:?}"
        ));
    }

    model.save(out).map_err(|e| e.to_string())?;
    let layout = match preset.positions {
        Positions::Bert => "BERT",
        Positions::Roberta => "XLM-RoBERTa",
    };
    println!(
        "preset        {preset_name} ({layout}, {} layers)",
        preset.layers
    );
    report(applied.applied.len(), &source_digest, out)
}

/// Converts Silero VAD v5's published 16 kHz weights.
fn convert_voice_activity(source: &Path, out: &Path) -> Result<(), String> {
    let weights = source.join("silero_vad_16k.safetensors");
    let source_digest = sha256_of(&weights)?;
    let device = Device::flex();
    let mut model = VoiceActivity::init(&device);
    let mut store = VOICE_RENAMES
        .iter()
        .fold(
            SafetensorsStore::from_file(weights.clone()),
            |s, (from, to)| s.with_key_remapping(from, *to),
        )
        .with_from_adapter(PyTorchToBurnAdapter);
    let applied = model
        .load_from(&mut store)
        .map_err(|e| format!("{} can't be read: {e}", weights.display()))?;
    if !applied.errors.is_empty() || !applied.missing.is_empty() || !applied.unused.is_empty() {
        return Err(format!("the weights don't fit silero-vad-16k: {applied}"));
    }
    model.save(out).map_err(|e| e.to_string())?;
    println!("preset        silero-vad-16k (Silero VAD v5, 16 kHz)");
    report(applied.applied.len(), &source_digest, out)
}

/// Converts Whisper tiny's published weights.
fn convert_whisper(source: &Path, out: &Path) -> Result<(), String> {
    let preset = WhisperConfig::tiny();
    let read = |name: &str| {
        let path = source.join(name);
        std::fs::read(&path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    config::whisper_matches(&preset, &read("config.json")?)?;
    config::languages_match(&read("generation_config.json")?, &LANGUAGES, FIRST_LANGUAGE)?;
    let weights = source.join("model.safetensors");
    let source_digest = sha256_of(&weights)?;
    let device = Device::flex();
    let mut model = preset.init(&device);
    let mut store = SafetensorsStore::from_file(weights.clone())
        .with_key_remapping(r"^model\.(encoder|decoder)\.", "${1}.")
        .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(DType::F32)));
    let applied = model
        .load_from(&mut store)
        .map_err(|e| format!("{} can't be read: {e}", weights.display()))?;
    if !applied.errors.is_empty() || !applied.missing.is_empty() || !applied.unused.is_empty() {
        return Err(format!("the weights don't fit whisper-tiny: {applied}"));
    }
    model.save(out).map_err(|e| e.to_string())?;
    println!("preset        whisper-tiny (4 + 4 layers, 384 wide)");
    report(applied.applied.len(), &source_digest, out)
}

/// Prints what was loaded and the checksums and size, for `models.toml`.
fn report(loaded: usize, source_digest: &str, out: &Path) -> Result<(), String> {
    let bytes = std::fs::metadata(out)
        .map_err(|e| format!("{} can't be read back: {e}", out.display()))?
        .len();
    let out_digest = sha256_of(out)?;
    println!("loaded        {loaded} weights");
    println!("source sha256 {source_digest}");
    println!("file          {}", out.display());
    println!("sha256        {out_digest}");
    println!("bytes         {bytes}");
    Ok(())
}

/// The SHA-256 of the file at `path`, in lower-case hex.
fn sha256_of(path: &Path) -> Result<String, String> {
    let mut file =
        std::fs::File::open(path).map_err(|e| format!("{} can't be read: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher)
        .map_err(|e| format!("{} can't be read: {e}", path.display()))?;
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}
