//! Turns a published text encoder's weights into the file Helicon publishes.
//!
//! ```text
//! helicon-convert <preset> <source folder> <out.bpk>
//! ```
//!
//! The source folder holds the model as its publisher released it: `config.json` and
//! `model.safetensors`. The converter checks the config against the preset, loads every weight
//! by name, refuses if one is missing or one it doesn't know is left over, and saves a Burnpack
//! at 16-bit precision. It prints the SHA-256 and size of the source and of the result, for
//! `models.toml`. It reads and writes local files only.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its terminal"
)]

use std::path::Path;
use std::process::ExitCode;

use burn::tensor::{DType, Device};
use burn_store::burn_pack::Tensor as PackTensor;
use burn_store::{
    BurnpackStore, FloatCastAdapter, ModuleAdapter, ModuleContext, ModuleSnapshot,
    PyTorchToBurnAdapter, SafetensorsStore,
};
use helicon_models::{Positions, TextEncoderConfig};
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
        eprintln!("presets: granite-107m-multilingual, e5-small-multilingual");
        return ExitCode::from(2);
    };
    match convert(preset, Path::new(source), Path::new(out)) {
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

    let mut saved = BurnpackStore::from_file(out)
        .auto_extension(false)
        .with_to_adapter(FloatCastAdapter::to(DType::F16).chain(NoParamIds));
    model
        .save_into(&mut saved)
        .map_err(|e| format!("{} can't be written: {e}", out.display()))?;
    let bytes = std::fs::metadata(out)
        .map_err(|e| format!("{} can't be read back: {e}", out.display()))?
        .len();
    let out_digest = sha256_of(out)?;
    let layout = match preset.positions {
        Positions::Bert => "BERT",
        Positions::Roberta => "XLM-RoBERTa",
    };
    println!(
        "preset        {preset_name} ({layout}, {} layers)",
        preset.layers
    );
    println!("loaded        {} weights", applied.applied.len());
    println!("source sha256 {source_digest}");
    println!("file          {}", out.display());
    println!("sha256        {out_digest}");
    println!("bytes         {bytes}");
    Ok(())
}

/// Leaves out each weight's parameter id. Burn draws them at random and only training needs
/// them, so without them the same source always converts to the same bytes and checksum.
#[derive(Clone)]
struct NoParamIds;

impl ModuleAdapter for NoParamIds {
    fn adapt(&self, mut tensor: PackTensor, _ctx: ModuleContext<'_>) -> PackTensor {
        tensor.param_id = None;
        tensor
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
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
