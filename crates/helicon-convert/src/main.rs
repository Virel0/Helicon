//! Turns a published model's weights into the file Helicon publishes.
//!
//! ```text
//! helicon-convert <preset> <source folder> <out.bpk>
//! ```
//!
//! The source folder holds the model as its publisher released it. For a text encoder that's
//! `config.json` and `model.safetensors`: the converter checks the config against the preset
//! and saves at 16-bit precision. For `silero-vad-16k` it's `silero_vad_16k.safetensors`, saved
//! at full precision. For `whisper-tiny` and `whisper-large-v3-turbo` it's `config.json`,
//! `generation_config.json` and `model.safetensors`: the config is checked against the preset,
//! every language's token and the non-speech tokens against Helicon's lists, and it's saved at
//! 16-bit precision. For `mobilenetv4-small` it's
//! timm's `model.safetensors`, saved with 16-bit convolutions and full-precision batch norms.
//! For `opus-mt` it's an OPUS-MT model's `config.json`, `source.spm`, `vocab.json` and
//! `model.safetensors` or `pytorch_model.bin`: the config is checked against the preset, the
//! tokenizer files are read as the model will read them, and it's saved at full precision.
//! For `m2m100-418m` it's `config.json`, `sentencepiece.bpe.model`, `vocab.json` and
//! `pytorch_model.bin`: the config is checked against the preset, the tokenizer files are read
//! as the model will read them, and it's saved at 16-bit precision.
//! For `beat-this` and `beat-this-small` it's the publisher's Lightning checkpoint,
//! `final0.ckpt` or `small0.ckpt`, saved at full precision.
//! For `qwen3-0.6b` it's `config.json`, `tokenizer.json` and `model.safetensors`: the config is
//! checked against the preset, the tokenizer read as the model will read it, and it's saved in
//! bfloat16, the precision it's published in.
//! For `qwen3-tts-12hz-1.7b-base` it's `config.json` and `model.safetensors`: the config is
//! checked against the preset, the talker and the code predictor are saved in bfloat16 as
//! published, and the speaker encoder is left out.
//! For `qwen3-tts-12hz-1.7b-speaker-encoder` it's the same folder: only the speaker encoder is
//! saved, in bfloat16 as published.
//! For `qwen3-tts-12hz-codec-encoder` it's the same model's `speech_tokenizer` folder,
//! `config.json` and `model.safetensors`: the config is checked against the preset, and the
//! codec's encoder with the sixteen codebooks the talker reads is saved at full precision as
//! published; its decoder and other sixteen codebooks are left out.
//! For `htdemucs` it's the publisher's `955717e8-8726e21a.th`, saved at 16-bit precision as
//! published.
//! For `clap-music-speech` it's LAION CLAP's `larger_clap_music_and_speech` as `transformers`
//! publishes it, `pytorch_model.bin`: the audio encoder and its projection are saved at full
//! precision, the text half left out. For `clap-music-speech-text` it's the same file and
//! `tokenizer.json`: the tokenizer is read as the model will read it, and the text encoder, its
//! pooler and its projection are saved at full precision.
//! For `pp-ocrv6-small-det` it's PaddlePaddle's `inference.json` and `inference.pdiparams` for
//! PP-OCRv6 small's text detector: each weight is matched to the graph's parameter used at the
//! same point (the weights file holds no names but the graph's, in their order), every shape
//! must agree, and it's saved at full precision.
//! For `pp-ocrv6-small-rec` it's the same files and `inference.yml` for the text recogniser,
//! loaded the same way; its dictionary is read from `inference.yml` and written beside the
//! result as `<name>-characters.txt`, one character a line.
//! Every other weight is loaded by name, and the converter refuses if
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
    FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, PytorchStore,
    SafetensorsStore,
};
use helicon_models::translation::languages::{LANGUAGES, ManyText};
use helicon_models::translation::text::Text;
use helicon_models::whisper::{self, END, FIRST_LANGUAGE, NON_SPEECH};
use helicon_models::{
    BeatTrackerConfig, Bpe, DescriptionEncoder, ImageEncoder, Positions, SoundEncoder,
    TextEncoderConfig, TextFinder, TextReader, VoiceActivity, WhisperConfig,
};
use sha2::{Digest, Sha256};

mod config;
mod paddle;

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

/// The published names of MobileNetV4's blocks, and Helicon's, which say each block's kind.
const IMAGE_RENAMES: [(&str, &str); 2] = [
    (
        r"^blocks\.(\d+)\.(\d+)\.(conv|bn1)\.",
        "blocks.${1}.${2}.Conv.${3}.",
    ),
    (
        r"^blocks\.(\d+)\.(\d+)\.(dw_start|pw_exp|dw_mid|pw_proj)\.",
        "blocks.${1}.${2}.Bottleneck.${3}.",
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
        eprintln!(
            "presets: granite-107m-multilingual, e5-small-multilingual, silero-vad-16k, whisper-tiny, whisper-large-v3-turbo, mobilenetv4-small, opus-mt, m2m100-418m, qwen3-0.6b, qwen3-tts-12hz-1.7b-base, qwen3-tts-12hz-1.7b-speaker-encoder, qwen3-tts-12hz-codec-encoder, beat-this, beat-this-small, htdemucs, clap-music-speech, clap-music-speech-text"
        );
        return ExitCode::from(2);
    };
    let result = match preset.as_str() {
        "silero-vad-16k" => convert_voice_activity(Path::new(source), Path::new(out)),
        "whisper-tiny" => convert_whisper(
            "whisper-tiny",
            &WhisperConfig::tiny(),
            Path::new(source),
            Path::new(out),
        ),
        "whisper-large-v3-turbo" => convert_whisper(
            "whisper-large-v3-turbo",
            &WhisperConfig::large_v3_turbo(),
            Path::new(source),
            Path::new(out),
        ),
        "mobilenetv4-small" => convert_image_encoder(Path::new(source), Path::new(out)),
        "opus-mt" => convert_translator(Path::new(source), Path::new(out)),
        "m2m100-418m" => convert_many_translator(Path::new(source), Path::new(out)),
        "qwen3-0.6b" => convert_language_model(Path::new(source), Path::new(out)),
        "qwen3-tts-12hz-1.7b-base" => convert_speech(Path::new(source), Path::new(out)),
        "qwen3-tts-12hz-1.7b-speaker-encoder" => {
            convert_speaker_encoder(Path::new(source), Path::new(out))
        }
        "qwen3-tts-12hz-codec-encoder" => convert_codec_encoder(Path::new(source), Path::new(out)),
        "beat-this" => convert_beat_tracker(
            "beat-this",
            &BeatTrackerConfig::beat_this(),
            &Path::new(source).join("final0.ckpt"),
            Path::new(out),
        ),
        "beat-this-small" => convert_beat_tracker(
            "beat-this-small",
            &BeatTrackerConfig::beat_this_small(),
            &Path::new(source).join("small0.ckpt"),
            Path::new(out),
        ),
        "htdemucs" => convert_stem_separator(Path::new(source), Path::new(out)),
        "clap-music-speech" => convert_sound_encoder(Path::new(source), Path::new(out)),
        "clap-music-speech-text" => convert_description_encoder(Path::new(source), Path::new(out)),
        "pp-ocrv6-small-det" => convert_text_finder(Path::new(source), Path::new(out)),
        "pp-ocrv6-small-rec" => convert_text_reader(Path::new(source), Path::new(out)),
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
fn convert_whisper(
    name: &str,
    preset: &WhisperConfig,
    source: &Path,
    out: &Path,
) -> Result<(), String> {
    let read = |file: &str| {
        let path = source.join(file);
        std::fs::read(&path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    config::whisper_matches(preset, &read("config.json")?)?;
    let generation = read("generation_config.json")?;
    let languages: Vec<&str> = (0..preset.languages())
        .filter_map(whisper::language_code)
        .collect();
    config::languages_match(&generation, &languages, FIRST_LANGUAGE)?;
    config::non_speech_match(&generation, &NON_SPEECH, END)?;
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
        return Err(format!("the weights don't fit {name}: {applied}"));
    }
    model.save(out).map_err(|e| e.to_string())?;
    println!(
        "preset        {name} ({} + {} layers, {} wide, {} languages)",
        preset.encoder_layers,
        preset.decoder_layers,
        preset.width,
        languages.len()
    );
    report(applied.applied.len(), &source_digest, out)
}

/// Converts timm's MobileNetV4 conv small, trained on ImageNet-1k.
fn convert_image_encoder(source: &Path, out: &Path) -> Result<(), String> {
    let weights = source.join("model.safetensors");
    let source_digest = sha256_of(&weights)?;
    let device = Device::flex();
    let mut model = ImageEncoder::init(&device);
    let mut store = IMAGE_RENAMES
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
    // PyTorch's count of training steps a batch norm has seen: Burn's don't keep one.
    let unknown: Vec<&String> = applied
        .unused
        .iter()
        .filter(|name| !name.ends_with(".num_batches_tracked"))
        .collect();
    if !applied.errors.is_empty() || !applied.missing.is_empty() || !unknown.is_empty() {
        return Err(format!(
            "the weights don't fit mobilenetv4-small: {applied}\nleft over: {unknown:?}"
        ));
    }
    model.save(out).map_err(|e| e.to_string())?;
    println!("preset        mobilenetv4-small (MobileNetV4 conv small, ImageNet-1k)");
    report(applied.applied.len(), &source_digest, out)
}

/// Published OPUS-MT and m2m100 weights Helicon's model doesn't read: the fixed positions (Helicon makes
/// them) and the token table's other names, all the one shared table.
const TRANSLATOR_UNUSED: [&str; 5] = [
    "model.encoder.embed_positions.weight",
    "model.decoder.embed_positions.weight",
    "model.shared.weight",
    "model.encoder.embed_tokens.weight",
    "lm_head.weight",
];

/// Converts an OPUS-MT translation model.
fn convert_translator(source: &Path, out: &Path) -> Result<(), String> {
    let read = |file: &str| {
        let path = source.join(file);
        std::fs::read(&path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let preset = config::opus_mt(&read("config.json")?)?;
    let text = Text::from_files(&read("source.spm")?, &read("vocab.json")?, preset.positions)
        .map_err(|e| e.to_string())?;
    if text.vocab_size() != preset.vocab_size
        || text.pad() != preset.pad
        || text.end() != preset.end
    {
        return Err("vocab.json doesn't fit config.json's vocabulary, padding or end".to_owned());
    }
    let safetensors = source.join("model.safetensors");
    let weights = if safetensors.exists() {
        safetensors
    } else {
        source.join("pytorch_model.bin")
    };
    let source_digest = sha256_of(&weights)?;
    let device = Device::flex();
    let mut model = preset.init(&device);
    let applied = if weights.extension().is_some_and(|e| e == "safetensors") {
        let mut store = SafetensorsStore::from_file(weights.clone())
            .with_key_remapping(r"^model\.decoder\.embed_tokens\.", "shared.")
            .with_key_remapping(r"^model\.(encoder|decoder)\.layers\.", "${1}.layers.")
            .allow_partial(true)
            .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(DType::F32)));
        model.load_from(&mut store).map_err(|e| e.to_string())
    } else {
        // PyTorch's files are always read through `PyTorchToBurnAdapter`; OPUS-MT's are 32-bit.
        let mut store = PytorchStore::from_file(weights.clone())
            .with_key_remapping(r"^model\.decoder\.embed_tokens\.", "shared.")
            .with_key_remapping(r"^model\.(encoder|decoder)\.layers\.", "${1}.layers.")
            .allow_partial(true);
        model.load_from(&mut store).map_err(|e| e.to_string())
    }
    .map_err(|e| format!("{} can't be read: {e}", weights.display()))?;
    let unknown: Vec<&String> = applied
        .unused
        .iter()
        .filter(|name| !TRANSLATOR_UNUSED.contains(&name.as_str()))
        .collect();
    if !applied.errors.is_empty() || !applied.missing.is_empty() || !unknown.is_empty() {
        return Err(format!(
            "the weights don't fit opus-mt: {applied}\nleft over: {unknown:?}"
        ));
    }
    model.save(out).map_err(|e| e.to_string())?;
    println!(
        "preset        opus-mt ({} + {} layers, {} wide, {} tokens)",
        preset.encoder_layers, preset.decoder_layers, preset.width, preset.vocab_size
    );
    for file in ["source.spm", "vocab.json"] {
        println!("{file:<13} sha256 {}", sha256_of(&source.join(file))?);
    }
    report(applied.applied.len(), &source_digest, out)
}

/// Converts m2m100 418M. Its token table is published three times more, for the encoder, the
/// decoder and the output, all the same; the decoder's is read.
fn convert_many_translator(source: &Path, out: &Path) -> Result<(), String> {
    let read = |file: &str| {
        let path = source.join(file);
        std::fs::read(&path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let preset = config::m2m100_418m(&read("config.json")?)?;
    let text = ManyText::from_files(
        &read("sentencepiece.bpe.model")?,
        &read("vocab.json")?,
        preset.positions,
    )
    .map_err(|e| e.to_string())?;
    if text.vocab_size() + LANGUAGES.len() > preset.vocab_size
        || text.pad() != preset.pad
        || text.end() != preset.end
    {
        return Err("vocab.json doesn't fit config.json's vocabulary, padding or end".to_owned());
    }
    let weights = source.join("pytorch_model.bin");
    let source_digest = sha256_of(&weights)?;
    let device = Device::flex();
    let mut model = preset.init(&device);
    let mut store = PytorchStore::from_file(weights.clone())
        .with_key_remapping(r"^model\.decoder\.embed_tokens\.", "shared.")
        .with_key_remapping(r"^model\.(encoder|decoder)\.layers\.", "${1}.layers.")
        .with_key_remapping(
            r"^model\.(encoder|decoder)\.layer_norm\.",
            "${1}.layer_norm.",
        )
        .allow_partial(true);
    let applied = model
        .load_from(&mut store)
        .map_err(|e| format!("{} can't be read: {e}", weights.display()))?;
    let unknown: Vec<&String> = applied
        .unused
        .iter()
        .filter(|name| !TRANSLATOR_UNUSED.contains(&name.as_str()))
        .collect();
    if !applied.errors.is_empty() || !applied.missing.is_empty() || !unknown.is_empty() {
        return Err(format!(
            "the weights don't fit m2m100-418m: {applied}\nleft over: {unknown:?}"
        ));
    }
    model.save(out).map_err(|e| e.to_string())?;
    println!(
        "preset        m2m100-418m ({} + {} layers, {} wide, {} tokens)",
        preset.encoder_layers, preset.decoder_layers, preset.width, preset.vocab_size
    );
    for file in ["sentencepiece.bpe.model", "vocab.json"] {
        println!("{file:<13} sha256 {}", sha256_of(&source.join(file))?);
    }
    report(applied.applied.len(), &source_digest, out)
}

/// Converts Qwen3 0.6B. Its output shares the token table (`tie_word_embeddings`), so the
/// published copy of that table as `lm_head.weight` is left unread, as the publisher's own code
/// leaves it.
fn convert_language_model(source: &Path, out: &Path) -> Result<(), String> {
    let read = |file: &str| {
        let path = source.join(file);
        std::fs::read(&path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let preset = config::qwen3_0_6b(&read("config.json")?)?;
    let tokens = Bpe::from_bytes(&read("tokenizer.json")?).map_err(|e| e.to_string())?;
    if tokens.vocab_size() > preset.vocab_size {
        return Err("tokenizer.json has more tokens than config.json".to_owned());
    }
    let weights = source.join("model.safetensors");
    let source_digest = sha256_of(&weights)?;
    let device = Device::flex();
    let mut model = preset.init(&device);
    let mut store = SafetensorsStore::from_file(weights.clone())
        .with_key_remapping(r"^model\.", "")
        .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(DType::F32)));
    let applied = model
        .load_from(&mut store)
        .map_err(|e| format!("{} can't be read: {e}", weights.display()))?;
    let unknown = applied.unused.iter().any(|name| name != "lm_head.weight");
    if !applied.errors.is_empty() || !applied.missing.is_empty() || unknown {
        return Err(format!("the weights don't fit qwen3-0.6b: {applied}"));
    }
    model.save(out).map_err(|e| e.to_string())?;
    println!(
        "preset        qwen3-0.6b ({} layers, {} wide, {} tokens)",
        preset.layers, preset.width, preset.vocab_size
    );
    println!(
        "tokenizer     sha256 {}",
        sha256_of(&source.join("tokenizer.json"))?
    );
    report(applied.applied.len(), &source_digest, out)
}

/// Converts Qwen3-TTS 12 Hz 1.7B Base: the talker and the code predictor, kept in bfloat16 as
/// published. The speaker encoder (`speaker_encoder.*`) makes a speaker's vector from a
/// recording; it's left out, and every other weight must load.
fn convert_speech(source: &Path, out: &Path) -> Result<(), String> {
    let path = source.join("config.json");
    let published =
        std::fs::read(&path).map_err(|e| format!("{} can't be read: {e}", path.display()))?;
    let preset = config::qwen3_tts_1_7b(&published)?;
    let weights = source.join("model.safetensors");
    let source_digest = sha256_of(&weights)?;
    let device = Device::flex();
    let mut model = preset.init(&device);
    let mut store = SafetensorsStore::from_file(weights.clone())
        .allow_partial(true)
        .with_from_adapter(PyTorchToBurnAdapter);
    let applied = model
        .load_from(&mut store)
        .map_err(|e| format!("{} can't be read: {e}", weights.display()))?;
    let unknown = applied
        .unused
        .iter()
        .any(|name| !name.starts_with("speaker_encoder."));
    if !applied.errors.is_empty() || !applied.missing.is_empty() || unknown {
        return Err(format!(
            "the weights don't fit qwen3-tts-12hz-1.7b-base: {applied}"
        ));
    }
    model.save(out).map_err(|e| e.to_string())?;
    println!(
        "preset        qwen3-tts-12hz-1.7b-base (talker {} layers, {} wide; code predictor {} layers, {} wide)",
        preset.talker.layers, preset.talker.width, preset.predictor.layers, preset.predictor.width
    );
    report(applied.applied.len(), &source_digest, out)
}

/// The publisher's names for the speaker encoder's layers that Helicon's differ from: its
/// first convolution has a name of its own, and the blocks after it are numbered from 0. Each
/// is applied in turn, so the blocks are renumbered upwards.
const SPEAKER_RENAMES: [(&str, &str); 5] = [
    (r"^speaker_encoder\.blocks\.0\.", "first."),
    (r"^speaker_encoder\.blocks\.1\.", "blocks.0."),
    (r"^speaker_encoder\.blocks\.2\.", "blocks.1."),
    (r"^speaker_encoder\.blocks\.3\.", "blocks.2."),
    (r"^speaker_encoder\.", ""),
];

/// Converts Qwen3-TTS 12 Hz 1.7B Base's speaker encoder (`speaker_encoder.*`), saved in
/// bfloat16 as published; every other weight is the talker's or the code predictor's.
fn convert_speaker_encoder(source: &Path, out: &Path) -> Result<(), String> {
    let path = source.join("config.json");
    let published =
        std::fs::read(&path).map_err(|e| format!("{} can't be read: {e}", path.display()))?;
    let preset = config::qwen3_tts_speaker_encoder(&published)?;
    let weights = source.join("model.safetensors");
    let source_digest = sha256_of(&weights)?;
    let device = Device::flex();
    let mut model = preset.init(&device);
    let mut store = SPEAKER_RENAMES.iter().fold(
        SafetensorsStore::from_file(weights.clone())
            .allow_partial(true)
            .with_from_adapter(PyTorchToBurnAdapter),
        |s, (from, to)| s.with_key_remapping(from, *to),
    );
    let applied = model
        .load_from(&mut store)
        .map_err(|e| format!("{} can't be read: {e}", weights.display()))?;
    let unknown = applied
        .unused
        .iter()
        .any(|name| !name.starts_with("talker."));
    if !applied.errors.is_empty() || !applied.missing.is_empty() || unknown {
        return Err(format!(
            "the weights don't fit qwen3-tts-12hz-1.7b-speaker-encoder: {applied}"
        ));
    }
    model.save(out).map_err(|e| e.to_string())?;
    println!(
        "preset        qwen3-tts-12hz-1.7b-speaker-encoder ({} blocks of {} channels, {} wide)",
        preset.blocks.len(),
        preset.channels,
        preset.width
    );
    report(applied.applied.len(), &source_digest, out)
}

/// The publisher's names for the speech codec encoder's layers that Helicon's differ from: the
/// SEANet encoder's are numbered in one list with its ELUs there, and are named by what they
/// do here; the codebooks drop a level. Each is applied in turn.
const CODEC_RENAMES: [(&str, &str); 19] = [
    (r"^encoder\.encoder\.layers\.0\.conv\.", "first."),
    (
        r"^encoder\.encoder\.layers\.1\.block\.1\.conv\.",
        "stages.0.residual.narrow.",
    ),
    (
        r"^encoder\.encoder\.layers\.1\.block\.3\.conv\.",
        "stages.0.residual.widen.",
    ),
    (r"^encoder\.encoder\.layers\.3\.conv\.", "stages.0.down."),
    (
        r"^encoder\.encoder\.layers\.4\.block\.1\.conv\.",
        "stages.1.residual.narrow.",
    ),
    (
        r"^encoder\.encoder\.layers\.4\.block\.3\.conv\.",
        "stages.1.residual.widen.",
    ),
    (r"^encoder\.encoder\.layers\.6\.conv\.", "stages.1.down."),
    (
        r"^encoder\.encoder\.layers\.7\.block\.1\.conv\.",
        "stages.2.residual.narrow.",
    ),
    (
        r"^encoder\.encoder\.layers\.7\.block\.3\.conv\.",
        "stages.2.residual.widen.",
    ),
    (r"^encoder\.encoder\.layers\.9\.conv\.", "stages.2.down."),
    (
        r"^encoder\.encoder\.layers\.10\.block\.1\.conv\.",
        "stages.3.residual.narrow.",
    ),
    (
        r"^encoder\.encoder\.layers\.10\.block\.3\.conv\.",
        "stages.3.residual.widen.",
    ),
    (r"^encoder\.encoder\.layers\.12\.conv\.", "stages.3.down."),
    (r"^encoder\.encoder\.layers\.14\.conv\.", "last."),
    (r"^encoder\.encoder_transformer\.layers\.", "transformer."),
    (r"^encoder\.downsample\.conv\.", "downsample."),
    (
        r"^encoder\.quantizer\.semantic_residual_vector_quantizer\.",
        "semantic.",
    ),
    (
        r"^encoder\.quantizer\.acoustic_residual_vector_quantizer\.",
        "acoustic.",
    ),
    (
        r"^(semantic|acoustic)\.layers\.(\d+)\.codebook\.",
        "${1}.codebooks.${2}.",
    ),
];

/// Whether a published weight the codec encoder doesn't read is one it leaves out: the
/// decoder's, the quantizers' projections back (only the decoder uses them), whether a codebook
/// was initialised in training, and the acoustic codebooks after the first `acoustic`.
fn left_out_of_codec(name: &str, acoustic: usize) -> bool {
    if name.starts_with("decoder.")
        || name.ends_with(".initialized")
        || name.ends_with(".output_proj.weight")
    {
        return true;
    }
    name.strip_prefix("acoustic.codebooks.")
        .and_then(|rest| rest.split('.').next())
        .and_then(|n| n.parse::<usize>().ok())
        .is_some_and(|n| n >= acoustic)
}

/// Converts Qwen3-TTS 12 Hz's speech codec encoder from the `speech_tokenizer` folder, saved at
/// full precision as published, with the codebooks the talker reads.
fn convert_codec_encoder(source: &Path, out: &Path) -> Result<(), String> {
    let path = source.join("config.json");
    let published =
        std::fs::read(&path).map_err(|e| format!("{} can't be read: {e}", path.display()))?;
    let preset = config::qwen3_tts_codec_encoder(&published)?;
    let weights = source.join("model.safetensors");
    let source_digest = sha256_of(&weights)?;
    let device = Device::flex();
    let mut model = preset.init(&device);
    let mut store = CODEC_RENAMES.iter().fold(
        SafetensorsStore::from_file(weights.clone())
            .allow_partial(true)
            .with_from_adapter(PyTorchToBurnAdapter),
        |s, (from, to)| s.with_key_remapping(from, *to),
    );
    let applied = model
        .load_from(&mut store)
        .map_err(|e| format!("{} can't be read: {e}", weights.display()))?;
    let acoustic = preset.codebooks.saturating_sub(1);
    let unknown: Vec<&String> = applied
        .unused
        .iter()
        .filter(|name| !left_out_of_codec(name, acoustic))
        .collect();
    if !applied.errors.is_empty() || !applied.missing.is_empty() || !unknown.is_empty() {
        return Err(format!(
            "the weights don't fit qwen3-tts-12hz-codec-encoder: {applied}; unknown: {unknown:?}"
        ));
    }
    model.save(out).map_err(|e| e.to_string())?;
    println!(
        "preset        qwen3-tts-12hz-codec-encoder ({} transformer layers, {} wide; {} codebooks of {})",
        preset.layers, preset.width, preset.codebooks, preset.entries
    );
    report(applied.applied.len(), &source_digest, out)
}

/// The publisher's names for Beat This!'s layers that Helicon's differ from (Helicon's are
/// snake case, and name the parts of its feed-forward steps and transformer layers).
const BEAT_RENAMES: [(&str, &str); 11] = [
    (r"^(_orig_mod\.)?model\.(_orig_mod\.)?", ""),
    (r"\.attnF\.", ".attn_f."),
    (r"\.attnT\.", ".attn_t."),
    (r"\.ffF\.", ".ff_f."),
    (r"\.ffT\.", ".ff_t."),
    (r"\.to_out\.0\.", ".to_out."),
    (r"\.net\.0\.", ".norm."),
    (r"\.net\.1\.", ".up."),
    (r"\.net\.4\.", ".down."),
    (
        r"^transformer_blocks\.layers\.(\d+)\.0\.",
        "transformer_blocks.layers.${1}.attention.",
    ),
    (
        r"^transformer_blocks\.layers\.(\d+)\.1\.",
        "transformer_blocks.layers.${1}.feed_forward.",
    ),
];

/// Converts a Beat This! checkpoint. Only the batch norms' counts of training batches are left
/// unread; inference doesn't use them.
fn convert_beat_tracker(
    name: &str,
    preset: &BeatTrackerConfig,
    weights: &Path,
    out: &Path,
) -> Result<(), String> {
    let source_digest = sha256_of(weights)?;
    let device = Device::flex();
    let mut model = preset.init(&device);
    let mut store = PytorchStore::from_file(weights).with_top_level_key("state_dict");
    for (from, to) in BEAT_RENAMES {
        store = store.with_key_remapping(from, to);
    }
    let applied = model
        .load_from(&mut store)
        .map_err(|e| format!("{} can't be read: {e}", weights.display()))?;
    let unknown: Vec<&String> = applied
        .unused
        .iter()
        .filter(|name| !name.ends_with(".num_batches_tracked"))
        .collect();
    if !applied.errors.is_empty() || !applied.missing.is_empty() || !unknown.is_empty() {
        return Err(format!(
            "the weights don't fit {name}: {applied}\nleft over: {unknown:?}"
        ));
    }
    model.save(out).map_err(|e| e.to_string())?;
    println!(
        "preset        {name} ({} transformer layers, {} wide)",
        preset.layers, preset.width
    );
    report(applied.applied.len(), &source_digest, out)
}

/// The publisher's names for HT-Demucs's layers that Helicon's differ from: the steps of each
/// residual branch are named.
const STEM_RENAMES: [(&str, &str); 5] = [
    (
        r"\.dconv\.layers\.(\d+)\.0\.",
        ".dconv.layers.${1}.conv_in.",
    ),
    (
        r"\.dconv\.layers\.(\d+)\.1\.",
        ".dconv.layers.${1}.norm_in.",
    ),
    (
        r"\.dconv\.layers\.(\d+)\.3\.",
        ".dconv.layers.${1}.conv_out.",
    ),
    (
        r"\.dconv\.layers\.(\d+)\.4\.",
        ".dconv.layers.${1}.norm_out.",
    ),
    (r"\.dconv\.layers\.(\d+)\.6\.", ".dconv.layers.${1}.scale."),
];

/// Converts HT-Demucs from the publisher's checkpoint, whose weights are under `state`.
fn convert_stem_separator(source: &Path, out: &Path) -> Result<(), String> {
    let weights = source.join("955717e8-8726e21a.th");
    let source_digest = sha256_of(&weights)?;
    let device = Device::flex();
    let mut model = helicon_models::stems::init(&device);
    let mut store = PytorchStore::from_file(weights.clone()).with_top_level_key("state");
    for (from, to) in STEM_RENAMES {
        store = store.with_key_remapping(from, to);
    }
    let applied = model
        .load_from(&mut store)
        .map_err(|e| format!("{} can't be read: {e}", weights.display()))?;
    if !applied.errors.is_empty() || !applied.missing.is_empty() || !applied.unused.is_empty() {
        return Err(format!("the weights don't fit htdemucs: {applied}"));
    }
    model.save(out).map_err(|e| e.to_string())?;
    println!("preset        htdemucs (4 stems, 44.1 kHz stereo, 7.8-second segments)");
    report(applied.applied.len(), &source_digest, out)
}

/// The reference's names for CLAP's audio layers that Helicon's differ from: Helicon's leave out
/// the wrappers around single layers.
const SOUND_RENAMES: [(&str, &str); 6] = [
    (r"^audio_model\.audio_encoder\.", ""),
    (r"^audio_projection\.", "projection."),
    (r"\.attention\.self\.", ".attention."),
    (r"\.attention\.output\.dense\.", ".attention.output."),
    (r"\.intermediate\.dense\.", ".intermediate."),
    (r"\.blocks\.(\d+)\.output\.dense\.", ".blocks.${1}.output."),
];

/// Converts LAION CLAP's audio encoder and its projection. Left unread: the text half, the
/// logit scales (only training uses them), the batch norm's count of training batches, and the
/// tables of relative positions, which Helicon computes.
fn convert_sound_encoder(source: &Path, out: &Path) -> Result<(), String> {
    let weights = source.join("pytorch_model.bin");
    let source_digest = sha256_of(&weights)?;
    let device = Device::flex();
    let mut model = SoundEncoder::init(&device);
    let mut store = PytorchStore::from_file(&weights);
    for (from, to) in SOUND_RENAMES {
        store = store.with_key_remapping(from, to);
    }
    let applied = model
        .load_from(&mut store)
        .map_err(|e| format!("{} can't be read: {e}", weights.display()))?;
    let unknown: Vec<&String> = applied
        .unused
        .iter()
        .filter(|name| {
            !(name.starts_with("text_model.")
                || name.starts_with("text_projection.")
                || name.starts_with("logit_scale_")
                || name.ends_with(".num_batches_tracked")
                || name.ends_with(".relative_position_index"))
        })
        .collect();
    if !applied.errors.is_empty() || !applied.missing.is_empty() || !unknown.is_empty() {
        return Err(format!(
            "the weights don't fit clap-music-speech: {applied}\nleft over: {unknown:?}"
        ));
    }
    model.save(out).map_err(|e| e.to_string())?;
    println!("preset        clap-music-speech (audio encoder and projection)");
    report(applied.applied.len(), &source_digest, out)
}

/// Converts LAION CLAP's text encoder, its pooler and its projection. Left unread: the audio
/// half (it has its own file), the logit scales, and the position and type ids RoBERTa keeps
/// as weights, which Helicon computes.
fn convert_description_encoder(source: &Path, out: &Path) -> Result<(), String> {
    let tokenizer = source.join("tokenizer.json");
    let json = std::fs::read(&tokenizer)
        .map_err(|e| format!("{} can't be read: {e}", tokenizer.display()))?;
    let bpe = Bpe::from_bytes(&json).map_err(|e| e.to_string())?;
    DescriptionEncoder::ids(&bpe, "calm solo piano").map_err(|e| e.to_string())?;
    let weights = source.join("pytorch_model.bin");
    let source_digest = sha256_of(&weights)?;
    let device = Device::flex();
    let mut model = DescriptionEncoder::init(&device);
    let mut store = PytorchStore::from_file(&weights)
        .with_key_remapping(r"^text_model\.pooler\.dense\.", "pooler.")
        .with_key_remapping(r"^text_projection\.", "projection.")
        .with_key_remapping(r"^text_model\.", "");
    for (from, to) in RENAMES {
        store = store.with_key_remapping(from, to);
    }
    store = store.with_key_remapping(r"^(embeddings|layers)\.", "encoder.${1}.");
    let applied = model
        .load_from(&mut store)
        .map_err(|e| format!("{} can't be read: {e}", weights.display()))?;
    let unknown: Vec<&String> = applied
        .unused
        .iter()
        .filter(|name| {
            !(name.starts_with("audio_model.")
                || name.starts_with("audio_projection.")
                || name.starts_with("logit_scale_")
                || name.as_str() == "encoder.embeddings.position_ids"
                || name.as_str() == "encoder.embeddings.token_type_ids")
        })
        .collect();
    if !applied.errors.is_empty() || !applied.missing.is_empty() || !unknown.is_empty() {
        return Err(format!(
            "the weights don't fit clap-music-speech-text: {applied}\nleft over: {unknown:?}"
        ));
    }
    model.save(out).map_err(|e| e.to_string())?;
    println!("preset        clap-music-speech-text (RoBERTa, pooler and projection)");
    report(applied.applied.len(), &source_digest, out)
}

/// Converts PP-OCRv6 small's text detector from PaddlePaddle's inference files.
fn convert_text_finder(source: &Path, out: &Path) -> Result<(), String> {
    let source_digest = sha256_of(&source.join("inference.pdiparams"))?;
    let weights = paddle::read(source)?;
    let device = Device::flex();
    let mut model = TextFinder::init(&device);
    let loaded = paddle::load(&mut model, weights, "pp-ocrv6-small-det")?;
    model.save(out).map_err(|e| e.to_string())?;
    println!("preset        pp-ocrv6-small-det (PP-OCRv6 small text detector)");
    report(loaded, &source_digest, out)
}

/// Converts PP-OCRv6 small's text recogniser from PaddlePaddle's inference files, and writes
/// its dictionary beside it.
fn convert_text_reader(source: &Path, out: &Path) -> Result<(), String> {
    let yml_path = source.join("inference.yml");
    let yml = std::fs::read_to_string(&yml_path)
        .map_err(|e| format!("{} can't be read: {e}", yml_path.display()))?;
    let characters = paddle::dictionary(&yml)?;
    if characters.len() + 2 != helicon_models::text_reader::CLASSES {
        return Err(format!(
            "the dictionary has {} characters; the model reads {} classes",
            characters.len(),
            helicon_models::text_reader::CLASSES
        ));
    }
    let source_digest = sha256_of(&source.join("inference.pdiparams"))?;
    let weights = paddle::read(source)?;
    let device = Device::flex();
    let mut model = TextReader::init(&device);
    let loaded = paddle::load(&mut model, weights, "pp-ocrv6-small-rec")?;
    model.save(out).map_err(|e| e.to_string())?;
    let stem = out
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or(format!("{} has no name", out.display()))?;
    let dictionary = out.with_file_name(format!("{stem}-characters.txt"));
    let mut text = characters.join("\n");
    text.push('\n');
    std::fs::write(&dictionary, text)
        .map_err(|e| format!("{} can't be written: {e}", dictionary.display()))?;
    println!("preset        pp-ocrv6-small-rec (PP-OCRv6 small text recogniser)");
    println!(
        "dictionary    {} ({} characters, sha256 {}, {} bytes)",
        dictionary.display(),
        characters.len(),
        sha256_of(&dictionary)?,
        std::fs::metadata(&dictionary)
            .map_err(|e| e.to_string())?
            .len()
    );
    report(loaded, &source_digest, out)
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
