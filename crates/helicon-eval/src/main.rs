//! Measures Helicon's models. It reads and writes local files only.
//!
//! ```text
//! helicon-eval check <preset> <source folder> <file.bpk> [recording.wav | picture.ppm ...]
//! helicon-eval check opus-mt <source folder> <file.bpk> <fixtures.json>
//! helicon-eval check qwen3-0.6b <source folder> <file.bpk>
//! helicon-eval check <beat-this | beat-this-small> <file.bpk> <clips.json>
//! helicon-eval check m2m100-tokens <source folder> <tokens.json> <translations.json>
//! helicon-eval check m2m100 <source folder> <file.bpk> <translations.json>
//! helicon-eval check htdemucs <file.bpk> <clips.json>
//! helicon-eval check clap-music-speech <file.bpk> <clips.json>
//! helicon-eval check clap-music-speech-text <file.bpk> <tokenizer.json> <texts.json>
//! helicon-eval check qwen3-tts-12hz-1.7b-base <file.bpk> <batch.json> [flex | vulkan]
//! helicon-eval check qwen3-tts-12hz-1.7b-speaker-encoder <file.bpk> <speaker.json> [flex | vulkan]
//! helicon-eval check qwen3-tts-12hz-codec-encoder <source folder> <file.bpk> <codec.json> [flex | vulkan]
//! helicon-eval check pp-ocrv6-small-det <file.bpk> <finder.json> [flex | vulkan]
//! helicon-eval check pp-ocrv6-small-rec <file.bpk> <characters.txt> <reader.json> [flex | vulkan]
//! helicon-eval check pp-ocrv6-crops <crops.json>
//! helicon-eval finder-score <file.bpk> <folder> [<split.json> <dev | test>] [flex | vulkan]
//! helicon-eval score <encoder> <folder> [flex | vulkan]
//! helicon-eval segments <whisper preset> <source folder> <file.bpk> <flex | vulkan> <recording.wav ...>
//! helicon-eval tokens <tokenizer.json>
//! helicon-eval filters <source folder> <file.bpk> <phrases.json> [flex | vulkan]
//! helicon-eval taste <encoder> <folder> <training set.json> <dev | test> [vectors file]
//! helicon-eval mix-rules <mix set.json> <head.bpk>
//! ```
//!
//! `check` encodes the same texts two ways: with Hugging Face's own Rust implementation
//! (candle) straight from the publisher's `model.safetensors`, and with Helicon's encoder from
//! the converted file. It fails unless every pair of vectors points the same way, so the
//! renamed weights, their precision, the positions and the pooling are all checked at once.
//!
//! `check silero-vad-16k` runs generated recordings, and any 16 kHz mono WAV files given,
//! through Helicon's voice activity model and through `tract` running the publisher's ONNX
//! file, and fails unless every chunk's probability agrees.
//!
//! `check whisper-tiny` (or `whisper-large-v3-turbo`) gives Helicon's Whisper and candle's the same spectrograms and compares
//! the encoder's output and the language probabilities; it checks the spectrogram itself
//! against OpenAI's mel filters and a plain transform written from OpenAI's definition.
//!
//! `check mobilenetv4-small` gives Helicon's image encoder and candle's the same pictures,
//! generated and any binary PPM files given, and compares the pooled numbers and the class
//! scores.
//!
//! `check opus-mt` gives Helicon's translation model and candle's the same source tokens and
//! compares the encoder's output and the decoder's scores, and checks Helicon's tokenizer and
//! greedy translations against fixtures made with the publisher's Python code
//! (`fixtures/opus-mt`).
//!
//! `check qwen3-0.6b` gives Helicon's language model and candle's the same chat-formatted
//! prompts and compares every position's output, the last position's scores and the tokens
//! each writes greedily.
//!
//! `check beat-this` (or `beat-this-small`) makes the drum clips the fixtures describe and
//! checks Helicon's spectrogram, every frame's beat and downbeat scores and the beats found
//! against fixtures made with the publisher's Python code (`fixtures/beat-this`).
//!
//! `check m2m100-tokens` checks Helicon's tokenizer for m2m100, read from the publisher's
//! folder, against fixtures made with the reference in `transformers` (`fixtures/m2m100`): the
//! ids of every text and the text of every translation's tokens. `check m2m100` checks the
//! converted model against the same fixtures: the tokens of every translation, greedily and by
//! beam search.
//!
//! `check htdemucs` makes the songs the fixtures describe and checks Helicon's stems, from
//! single segments and from whole songs, against fixtures made with the publisher's Python code
//! (`fixtures/htdemucs`).
//!
//! `check clap-music-speech` makes the drum clips its fixtures describe, at 48 kHz, and checks
//! Helicon's spectrogram, the sound encoder's pooled numbers and the embedding against fixtures
//! made with the reference in `transformers` (`fixtures/clap-music-speech`).
//! `check clap-music-speech-text` checks the ids of each description in its fixtures,
//! RoBERTa's pooled vector and the embedding, against the same reference.
//!
//! `check qwen3-tts-12hz-1.7b-base` lays out the lines its fixtures describe as fine-tuning
//! does and checks the speech model's scores for every position and frame, and the two
//! losses, against fixtures made with the publisher's Python code (`fixtures/qwen3-tts`).
//! `check qwen3-tts-12hz-1.7b-speaker-encoder` makes the recording its fixtures describe, at
//! 24 kHz, and checks the spectrogram and the speaker's vector against the same code.
//! `check qwen3-tts-12hz-codec-encoder` makes the recording its fixtures describe and checks
//! what the speech codec encoder's quantizers read and every frame's codes against the same
//! code, and the codes against candle's Mimi reading the publisher's file (`codec.rs`).
//!
//! `check pp-ocrv6-small-det` makes the pictures of text its fixtures describe and checks the
//! text finder's resized pixels, its probability map and the boxes found in it against
//! fixtures made with the publisher's Python code (`fixtures/pp-ocrv6`), and times it.
//! `check pp-ocrv6-small-rec` makes the crops of one line its fixtures describe, vertical text
//! among them, and checks the text reader's turn, resized pixels, probabilities, text and score
//! against the same code, with the dictionary the converter wrote, and times it.
//! `check pp-ocrv6-crops` makes the pictures of tilted text its fixtures describe and checks
//! the crops the text reader reads, cut by four corners each, against the same code.
//!
//! `finder-score` scores a text finder on video frames people marked, kept outside Helicon:
//! precision, recall and F1 of its boxes, recall by the marked boxes' shape and size, and the
//! boxes it finds on frames with nothing to read; see `finder_score.rs`.
//!
//! `segments` prints the timestamped text of each 16 kHz mono WAV given, read by a Whisper
//! preset's converted file with the `tokenizer.json` in the source folder, on the CPU (`flex`)
//! or a GPU (`vulkan`, with the build's `vulkan` feature).
//!
//! `filters` scores Qwen3 0.6B (`helicon-convert qwen3-0.6b`, with the `tokenizer.json` in the
//! source folder) on turning phrases into music search filters as Melete asks for them, against
//! the filters written for each (`fixtures/music-filters`), and times it; see `filters.rs`.
//!
//! `tokens` checks Helicon's compact tokenizer gives the same ids as the general `tokenizers`
//! crate reading the same file, on every test-set text and 20,000 seeded random ones.
//!
//! `taste` ranks the training set's invented titles for synthetic people with a taste model
//! and simpler ways, from each person's made-up history; see `taste.rs`. The titles' vectors
//! are kept in the vectors file when one is given, and read from it on later runs.
//!
//! `mix-rules` scores the mix head on its set's held-back descriptions, against the plain
//! likeness of vectors for genres and keyword rules for the rest; see `mix.rs`.
//!
//! `score` ranks the test set's invented titles for each of its search phrases with one
//! encoder, and reports how often the right title comes first, in the first five and in the
//! first ten, with how long loading, encoding every title and encoding one phrase take. The
//! encoder is a preset, read from `model.bpk` and `tokenizer.json` in the folder, or
//! `potion-multilingual-128m`, read from the publisher's files.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its terminal"
)]

use std::process::ExitCode;

use helicon_models::{TextEncoderConfig, TranslatorConfig};

mod beats;
mod check;
mod codec;
mod crops;
mod encoder;
mod filters;
mod finder;
mod finder_score;
mod image;
mod language;
mod many;
mod mix;
mod pictures;
mod potion;
mod reader;
mod reference;
mod reference_tokens;
mod score;
mod sound;
mod speaker;
mod speech;
mod stems;
mod taste;
mod testset;
mod tokens;
mod translation;
mod voice;
mod whisper;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.as_slice() {
        [command, preset, source, file, recordings @ ..]
            if command == "check" && preset == "silero-vad-16k" =>
        {
            let recordings: Vec<std::path::PathBuf> = recordings.iter().map(Into::into).collect();
            voice::run(source.as_ref(), file.as_ref(), &recordings)
        }
        [command, preset, source, file, recordings @ ..]
            if command == "check" && whisper::preset(preset).is_some() =>
        {
            let recordings: Vec<std::path::PathBuf> = recordings.iter().map(Into::into).collect();
            whisper::run(preset, source.as_ref(), file.as_ref(), &recordings)
        }
        [command, preset, source, file, pictures @ ..]
            if command == "check" && preset == "mobilenetv4-small" =>
        {
            let pictures: Vec<std::path::PathBuf> = pictures.iter().map(Into::into).collect();
            image::run(source.as_ref(), file.as_ref(), &pictures)
        }
        [command, preset, source, file] if command == "check" && preset == "qwen3-0.6b" => {
            language::run(source.as_ref(), file.as_ref())
        }
        [command, preset, source, file, fixtures] if command == "check" && preset == "opus-mt" => {
            translation::run(source.as_ref(), file.as_ref(), fixtures.as_ref())
        }
        [command, preset, rest @ ..]
            if command == "check" && FIXTURE_CHECKS.contains(&preset.as_str()) =>
        {
            check_fixtures(preset, rest)
        }
        [command, preset, source, file, device, recordings @ ..]
            if command == "segments" && whisper::preset(preset).is_some() =>
        {
            let recordings: Vec<std::path::PathBuf> = recordings.iter().map(Into::into).collect();
            match self::device(device) {
                Ok(device) => {
                    whisper::segments(preset, source.as_ref(), file.as_ref(), &recordings, &device)
                }
                Err(why) => Err(why),
            }
        }
        [command, preset, source, file] if command == "check" => {
            check::run(preset, source.as_ref(), file.as_ref())
        }
        [command, file, folder, rest @ ..] if command == "finder-score" && rest.len() <= 3 => {
            finder_score_command(file, folder, rest)
        }
        [command, file] if command == "tokens" => tokens::run(file.as_ref()),
        [command, source, file, phrases, rest @ ..] if command == "filters" && rest.len() <= 1 => {
            rest.first()
                .map_or(Ok(burn::tensor::Device::flex()), |d| self::device(d))
                .and_then(|device| {
                    filters::run(source.as_ref(), file.as_ref(), phrases.as_ref(), &device)
                })
        }
        [command, set, head] if command == "mix-rules" => mix::run(set.as_ref(), head.as_ref()),
        [command, encoder, folder, training_set, part, kept @ ..]
            if command == "taste" && kept.len() <= 1 =>
        {
            let part = match part.as_str() {
                "dev" => Ok(taste::Part::Development),
                "test" => Ok(taste::Part::Test),
                other => Err(format!("{other:?} isn't dev or test")),
            };
            part.and_then(|part| {
                taste::run(
                    encoder,
                    folder.as_ref(),
                    training_set.as_ref(),
                    kept.first().map(AsRef::as_ref),
                    part,
                )
            })
        }
        [command, encoder, folder] if command == "score" => {
            score::run(encoder, folder.as_ref(), burn::tensor::Device::flex())
        }
        [command, encoder, folder, device] if command == "score" => match self::device(device) {
            Ok(device) => score::run(encoder, folder.as_ref(), device),
            Err(why) => Err(why),
        },
        _ => {
            usage();
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("helicon-eval: {why}");
            ExitCode::FAILURE
        }
    }
}

/// The checks against fixtures made once with a publisher's Python code.
const FIXTURE_CHECKS: [&str; 13] = [
    "beat-this",
    "beat-this-small",
    "m2m100-tokens",
    "m2m100",
    "htdemucs",
    "clap-music-speech",
    "clap-music-speech-text",
    "qwen3-tts-12hz-1.7b-base",
    "qwen3-tts-12hz-1.7b-speaker-encoder",
    "qwen3-tts-12hz-codec-encoder",
    "pp-ocrv6-small-det",
    "pp-ocrv6-small-rec",
    "pp-ocrv6-crops",
];

/// Runs the check against fixtures `preset`, one of [`FIXTURE_CHECKS`], with its arguments.
fn check_fixtures(preset: &str, args: &[String]) -> Result<(), String> {
    match (preset, args) {
        ("beat-this" | "beat-this-small", [file, fixtures]) => {
            beats::run(preset, file.as_ref(), fixtures.as_ref())
        }
        ("m2m100-tokens", [source, tokens, translations]) => {
            many::tokens(source.as_ref(), tokens.as_ref(), translations.as_ref())
        }
        ("m2m100", [source, file, translations]) => {
            many::run(source.as_ref(), file.as_ref(), translations.as_ref())
        }
        ("htdemucs", [file, fixtures]) => stems::run(file.as_ref(), fixtures.as_ref()),
        ("clap-music-speech", [file, fixtures]) => sound::run(file.as_ref(), fixtures.as_ref()),
        ("clap-music-speech-text", [file, tokenizer, fixtures]) => {
            sound::run_texts(file.as_ref(), tokenizer.as_ref(), fixtures.as_ref())
        }
        ("qwen3-tts-12hz-1.7b-base", [file, fixtures]) => speech::run(
            file.as_ref(),
            fixtures.as_ref(),
            &burn::tensor::Device::flex(),
        ),
        ("qwen3-tts-12hz-1.7b-base", [file, fixtures, device]) => self::device(device)
            .and_then(|device| speech::run(file.as_ref(), fixtures.as_ref(), &device)),
        ("qwen3-tts-12hz-1.7b-speaker-encoder", [file, fixtures]) => speaker::run(
            file.as_ref(),
            fixtures.as_ref(),
            &burn::tensor::Device::flex(),
        ),
        ("qwen3-tts-12hz-1.7b-speaker-encoder", [file, fixtures, device]) => self::device(device)
            .and_then(|device| speaker::run(file.as_ref(), fixtures.as_ref(), &device)),
        ("qwen3-tts-12hz-codec-encoder", [source, file, fixtures]) => codec::run(
            source.as_ref(),
            file.as_ref(),
            fixtures.as_ref(),
            &burn::tensor::Device::flex(),
        ),
        ("qwen3-tts-12hz-codec-encoder", [source, file, fixtures, device]) => self::device(device)
            .and_then(|device| {
                codec::run(source.as_ref(), file.as_ref(), fixtures.as_ref(), &device)
            }),
        ("pp-ocrv6-small-det", [file, fixtures]) => finder::run(
            file.as_ref(),
            fixtures.as_ref(),
            &burn::tensor::Device::flex(),
        ),
        ("pp-ocrv6-small-det", [file, fixtures, device]) => self::device(device)
            .and_then(|device| finder::run(file.as_ref(), fixtures.as_ref(), &device)),
        ("pp-ocrv6-small-rec", [file, characters, fixtures]) => reader::run(
            file.as_ref(),
            characters.as_ref(),
            fixtures.as_ref(),
            &burn::tensor::Device::flex(),
        ),
        ("pp-ocrv6-small-rec", [file, characters, fixtures, device]) => self::device(device)
            .and_then(|device| {
                reader::run(
                    file.as_ref(),
                    characters.as_ref(),
                    fixtures.as_ref(),
                    &device,
                )
            }),
        ("pp-ocrv6-crops", [fixtures]) => crops::run(fixtures.as_ref()),
        _ => Err(format!(
            "check {preset}: the wrong number of arguments (see the usage with no arguments)"
        )),
    }
}

/// Prints how to run each command.
fn usage() {
    eprintln!("usage: helicon-eval check <preset> <source folder> <file.bpk>");
    eprintln!(
        "       helicon-eval check silero-vad-16k <source folder> <file.bpk> [recording.wav ...]"
    );
    eprintln!(
        "       helicon-eval check whisper-tiny <source folder> <file.bpk> [recording.wav ...]"
    );
    eprintln!(
        "       helicon-eval check mobilenetv4-small <source folder> <file.bpk> [picture.ppm ...]"
    );
    eprintln!("       helicon-eval check opus-mt <source folder> <file.bpk> <fixtures.json>");
    eprintln!("       helicon-eval check qwen3-0.6b <source folder> <file.bpk>");
    eprintln!("       helicon-eval check <beat-this | beat-this-small> <file.bpk> <clips.json>");
    eprintln!(
        "       helicon-eval check m2m100-tokens <source folder> <tokens.json> <translations.json>"
    );
    eprintln!("       helicon-eval check m2m100 <source folder> <file.bpk> <translations.json>");
    eprintln!("       helicon-eval check htdemucs <file.bpk> <clips.json>");
    eprintln!("       helicon-eval check clap-music-speech <file.bpk> <clips.json>");
    eprintln!(
        "       helicon-eval check clap-music-speech-text <file.bpk> <tokenizer.json> <texts.json>"
    );
    eprintln!(
        "       helicon-eval segments <whisper preset> <source folder> <file.bpk> <flex | vulkan> <recording.wav ...>"
    );
    eprintln!(
        "       helicon-eval check qwen3-tts-12hz-1.7b-base <file.bpk> <batch.json> [flex | vulkan]"
    );
    eprintln!(
        "       helicon-eval check qwen3-tts-12hz-1.7b-speaker-encoder <file.bpk> <speaker.json> [flex | vulkan]"
    );
    eprintln!(
        "       helicon-eval check qwen3-tts-12hz-codec-encoder <source folder> <file.bpk> <codec.json> [flex | vulkan]"
    );
    eprintln!(
        "       helicon-eval check pp-ocrv6-small-det <file.bpk> <finder.json> [flex | vulkan]"
    );
    eprintln!(
        "       helicon-eval check pp-ocrv6-small-rec <file.bpk> <characters.txt> <reader.json> [flex | vulkan]"
    );
    eprintln!("       helicon-eval check pp-ocrv6-crops <crops.json>");
    eprintln!(
        "       helicon-eval finder-score <file.bpk> <folder> [<split.json> <dev | test>] [flex | vulkan]"
    );
    eprintln!("       helicon-eval score <encoder> <folder> [flex | vulkan]");
    eprintln!("       helicon-eval tokens <tokenizer.json>");
    eprintln!(
        "       helicon-eval filters <source folder> <file.bpk> <phrases.json> [flex | vulkan]"
    );
    eprintln!(
        "       helicon-eval taste <encoder> <folder> <training set.json> <dev | test> [vectors file]"
    );
    eprintln!("       helicon-eval mix-rules <mix set.json> <head.bpk>");
}

/// `finder-score` with its arguments after the file and the folder: a split file and a part,
/// a device, both or neither.
fn finder_score_command(file: &str, folder: &str, rest: &[String]) -> Result<(), String> {
    let (split, device) = match rest {
        [] => (None, None),
        [device] => (None, Some(device)),
        [split, part] => (Some((split, part)), None),
        [split, part, device] => (Some((split, part)), Some(device)),
        _ => return Err("too many arguments".to_owned()),
    };
    let device = device.map_or(Ok(burn::tensor::Device::flex()), |d| self::device(d))?;
    let split = split.map(|(s, p)| (std::path::Path::new(s.as_str()), p.as_str()));
    finder_score::run(file.as_ref(), folder.as_ref(), split, &device)
}

/// The preset called `name`.
fn preset(name: &str) -> Result<TextEncoderConfig, String> {
    match name {
        "granite-107m-multilingual" => Ok(TextEncoderConfig::granite_107m_multilingual()),
        "e5-small-multilingual" => Ok(TextEncoderConfig::e5_small_multilingual()),
        other => Err(format!("no preset called {other:?}")),
    }
}

/// The OPUS-MT model the publisher's `config.json` describes: its vocabulary's size read from
/// it, the rest Helicon's preset (the converter checks the rest fits).
fn translation_config(config_json: &[u8]) -> Result<TranslatorConfig, String> {
    let config: serde_json::Value =
        serde_json::from_slice(config_json).map_err(|e| format!("config.json: {e}"))?;
    let vocab_size = config
        .get("vocab_size")
        .and_then(serde_json::Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("config.json: no vocab_size")?;
    Ok(TranslatorConfig::opus_mt(vocab_size))
}

/// The device called `name`.
fn device(name: &str) -> Result<burn::tensor::Device, String> {
    match name {
        "flex" => Ok(burn::tensor::Device::flex()),
        #[cfg(feature = "vulkan")]
        "vulkan" => Ok(burn::tensor::Device::vulkan(
            burn::tensor::DeviceKind::DefaultDevice,
        )),
        other => Err(format!("no device {other:?} in this build")),
    }
}

/// How alike two unit vectors are: 1 when they point the same way.
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
