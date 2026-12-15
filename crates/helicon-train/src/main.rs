//! Fine-tunes a text encoder on the training set `helicon-teach` writes. It reads and writes
//! local files only.
//!
//! ```text
//! helicon-train <train.json> <encoder folder> <out.bpk> [flex | vulkan]
//! helicon-train mix-rules <mix set.json> <out.bpk>
//! helicon-train speech <lines.jsonl> <speaker.json> <tokenizer.json> <model.bpk> <out folder> [flex | vulkan]
//! helicon-train speaker <recording.wav> <speaker encoder.bpk> <speaker.json> [flex | vulkan]
//! helicon-train codes <lines.jsonl> <codec encoder.bpk> <out.jsonl> [flex | vulkan]
//! helicon-train text-free <text finder.bpk> <frames folder> [flex | vulkan]
//! helicon-train signs <fonts folder> <backgrounds list> <out folder> <count> [seed]
//! helicon-train text-finder <set folder> <text finder.bpk> <out folder> <passes> [flex | vulkan] [--seed <n>]
//! ```
//!
//! The encoder folder holds `model.bpk` and `tokenizer.json`. One title in twenty is held back
//! and its searches checked before training and after each round; the test set isn't read.
//! To score the result on the test set, put `out.bpk` as `model.bpk` in a folder with the
//! same `tokenizer.json` and run `helicon-eval score`.
//!
//! `mix-rules` trains the mix head (`helicon_models::mix_rules`) on the set `helicon-teach
//! mix-collect` writes, on the CPU, leaving out its held-back descriptions and genre names;
//! `helicon-eval mix-rules` scores it on them.
//!
//! `speech` fine-tunes a narrator's voice into the speech model (`helicon-convert
//! qwen3-tts-12hz-1.7b-base`) from lines read in that voice: a JSON Lines file with each
//! line's `text` and its frames' `audio_codes`, and the voice's speaker vector as a JSON list.
//! `tokenizer.json` is Qwen3's, whose vocabulary and merges the speech model's text uses. Each
//! pass's voice and the metrics are written into the out folder, which mustn't exist.
//!
//! `speaker` makes the speaker vector `speech` reads from a recording of the voice (24 kHz
//! mono) with the speaker encoder (`helicon-convert qwen3-tts-12hz-1.7b-speaker-encoder`).
//!
//! `codes` adds the `audio_codes` `speech` reads to lines that name their recordings (`audio`,
//! 24 kHz mono WAV), made with the speech codec's encoder (`helicon-convert
//! qwen3-tts-12hz-codec-encoder`).
//!
//! `text-free` runs the text finder over every PNG frame in a folder and lists those where it
//! finds nothing in `text-free.txt` there: the backgrounds made-up signs are drawn on.
//!
//! `signs` makes a training set for the text finder: `count` pictures of invented text in the
//! fonts of the fonts folder on the frames the list names, each with a label file, the same
//! for the same seed (`helicon_signs::generator`). The out folder mustn't exist.
//!
//! `text-finder` fine-tunes the text finder on such a set with the publisher's objective,
//! writing the finder after every pass into the out folder, which mustn't exist (`finder.rs`).
//! `--seed` sets where its random numbers start (the threshold head, the pictures' order and
//! crops); without it, the same seed every time.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its terminal"
)]

use std::path::Path;
use std::process::ExitCode;

use burn::tensor::Device;
use helicon_models::{TextEncoderConfig, Tokens};

mod check;
mod codes;
mod data;
mod finder;
mod mix;
mod speech;
mod text_free;
mod train;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let [command, set, out] = args.as_slice()
        && command == "mix-rules"
    {
        return finish(mix_rules(Path::new(set), Path::new(out)));
    }
    if let [command, lines, speaker, tokenizer, model, out, rest @ ..] = args.as_slice()
        && command == "speech"
        && rest.len() <= 1
    {
        let device = rest.first().map_or(Ok(Device::flex()), |d| self::device(d));
        let paths = [lines, speaker, tokenizer, model, out].map(Path::new);
        return finish(device.and_then(|device| speech(paths, &device)));
    }
    if let [command, recording, encoder, out, rest @ ..] = args.as_slice()
        && command == "speaker"
        && rest.len() <= 1
    {
        let device = rest.first().map_or(Ok(Device::flex()), |d| self::device(d));
        let paths = [recording, encoder, out].map(Path::new);
        return finish(device.and_then(|device| speaker(paths, &device)));
    }
    if let [command, lines, encoder, out, rest @ ..] = args.as_slice()
        && command == "codes"
        && rest.len() <= 1
    {
        let device = rest.first().map_or(Ok(Device::flex()), |d| self::device(d));
        let out = Path::new(out);
        if out.exists() {
            return finish(Err(format!(
                "{} exists; nothing was overwritten",
                out.display()
            )));
        }
        let paths = [Path::new(lines), Path::new(encoder), out];
        return finish(device.and_then(|device| codes::run(paths, &device)));
    }
    if let [command, finder, folder, rest @ ..] = args.as_slice()
        && command == "text-free"
        && rest.len() <= 1
    {
        let device = rest.first().map_or(Ok(Device::flex()), |d| self::device(d));
        return finish(device.and_then(|device| {
            let (kept, all) = text_free::run(Path::new(finder), Path::new(folder), &device)?;
            println!("{kept} of {all} frames have no text the finder finds");
            Ok(())
        }));
    }
    if let [command, set, finder, out, passes, rest @ ..] = args.as_slice()
        && command == "text-finder"
    {
        return finish(
            seed_option(rest).and_then(|(seed, rest)| match rest.as_slice() {
                [] | [_] => text_finder_command(
                    [Path::new(set), Path::new(finder), Path::new(out)],
                    passes,
                    rest.first().copied(),
                    seed,
                ),
                _ => Err("text-finder takes a device and --seed <n>, nothing more".to_owned()),
            }),
        );
    }
    if let [command, fonts, list, out, count, rest @ ..] = args.as_slice()
        && command == "signs"
        && rest.len() <= 1
    {
        let seed = rest.first().map_or("1", String::as_str);
        return finish(signs_command(
            [fonts, list, out].map(Path::new),
            count,
            seed,
        ));
    }
    let (set, encoder, out, device) = match args.as_slice() {
        [set, encoder, out] => (set, encoder, out, Ok(Device::flex())),
        [set, encoder, out, device] => (set, encoder, out, self::device(device)),
        _ => {
            usage();
            return ExitCode::from(2);
        }
    };
    let result =
        device.and_then(|device| run(Path::new(set), Path::new(encoder), Path::new(out), &device));
    finish(result)
}

/// Prints how to run each command.
fn usage() {
    eprintln!("usage: helicon-train <train.json> <encoder folder> <out.bpk> [flex | vulkan]");
    eprintln!("       helicon-train mix-rules <mix set.json> <out.bpk>");
    eprintln!(
        "       helicon-train speech <lines.jsonl> <speaker.json> <tokenizer.json> <model.bpk> <out folder> [flex | vulkan]"
    );
    eprintln!(
        "       helicon-train speaker <recording.wav> <speaker encoder.bpk> <speaker.json> [flex | vulkan]"
    );
    eprintln!(
        "       helicon-train codes <lines.jsonl> <codec encoder.bpk> <out.jsonl> [flex | vulkan]"
    );
    eprintln!("       helicon-train text-free <text finder.bpk> <frames folder> [flex | vulkan]");
    eprintln!(
        "       helicon-train signs <fonts folder> <backgrounds list> <out folder> <count> [seed]"
    );
    eprintln!(
        "       helicon-train text-finder <set folder> <text finder.bpk> <out folder> <passes> [flex | vulkan] [--seed <n>]"
    );
}

/// The exit code for `result`, with the reason for a failure.
fn finish(result: Result<(), String>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("helicon-train: {why}");
            ExitCode::FAILURE
        }
    }
}

/// Makes `count` made-up sign pictures from `seed`: `[fonts, list, out]`.
/// `text-finder`: fine-tunes the text finder in `finder` on the set in `set` for `passes`
/// passes into `out`, on the device named, or the CPU.
fn text_finder_command(
    [set, finder, out]: [&Path; 3],
    passes: &str,
    device: Option<&String>,
    seed: u64,
) -> Result<(), String> {
    let device = device.map_or(Ok(Device::flex()), |d| self::device(d))?;
    let passes = passes
        .parse()
        .map_err(|_| format!("{passes} isn't a number of passes"))?;
    finder::run(set, finder, out, passes, seed, &device)
}

/// `--seed <n>` taken out of `args`, wherever it is: the seed, or [`finder::SEED`] without
/// one, and the other arguments. A `--seed` without a number after it is an error.
fn seed_option(args: &[String]) -> Result<(u64, Vec<&String>), String> {
    let mut seed = finder::SEED;
    let mut rest = Vec::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if arg == "--seed" {
            let value = args.next().ok_or("--seed needs a number")?;
            seed = value
                .parse()
                .map_err(|_| format!("{value} isn't a seed: a whole number"))?;
        } else {
            rest.push(arg);
        }
    }
    Ok((seed, rest))
}

fn signs_command([fonts, list, out]: [&Path; 3], count: &str, seed: &str) -> Result<(), String> {
    if out.exists() {
        return Err(format!("{} exists; nothing was overwritten", out.display()));
    }
    let count: u64 = count
        .parse()
        .map_err(|_| format!("{count:?} isn't a count"))?;
    let seed: u64 = seed.parse().map_err(|_| format!("{seed:?} isn't a seed"))?;
    let kit = helicon_signs::generator::Kit::load(fonts, list)?;
    let (faces, backgrounds, kanji) = kit.sizes();
    println!("{faces} fonts, {backgrounds} backgrounds, {kanji} kanji in every Japanese font");
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let tally = helicon_signs::generator::write(&kit, seed, 0, count, out, threads)?;
    let report = serde_json::json!({ "seed": seed, "count": count, "fonts": faces,
        "backgrounds": backgrounds, "kanji": kanji, "tally": tally });
    let path = out.join("set.json");
    std::fs::write(&path, report.to_string())
        .map_err(|e| format!("{} can't be written: {e}", path.display()))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&tally).map_err(|e| e.to_string())?
    );
    println!("written to {}", out.display());
    Ok(())
}

/// Trains the mix head on the set at `set` and writes it to `out`.
fn mix_rules(set: &Path, out: &Path) -> Result<(), String> {
    if out.exists() {
        return Err(format!("{} exists; nothing was overwritten", out.display()));
    }
    let text = std::fs::read(set).map_err(|e| format!("{}: {e}", set.display()))?;
    let set: helicon_models::mix_rules::MixSet =
        serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", set.display()))?;
    let (train, dev) = mix::Rows::from_set(&set);
    let head = mix::run(&train, &dev, &Device::flex())?;
    head.save(out).map_err(|e| e.to_string())?;
    println!("written to {}", out.display());
    Ok(())
}

/// Fine-tunes a voice into the speech model: `[lines, speaker, tokenizer, model, out]`.
fn speech(
    [lines, speaker, tokenizer, model, out]: [&Path; 5],
    device: &Device,
) -> Result<(), String> {
    if out.exists() {
        return Err(format!("{} exists; nothing was overwritten", out.display()));
    }
    let tokenizer_json = std::fs::read(tokenizer)
        .map_err(|e| format!("{} can't be read: {e}", tokenizer.display()))?;
    let bpe = helicon_models::Bpe::from_bytes(&tokenizer_json).map_err(|e| e.to_string())?;
    let lines = speech::read_lines(lines, &bpe)?;
    let speaker = speech::read_speaker(speaker)?;
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let config = helicon_models::SpeechConfig::qwen3_tts_1_7b();
    speech::run(&config, &lines, &speaker, model, out, device)?;
    println!("written to {}", out.display());
    Ok(())
}

/// Writes the speaker vector of the voice in `recording`, made with the speaker encoder in
/// `encoder`, to `out` as a JSON list.
fn speaker([recording, encoder, out]: [&Path; 3], device: &Device) -> Result<(), String> {
    if out.exists() {
        return Err(format!("{} exists; nothing was overwritten", out.display()));
    }
    let samples = speech::read_recording(recording)?;
    let bytes =
        std::fs::read(encoder).map_err(|e| format!("{} can't be read: {e}", encoder.display()))?;
    let encoder = helicon_models::SpeakerConfig::qwen3_tts_1_7b()
        .load(bytes, device)
        .map_err(|e| e.to_string())?;
    let vector = encoder
        .embed(&samples, device)
        .map_err(|e| e.to_string())?
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("{e:?}"))?;
    let json = serde_json::to_vec(&vector).map_err(|e| e.to_string())?;
    std::fs::write(out, json).map_err(|e| format!("{} can't be written: {e}", out.display()))?;
    println!("written to {}", out.display());
    Ok(())
}

/// Fine-tunes the encoder in `encoder` on the set at `set` and writes it to `out`.
fn run(set: &Path, encoder: &Path, out: &Path, device: &Device) -> Result<(), String> {
    if out.exists() {
        return Err(format!("{} exists; nothing was overwritten", out.display()));
    }
    let config = TextEncoderConfig::granite_107m_multilingual();
    let read = |file: &str| {
        let path = encoder.join(file);
        std::fs::read(&path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let tokens = Tokens::from_bytes(&read("tokenizer.json")?, config.longest())
        .map_err(|e| e.to_string())?;
    let model = config
        .load(read("model.bpk")?, device)
        .map_err(|e| e.to_string())?;
    let (split, linked) = data::read(set, &tokens)?;
    let trained = train::run(model, &split, &linked, device)?;
    trained.save(out).map_err(|e| e.to_string())?;
    println!("written to {}", out.display());
    Ok(())
}

/// The device called `name`.
fn device(name: &str) -> Result<Device, String> {
    match name {
        "flex" => Ok(Device::flex()),
        #[cfg(feature = "vulkan")]
        "vulkan" => Ok(Device::vulkan(burn::tensor::DeviceKind::DefaultDevice)),
        other => Err(format!(
            "no device called {other:?}: flex, or vulkan with the vulkan feature"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|&a| a.to_owned()).collect()
    }

    #[test]
    fn the_seed_is_taken_out_wherever_it_is() {
        let args = strings(&["vulkan", "--seed", "7"]);
        assert_eq!(seed_option(&args), Ok((7, vec![&args[0]])));
        let args = strings(&["--seed", "7", "vulkan"]);
        assert_eq!(seed_option(&args), Ok((7, vec![&args[2]])));
    }

    #[test]
    fn without_a_seed_the_usual_one_is_used() {
        let args = strings(&["flex"]);
        assert_eq!(seed_option(&args), Ok((finder::SEED, vec![&args[0]])));
        assert_eq!(seed_option(&[]), Ok((finder::SEED, Vec::new())));
    }

    #[test]
    fn a_seed_must_be_a_whole_number() {
        assert!(seed_option(&strings(&["--seed"])).is_err());
        assert!(seed_option(&strings(&["--seed", "x"])).is_err());
        assert!(seed_option(&strings(&["--seed", "-1"])).is_err());
    }
}
