//! Fine-tunes a text encoder on the training set `helicon-teach` writes. It reads and writes
//! local files only.
//!
//! ```text
//! helicon-train <train.json> <encoder folder> <out.bpk> [flex | vulkan]
//! helicon-train mix-rules <mix set.json> <out.bpk>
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
mod data;
mod mix;
mod train;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let [command, set, out] = args.as_slice()
        && command == "mix-rules"
    {
        return finish(mix_rules(Path::new(set), Path::new(out)));
    }
    let (set, encoder, out, device) = match args.as_slice() {
        [set, encoder, out] => (set, encoder, out, Ok(Device::flex())),
        [set, encoder, out, device] => (set, encoder, out, self::device(device)),
        _ => {
            eprintln!(
                "usage: helicon-train <train.json> <encoder folder> <out.bpk> [flex | vulkan]"
            );
            eprintln!("       helicon-train mix-rules <mix set.json> <out.bpk>");
            return ExitCode::from(2);
        }
    };
    let result =
        device.and_then(|device| run(Path::new(set), Path::new(encoder), Path::new(out), &device));
    finish(result)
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
