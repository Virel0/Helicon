//! Measures Helicon's models. It reads and writes local files only.
//!
//! ```text
//! helicon-eval check <preset> <source folder> <file.bpk>
//! ```
//!
//! `check` encodes the same texts two ways: with Hugging Face's own Rust implementation
//! (candle) straight from the publisher's `model.safetensors`, and with Helicon's encoder from
//! the converted file. It fails unless every pair of vectors points the same way, so the
//! renamed weights, their precision, the positions and the pooling are all checked at once.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its terminal"
)]

use std::process::ExitCode;

use helicon_models::TextEncoderConfig;

mod check;
mod reference;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.as_slice() {
        [command, preset, source, file] if command == "check" => {
            check::run(preset, source.as_ref(), file.as_ref())
        }
        _ => {
            eprintln!("usage: helicon-eval check <preset> <source folder> <file.bpk>");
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

/// The preset called `name`.
fn preset(name: &str) -> Result<TextEncoderConfig, String> {
    match name {
        "granite-107m-multilingual" => Ok(TextEncoderConfig::granite_107m_multilingual()),
        "e5-small-multilingual" => Ok(TextEncoderConfig::e5_small_multilingual()),
        other => Err(format!("no preset called {other:?}")),
    }
}

/// How alike two unit vectors are: 1 when they point the same way.
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
