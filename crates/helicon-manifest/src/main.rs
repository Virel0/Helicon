//! What `models.toml` says a release must hold, for the release workflow to check its files
//! against. It reads the manifest, refuses one that breaks its rules, and prints:
//!
//! ```text
//! helicon-manifest checksums <models.toml> [model ...]   # `sha256sum --check` lines, every file
//! helicon-manifest sizes <models.toml> [model ...]       # `<bytes>  <file>` lines, every file
//! helicon-manifest file <models.toml> <model>            # the name of the model's weights
//! helicon-manifest source <models.toml> <model>          # the SHA-256 of the weights it's made from
//! ```
//!
//! It reads one local file and writes to its terminal only.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its terminal"
)]

use std::process::ExitCode;

use helicon_manifest::Manifest;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match run(&args) {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("helicon-manifest: {why}");
            ExitCode::FAILURE
        }
    }
}

/// What the command asked for prints, or why it can't.
fn run(args: &[&str]) -> Result<String, String> {
    let usage = "usage: helicon-manifest checksums <models.toml> [model ...] | sizes <models.toml> [model ...] | file <models.toml> <model> | source <models.toml> <model>";
    let (command, path, names) = match args {
        [command, path, names @ ..] => (*command, *path, names),
        _ => return Err(usage.to_owned()),
    };
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path} can't be read: {e}"))?;
    let manifest = helicon_manifest::read(&text).map_err(|e| e.to_string())?;
    match (command, names) {
        ("checksums", names) => manifest.checksums(names),
        ("sizes", names) => manifest.sizes(names),
        ("file", [name]) => Ok(format!("{}\n", model(&manifest, name)?.file)),
        ("source", [name]) => match &model(&manifest, name)?.source {
            Some(source) => Ok(format!("{}\n", source.sha256)),
            None => Err(format!(
                "{name} is trained by Helicon, from no published weights"
            )),
        },
        _ => Err(usage.to_owned()),
    }
}

/// The model named `name`.
fn model<'a>(manifest: &'a Manifest, name: &str) -> Result<&'a helicon_manifest::Model, String> {
    manifest
        .model(name)
        .ok_or_else(|| format!("models.toml doesn't list {name:?}"))
}
