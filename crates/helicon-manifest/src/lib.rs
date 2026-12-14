//! `models.toml`: every model Helicon publishes, read and checked. Melete reads it to know which
//! file each model is, what it may weigh and the checksum it must have, so a file is never
//! loaded unless it is the one Helicon released.
//!
//! Each model is a `[[model]]` table:
//!
//! ```toml
//! [[model]]
//! name = "text-encoder"
//! version = 1
//! tier = 1
//! task = "Text into vectors, for search by description and titles like one"
//! file = "text-encoder-1.mpk"
//! sha256 = "<the published file's SHA-256, 64 lowercase hex digits>"
//! bytes = 31457280
//! licence = "MIT"
//!
//! [model.source]
//! name = "The published model it's made from"
//! url = "https://example.org/model"
//! licence = "MIT"
//! sha256 = "<the source weights' SHA-256>"
//! attribution = "Copyright (c) its authors"
//!
//! [[model.extra]]
//! file = "text-encoder-1-tokenizer.json"
//! what = "Its tokenizer"
//! sha256 = "<the file's SHA-256>"
//! bytes = 9081382
//! ```
//!
//! A model's weights are its `file`. Anything else it needs beside them, such as its tokenizer
//! or the text of its licence, is an `extra`, named `<name>-<version>-<part>.<extension>` and
//! checked the same way.
//!
//! A model with a `source` is made from published weights and is published under their
//! licence, with their attribution. A model without one is trained by Helicon itself and is
//! published under Apache-2.0. Either way the licence must be one of [`PERMISSIVE`].

use std::collections::HashSet;
use std::fmt;

use serde::Deserialize;

/// The licences a model's weights may have: permissive only, so whoever runs Melete or an app
/// takes on no terms the rest of Melete doesn't put on them.
pub const PERMISSIVE: [&str; 8] = [
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "CC0-1.0",
    "CC-BY-3.0",
    "CC-BY-4.0",
];

/// The licence of the weights Helicon trains itself.
pub const OWN_LICENCE: &str = "Apache-2.0";

/// Every model Helicon publishes.
#[derive(Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// The models, in the order the file lists them.
    #[serde(default, rename = "model")]
    pub models: Vec<Model>,
}

/// One published model.
#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Model {
    /// Its name: lower-case letters, digits and hyphens, starting with a letter.
    pub name: String,
    /// Its version, from 1, raised whenever its file changes.
    pub version: u32,
    /// The hardware it needs: 1 runs on any CPU, 2 wants a GPU.
    pub tier: u8,
    /// What it does, in one line.
    pub task: String,
    /// The published file's name: `<name>-<version>.<extension>`.
    pub file: String,
    /// The published file's SHA-256, in lower-case hex.
    pub sha256: String,
    /// The published file's size in bytes.
    pub bytes: u64,
    /// The published file's licence, an SPDX identifier from [`PERMISSIVE`].
    pub licence: String,
    /// The published weights it's made from; none when Helicon trained it.
    pub source: Option<Source>,
    /// The files published beside its weights, such as its tokenizer.
    #[serde(default, rename = "extra")]
    pub extras: Vec<Extra>,
}

/// A file published beside a model's weights.
#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Extra {
    /// Its name: `<model name>-<version>-<part>.<extension>`.
    pub file: String,
    /// What it is, in one line.
    pub what: String,
    /// Its SHA-256, in lower-case hex.
    pub sha256: String,
    /// Its size in bytes.
    pub bytes: u64,
}

/// The published weights a model is made from.
#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Source {
    /// What the source model is called.
    pub name: String,
    /// Where its weights were published, over https.
    pub url: String,
    /// Their licence, an SPDX identifier from [`PERMISSIVE`].
    pub licence: String,
    /// The SHA-256 of the weights the model was made from, in lower-case hex.
    pub sha256: String,
    /// The copyright notice that ships beside the file; needed for every licence but CC0.
    pub attribution: Option<String>,
}

/// One published file, as a release lists it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Published<'a> {
    /// Its name.
    pub file: &'a str,
    /// Its SHA-256, in lower-case hex.
    pub sha256: &'a str,
    /// Its size in bytes.
    pub bytes: u64,
}

impl Model {
    /// Every file published for this model: its weights first, then its extras in order.
    pub fn files(&self) -> Vec<Published<'_>> {
        let weights = Published {
            file: &self.file,
            sha256: &self.sha256,
            bytes: self.bytes,
        };
        let extras = self.extras.iter().map(|extra| Published {
            file: &extra.file,
            sha256: &extra.sha256,
            bytes: extra.bytes,
        });
        std::iter::once(weights).chain(extras).collect()
    }
}

impl Manifest {
    /// The model named `name`, if the manifest lists it.
    pub fn model(&self, name: &str) -> Option<&Model> {
        self.models.iter().find(|model| model.name == name)
    }

    /// The files of the models named, in the manifest's order, as `sha256sum --check` reads
    /// them: a line of `<sha256>  <file>` for each. Every model's when `names` is empty.
    ///
    /// # Errors
    ///
    /// When a name isn't listed: a release must never leave out a model it was asked for.
    pub fn checksums(&self, names: &[&str]) -> Result<String, String> {
        let files = self.published(names)?;
        Ok(files
            .iter()
            .map(|published| format!("{}  {}\n", published.sha256, published.file))
            .collect())
    }

    /// The same files as [`Manifest::checksums`], with their sizes instead: a line of
    /// `<bytes>  <file>` for each.
    ///
    /// # Errors
    ///
    /// When a name isn't listed, as for [`Manifest::checksums`].
    pub fn sizes(&self, names: &[&str]) -> Result<String, String> {
        let files = self.published(names)?;
        Ok(files
            .iter()
            .map(|published| format!("{}  {}\n", published.bytes, published.file))
            .collect())
    }

    /// The files of the models named, in the manifest's order; every model's when `names` is
    /// empty.
    fn published(&self, names: &[&str]) -> Result<Vec<Published<'_>>, String> {
        if let Some(missing) = names.iter().find(|name| self.model(name).is_none()) {
            return Err(format!("models.toml doesn't list {missing:?}"));
        }
        Ok(self
            .models
            .iter()
            .filter(|model| names.is_empty() || names.contains(&model.name.as_str()))
            .flat_map(Model::files)
            .collect())
    }
}

/// Something wrong with one model's entry.
#[derive(Debug, PartialEq, Eq)]
pub struct Problem {
    /// The model's name as the entry gives it.
    pub model: String,
    /// What's wrong.
    pub what: String,
}

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.model, self.what)
    }
}

/// Why a manifest can't be used.
#[derive(Debug)]
pub enum Error {
    /// It isn't TOML of the manifest's shape.
    Unreadable(toml::de::Error),
    /// It reads, but entries break the rules.
    Problems(Vec<Problem>),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unreadable(err) => write!(f, "models.toml can't be read: {err}"),
            Error::Problems(problems) => {
                write!(f, "models.toml breaks its rules:")?;
                for problem in problems {
                    write!(f, "\n  {problem}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for Error {}

/// Reads a manifest and checks every entry.
///
/// # Errors
///
/// When the text isn't a manifest, or any entry breaks the rules: then none of it is used.
pub fn read(text: &str) -> Result<Manifest, Error> {
    let manifest: Manifest = toml::from_str(text).map_err(Error::Unreadable)?;
    let problems = check(&manifest);
    if problems.is_empty() {
        Ok(manifest)
    } else {
        Err(Error::Problems(problems))
    }
}

/// Everything wrong with a manifest's entries, in the order they're listed.
pub fn check(manifest: &Manifest) -> Vec<Problem> {
    let mut problems = Vec::new();
    let mut names = HashSet::new();
    for model in &manifest.models {
        let mut wrong = |what: String| {
            problems.push(Problem {
                model: model.name.clone(),
                what,
            });
        };
        if !names.insert(model.name.as_str()) {
            wrong("is listed twice".to_owned());
        }
        for what in model_problems(model) {
            wrong(what);
        }
    }
    problems
}

/// What's wrong with one entry, besides being listed twice.
fn model_problems(model: &Model) -> Vec<String> {
    let mut wrong = Vec::new();
    if !is_name(&model.name) {
        wrong.push("its name must be lower-case letters, digits and hyphens".to_owned());
    }
    if model.version == 0 {
        wrong.push("its version starts at 1".to_owned());
    }
    if !matches!(model.tier, 1 | 2) {
        wrong.push(format!("its tier is {}, not 1 or 2", model.tier));
    }
    if model.task.trim().is_empty() || model.task.contains('\n') {
        wrong.push("its task must be one line".to_owned());
    }
    if !is_file_of(&model.file, &model.name, model.version) {
        wrong.push(format!(
            "its file must be named {}-{}.<extension>",
            model.name, model.version
        ));
    }
    if !is_sha256(&model.sha256) {
        wrong.push("its sha256 must be 64 lower-case hex digits".to_owned());
    }
    if model.bytes == 0 {
        wrong.push("its size can't be 0 bytes".to_owned());
    }
    if !PERMISSIVE.contains(&model.licence.as_str()) {
        wrong.push(format!("its licence {:?} isn't permissive", model.licence));
    }
    match &model.source {
        None if model.licence != OWN_LICENCE => wrong.push(format!(
            "a model Helicon trains is published under {OWN_LICENCE}"
        )),
        None => {}
        Some(source) => wrong.extend(source_problems(source, &model.licence)),
    }
    let mut extras = HashSet::new();
    for extra in &model.extras {
        wrong.extend(extra_problems(extra, model));
        if !extras.insert(extra.file.as_str()) {
            wrong.push(format!("its extra {} is listed twice", extra.file));
        }
    }
    wrong
}

/// What's wrong with a file published beside `model`'s weights.
fn extra_problems(extra: &Extra, model: &Model) -> Vec<String> {
    let mut wrong = Vec::new();
    let file = &extra.file;
    if !is_extra_of(file, &model.name, model.version) {
        wrong.push(format!(
            "its extra {file} must be named {}-{}-<part>.<extension>",
            model.name, model.version
        ));
    }
    if extra.what.trim().is_empty() || extra.what.contains('\n') {
        wrong.push(format!("its extra {file} must say what it is in one line"));
    }
    if !is_sha256(&extra.sha256) {
        wrong.push(format!(
            "its extra {file}'s sha256 must be 64 lower-case hex digits"
        ));
    }
    if extra.bytes == 0 {
        wrong.push(format!("its extra {file} can't be 0 bytes"));
    }
    wrong
}

/// What's wrong with a model's source, published under `licence`.
fn source_problems(source: &Source, licence: &str) -> Vec<String> {
    let mut wrong = Vec::new();
    if source.name.trim().is_empty() {
        wrong.push("its source needs a name".to_owned());
    }
    if !source.url.starts_with("https://") {
        wrong.push("its source's address must be https".to_owned());
    }
    if !PERMISSIVE.contains(&source.licence.as_str()) {
        wrong.push(format!(
            "its source's licence {:?} isn't permissive",
            source.licence
        ));
    }
    if source.licence != licence {
        wrong.push(format!(
            "it's published under {licence:?}, but its source is {:?}",
            source.licence
        ));
    }
    if !is_sha256(&source.sha256) {
        wrong.push("its source's sha256 must be 64 lower-case hex digits".to_owned());
    }
    let attributed = source
        .attribution
        .as_deref()
        .is_some_and(|a| !a.trim().is_empty());
    if source.licence != "CC0-1.0" && !attributed {
        wrong.push(format!(
            "its source's licence {:?} needs an attribution",
            source.licence
        ));
    }
    wrong
}

/// Whether `name` is lower-case letters, digits and single hyphens, starting with a letter.
fn is_name(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_lowercase())
        && !name.ends_with('-')
        && !name.contains("--")
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

/// Whether `file` is `<name>-<version>.<extension>`, with a plain extension.
fn is_file_of(file: &str, name: &str, version: u32) -> bool {
    file.strip_prefix(&format!("{name}-{version}."))
        .is_some_and(|ext| !ext.is_empty() && ext.chars().all(|c| c.is_ascii_alphanumeric()))
}

/// Whether `file` is `<name>-<version>-<part>.<extension>`: a part of lower-case letters,
/// digits and single hyphens, and a plain extension.
fn is_extra_of(file: &str, name: &str, version: u32) -> bool {
    file.strip_prefix(&format!("{name}-{version}-"))
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(part, ext)| {
            is_name(part) && !ext.is_empty() && ext.chars().all(|c| c.is_ascii_alphanumeric())
        })
}

/// Whether `digest` is a SHA-256 in lower-case hex.
fn is_sha256(digest: &str) -> bool {
    digest.len() == 64 && digest.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f'))
}

#[cfg(test)]
mod tests;
