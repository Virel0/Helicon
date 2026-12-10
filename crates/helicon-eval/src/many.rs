//! `helicon-eval check m2m100-tokens` and `check m2m100`: Helicon's tokenizer for m2m100 and
//! Helicon's m2m100 against the reference in Hugging Face `transformers`.
//!
//! There's no Rust implementation of m2m100 to compare with, so the reference is fixtures made
//! once with `transformers` and `sentencepiece` (`fixtures/m2m100/make.py`): the ids of texts
//! that try the tokenizer and of every test text, each in its language, the tokens of each
//! text's translation into English and French, greedily and by beam search, and the text the
//! reference makes of them.

use std::path::Path;
use std::time::Instant;

use burn::tensor::Device;
use helicon_models::TranslatorConfig;
use helicon_models::translation::Search;
use helicon_models::translation::languages::ManyText;
use serde::Deserialize;

/// The most tokens m2m100's encoder reads.
const POSITIONS: usize = 1024;

/// The tokenizer fixtures.
#[derive(Deserialize)]
struct Tokens {
    cases: Vec<TokenCase>,
}

/// One text and the ids the reference gives it.
#[derive(Deserialize)]
struct TokenCase {
    language: String,
    text: String,
    ids: Vec<u32>,
}

/// The most tokens the reference's generation config lets the decoder read, the one it starts
/// from included.
const MAX_LENGTH: usize = 200;

/// The translation fixtures.
#[derive(Deserialize)]
struct Translations {
    beams: usize,
    cases: Vec<Translation>,
}

/// One test text, as the reference tokenized and translated it.
#[derive(Deserialize)]
struct Translation {
    source: String,
    target: String,
    text: String,
    source_ids: Vec<u32>,
    greedy_ids: Vec<u32>,
    greedy_text: String,
    beam_ids: Vec<u32>,
    beam_text: String,
}

/// Checks the tokenizer read from `source` (m2m100's folder) against the fixtures.
pub fn tokens(source: &Path, tokens: &Path, translations: &Path) -> Result<(), String> {
    let read = |path: &Path| {
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let text = ManyText::from_files(
        &read(&source.join("sentencepiece.bpe.model"))?,
        &read(&source.join("vocab.json"))?,
        POSITIONS,
    )
    .map_err(|e| e.to_string())?;
    let tokens: Tokens =
        serde_json::from_slice(&read(tokens)?).map_err(|e| format!("the fixtures: {e}"))?;
    let translations: Translations =
        serde_json::from_slice(&read(translations)?).map_err(|e| format!("the fixtures: {e}"))?;
    let mut failures = Vec::new();
    let mut texts = 0;
    let cases = tokens
        .cases
        .iter()
        .map(|c| (&c.language, &c.text, &c.ids))
        .chain(
            translations
                .cases
                .iter()
                .map(|c| (&c.source, &c.text, &c.source_ids)),
        );
    for (language, words, expected) in cases {
        texts += 1;
        let ids = text
            .source_ids(words, language)
            .map_err(|e| e.to_string())?;
        if &ids != expected {
            failures.push(format!(
                "{language} {words:?}: {ids:?} against {expected:?}"
            ));
        }
    }
    for case in &translations.cases {
        for (ids, expected) in [
            (&case.greedy_ids, &case.greedy_text),
            (&case.beam_ids, &case.beam_text),
        ] {
            texts += 1;
            let made = text.text(ids);
            if &made != expected {
                failures.push(format!("{ids:?}: {made:?} against {expected:?}"));
            }
        }
    }
    println!(
        "{} of {texts} give the reference's ids or text",
        texts - failures.len()
    );
    for failure in failures.iter().take(20) {
        println!("  {failure}");
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!("{} differ from the reference", failures.len()))
    }
}

/// Reads a file, or says which can't be read.
fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
}

/// The tokens of a reference translation without the token decoding started from, the
/// language's and the end.
fn written(ids: &[u32], end: u32) -> &[u32] {
    let ids = ids.get(2..).unwrap_or_default();
    ids.strip_suffix(&[end]).unwrap_or(ids)
}

/// Checks the converted `file`, with the tokenizer read from `source` (m2m100's folder),
/// against the translation fixtures: every text's tokens written greedily and by beam search.
pub fn run(source: &Path, file: &Path, translations: &Path) -> Result<(), String> {
    let text = ManyText::from_files(
        &read(&source.join("sentencepiece.bpe.model"))?,
        &read(&source.join("vocab.json"))?,
        POSITIONS,
    )
    .map_err(|e| e.to_string())?;
    let fixtures: Translations =
        serde_json::from_slice(&read(translations)?).map_err(|e| format!("the fixtures: {e}"))?;
    let device = Device::flex();
    let model = TranslatorConfig::m2m100_418m()
        .load(read(file)?, &device)
        .map_err(|e| e.to_string())?;
    let search = Search {
        beams: fixtures.beams,
        longest: MAX_LENGTH - 1,
    };
    let (mut greedy_same, mut beam_same, mut tokens) = (0, 0, 0_u32);
    let (mut greedy_seconds, mut beam_seconds) = (0.0, 0.0);
    let mut failures = Vec::new();
    for case in &fixtures.cases {
        let ids = text
            .source_ids(&case.text, &case.source)
            .map_err(|e| e.to_string())?;
        let language = text
            .language(&case.target)
            .ok_or_else(|| format!("no language {}", case.target))?;
        let started = Instant::now();
        let greedy = model
            .translate_into(&ids, language, MAX_LENGTH - 1, &device)
            .map_err(|e| e.to_string())?;
        greedy_seconds += started.elapsed().as_secs_f64();
        tokens += u32::try_from(greedy.len()).unwrap_or(u32::MAX);
        let started = Instant::now();
        let beam = model
            .translate_beams_into(&ids, language, search, &device)
            .map_err(|e| e.to_string())?;
        beam_seconds += started.elapsed().as_secs_f64();
        let pair = format!("{}-{}", case.source, case.target);
        if greedy.as_slice() == written(&case.greedy_ids, text.end()) {
            greedy_same += 1;
        } else {
            failures.push(format!(
                "{pair} greedy {:?}: {:?} against {:?}",
                case.text,
                text.text(&greedy),
                case.greedy_text
            ));
        }
        if beam.as_slice() == written(&case.beam_ids, text.end()) {
            beam_same += 1;
        } else {
            failures.push(format!(
                "{pair} beams {:?}: {:?} against {:?}",
                case.text,
                text.text(&beam),
                case.beam_text
            ));
        }
    }
    let cases = fixtures.cases.len();
    println!("greedy: {greedy_same} of {cases} the reference's tokens");
    println!(
        "beam search ({} beams): {beam_same} of {cases} the reference's tokens",
        fixtures.beams
    );
    println!(
        "{:.1} tokens a second written greedily on the CPU, {:.2} s a text by beam search",
        f64::from(tokens) / greedy_seconds.max(1e-9),
        beam_seconds / f64::from(u32::try_from(cases).unwrap_or(1).max(1))
    );
    for failure in &failures {
        println!("  {failure}");
    }
    if failures.is_empty() {
        println!("every translation agrees");
        Ok(())
    } else {
        Err(format!(
            "{} translations differ from the reference",
            failures.len()
        ))
    }
}
