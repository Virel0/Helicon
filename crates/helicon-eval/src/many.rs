//! `helicon-eval check m2m100-tokens`: Helicon's tokenizer for m2m100 against the reference in
//! Hugging Face `transformers`.
//!
//! There's no Rust implementation of m2m100's tokenizer to compare with, so the reference is
//! fixtures made once with `transformers` and `sentencepiece` (`fixtures/m2m100/make.py`): the
//! ids of texts that try the tokenizer and of every test text, each in its language, and the
//! text the reference makes of each translation's tokens.

use std::path::Path;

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

/// The translation fixtures.
#[derive(Deserialize)]
struct Translations {
    cases: Vec<Translation>,
}

/// One test text, as the reference tokenized and translated it.
#[derive(Deserialize)]
struct Translation {
    source: String,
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
