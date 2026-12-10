//! Helicon's compact tokenizer against the reference, the general `tokenizers` crate reading
//! the same file: every text of the test set, then seeded random texts built from the pieces
//! that trip tokenizers up.
//!
//! A byte-level BPE file (a language model's) is read by Helicon's [`Bpe`] instead, and both
//! the ids and the text they give back are compared. Special tokens' names in a text are read
//! as text by both; the random texts hold none of the file's other added tokens (`<think>`),
//! which the reference reads as tokens and Helicon as text.

use std::path::Path;

use helicon_models::{Bpe, Tokens};
use tokenizers::Tokenizer;

use crate::reference_tokens;
use crate::testset;

/// Random texts compared after the test set's.
const RANDOM_TEXTS: usize = 20_000;

/// What random texts are made of: plain words, every kind of space, accents written both
/// ways, ligatures, full-width forms, many scripts, emoji sequences, invisible and control
/// characters, and the special tokens' own text.
const FRAGMENTS: [&str; 58] = [
    "the",
    "Heist",
    "space",
    "1987",
    "S02E07",
    "it's",
    "co-op",
    ",",
    ".",
    "!",
    "?",
    "(",
    ")",
    " ",
    "  ",
    "   ",
    "\t",
    "\n",
    "\r\n",
    "\u{a0}",
    "\u{3000}",
    "\u{2009}",
    "é",
    "e\u{301}",
    "ß",
    "İ",
    "ﬁ",
    "Ａｂｃ",
    "①",
    "½",
    "™",
    "…",
    "—",
    "\u{201c}",
    "中文电影",
    "日本語",
    "ひらがな",
    "カタカナ",
    "한국어",
    "العربية",
    "русский",
    "हिन्दी",
    "ไทย",
    "Ελληνικά",
    "😀",
    "👩\u{200d}👩\u{200d}👧",
    "🇫🇷",
    "\u{200b}",
    "\u{feff}",
    "\u{1}",
    "\u{7f}",
    "▁",
    "<s>",
    "</s>",
    "<mask>",
    "<unk>",
    "query: ",
    "Ǆ",
];

/// More pieces for byte-level BPE: contractions in both cases, runs of digits, the spaces and
/// line breaks its pattern treats apart, code, invalid-looking bytes' characters, and Qwen's
/// special tokens' names.
const BPE_FRAGMENTS: [&str; 22] = [
    "'S",
    "'ll",
    "'RE",
    "don't",
    "12345",
    "3.14",
    "\n",
    "\n\n",
    " \n ",
    "x  \n",
    "\r\r\n",
    "fn main() {}",
    "    let x = 1;",
    "<div class=\"a\">",
    "Ā",
    "Ġ",
    "ĉ",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "user",
    "assistant",
];

/// A small seeded generator (splitmix64), so every run compares the same texts.
struct Seeded(u64);

impl Seeded {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A number below `n`.
    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % (n as u64)).unwrap_or(0)
    }
}

/// Compares both tokenizers from `file`, printing how many texts agree.
pub fn run(file: &Path) -> Result<(), String> {
    let json = std::fs::read(file).map_err(|e| format!("{} can't be read: {e}", file.display()))?;
    let kind: serde_json::Value = serde_json::from_slice(&json).map_err(|e| e.to_string())?;
    if kind
        .pointer("/model/type")
        .and_then(serde_json::Value::as_str)
        == Some("BPE")
    {
        return run_bpe(&json);
    }
    let ours = Tokens::from_bytes(&json, 512).map_err(|e| e.to_string())?;
    let theirs = reference_tokens::Tokens::from_bytes(&json, 512).map_err(|e| e.to_string())?;
    drop(json);

    let set = testset::load()?;
    let mut texts: Vec<String> = vec![String::new()];
    for title in &set.titles {
        texts.push(format!("{}. {}", title.name, title.description));
        texts.push(format!("passage: {}. {}", title.name, title.description));
    }
    for query in &set.queries {
        texts.push(query.text.clone());
        texts.push(format!("query: {}", query.text));
    }
    let mut seeded = Seeded(7);
    for _ in 0..RANDOM_TEXTS {
        let parts = seeded.below(40);
        let text: String = (0..parts)
            .filter_map(|_| FRAGMENTS.get(seeded.below(FRAGMENTS.len())))
            .copied()
            .collect();
        texts.push(text);
    }

    let mut differ = 0_usize;
    for text in &texts {
        let a = ours.ids(text).map_err(|e| e.to_string())?;
        let b = theirs.ids(text).map_err(|e| e.to_string())?;
        if a != b {
            differ += 1;
            if differ <= 5 {
                println!("differs: {text:?}\n  ours   {a:?}\n  theirs {b:?}");
            }
        }
    }
    println!(
        "{} of {} texts give the same ids",
        texts.len() - differ,
        texts.len()
    );
    if differ > 0 {
        return Err(format!("{differ} texts give other ids than the reference"));
    }
    Ok(())
}

/// Compares Helicon's byte-level BPE with the reference on the test set's texts and seeded
/// random ones: the ids of each, and the text the ids give back.
fn run_bpe(json: &[u8]) -> Result<(), String> {
    let ours = Bpe::from_bytes(json).map_err(|e| e.to_string())?;
    let mut theirs = Tokenizer::from_bytes(json).map_err(|e| e.to_string())?;
    theirs.with_padding(None);
    theirs.set_encode_special_tokens(true);
    theirs.with_truncation(None).map_err(|e| e.to_string())?;

    let set = testset::load()?;
    let mut texts: Vec<String> = vec![String::new()];
    for title in &set.titles {
        texts.push(format!("{}. {}", title.name, title.description));
    }
    texts.extend(set.queries.iter().map(|q| q.text.clone()));
    let pieces: Vec<&str> = FRAGMENTS.iter().chain(&BPE_FRAGMENTS).copied().collect();
    let mut seeded = Seeded(11);
    for _ in 0..RANDOM_TEXTS {
        let parts = seeded.below(40);
        let text: String = (0..parts)
            .filter_map(|_| pieces.get(seeded.below(pieces.len())))
            .copied()
            .collect();
        texts.push(text);
    }

    let mut differ = 0_usize;
    for text in &texts {
        let a = ours.ids(text).map_err(|e| e.to_string())?;
        let b = theirs
            .encode(text.as_str(), false)
            .map_err(|e| e.to_string())?
            .get_ids()
            .to_vec();
        let back = ours.text(&a);
        let their_back = theirs.decode(&b, false).map_err(|e| e.to_string())?;
        if a != b || back != their_back {
            differ += 1;
            if differ <= 5 {
                println!(
                    "differs: {text:?}\n  ours   {a:?} {back:?}\n  theirs {b:?} {their_back:?}"
                );
            }
        }
    }
    println!(
        "{} of {} texts give the same ids and the same text back",
        texts.len() - differ,
        texts.len()
    );
    if differ > 0 {
        return Err(format!("{differ} texts differ from the reference"));
    }
    Ok(())
}
