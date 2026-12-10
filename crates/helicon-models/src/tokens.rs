//! Text into the token ids a text encoder reads: SentencePiece's Unigram tokenizer, as the
//! multilingual encoders publish it in a `tokenizer.json`, read into compact tables.
//!
//! The steps are the published ones: the SentencePiece character map normalises the text
//! (`spm_precompiled`), runs of spaces become one, spaces become `▁` and start each word, and
//! each word is cut into the vocabulary's pieces whose scores add up highest (Viterbi), a
//! character no piece covers counting as unknown, with unknown runs joined into one. The ids
//! are then put between the start and end tokens. Special tokens typed into the text (`<s>`)
//! get no special handling: they are cut into pieces like any other text.
//!
//! The general `tokenizers` crate holds a 250,000-piece vocabulary in about 230 MB; these
//! tables take a tenth of that. `helicon-eval tokens` checks that both give the same ids.

use std::collections::HashMap;

use serde::Deserialize;
use serde_json::Value;
use spm_precompiled::Precompiled;

use crate::Error;

/// What starts each word.
const WORD_MARK: char = '\u{2581}';

/// How far below the vocabulary's lowest score an unknown character scores, as SentencePiece
/// sets it.
const UNKNOWN_PENALTY: f64 = 10.0;

/// A model's tokenizer, with the longest sequence its model reads.
pub struct Tokens {
    unigram: Unigram,
    start: u32,
    end: u32,
    longest: usize,
}

/// A Unigram vocabulary with its character map: text into the pieces whose scores add up
/// highest.
pub(crate) struct Unigram {
    charsmap: Precompiled,
    pieces: HashMap<Box<str>, u32>,
    scores: Vec<f64>,
    unknown: u32,
    unknown_score: f64,
    longest_piece: usize,
}

/// The parts of a `tokenizer.json` read here.
#[derive(Deserialize)]
struct File {
    normalizer: Value,
    pre_tokenizer: Value,
    model: Model,
    post_processor: Value,
}

/// A Unigram vocabulary.
#[derive(Deserialize)]
struct Model {
    #[serde(rename = "type")]
    kind: String,
    unk_id: Option<u32>,
    vocab: Vec<(String, f64)>,
    #[serde(default)]
    byte_fallback: Option<bool>,
}

impl Tokens {
    /// The tokenizer in `json` (a `tokenizer.json`), for a model that reads at most `longest`
    /// tokens, its start and end tokens included.
    ///
    /// # Errors
    ///
    /// When `json` isn't a tokenizer, isn't SentencePiece's Unigram tokenizer as the
    /// multilingual encoders publish it, or `longest` leaves no room for any text.
    pub fn from_bytes(json: &[u8], longest: usize) -> Result<Self, Error> {
        let fail = |why: &str| Error::Tokens(why.to_owned());
        if longest < 3 {
            return Err(Error::Tokens(format!(
                "a model reading {longest} tokens has no room for text"
            )));
        }
        let file: File = serde_json::from_slice(json).map_err(|e| Error::Tokens(e.to_string()))?;
        let charsmap = charsmap(&file.normalizer)?;
        words_start_with_mark(&file.pre_tokenizer)?;
        let (start, end) = start_and_end(&file.post_processor)?;
        let model = file.model;
        if model.kind != "Unigram" || model.byte_fallback == Some(true) {
            return Err(fail(
                "the vocabulary isn't a Unigram one without byte fallback",
            ));
        }
        let unknown = model
            .unk_id
            .ok_or_else(|| fail("the vocabulary has no unknown token"))?;
        let vocab = model.vocab.into_iter().map(|(p, s)| (p, s, true)).collect();
        let unigram = Unigram::new(charsmap, vocab, unknown)?;
        let known = |id: u32| (id as usize) < unigram.scores.len();
        if !known(start) || !known(end) {
            return Err(fail("a special token's id is outside the vocabulary"));
        }
        Ok(Self {
            unigram,
            start,
            end,
            longest,
        })
    }

    /// The token ids of `text`, with the model's start and end tokens. A text longer than the
    /// model reads is cut short, keeping its end token.
    ///
    /// # Errors
    ///
    /// None at present; kept so a tokenizer that can fail fits the same call.
    pub fn ids(&self, text: &str) -> Result<Vec<u32>, Error> {
        let normal = self.unigram.normalize(text);
        let mut ids = vec![self.start];
        for word in words(&marked(&normal)) {
            let found = self.unigram.spans(word);
            ids.extend(found.iter().map(|&(from, to, id)| {
                if id == self.unigram.unknown {
                    // A joined run that happens to be a piece is that piece, as published.
                    word.get(from..to)
                        .and_then(|run| self.unigram.pieces.get(run))
                        .copied()
                        .unwrap_or(self.unigram.unknown)
                } else {
                    id
                }
            }));
        }
        ids.push(self.end);
        Ok(cut(&ids, self.longest))
    }
}

impl Unigram {
    /// The vocabulary `vocab` (each piece, its score and whether text may be cut into it), with
    /// `charsmap` and `unknown`, the id standing for a character no piece covers.
    ///
    /// # Errors
    ///
    /// When the vocabulary is too large or `unknown` is outside it.
    pub(crate) fn new(
        charsmap: Precompiled,
        vocab: Vec<(String, f64, bool)>,
        unknown: u32,
    ) -> Result<Self, Error> {
        let fail = |why: &str| Error::Tokens(why.to_owned());
        let mut pieces = HashMap::with_capacity(vocab.len());
        let mut scores = Vec::with_capacity(vocab.len());
        let mut longest_piece = 0;
        let mut lowest = f64::INFINITY;
        for (id, (piece, score, usable)) in vocab.into_iter().enumerate() {
            let id = u32::try_from(id).map_err(|_| fail("the vocabulary is too large"))?;
            scores.push(score);
            if !usable {
                continue;
            }
            longest_piece = longest_piece.max(piece.len());
            lowest = lowest.min(score);
            // A piece listed twice keeps its last id, as the published tokenizer does.
            pieces.insert(piece.into_boxed_str(), id);
        }
        if (unknown as usize) >= scores.len() {
            return Err(fail("a special token's id is outside the vocabulary"));
        }
        Ok(Self {
            charsmap,
            pieces,
            scores,
            unknown,
            unknown_score: lowest - UNKNOWN_PENALTY,
            longest_piece,
        })
    }

    /// `text` through the character map, with every run of spaces made one.
    pub(crate) fn normalize(&self, text: &str) -> String {
        one_space(&self.charsmap.normalize_string(text))
    }

    /// The id standing for characters no piece covers.
    pub(crate) fn unknown(&self) -> u32 {
        self.unknown
    }

    /// The pieces of `word` whose scores add up highest, as byte ranges of it with their ids,
    /// runs of unknown characters joined into one.
    pub(crate) fn spans(&self, word: &str) -> Vec<(usize, usize, u32)> {
        // best[i]: the best path ending at byte i: its score, where its last piece starts,
        // and that piece's id.
        let mut best: Vec<Option<(f64, usize, u32)>> = vec![None; word.len() + 1];
        let mut so_far = 0.0;
        for (from, c) in word.char_indices() {
            if from > 0 {
                // Every character boundary is reached: a character no piece covers is unknown.
                so_far = best
                    .get(from)
                    .copied()
                    .flatten()
                    .map_or(0.0, |(score, _, _)| score);
            }
            let mut one_char_piece = false;
            let ends = word
                .get(from..)
                .unwrap_or("")
                .char_indices()
                .map(|(at, c)| from + at + c.len_utf8())
                .take_while(|&to| to - from <= self.longest_piece);
            for to in ends {
                let Some(&id) = word.get(from..to).and_then(|p| self.pieces.get(p)) else {
                    continue;
                };
                let score = so_far + self.scores.get(id as usize).copied().unwrap_or(0.0);
                offer(&mut best, to, (score, from, id));
                one_char_piece |= to - from == c.len_utf8();
            }
            if !one_char_piece {
                let path = (so_far + self.unknown_score, from, self.unknown);
                offer(&mut best, from + c.len_utf8(), path);
            }
        }
        // Back from the end, joining runs of unknown characters into one.
        let mut found: Vec<(usize, usize, u32)> = Vec::new();
        let mut to = word.len();
        while let Some((_, from, id)) = best.get(to).copied().flatten() {
            match found.last_mut() {
                Some(last) if id == self.unknown && last.2 == self.unknown => last.0 = from,
                _ => found.push((from, to, id)),
            }
            if from == 0 || from >= to {
                break;
            }
            to = from;
        }
        found.reverse();
        found
    }
}

/// `normal` (normalised text) with each space made a word mark, and one put before the first
/// word; empty for empty text.
pub(crate) fn marked(normal: &str) -> String {
    if normal.is_empty() {
        return String::new();
    }
    let mut marked: String = normal
        .chars()
        .map(|c| if c == ' ' { WORD_MARK } else { c })
        .collect();
    if !marked.starts_with(WORD_MARK) {
        marked.insert(0, WORD_MARK);
    }
    marked
}

/// Keeps `path` as the best ending at byte `to` if none is yet or it scores higher.
fn offer(best: &mut [Option<(f64, usize, u32)>], to: usize, path: (f64, usize, u32)) {
    if let Some(slot) = best.get_mut(to)
        && slot.is_none_or(|(score, _, _)| path.0 > score)
    {
        *slot = Some(path);
    }
}

/// `text` with every run of two or more spaces made one.
pub(crate) fn one_space(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if !(c == ' ' && out.ends_with(' ')) {
            out.push(c);
        }
    }
    out
}

/// `marked` split before each word mark, each part keeping the mark it starts with.
pub(crate) fn words(marked: &str) -> impl Iterator<Item = &str> {
    let mut starts: Vec<usize> = marked
        .char_indices()
        .filter(|&(at, c)| c == WORD_MARK && at > 0)
        .map(|(at, _)| at)
        .collect();
    starts.insert(0, 0);
    starts.push(marked.len());
    let parts: Vec<&str> = starts
        .windows(2)
        .filter_map(|w| marked.get(*w.first()?..*w.get(1)?))
        .filter(|part| !part.is_empty())
        .collect();
    parts.into_iter()
}

/// The character map from a normaliser that is the character map then one space for many.
fn charsmap(normalizer: &Value) -> Result<Precompiled, Error> {
    let steps = (normalizer.get("type") == Some(&"Sequence".into()))
        .then(|| normalizer.get("normalizers").and_then(Value::as_array))
        .flatten();
    let Some([map, spaces]) = steps.map(Vec::as_slice) else {
        return Err(Error::Tokens(
            "the normaliser isn't SentencePiece's character map then one space".to_owned(),
        ));
    };
    let one_space = spaces.get("type") == Some(&"Replace".into())
        && spaces.pointer("/pattern/Regex") == Some(&" {2,}".into())
        && spaces.get("content") == Some(&" ".into());
    if map.get("type") != Some(&"Precompiled".into()) || !one_space {
        return Err(Error::Tokens(
            "the normaliser isn't SentencePiece's character map then one space".to_owned(),
        ));
    }
    Precompiled::deserialize(map).map_err(|e| Error::Tokens(format!("the character map: {e}")))
}

/// Checks the pre-tokeniser marks and splits words as `ids` does.
fn words_start_with_mark(pre: &Value) -> Result<(), Error> {
    let always = match (pre.get("prepend_scheme"), pre.get("add_prefix_space")) {
        (Some(scheme), _) => scheme == "always",
        (None, Some(add)) => add == &Value::Bool(true),
        (None, None) => true,
    };
    let split = pre.get("split").is_none_or(|s| s == &Value::Bool(true));
    let ok = pre.get("type") == Some(&"Metaspace".into())
        && pre.get("replacement") == Some(&WORD_MARK.to_string().into())
        && always
        && split;
    ok.then_some(())
        .ok_or_else(|| Error::Tokens("the pre-tokeniser doesn't mark every word with ▁".to_owned()))
}

/// The ids put before and after a text, from a template that is exactly start, text, end.
fn start_and_end(post: &Value) -> Result<(u32, u32), Error> {
    let fail = || Error::Tokens("the template isn't start token, text, end token".to_owned());
    let single = post
        .get("single")
        .and_then(Value::as_array)
        .ok_or_else(fail)?;
    let [first, text, last] = single.as_slice() else {
        return Err(fail());
    };
    if post.get("type") != Some(&"TemplateProcessing".into())
        || text.pointer("/Sequence/id") != Some(&"A".into())
    {
        return Err(fail());
    }
    let id_of = |special: &Value| -> Option<u32> {
        let name = special.pointer("/SpecialToken/id")?.as_str()?;
        let ids = post
            .get("special_tokens")?
            .get(name)?
            .get("ids")?
            .as_array()?;
        match ids.as_slice() {
            [id] => u32::try_from(id.as_u64()?).ok(),
            _ => None,
        }
    };
    Ok((
        id_of(first).ok_or_else(fail)?,
        id_of(last).ok_or_else(fail)?,
    ))
}

/// `ids` cut to at most `longest`, keeping the last id (the end token).
fn cut(ids: &[u32], longest: usize) -> Vec<u32> {
    match ids.split_last() {
        Some((last, rest)) if ids.len() > longest => {
            let mut kept: Vec<u32> = rest.iter().take(longest - 1).copied().collect();
            kept.push(*last);
            kept
        }
        _ => ids.to_vec(),
    }
}

#[cfg(test)]
mod tests;
