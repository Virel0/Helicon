//! Text into m2m100's tokens and back, from the files its publisher released: one
//! SentencePiece BPE model for every language (`sentencepiece.bpe.model`) and the vocabulary
//! (`vocab.json`), followed by a token for each of the model's 100 languages.
//!
//! The text is normalised by the SentencePiece model's character map (NFKC for translation),
//! runs of spaces become one and spaces at either end go, spaces become `▁` and start each
//! word. Each word is cut into characters, and the neighbouring pair whose joined text is the
//! piece scored highest is merged, the leftmost on a tie, until no pair joins into a piece.
//! Characters no piece holds are joined into runs. Each piece or run is then looked up in the
//! vocabulary as it is, as the publisher's tokenizer does, one it doesn't hold being unknown. The source language's token comes first and
//! the end token last. A translation's tokens become text by joining their pieces, leaving out
//! the special and language tokens, and making each `▁` a space.
//!
//! Special tokens' names typed into a text (`</s>`, `__en__`) get no special handling: they are
//! cut into pieces like any other text, and never become those tokens.

use std::collections::HashMap;

use spm_precompiled::Precompiled;

use super::text::{BPE_MODEL, SpmModel};
use crate::Error;
use crate::tokens::{marked, one_space, words};

/// What starts each word.
const WORD_MARK: char = '\u{2581}';

/// The languages m2m100 translates between, in the order of their tokens, which follow the
/// vocabulary's.
pub const LANGUAGES: [&str; 100] = [
    "af", "am", "ar", "ast", "az", "ba", "be", "bg", "bn", "br", "bs", "ca", "ceb", "cs", "cy",
    "da", "de", "el", "en", "es", "et", "fa", "ff", "fi", "fr", "fy", "ga", "gd", "gl", "gu", "ha",
    "he", "hi", "hr", "ht", "hu", "hy", "id", "ig", "ilo", "is", "it", "ja", "jv", "ka", "kk",
    "km", "kn", "ko", "lb", "lg", "ln", "lo", "lt", "lv", "mg", "mk", "ml", "mn", "mr", "ms", "my",
    "ne", "nl", "no", "ns", "oc", "or", "pa", "pl", "ps", "pt", "ro", "ru", "sd", "si", "sk", "sl",
    "so", "sq", "sr", "ss", "su", "sv", "sw", "ta", "th", "tl", "tn", "tr", "uk", "ur", "uz", "vi",
    "wo", "xh", "yi", "yo", "zh", "zu",
];

/// m2m100's text: its SentencePiece pieces, its vocabulary and its language tokens.
pub struct ManyText {
    charsmap: Precompiled,
    /// The score of each piece text may be cut into.
    scores: HashMap<Box<str>, f64>,
    vocab: HashMap<Box<str>, u32>,
    pieces: Vec<Box<str>>,
    unknown: u32,
    start: u32,
    end: u32,
    pad: u32,
    longest: usize,
}

impl ManyText {
    /// The text of m2m100 from its `sentencepiece.bpe.model` and `vocab.json`, for a model
    /// whose encoder reads at most `longest` tokens, the language and end tokens included.
    ///
    /// # Errors
    ///
    /// When either file can't be read as one, the SentencePiece model isn't a BPE one without
    /// byte fallback, or the vocabulary lacks its special tokens or has gaps.
    pub fn from_files(spm: &[u8], vocab_json: &[u8], longest: usize) -> Result<Self, Error> {
        let fail = |why: &str| Error::Tokens(why.to_owned());
        if longest < 3 {
            return Err(fail(
                "a model reading fewer than 3 tokens has no room for text",
            ));
        }
        let model = SpmModel::read(spm)?;
        if model.kind != BPE_MODEL {
            return Err(fail("the SentencePiece model: not a BPE model"));
        }
        let raw: HashMap<String, u32> =
            serde_json::from_slice(vocab_json).map_err(|e| Error::Tokens(e.to_string()))?;
        let mut pieces = vec![None; raw.len()];
        for (piece, &id) in &raw {
            let slot = pieces
                .get_mut(id as usize)
                .ok_or_else(|| fail("the vocabulary's ids aren't numbered from 0 without gaps"))?;
            *slot = Some(piece.clone().into_boxed_str());
        }
        let pieces: Vec<Box<str>> = pieces
            .into_iter()
            .collect::<Option<_>>()
            .ok_or_else(|| fail("the vocabulary's ids aren't numbered from 0 without gaps"))?;
        let vocab: HashMap<Box<str>, u32> = raw
            .into_iter()
            .map(|(piece, id)| (piece.into_boxed_str(), id))
            .collect();
        let special = |name: &str| {
            vocab
                .get(name)
                .copied()
                .ok_or_else(|| Error::Tokens(format!("the vocabulary has no {name}")))
        };
        let (unknown, start, end, pad) = (
            special("<unk>")?,
            special("<s>")?,
            special("</s>")?,
            special("<pad>")?,
        );
        let scores = model
            .pieces
            .into_iter()
            .filter(|&(_, _, usable)| usable)
            .map(|(piece, score, _)| (piece.into_boxed_str(), score))
            .collect();
        let charsmap = Precompiled::from(&model.charsmap)
            .map_err(|e| Error::Tokens(format!("the character map: {e}")))?;
        Ok(Self {
            charsmap,
            scores,
            vocab,
            pieces,
            unknown,
            start,
            end,
            pad,
            longest,
        })
    }

    /// The token of the language whose code (from [`LANGUAGES`]) is `code`.
    pub fn language(&self, code: &str) -> Option<u32> {
        let at = LANGUAGES.iter().position(|&l| l == code)?;
        u32::try_from(self.pieces.len() + at).ok()
    }

    /// The tokens the encoder reads for `text` in the language `code`: the language's token,
    /// the text's and the end token. A text longer than the encoder reads is cut short,
    /// keeping its language and end tokens.
    ///
    /// # Errors
    ///
    /// `code` isn't one of [`LANGUAGES`].
    pub fn source_ids(&self, text: &str, code: &str) -> Result<Vec<u32>, Error> {
        let language = self
            .language(code)
            .ok_or_else(|| Error::Input(format!("m2m100 doesn't read the language {code:?}")))?;
        let normal = one_space(&self.charsmap.normalize_string(text));
        let normal = normal.trim_matches(' ');
        let mut ids = vec![language];
        for word in words(&marked(normal)) {
            for piece in self.pieces_of(word) {
                let id = self
                    .vocab
                    .get(piece)
                    .copied()
                    .filter(|id| !self.special().contains(id));
                ids.push(id.unwrap_or(self.unknown));
            }
        }
        ids.truncate(self.longest - 1);
        ids.push(self.end);
        Ok(ids)
    }

    /// `word` cut into pieces by merging pairs, as described above, runs of characters the
    /// SentencePiece model doesn't hold joined into one.
    fn pieces_of<'a>(&self, word: &'a str) -> Vec<&'a str> {
        let mut spans: Vec<(usize, usize)> = word
            .char_indices()
            .map(|(at, c)| (at, at + c.len_utf8()))
            .collect();
        loop {
            let mut best: Option<(f64, usize)> = None;
            for (at, pair) in spans.windows(2).enumerate() {
                let (Some(&(from, _)), Some(&(_, to))) = (pair.first(), pair.get(1)) else {
                    continue;
                };
                let joined = word.get(from..to).and_then(|t| self.scores.get(t));
                if let Some(&score) = joined
                    && best.is_none_or(|(b, _)| score > b)
                {
                    best = Some((score, at));
                }
            }
            let Some((_, at)) = best else {
                break;
            };
            if let Some(&(_, to)) = spans.get(at + 1)
                && let Some(left) = spans.get_mut(at)
            {
                left.1 = to;
            }
            spans.remove(at + 1);
        }
        let mut out: Vec<&str> = Vec::with_capacity(spans.len());
        let mut run: Option<(usize, usize)> = None;
        for (from, to) in spans {
            let text = word.get(from..to).unwrap_or_default();
            if self.scores.contains_key(text) {
                if let Some((a, b)) = run.take() {
                    out.push(word.get(a..b).unwrap_or_default());
                }
                out.push(text);
            } else {
                run = Some(run.map_or((from, to), |(a, _)| (a, to)));
            }
        }
        if let Some((a, b)) = run {
            out.push(word.get(a..b).unwrap_or_default());
        }
        out
    }

    /// The text of a translation's tokens, leaving out the special and language tokens and
    /// any outside the vocabulary, with spaces at either end gone.
    pub fn text(&self, ids: &[u32]) -> String {
        let special = self.special();
        let joined: String = ids
            .iter()
            .filter(|id| !special.contains(id))
            .filter_map(|&id| self.pieces.get(id as usize))
            .map(AsRef::as_ref)
            .collect();
        joined.replace(WORD_MARK, " ").trim().to_owned()
    }

    /// The start, end, unknown and padding tokens, which typed text never becomes.
    fn special(&self) -> [u32; 4] {
        [self.start, self.end, self.unknown, self.pad]
    }

    /// The token the decoder starts from: the end token, as m2m100 was trained.
    pub fn end(&self) -> u32 {
        self.end
    }

    /// The padding token, never written.
    pub fn pad(&self) -> u32 {
        self.pad
    }

    /// How many tokens the vocabulary holds, before the language tokens.
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }
}

#[cfg(test)]
mod tests;
