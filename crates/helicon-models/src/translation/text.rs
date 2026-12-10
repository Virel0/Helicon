//! Text into a translation model's tokens and back, from the files its publisher released: the
//! source language's SentencePiece model (`source.spm`) and the vocabulary both languages share
//! (`vocab.json`).
//!
//! The source text is normalised by the SentencePiece model's character map, runs of spaces
//! become one and spaces at either end go, spaces become `▁` and start each word, and each word
//! is cut into the model's pieces whose scores add up highest. Each piece is then looked up in
//! the shared vocabulary, a piece it doesn't hold being unknown, and the end token follows. A
//! translation's tokens become text by joining their pieces, leaving out the special ones, and
//! making each `▁` a space.

use std::collections::HashMap;

use spm_precompiled::Precompiled;

use crate::Error;
use crate::tokens::{Unigram, marked, words};

/// What starts each word.
const WORD_MARK: char = '\u{2581}';

/// A SentencePiece piece's kinds, as its model file numbers them.
const NORMAL: u64 = 1;
const UNKNOWN: u64 = 2;
const USER_DEFINED: u64 = 4;

/// SentencePiece's Unigram and BPE models, by their numbers in the model file.
const UNIGRAM_MODEL: u64 = 1;
pub(super) const BPE_MODEL: u64 = 2;

/// One pair's text: its source language's pieces and the shared vocabulary.
pub struct Text {
    source: Unigram,
    /// Each source piece's id in the shared vocabulary, by its id in the source model.
    source_ids: Vec<Option<u32>>,
    vocab: HashMap<Box<str>, u32>,
    pieces: Vec<Box<str>>,
    unknown: u32,
    end: u32,
    pad: u32,
    longest: usize,
}

impl Text {
    /// The text of a pair from its `source.spm` and `vocab.json`, for a model whose encoder
    /// reads at most `longest` tokens, the end token included.
    ///
    /// # Errors
    ///
    /// When either file can't be read as one, the SentencePiece model isn't a Unigram one as
    /// OPUS-MT publishes them, or the vocabulary lacks its special tokens or has gaps.
    pub fn from_files(source_spm: &[u8], vocab_json: &[u8], longest: usize) -> Result<Self, Error> {
        let fail = |why: &str| Error::Tokens(why.to_owned());
        if longest < 2 {
            return Err(fail(
                "a model reading fewer than 2 tokens has no room for text",
            ));
        }
        let model = SpmModel::read(source_spm)?;
        if model.kind != UNIGRAM_MODEL {
            return Err(fail(
                "the SentencePiece model: not a Unigram model without byte fallback",
            ));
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
        let (unknown, end, pad) = (special("<unk>")?, special("</s>")?, special("<pad>")?);
        let source_ids = model
            .pieces
            .iter()
            .map(|(piece, _, _)| vocab.get(piece.as_str()).copied())
            .collect();
        let charsmap = Precompiled::from(&model.charsmap)
            .map_err(|e| Error::Tokens(format!("the character map: {e}")))?;
        let unigram = Unigram::new(charsmap, model.pieces, model.unknown)?;
        Ok(Self {
            source: unigram,
            source_ids,
            vocab,
            pieces,
            unknown,
            end,
            pad,
            longest,
        })
    }

    /// The tokens the encoder reads for `text`, with the end token. A text longer than the
    /// encoder reads is cut short, keeping its end token.
    pub fn source_ids(&self, text: &str) -> Vec<u32> {
        let normal = self.source.normalize(text);
        let normal = normal.trim_matches(' ');
        let mut ids = Vec::new();
        for word in words(&marked(normal)) {
            for (from, to, id) in self.source.spans(word) {
                let found = if id == self.source.unknown() {
                    // An unknown run is looked up as it is, as the publisher's tokenizer does.
                    word.get(from..to)
                        .and_then(|run| self.vocab.get(run))
                        .copied()
                } else {
                    self.source_ids.get(id as usize).copied().flatten()
                };
                ids.push(found.unwrap_or(self.unknown));
            }
        }
        ids.truncate(self.longest - 1);
        ids.push(self.end);
        ids
    }

    /// The text of a translation's tokens, leaving out the end, unknown and padding tokens and
    /// any outside the vocabulary.
    pub fn text(&self, ids: &[u32]) -> String {
        let joined: String = ids
            .iter()
            .filter(|&&id| id != self.end && id != self.unknown && id != self.pad)
            .filter_map(|&id| self.pieces.get(id as usize))
            .map(AsRef::as_ref)
            .collect();
        let spaced = joined.replace(WORD_MARK, " ");
        spaced.strip_prefix(' ').unwrap_or(&spaced).to_owned()
    }

    /// The token the decoder starts from and never writes.
    pub fn pad(&self) -> u32 {
        self.pad
    }

    /// The token a text ends with.
    pub fn end(&self) -> u32 {
        self.end
    }

    /// How many tokens the shared vocabulary holds.
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }
}

/// What's read from a SentencePiece model file.
pub(super) struct SpmModel {
    /// Each piece, its score and whether text may be cut into it.
    pub(super) pieces: Vec<(String, f64, bool)>,
    pub(super) unknown: u32,
    pub(super) charsmap: Vec<u8>,
    /// The kind of model: [`UNIGRAM_MODEL`] or [`BPE_MODEL`].
    pub(super) kind: u64,
}

impl SpmModel {
    /// Reads a SentencePiece model file (a protocol buffer): its pieces, its trainer's model
    /// kind and its normaliser's character map and switches.
    pub(super) fn read(bytes: &[u8]) -> Result<Self, Error> {
        let fail = |why: &str| Error::Tokens(format!("the SentencePiece model: {why}"));
        let mut pieces = Vec::new();
        let mut unknown = None;
        let mut kind = UNIGRAM_MODEL;
        let mut byte_fallback = false;
        let mut charsmap = None;
        let mut switches = [true, true, true];
        for field in Fields::new(bytes) {
            match field? {
                (1, Value::Bytes(piece)) => {
                    let (text, score, piece_kind) = read_piece(piece)?;
                    if piece_kind == UNKNOWN {
                        unknown = Some(u32::try_from(pieces.len()).map_err(|_| fail("too large"))?);
                    }
                    let usable = piece_kind == NORMAL || piece_kind == USER_DEFINED;
                    pieces.push((text, score, usable));
                }
                (2, Value::Bytes(trainer)) => {
                    for field in Fields::new(trainer) {
                        match field? {
                            (3, Value::Number(n)) => kind = n,
                            (35, Value::Number(n)) => byte_fallback = n != 0,
                            _ => {}
                        }
                    }
                }
                (3, Value::Bytes(normalizer)) => {
                    for field in Fields::new(normalizer) {
                        match field? {
                            (2, Value::Bytes(map)) => charsmap = Some(map.to_vec()),
                            (n @ 3..=5, Value::Number(on)) => {
                                if let Some(switch) = switches.get_mut(n as usize - 3) {
                                    *switch = on != 0;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        if byte_fallback {
            return Err(fail("a model with byte fallback"));
        }
        if switches != [true, true, true] {
            return Err(fail(
                "its normaliser doesn't add a space first, drop extra spaces and mark them",
            ));
        }
        Ok(Self {
            pieces,
            unknown: unknown.ok_or_else(|| fail("no unknown piece"))?,
            charsmap: charsmap.ok_or_else(|| fail("no character map"))?,
            kind,
        })
    }
}

/// One piece of a SentencePiece model: its text, score and kind.
fn read_piece(bytes: &[u8]) -> Result<(String, f64, u64), Error> {
    let mut text = None;
    let mut score = 0.0;
    let mut kind = NORMAL;
    for field in Fields::new(bytes) {
        match field? {
            (1, Value::Bytes(piece)) => {
                text = Some(String::from_utf8(piece.to_vec()).map_err(|_| {
                    Error::Tokens("the SentencePiece model: a piece isn't UTF-8".to_owned())
                })?);
            }
            (2, Value::Fixed32(bits)) => score = f64::from(f32::from_bits(bits)),
            (3, Value::Number(n)) => kind = n,
            _ => {}
        }
    }
    let text = text
        .ok_or_else(|| Error::Tokens("the SentencePiece model: a piece has no text".to_owned()))?;
    Ok((text, score, kind))
}

/// A protocol buffer field's value, as far as SentencePiece's files need.
enum Value<'a> {
    Number(u64),
    Fixed32(u32),
    Bytes(&'a [u8]),
    Fixed64,
}

/// The fields of a protocol buffer message, each its number and value.
struct Fields<'a> {
    bytes: &'a [u8],
    failed: bool,
}

impl<'a> Fields<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            failed: false,
        }
    }

    fn varint(&mut self) -> Option<u64> {
        let mut value = 0_u64;
        for shift in (0..64).step_by(7) {
            let (&byte, rest) = self.bytes.split_first()?;
            self.bytes = rest;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Some(value);
            }
        }
        None
    }

    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        if count > self.bytes.len() {
            return None;
        }
        let (taken, rest) = self.bytes.split_at(count);
        self.bytes = rest;
        Some(taken)
    }

    fn field(&mut self) -> Option<(u64, Value<'a>)> {
        let key = self.varint()?;
        let value = match key & 7 {
            0 => Value::Number(self.varint()?),
            1 => {
                self.take(8)?;
                Value::Fixed64
            }
            2 => {
                let length = usize::try_from(self.varint()?).ok()?;
                Value::Bytes(self.take(length)?)
            }
            5 => {
                let bytes: [u8; 4] = self.take(4)?.try_into().ok()?;
                Value::Fixed32(u32::from_le_bytes(bytes))
            }
            _ => return None,
        };
        Some((key >> 3, value))
    }
}

impl<'a> Iterator for Fields<'a> {
    type Item = Result<(u64, Value<'a>), Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed || self.bytes.is_empty() {
            return None;
        }
        match self.field() {
            Some(field) => Some(Ok(field)),
            None => {
                self.failed = true;
                Some(Err(Error::Tokens(
                    "the SentencePiece model isn't a well-formed file".to_owned(),
                )))
            }
        }
    }
}

#[cfg(test)]
mod tests;
