//! Text into the token ids a language model reads, and back: byte-level BPE, as Qwen
//! publishes it in a `tokenizer.json`, and as GPT-2 and RoBERTa do.
//!
//! The steps are the published ones. The text is put in Unicode's composed form (NFC) if the
//! file asks for it, split by the file's pattern (GPT-2's, for a file that names none) into
//! words, numbers, punctuation and spaces, and each piece's UTF-8
//! bytes are merged pairwise, the merge listed first applying first, into the vocabulary's
//! tokens. Every byte is a token of its own, so any text can be written. Turning ids back
//! into text joins their bytes and reads them as UTF-8.
//!
//! [`Bpe::ids`] reads text as text only: a special token's name typed into it (`<|im_end|>`)
//! is cut into ordinary tokens, so nothing a person types can pose as the prompt's own
//! structure. Prompts put special tokens in by id ([`Bpe::special`]), between the ids of their
//! texts, as the publisher's tokenizer splits a prompt at them. `helicon-eval tokens` checks
//! both against the general `tokenizers` crate.

use std::collections::HashMap;

use fancy_regex::Regex;
use serde::Deserialize;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

use crate::Error;

/// A byte-level BPE tokenizer.
pub struct Bpe {
    /// Each token's id by its bytes.
    ids: HashMap<Box<[u8]>, u32>,
    /// Each token's bytes by its id; special tokens hold their names.
    bytes: Vec<Box<[u8]>>,
    /// For each pair of tokens that merge: the merge's rank (lower first) and the token made.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// The special tokens, by name.
    special: HashMap<Box<str>, u32>,
    /// What splits text into the pieces merged one by one.
    split: Regex,
    /// Whether text is put in Unicode's composed form first.
    compose: bool,
}

/// GPT-2's pattern, which a byte-level pre-tokenizer uses when the file gives none: English
/// contractions, then runs of letters, of digits and of other characters, each with the space
/// before it, then spaces.
const GPT2_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

#[derive(Deserialize)]
struct File {
    normalizer: Value,
    pre_tokenizer: Value,
    decoder: Value,
    model: Model,
    added_tokens: Vec<Added>,
}

#[derive(Deserialize)]
struct Model {
    #[serde(rename = "type")]
    kind: String,
    dropout: Option<f64>,
    unk_token: Option<String>,
    #[serde(default)]
    continuing_subword_prefix: Option<String>,
    #[serde(default)]
    end_of_word_suffix: Option<String>,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(default)]
    ignore_merges: bool,
    vocab: HashMap<String, u32>,
    merges: Vec<Value>,
}

#[derive(Deserialize)]
struct Added {
    id: u32,
    content: String,
    #[serde(default)]
    normalized: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    single_word: bool,
}

impl Bpe {
    /// The tokenizer a `tokenizer.json` describes.
    ///
    /// # Errors
    ///
    /// The file isn't JSON, or describes another kind of tokenizer than Qwen's or GPT-2's: one
    /// that normalises other than by NFC, splits other than by one pattern then byte-level or
    /// by GPT-2's pattern, adds a space before the text, or whose BPE has dropout, an unknown
    /// token, byte fallback, prefixes or suffixes; or its vocabulary, merges or special tokens
    /// don't fit together. A special token that is the vocabulary's own token of that name
    /// (RoBERTa's `<s>`) is taken as it is, since text is never matched against special
    /// tokens' names; any other must be matched by its exact name alone.
    pub fn from_bytes(json: &[u8]) -> Result<Self, Error> {
        let fail = |why: &str| Error::Tokens(why.to_owned());
        let file: File = serde_json::from_slice(json).map_err(|e| Error::Tokens(e.to_string()))?;
        let (pattern, compose) = layout(&file)?;
        let model = file.model;
        let plain = |s: &Option<String>| s.as_deref().is_none_or(str::is_empty);
        if model.kind != "BPE"
            || model.dropout.is_some()
            || model.unk_token.is_some()
            || model.byte_fallback
            || model.ignore_merges
            || !plain(&model.continuing_subword_prefix)
            || !plain(&model.end_of_word_suffix)
        {
            return Err(fail("the tokenizer isn't plain byte-level BPE"));
        }
        let split = Regex::new(&pattern).map_err(|e| Error::Tokens(format!("its pattern: {e}")))?;
        let to_byte = unicode_to_byte();
        let as_bytes = |token: &str| -> Option<Box<[u8]>> {
            token.chars().map(|c| to_byte.get(&c).copied()).collect()
        };
        let size = model
            .vocab
            .values()
            .chain(file.added_tokens.iter().map(|a| &a.id))
            .max()
            .map_or(0, |&id| id as usize + 1);
        let mut bytes: Vec<Option<Box<[u8]>>> = vec![None; size];
        let mut ids = HashMap::with_capacity(model.vocab.len());
        for (token, &id) in &model.vocab {
            let token_bytes = as_bytes(token)
                .ok_or_else(|| Error::Tokens(format!("the token {token:?} isn't byte-level")))?;
            if ids.insert(token_bytes.clone(), id).is_some() {
                return Err(fail("two tokens have the same bytes"));
            }
            if let Some(slot) = bytes.get_mut(id as usize) {
                *slot = Some(token_bytes);
            }
        }
        if (0..=u8::MAX).any(|b| !ids.contains_key(&[b][..])) {
            return Err(fail("some byte has no token of its own"));
        }
        let mut special = HashMap::new();
        for added in &file.added_tokens {
            if model.vocab.get(&added.content) == Some(&added.id) {
                special.insert(added.content.clone().into_boxed_str(), added.id);
                continue;
            }
            if added.normalized || added.lstrip || added.rstrip || added.single_word {
                return Err(fail(
                    "a special token is matched other than by its exact name",
                ));
            }
            if model.vocab.contains_key(&added.content) {
                return Err(fail("a special token's name is also an ordinary token"));
            }
            let slot = bytes
                .get_mut(added.id as usize)
                .ok_or_else(|| fail("a special token's id is out of range"))?;
            if slot.is_some() {
                return Err(fail("a special token's id is taken"));
            }
            *slot = Some(added.content.as_bytes().into());
            special.insert(added.content.clone().into_boxed_str(), added.id);
        }
        let bytes: Vec<Box<[u8]>> = bytes.into_iter().map(Option::unwrap_or_default).collect();
        let mut merges = HashMap::with_capacity(model.merges.len());
        for (rank, merge) in model.merges.iter().enumerate() {
            let (left, right) =
                merge_pair(merge).ok_or_else(|| fail("a merge isn't two tokens"))?;
            let id = |token: &str| {
                as_bytes(token)
                    .and_then(|b| ids.get(&b).copied())
                    .ok_or_else(|| {
                        Error::Tokens(format!(
                            "the merge's token {token:?} isn't in the vocabulary"
                        ))
                    })
            };
            let (a, b) = (id(&left)?, id(&right)?);
            let joined: Box<[u8]> = as_bytes(&format!("{left}{right}"))
                .ok_or_else(|| fail("a merge isn't byte-level"))?;
            let made = *ids.get(&joined).ok_or_else(|| {
                Error::Tokens(format!("the merge {left:?} {right:?} makes no token"))
            })?;
            let rank = u32::try_from(rank).map_err(|_| fail("too many merges"))?;
            merges.entry((a, b)).or_insert((rank, made));
        }
        Ok(Self {
            ids,
            bytes,
            merges,
            special,
            split,
            compose,
        })
    }

    /// The ids of `text`, read as text only (see the module's notes).
    ///
    /// # Errors
    ///
    /// The pattern gave up on the text, as a backtracking pattern can on a pathological one.
    pub fn ids(&self, text: &str) -> Result<Vec<u32>, Error> {
        let normal: std::borrow::Cow<'_, str> = if self.compose {
            text.nfc().collect::<String>().into()
        } else {
            text.into()
        };
        let mut out = Vec::new();
        let mut from = 0;
        for found in self.split.find_iter(&normal) {
            let found = found.map_err(|e| Error::Tokens(format!("the pattern gave up: {e}")))?;
            if let Some(gap) = normal.get(from..found.start()) {
                self.merge_into(gap.as_bytes(), &mut out);
            }
            self.merge_into(found.as_str().as_bytes(), &mut out);
            from = found.end();
        }
        if let Some(rest) = normal.get(from..) {
            self.merge_into(rest.as_bytes(), &mut out);
        }
        Ok(out)
    }

    /// The id of the special token called `name`, such as `<|im_start|>`.
    pub fn special(&self, name: &str) -> Option<u32> {
        self.special.get(name).copied()
    }

    /// The text of `ids`: their bytes joined and read as UTF-8, a byte sequence that isn't
    /// written as `�`. A special token is written as its name; ids outside the vocabulary are
    /// left out.
    pub fn text(&self, ids: &[u32]) -> String {
        let joined: Vec<u8> = ids
            .iter()
            .filter_map(|&id| self.bytes.get(id as usize))
            .flat_map(|b| b.iter().copied())
            .collect();
        String::from_utf8_lossy(&joined).into_owned()
    }

    /// How many ids there are, special tokens included.
    pub fn vocab_size(&self) -> usize {
        self.bytes.len()
    }

    /// The tokens of one piece of text's `bytes`, appended to `out`.
    fn merge_into(&self, bytes: &[u8], out: &mut Vec<u32>) {
        if bytes.is_empty() {
            return;
        }
        let mut tokens: Vec<u32> = bytes
            .iter()
            .filter_map(|b| self.ids.get(&[*b][..]).copied())
            .collect();
        loop {
            let best = tokens
                .windows(2)
                .enumerate()
                .filter_map(|(at, pair)| match pair {
                    [a, b] => self
                        .merges
                        .get(&(*a, *b))
                        .map(|&(rank, made)| (rank, at, made)),
                    _ => None,
                })
                .min();
            let Some((rank, _, _)) = best else {
                break;
            };
            // Every pair with that merge is merged, left to right, as BPE's words are.
            let mut merged = Vec::with_capacity(tokens.len());
            let mut at = 0;
            while let Some(&token) = tokens.get(at) {
                match tokens
                    .get(at + 1)
                    .and_then(|&next| self.merges.get(&(token, next)))
                {
                    Some(&(r, made)) if r == rank => {
                        merged.push(made);
                        at += 2;
                    }
                    _ => {
                        merged.push(token);
                        at += 1;
                    }
                }
            }
            tokens = merged;
        }
        out.extend(tokens);
    }
}

/// The pattern a file splits text by, and whether it composes text first; or why it
/// describes a kind of tokenizer Helicon doesn't read.
fn layout(file: &File) -> Result<(String, bool), Error> {
    let fail = |why: &str| Error::Tokens(why.to_owned());
    let compose = match &file.normalizer {
        Value::Null => false,
        n if n.get("type").and_then(Value::as_str) == Some("NFC") => true,
        _ => return Err(fail("the tokenizer normalises other than by NFC")),
    };
    let pattern = split_pattern(&file.pre_tokenizer)
        .or_else(|| gpt2_pattern(&file.pre_tokenizer))
        .ok_or_else(|| fail("the tokenizer doesn't split by one pattern, then by bytes"))?;
    if file.decoder.get("type").and_then(Value::as_str) != Some("ByteLevel") {
        return Err(fail("the tokenizer doesn't decode bytes"));
    }
    Ok((pattern, compose))
}

/// The pattern of a pre-tokenizer that splits by one pattern, keeping each match apart, and
/// then maps bytes without splitting again.
fn split_pattern(pre: &Value) -> Option<String> {
    let steps = pre.get("pretokenizers")?.as_array()?;
    if pre.get("type")?.as_str()? != "Sequence" {
        return None;
    }
    let [split, bytes] = steps.as_slice() else {
        return None;
    };
    let isolated = split.get("type")?.as_str()? == "Split"
        && split.get("behavior")?.as_str()? == "Isolated"
        && !split.get("invert")?.as_bool()?;
    if !isolated || !byte_level(bytes) || bytes.get("use_regex")?.as_bool()? {
        return None;
    }
    split
        .get("pattern")?
        .get("Regex")?
        .as_str()
        .map(str::to_owned)
}

/// GPT-2's pattern, for a pre-tokenizer that splits by it and maps bytes in one step without
/// adding a space first.
fn gpt2_pattern(pre: &Value) -> Option<String> {
    (byte_level(pre) && pre.get("use_regex")?.as_bool()?).then(|| GPT2_PATTERN.to_owned())
}

/// Whether a step maps bytes to characters (or back) without adding a space first.
fn byte_level(step: &Value) -> bool {
    step.get("type").and_then(Value::as_str) == Some("ByteLevel")
        && step.get("add_prefix_space").and_then(Value::as_bool) == Some(false)
}

/// A merge, written as `"a b"` or `["a", "b"]`.
fn merge_pair(merge: &Value) -> Option<(String, String)> {
    match merge {
        Value::String(both) => {
            let (a, b) = both.split_once(' ')?;
            Some((a.to_owned(), b.to_owned()))
        }
        Value::Array(pair) => match pair.as_slice() {
            [Value::String(a), Value::String(b)] => Some((a.clone(), b.clone())),
            _ => None,
        },
        _ => None,
    }
}

/// Byte-level BPE's characters for bytes, reversed: printable bytes stand for themselves, the
/// rest for the characters from U+0100 on, in order.
fn unicode_to_byte() -> HashMap<char, u8> {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
    let mut next = 0x100_u32;
    let mut map = HashMap::with_capacity(256);
    for b in 0..=u8::MAX {
        let c = if printable(b) {
            char::from(b)
        } else {
            let c = char::from_u32(next).unwrap_or('\u{fffd}');
            next += 1;
            c
        };
        map.insert(c, b);
    }
    map
}

#[cfg(test)]
mod tests;
