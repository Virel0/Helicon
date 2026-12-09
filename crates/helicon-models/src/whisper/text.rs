//! Whisper's text from its tokens. Whisper's tokenizer is byte-level BPE: each token stands for
//! a few bytes, written in `tokenizer.json` as printable characters (GPT-2's mapping), so a
//! transcript is its tokens' bytes in order, read as UTF-8. No merges are needed to decode.

use std::collections::HashMap;

use crate::Error;

use super::END;

/// Each token's bytes, read from a published `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct WhisperText {
    pieces: HashMap<u32, Vec<u8>>,
}

impl WhisperText {
    /// The tokens' bytes in `tokenizer_json`, the publisher's file.
    ///
    /// # Errors
    ///
    /// The file isn't a tokenizer with a vocabulary, or a token has a character outside
    /// GPT-2's mapping.
    pub fn from_bytes(tokenizer_json: &[u8]) -> Result<Self, Error> {
        let file: serde_json::Value =
            serde_json::from_slice(tokenizer_json).map_err(|e| Error::Tokens(e.to_string()))?;
        let vocab = file
            .pointer("/model/vocab")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| Error::Tokens("tokenizer.json has no model.vocab".to_owned()))?;
        let bytes = unicode_to_bytes();
        let mut pieces = HashMap::with_capacity(vocab.len());
        for (piece, id) in vocab {
            let id = id
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| Error::Tokens(format!("{piece:?} has no id")))?;
            let decoded = piece
                .chars()
                .map(|c| bytes.get(&c).copied())
                .collect::<Option<Vec<u8>>>()
                .ok_or_else(|| Error::Tokens(format!("{piece:?} isn't byte-level")))?;
            pieces.insert(id, decoded);
        }
        Ok(Self { pieces })
    }

    /// The text of `tokens`; special tokens (from [`END`] on) are left out.
    pub fn text(&self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens
            .iter()
            .filter(|&&t| t < END)
            .filter_map(|t| self.pieces.get(t))
            .flatten()
            .copied()
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// GPT-2's characters for bytes, reversed: printable bytes stand for themselves, and the rest
/// (controls, space, and a few others) for the characters from U+0100 on, in byte order.
fn unicode_to_bytes() -> HashMap<char, u8> {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut map = HashMap::with_capacity(256);
    let mut next = 0x100_u32;
    for b in 0..=u8::MAX {
        let c = if printable(b) {
            char::from(b)
        } else {
            let c = char::from_u32(next).unwrap_or(char::REPLACEMENT_CHARACTER);
            next += 1;
            c
        };
        map.insert(c, b);
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_become_their_bytes_read_as_utf8() {
        // GPT-2's characters: Ġ is a space, and "Ã©" the two bytes of é.
        let json = r#"{"model": {"vocab": {"Hello": 0, "Ġw": 1, "orld": 2, "Ġcaf": 3, "Ã©": 4}}}"#;
        let text = WhisperText::from_bytes(json.as_bytes()).unwrap();
        assert_eq!(text.text(&[0, 1, 2]), "Hello world");
        assert_eq!(text.text(&[3, 4]), " café");
        // Special tokens are left out.
        assert_eq!(text.text(&[0, END, 50_363]), "Hello");
    }

    #[test]
    fn every_byte_has_one_character() {
        let map = unicode_to_bytes();
        assert_eq!(map.len(), 256);
        assert_eq!(map.get(&'Ġ'), Some(&b' '));
        assert_eq!(map.get(&'Ċ'), Some(&b'\n'));
        assert_eq!(map.get(&'a'), Some(&b'a'));
    }

    #[test]
    fn a_file_without_a_vocabulary_is_refused() {
        assert!(WhisperText::from_bytes(b"{}").is_err());
        assert!(WhisperText::from_bytes(b"not json").is_err());
    }
}
