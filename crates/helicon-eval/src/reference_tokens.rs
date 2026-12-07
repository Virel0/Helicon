//! The reference for Helicon's tokenizer: the tokenizer published beside a model, read by
//! Hugging Face's general `tokenizers` crate. `helicon-eval tokens` checks Helicon's compact
//! tokenizer gives the same ids. Special tokens typed into a text are read as text, as
//! Helicon's tokenizer reads them.

use tokenizers::Tokenizer;

use helicon_models::Error;

/// A model's tokenizer, with the longest sequence its model reads.
pub struct Tokens {
    tokenizer: Tokenizer,
    longest: usize,
}

impl Tokens {
    /// The tokenizer in `json` (a `tokenizer.json`), for a model that reads at most `longest`
    /// tokens, its start and end tokens included.
    ///
    /// # Errors
    ///
    /// When `json` isn't a tokenizer, or `longest` leaves no room for any text.
    pub fn from_bytes(json: &[u8], longest: usize) -> Result<Self, Error> {
        if longest < 3 {
            return Err(Error::Tokens(format!(
                "a model reading {longest} tokens has no room for text"
            )));
        }
        let mut tokenizer =
            Tokenizer::from_bytes(json).map_err(|e| Error::Tokens(e.to_string()))?;
        // Padding is the encoder's business, and cutting is done here keeping the end token,
        // whatever the file asks for.
        tokenizer.with_padding(None);
        tokenizer.set_encode_special_tokens(true);
        tokenizer
            .with_truncation(None)
            .map_err(|e| Error::Tokens(e.to_string()))?;
        Ok(Self { tokenizer, longest })
    }

    /// The token ids of `text`, with the model's start and end tokens. A text longer than the
    /// model reads is cut short, keeping its end token.
    ///
    /// # Errors
    ///
    /// When the tokenizer fails on the text.
    pub fn ids(&self, text: &str) -> Result<Vec<u32>, Error> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| Error::Tokens(e.to_string()))?;
        Ok(cut(encoding.get_ids(), self.longest))
    }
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
mod tests {
    use super::*;

    /// A word-level tokenizer over five words, with `<s>` and `</s>` around every text. It asks
    /// for padding and truncation, which `Tokens` ignores.
    const TINY: &str = r#"{
      "version": "1.0",
      "truncation": {"direction": "Right", "max_length": 3, "strategy": "LongestFirst", "stride": 0},
      "padding": {"strategy": {"Fixed": 12}, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 1, "pad_type_id": 0, "pad_token": "<unk>"},
      "added_tokens": [],
      "normalizer": {"type": "Lowercase"},
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": {
        "type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
        "pair": [{"Sequence": {"id": "A", "type_id": 0}}],
        "special_tokens": {
          "<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]},
          "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]}
        }
      },
      "decoder": null,
      "model": {"type": "WordLevel", "vocab": {"<s>": 0, "<unk>": 1, "</s>": 2, "a": 3, "heist": 4, "in": 5, "space": 6}, "unk_token": "<unk>"}
    }"#;

    #[test]
    fn a_text_becomes_its_ids_between_start_and_end() {
        let tokens = Tokens::from_bytes(TINY.as_bytes(), 16).unwrap();
        assert_eq!(tokens.ids("A heist in SPACE").unwrap(), [0, 3, 4, 5, 6, 2]);
        assert_eq!(tokens.ids("a robbery").unwrap(), [0, 3, 1, 2]);
    }

    #[test]
    fn a_long_text_is_cut_keeping_its_end_token() {
        let tokens = Tokens::from_bytes(TINY.as_bytes(), 4).unwrap();
        assert_eq!(tokens.ids("a heist in space").unwrap(), [0, 3, 4, 2]);
        assert_eq!(cut(&[0, 2], 4), [0, 2]);
        assert_eq!(cut(&[], 4), Vec::<u32>::new());
    }

    #[test]
    fn a_damaged_tokenizer_or_no_room_is_an_error() {
        assert!(Tokens::from_bytes(b"{not json", 16).is_err());
        assert!(Tokens::from_bytes(TINY.as_bytes(), 2).is_err());
    }
}
