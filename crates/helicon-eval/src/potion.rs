//! A static encoder (model2vec): each token has a fixed vector, and a text's vector is the
//! average of its tokens', scaled to unit length. Measured beside the transformer encoders as
//! the cheapest possible choice; it reads the publisher's files as they are.

use std::path::Path;

use candle_core::{DType, Device};
use tokenizers::Tokenizer;

/// The most tokens of a text that count, as model2vec reads them.
const LONGEST: usize = 512;

/// A static encoder's table and tokenizer.
pub struct Static {
    table: Vec<f32>,
    width: usize,
    tokenizer: Tokenizer,
    unknown: Option<u32>,
}

impl Static {
    /// The encoder in `folder`: the publisher's `model.safetensors` and `tokenizer.json`.
    pub fn open(folder: &Path) -> Result<Self, String> {
        let fail = |e: candle_core::Error| format!("the static table can't be read: {e}");
        let tensors =
            candle_core::safetensors::load(folder.join("model.safetensors"), &Device::Cpu)
                .map_err(fail)?;
        let table = tensors
            .get("embeddings")
            .ok_or("model.safetensors has no embeddings")?;
        let width = table
            .dims()
            .last()
            .copied()
            .ok_or("the table has no shape")?;
        let table = table
            .to_dtype(DType::F32)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(fail)?;
        let tokenizer = Tokenizer::from_file(folder.join("tokenizer.json"))
            .map_err(|e| format!("tokenizer.json: {e}"))?;
        let unknown = tokenizer
            .token_to_id("[UNK]")
            .or_else(|| tokenizer.token_to_id("<unk>"));
        Ok(Self {
            table,
            width,
            tokenizer,
            unknown,
        })
    }

    /// The unit vector of `text`; zeros when none of its tokens are known.
    pub fn encode(&self, text: &str) -> Result<Vec<f32>, String> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| e.to_string())?;
        let mut sum = vec![0.0_f32; self.width];
        let mut counted = 0_u16;
        for &id in encoding
            .get_ids()
            .iter()
            .filter(|&&id| Some(id) != self.unknown)
            .take(LONGEST)
        {
            let start = id as usize * self.width;
            let row = self
                .table
                .get(start..start + self.width)
                .ok_or("a token is past the end of the table")?;
            sum.iter_mut().zip(row).for_each(|(s, r)| *s += r);
            counted += 1;
        }
        let length = sum.iter().map(|x| x * x).sum::<f32>().sqrt();
        if counted > 0 && length > 0.0 {
            sum.iter_mut().for_each(|s| *s /= length);
        }
        Ok(sum)
    }
}
