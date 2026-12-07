//! The encoder the screen compares texts with: the chosen text encoder, run on the CPU.

use std::path::Path;

use burn::tensor::Device;
use helicon_models::{TextEncoder, TextEncoderConfig, Tokens};

/// Texts encoded together: sorted by length first, so little is padding.
const BATCH: usize = 32;

/// The text encoder, its tokenizer and where it runs.
pub struct Encoder {
    model: TextEncoder,
    tokens: Tokens,
    device: Device,
}

impl Encoder {
    /// The text encoder from `folder`'s `model.bpk` and `tokenizer.json`.
    pub fn open(folder: &Path) -> Result<Self, String> {
        let config = TextEncoderConfig::granite_107m_multilingual();
        let read = |file: &str| {
            let path = folder.join(file);
            std::fs::read(&path).map_err(|e| format!("{} can't be read: {e}", path.display()))
        };
        let device = Device::flex();
        let tokens = Tokens::from_bytes(&read("tokenizer.json")?, config.longest())
            .map_err(|e| e.to_string())?;
        let model = config
            .load(read("model.bpk")?, &device)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            model,
            tokens,
            device,
        })
    }

    /// One unit vector per text, in order.
    pub fn encode(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        let ids = texts
            .iter()
            .map(|text| self.tokens.ids(text))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        let mut order: Vec<usize> = (0..ids.len()).collect();
        order.sort_by_key(|&i| ids.get(i).map_or(0, Vec::len));
        let mut vectors = vec![Vec::new(); ids.len()];
        for chunk in order.chunks(BATCH) {
            let batch: Vec<Vec<u32>> = chunk.iter().filter_map(|&i| ids.get(i).cloned()).collect();
            let encoded = self
                .model
                .encode(&batch, &self.device)
                .map_err(|e| e.to_string())?;
            for (&i, vector) in chunk.iter().zip(encoded) {
                if let Some(slot) = vectors.get_mut(i) {
                    *slot = vector;
                }
            }
        }
        Ok(vectors)
    }
}
