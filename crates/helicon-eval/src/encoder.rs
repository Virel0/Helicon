//! The encoders measured, behind one interface.

use std::path::Path;

use burn::tensor::Device;
use helicon_models::{TextEncoder, TextEncoderConfig, Tokens};

use crate::potion::Static;

/// What a text is: a search phrase, or the text searched. Some models were trained with a
/// prefix for each.
#[derive(Clone, Copy)]
pub enum Role {
    /// A search phrase.
    Query,
    /// A title and its description.
    Passage,
}

/// Texts encoded together by a transformer: sorted by length first, so little is padding.
const BATCH: usize = 16;

/// One of Helicon's Burn encoders, from a converted file.
pub struct Burn {
    /// Its preset.
    config: TextEncoderConfig,
    /// The model with its weights.
    model: TextEncoder,
    /// Its tokenizer.
    tokens: Tokens,
    /// Where it runs.
    device: Device,
}

/// An encoder ready to use.
pub enum Encoder {
    /// One of Helicon's Burn encoders.
    Burn(Box<Burn>),
    /// A static model2vec encoder, from the publisher's files.
    Static(Box<Static>),
}

impl Encoder {
    /// The encoder called `name`, from `folder`: `model.bpk` and `tokenizer.json` for a Burn
    /// preset, the publisher's files for the static one.
    pub fn open(name: &str, folder: &Path, device: Device) -> Result<Self, String> {
        if name == "potion-multilingual-128m" {
            return Static::open(folder).map(|s| Self::Static(Box::new(s)));
        }
        let config = crate::preset(name)?;
        let read = |file: &str| {
            let path = folder.join(file);
            std::fs::read(&path).map_err(|e| format!("{} can't be read: {e}", path.display()))
        };
        let tokens = Tokens::from_bytes(&read("tokenizer.json")?, config.longest())
            .map_err(|e| e.to_string())?;
        let model = config
            .load(read("model.bpk")?, &device)
            .map_err(|e| e.to_string())?;
        Ok(Self::Burn(Box::new(Burn {
            config,
            model,
            tokens,
            device,
        })))
    }

    /// One unit vector per text, in order.
    pub fn encode(&self, texts: &[&str], role: Role) -> Result<Vec<Vec<f32>>, String> {
        match self {
            Self::Static(model) => texts.iter().map(|text| model.encode(text)).collect(),
            Self::Burn(burn) => {
                let Burn {
                    config,
                    model,
                    tokens,
                    device,
                } = burn.as_ref();
                let prefix = match role {
                    Role::Query => config.query_prefix,
                    Role::Passage => config.passage_prefix,
                };
                let ids = texts
                    .iter()
                    .map(|text| tokens.ids(&format!("{prefix}{text}")))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())?;
                let mut order: Vec<usize> = (0..ids.len()).collect();
                order.sort_by_key(|&i| ids.get(i).map_or(0, Vec::len));
                let mut vectors = vec![Vec::new(); ids.len()];
                for chunk in order.chunks(BATCH) {
                    let batch: Vec<Vec<u32>> =
                        chunk.iter().filter_map(|&i| ids.get(i).cloned()).collect();
                    let encoded = model.encode(&batch, device).map_err(|e| e.to_string())?;
                    for (&i, vector) in chunk.iter().zip(encoded) {
                        if let Some(slot) = vectors.get_mut(i) {
                            *slot = vector;
                        }
                    }
                }
                Ok(vectors)
            }
        }
    }
}
