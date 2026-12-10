//! A description of a sound into the same space as [`crate::SoundEncoder`]'s embeddings: the
//! text half of LAION's CLAP (`larger_clap_music_and_speech`), so music can be found by describing it.
//!
//! The text is cut into tokens by byte-level BPE (RoBERTa's, [`crate::Bpe`]) and put between
//! the start and end tokens. A RoBERTa encoder ([`crate::TextEncoder`], 12 layers, 768 wide)
//! reads them; the start token's vector passes through a linear layer and `tanh` (RoBERTa's
//! pooler), then the same kind of projection as the sound's, to 512 numbers of unit length.

use std::path::Path;

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::tanh;
use burn::tensor::{Bytes, DType, Device, Tensor};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleAdapter, ModuleSnapshot};

use crate::sound_encoder::Projection;
use crate::text_encoder::{Pooling, Positions, TextEncoder, TextEncoderConfig};
use crate::{Bpe, Error, NoParamIds};

/// The RoBERTa encoder's shape, as the published `config.json` gives it.
pub fn config() -> TextEncoderConfig {
    TextEncoderConfig {
        vocab_size: 50_265,
        hidden_size: 768,
        layers: 12,
        heads: 12,
        intermediate_size: 3072,
        max_positions: 514,
        type_vocab_size: 1,
        layer_norm_eps: 1e-12,
        padding_id: 1,
        positions: Positions::Roberta,
        pooling: Pooling::Cls,
        query_prefix: "",
        passage_prefix: "",
    }
}

/// LAION CLAP's text encoder, its pooler and its projection.
#[derive(Module, Debug)]
pub struct DescriptionEncoder {
    encoder: TextEncoder,
    pooler: Linear,
    projection: Projection,
}

impl DescriptionEncoder {
    /// The encoder with random weights, to load published weights into.
    pub fn init(device: &Device) -> Self {
        let config = config();
        Self {
            encoder: config.init(device),
            pooler: LinearConfig::new(config.hidden_size, config.hidden_size).init(device),
            projection: Projection::init(config.hidden_size, device),
        }
    }

    /// Loads a Burnpack file of the encoder's weights.
    ///
    /// # Errors
    ///
    /// The file isn't a Burnpack file, or its weights don't fit the encoder.
    pub fn load(burnpack: Vec<u8>, device: &Device) -> Result<Self, Error> {
        let mut model = Self::init(device);
        let mut store = BurnpackStore::from_bytes(Some(Bytes::from_bytes_vec(burnpack)))
            .with_from_adapter(FloatCastAdapter::to(DType::F32));
        let applied = model
            .load_from(&mut store)
            .map_err(|e| Error::Weights(e.to_string()))?;
        if !applied.errors.is_empty() || !applied.missing.is_empty() || !applied.unused.is_empty() {
            return Err(Error::Weights(applied.to_string()));
        }
        Ok(model)
    }

    /// Writes the weights to `path` as a Burnpack file, at 32 bits.
    ///
    /// # Errors
    ///
    /// The file can't be written.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let mut store = BurnpackStore::from_file(path)
            .auto_extension(false)
            .with_to_adapter(FloatCastAdapter::to(DType::F32).chain(NoParamIds));
        self.save_into(&mut store)
            .map_err(|e| Error::Weights(format!("{} can't be written: {e}", path.display())))
    }

    /// The ids the encoder reads for `text`: its tokens between the start and end tokens.
    ///
    /// # Errors
    ///
    /// The tokenizer has no start or end token, gives up on the text, or the text has more
    /// tokens than the encoder has positions for.
    pub fn ids(bpe: &Bpe, text: &str) -> Result<Vec<u32>, Error> {
        let (Some(start), Some(end)) = (bpe.special("<s>"), bpe.special("</s>")) else {
            return Err(Error::Tokens("the tokenizer has no <s> or </s>".to_owned()));
        };
        let mut ids = vec![start];
        ids.extend(bpe.ids(text)?);
        ids.push(end);
        let longest = config().longest();
        if ids.len() > longest {
            return Err(Error::Input(format!(
                "a description of {} tokens; the encoder reads {longest} at most",
                ids.len()
            )));
        }
        Ok(ids)
    }

    /// RoBERTa's pooled vector for each text given as ids (from [`DescriptionEncoder::ids`]),
    /// `[batch, 768]`; none when there are no texts or every one is empty.
    pub fn pooled(&self, texts: &[Vec<u32>], device: &Device) -> Option<Tensor<2>> {
        let states = self.encoder.states_of_texts(texts, device)?;
        let [batch, _, width] = states.dims();
        let first = states.slice([0..batch, 0..1]).reshape([batch, width]);
        Some(tanh(self.pooler.forward(first)))
    }

    /// The embedding of each text given as ids, in the order given: 512 numbers of unit
    /// length, comparable with [`crate::SoundEncoder::embed`]'s.
    ///
    /// # Errors
    ///
    /// The embeddings can't be read back from the device.
    pub fn encode(&self, texts: &[Vec<u32>], device: &Device) -> Result<Vec<Vec<f32>>, Error> {
        let Some(pooled) = self.pooled(texts, device) else {
            return Ok(vec![Vec::new(); texts.len()]);
        };
        let embeddings = self.projection.forward(pooled);
        let width = embeddings.dims()[1];
        let values = embeddings
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Output(format!("{e:?}")))?;
        Ok(values.chunks(width).map(<[f32]>::to_vec).collect())
    }
}

#[cfg(test)]
mod tests;
