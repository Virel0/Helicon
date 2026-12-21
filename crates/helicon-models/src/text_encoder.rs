//! A text encoder of the BERT family (BERT and XLM-RoBERTa): text, as token ids, into one
//! vector of unit length, so texts that mean alike lie close together whatever their words.
//!
//! The layers are those the published models use, so their weights load as they are: token,
//! position and type embeddings summed and normalised, then layers of self-attention and a
//! feed-forward step, each added back to its input and normalised (post-norm, exact GELU). The
//! vector is the first token's (CLS pooling) or the average of every token's (mean pooling), as
//! the model was trained, scaled to unit length.
//!
//! [`TextEncoderConfig`] has a preset for each model Helicon may publish:
//! [`TextEncoderConfig::granite_107m_multilingual`] and
//! [`TextEncoderConfig::e5_small_multilingual`].

use std::path::Path;

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{AllocationProperty, Bytes, DType, Device, Int, Tensor, TensorData};
use burn_store::burn_pack::Tensor as PackTensor;
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleAdapter, ModuleContext, ModuleSnapshot};

use crate::{Error, NoParamIds};

/// How a model numbers positions in a text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Positions {
    /// BERT's: from 0.
    Bert,
    /// XLM-RoBERTa's: from the padding id plus one, padding itself at the padding id.
    Roberta,
}

/// How a model turns its tokens' vectors into the text's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    /// The first token's vector.
    Cls,
    /// The average of every token's.
    Mean,
}

/// A text encoder's shape, as its published `config.json` gives it, and how it's used.
#[derive(Debug, Clone, PartialEq)]
pub struct TextEncoderConfig {
    /// Distinct token ids.
    pub vocab_size: usize,
    /// The width of every vector inside the model, and of the one it gives.
    pub hidden_size: usize,
    /// Layers of attention and feed-forward.
    pub layers: usize,
    /// Attention heads per layer.
    pub heads: usize,
    /// The width of each feed-forward step.
    pub intermediate_size: usize,
    /// Positions the model has embeddings for.
    pub max_positions: usize,
    /// Token types the model has embeddings for; every text here is type 0.
    pub type_vocab_size: usize,
    /// The layer norms' epsilon.
    pub layer_norm_eps: f64,
    /// The id of the padding token.
    pub padding_id: u32,
    /// How positions are numbered.
    pub positions: Positions,
    /// How tokens' vectors become the text's.
    pub pooling: Pooling,
    /// Put before a search phrase, as the model was trained.
    pub query_prefix: &'static str,
    /// Put before a text that is searched, as the model was trained.
    pub passage_prefix: &'static str,
}

impl TextEncoderConfig {
    /// IBM's Granite Embedding 107M Multilingual (Apache-2.0): XLM-RoBERTa, 6 layers, 384 wide,
    /// CLS pooling, no prefixes.
    pub fn granite_107m_multilingual() -> Self {
        Self {
            vocab_size: 250_002,
            hidden_size: 384,
            layers: 6,
            heads: 12,
            intermediate_size: 1536,
            max_positions: 514,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            padding_id: 1,
            positions: Positions::Roberta,
            pooling: Pooling::Cls,
            query_prefix: "",
            passage_prefix: "",
        }
    }

    /// multilingual-e5-small (MIT): BERT, 12 layers, 384 wide, mean pooling, with the `query: `
    /// and `passage: ` prefixes it was trained with.
    pub fn e5_small_multilingual() -> Self {
        Self {
            vocab_size: 250_037,
            hidden_size: 384,
            layers: 12,
            heads: 12,
            intermediate_size: 1536,
            max_positions: 512,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            padding_id: 0,
            positions: Positions::Bert,
            pooling: Pooling::Mean,
            query_prefix: "query: ",
            passage_prefix: "passage: ",
        }
    }

    /// The most tokens a text may have, its start and end tokens included.
    pub fn longest(&self) -> usize {
        match self.positions {
            Positions::Bert => self.max_positions,
            Positions::Roberta => self
                .max_positions
                .saturating_sub(self.padding_id as usize + 1),
        }
    }

    /// A model of this shape with random weights, to load published weights into.
    pub fn init(&self, device: &Device) -> TextEncoder {
        let norm = || {
            LayerNormConfig::new(self.hidden_size)
                .with_epsilon(self.layer_norm_eps)
                .init(device)
        };
        let linear = |from, to| LinearConfig::new(from, to).init(device);
        let width = self.hidden_size;
        TextEncoder {
            embeddings: Embeddings {
                word: EmbeddingConfig::new(self.vocab_size, width).init(device),
                position: EmbeddingConfig::new(self.max_positions, width).init(device),
                token_type: EmbeddingConfig::new(self.type_vocab_size, width).init(device),
                norm: norm(),
            },
            layers: (0..self.layers)
                .map(|_| Layer {
                    query: linear(width, width),
                    key: linear(width, width),
                    value: linear(width, width),
                    attention_out: linear(width, width),
                    attention_norm: norm(),
                    intermediate: linear(width, self.intermediate_size),
                    output: linear(self.intermediate_size, width),
                    output_norm: norm(),
                })
                .collect(),
            heads: self.heads,
            padding_id: self.padding_id as usize,
            roberta_positions: self.positions == Positions::Roberta,
            cls_pooling: self.pooling == Pooling::Cls,
        }
    }

    /// A model of this shape with the weights in `burnpack`, a file Helicon published. A token
    /// table stored at 16-bit precision, as published files store it, is held at 16-bit;
    /// every other weight is held at 32-bit.
    ///
    /// # Errors
    ///
    /// When `burnpack` isn't a Burnpack, or its weights don't fit this shape exactly: a weight
    /// missing, one left over, or one of the wrong size.
    pub fn load(&self, burnpack: Vec<u8>, device: &Device) -> Result<TextEncoder, Error> {
        let mut model = self.init(device);
        // Shared, the token table is used where it was read instead of being copied beside it.
        let shared = Bytes::from_shared(burnpack.into(), AllocationProperty::Other);
        let mut store = BurnpackStore::from_bytes(Some(shared)).with_from_adapter(Precisions);
        let applied = model
            .load_from(&mut store)
            .map_err(|e| Error::Weights(e.to_string()))?;
        if !applied.errors.is_empty() || !applied.missing.is_empty() || !applied.unused.is_empty() {
            return Err(Error::Weights(applied.to_string()));
        }
        Ok(model)
    }
}

/// The token table: nine tenths of a text encoder's weights, only ever looked up, never
/// multiplied. Held at the 16-bit precision it is published in rather than widened, it takes
/// half the memory and gives exactly the vectors the file holds.
const TOKEN_TABLE: &str = "embeddings.word.weight";

/// Keeps a 16-bit token table as it is and reads every other weight as 32-bit floats.
#[derive(Clone)]
struct Precisions;

impl ModuleAdapter for Precisions {
    fn adapt(&self, tensor: PackTensor, ctx: ModuleContext<'_>) -> PackTensor {
        if tensor.name == TOKEN_TABLE && tensor.dtype == DType::F16 {
            return tensor;
        }
        FloatCastAdapter::to(DType::F32).adapt(tensor, ctx)
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// Token, position and type embeddings, summed and normalised.
#[derive(Module, Debug)]
pub struct Embeddings {
    word: Embedding,
    position: Embedding,
    token_type: Embedding,
    norm: LayerNorm,
}

/// One layer: self-attention, then a feed-forward step, each added back and normalised.
#[derive(Module, Debug)]
pub struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    attention_out: Linear,
    attention_norm: LayerNorm,
    intermediate: Linear,
    output: Linear,
    output_norm: LayerNorm,
}

/// A text encoder with its weights.
#[derive(Module, Debug)]
pub struct TextEncoder {
    embeddings: Embeddings,
    layers: Vec<Layer>,
    heads: usize,
    padding_id: usize,
    roberta_positions: bool,
    cls_pooling: bool,
}

impl TextEncoder {
    /// One unit-length vector for each text, given as token ids (from [`crate::Tokens`]), in
    /// the order given. Texts of different lengths may share a batch: padding changes nothing.
    ///
    /// # Errors
    ///
    /// When the vectors can't be read back from the device.
    pub fn encode(&self, texts: &[Vec<u32>], device: &Device) -> Result<Vec<Vec<f32>>, Error> {
        let batch = texts.len();
        let Some(vectors) = self.forward_texts(texts, device) else {
            return Ok(vec![Vec::new(); batch]);
        };
        let width = vectors.dims()[1];
        let values = vectors
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Output(format!("{e:?}")))?;
        Ok(values.chunks(width).map(<[f32]>::to_vec).collect())
    }

    /// The texts' vectors, `[batch, hidden]`, as a tensor that training can differentiate;
    /// none when there are no texts or every one is empty.
    pub fn forward_texts(&self, texts: &[Vec<u32>], device: &Device) -> Option<Tensor<2>> {
        let (ids, positions, mask) = self.inputs(texts, device)?;
        Some(self.forward(ids, positions, mask))
    }

    /// Every token's vector from the last layer for each text, `[batch, tokens, hidden]`,
    /// shorter texts padded at the end; none when there are no texts or every one is empty.
    pub fn states_of_texts(&self, texts: &[Vec<u32>], device: &Device) -> Option<Tensor<3>> {
        let (ids, positions, mask) = self.inputs(texts, device)?;
        Some(self.states(ids, positions, mask))
    }

    /// The texts' padded ids, positions and mask, as [`TextEncoder::forward`] takes them.
    fn inputs(
        &self,
        texts: &[Vec<u32>],
        device: &Device,
    ) -> Option<(Tensor<2, Int>, Tensor<2, Int>, Tensor<2>)> {
        let batch = texts.len();
        let longest = texts.iter().map(Vec::len).max().unwrap_or(0);
        if batch == 0 || longest == 0 {
            return None;
        }
        let padded = Padded::new(texts, longest, self.padding_id, self.roberta_positions);
        let shape = [batch, longest];
        let ids = Tensor::<2, Int>::from_data(TensorData::new(padded.ids, shape), device);
        let positions =
            Tensor::<2, Int>::from_data(TensorData::new(padded.positions, shape), device);
        let mask = Tensor::<2>::from_data(TensorData::new(padded.mask, shape), device);
        Some((ids, positions, mask))
    }

    /// The same model with its token table frozen: training leaves the table as it is and
    /// changes only the layers above it. The table is nine tenths of the weights and holds
    /// every language's tokens, most of which training data never shows.
    #[must_use]
    pub fn freeze_token_table(mut self) -> Self {
        self.embeddings.word = self.embeddings.word.freeze();
        self
    }

    /// Writes the model to `path` as Helicon publishes it: a Burnpack of 16-bit weights,
    /// without the random parameter ids only training uses, so the same weights always give
    /// the same bytes.
    ///
    /// # Errors
    ///
    /// When the file can't be written.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let mut store = BurnpackStore::from_file(path)
            .auto_extension(false)
            .with_to_adapter(FloatCastAdapter::to(DType::F16).chain(NoParamIds));
        self.save_into(&mut store)
            .map_err(|e| Error::Weights(format!("{} can't be written: {e}", path.display())))
    }

    /// The texts' vectors, `[batch, hidden]`, from their padded ids, positions and mask (1 for
    /// a token, 0 for padding), each `[batch, tokens]`.
    pub fn forward(
        &self,
        ids: Tensor<2, Int>,
        positions: Tensor<2, Int>,
        mask: Tensor<2>,
    ) -> Tensor<2> {
        let batch = ids.dims()[0];
        let x = self.states(ids, positions, mask.clone());
        let pooled = if self.cls_pooling {
            let width = x.dims()[2];
            x.slice([0..batch, 0..1]).reshape([batch, width])
        } else {
            let weights = mask.unsqueeze_dim::<3>(2);
            let summed = (x * weights.clone()).sum_dim(1);
            let width = summed.dims()[2];
            let counted = weights.sum_dim(1).clamp_min(1.0);
            (summed / counted).reshape([batch, width])
        };
        let length = pooled
            .clone()
            .powi_scalar(2)
            .sum_dim(1)
            .sqrt()
            .clamp_min(1.0e-12);
        pooled / length
    }

    /// Every token's vector from the last layer, `[batch, tokens, hidden]`, from the texts'
    /// padded ids, positions and mask, as [`TextEncoder::forward`] takes them.
    pub fn states(
        &self,
        ids: Tensor<2, Int>,
        positions: Tensor<2, Int>,
        mask: Tensor<2>,
    ) -> Tensor<3> {
        let [batch, tokens] = ids.dims();
        let types = Tensor::<2, Int>::zeros([batch, tokens], &ids.device());
        let e = &self.embeddings;
        let mut x = e.norm.forward(
            e.word.forward(ids).cast(DType::F32)
                + e.position.forward(positions)
                + e.token_type.forward(types),
        );
        // Padding is left out of attention: a large negative score before the softmax.
        let blocked = mask
            .clone()
            .sub_scalar(1.0)
            .mul_scalar(1.0e9)
            .reshape([batch, 1, 1, tokens]);
        for layer in &self.layers {
            x = layer.forward(x, blocked.clone(), self.heads);
        }
        x
    }
}

impl Layer {
    /// The layer on `x`, `[batch, tokens, hidden]`, with `blocked` added to attention scores.
    fn forward(&self, x: Tensor<3>, blocked: Tensor<4>, heads: usize) -> Tensor<3> {
        let [batch, tokens, width] = x.dims();
        let head = width / heads;
        let split = |t: Tensor<3>| t.reshape([batch, tokens, heads, head]).swap_dims(1, 2);
        let query = split(self.query.forward(x.clone()));
        let key = split(self.key.forward(x.clone()));
        let value = split(self.value.forward(x.clone()));
        #[allow(clippy::cast_precision_loss, reason = "a head is a few dozen wide")]
        let scale = (head as f64).sqrt();
        let scores = query.matmul(key.swap_dims(2, 3)).div_scalar(scale) + blocked;
        let context = softmax(scores, 3)
            .matmul(value)
            .swap_dims(1, 2)
            .reshape([batch, tokens, width]);
        let x = self
            .attention_norm
            .forward(self.attention_out.forward(context) + x);
        let fed = self
            .output
            .forward(gelu(self.intermediate.forward(x.clone())));
        self.output_norm.forward(fed + x)
    }
}

/// Texts padded to one length, with their positions and mask, row after row.
struct Padded {
    ids: Vec<i64>,
    positions: Vec<i64>,
    mask: Vec<f32>,
}

impl Padded {
    fn new(texts: &[Vec<u32>], longest: usize, padding_id: usize, roberta: bool) -> Self {
        let cells = texts.len() * longest;
        let mut padded = Self {
            ids: Vec::with_capacity(cells),
            positions: Vec::with_capacity(cells),
            mask: Vec::with_capacity(cells),
        };
        let pad = i64::try_from(padding_id).unwrap_or(0);
        for text in texts {
            for at in 0..longest {
                let token = text.get(at);
                let at = i64::try_from(at).unwrap_or(i64::MAX);
                padded.ids.push(token.map_or(pad, |&id| i64::from(id)));
                padded.mask.push(if token.is_some() { 1.0 } else { 0.0 });
                padded.positions.push(match (roberta, token) {
                    (true, Some(_)) => pad + 1 + at,
                    (true, None) => pad,
                    (false, _) => at,
                });
            }
        }
        padded
    }
}

#[cfg(test)]
mod tests;
