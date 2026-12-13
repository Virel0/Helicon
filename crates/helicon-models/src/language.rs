//! A small language model: Qwen3, decoder-only, reading and writing the tokens of
//! [`crate::Bpe`].
//!
//! The layers are those the published model uses, so its weights load as they are. Each token's
//! embedding passes through layers of causal self-attention and a SwiGLU feed-forward step,
//! each with RMS normalisation before it and its input added back after. Attention has fewer
//! key and value heads than query heads, each serving a group of query heads in turn; queries
//! and keys are normalised per head, then turned by their positions (rotary positions, the
//! halves of each head rotated together). The last normalised output scores the next token
//! against the token table, which the embeddings share.
//!
//! [`LanguageModel::generate`] writes greedily, one token at a time. The keys and values of the
//! tokens read so far are kept from step to step ([`Cache`]), so a step reads only the new
//! token.

use std::path::Path;

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::tensor::activation::{silu, softmax};
use burn::tensor::{Bytes, DType, Device, Int, Tensor, TensorData};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleAdapter, ModuleSnapshot};

use crate::{Error, NoParamIds};

/// A language model's shape, as its published `config.json` gives it.
#[derive(Debug, Clone, PartialEq)]
pub struct LanguageModelConfig {
    /// Distinct tokens.
    pub vocab_size: usize,
    /// The width of the vectors between layers.
    pub width: usize,
    /// Layers.
    pub layers: usize,
    /// Query heads in each layer.
    pub heads: usize,
    /// Key and value heads in each layer, each serving `heads / kv_heads` query heads.
    pub kv_heads: usize,
    /// The width of each head.
    pub head_width: usize,
    /// The width of each feed-forward step.
    pub feed_forward: usize,
    /// The base of the rotary positions' angles.
    pub rope_theta: f64,
    /// The RMS norms' epsilon.
    pub norm_epsilon: f64,
    /// The most tokens read and written together.
    pub positions: usize,
}

impl LanguageModelConfig {
    /// Qwen3 0.6B (Apache-2.0): 28 layers, 1,024 wide, 16 query and 8 key and value heads of
    /// 128, about 600M parameters.
    pub fn qwen3_0_6b() -> Self {
        Self {
            vocab_size: 151_936,
            width: 1024,
            layers: 28,
            heads: 16,
            kv_heads: 8,
            head_width: 128,
            feed_forward: 3072,
            rope_theta: 1_000_000.0,
            norm_epsilon: 1.0e-6,
            positions: 40_960,
        }
    }

    /// A model of this shape with random weights, to load published weights into.
    pub fn init(&self, device: &Device) -> LanguageModel {
        let linear = |from, to| LinearConfig::new(from, to).with_bias(false).init(device);
        let norm = |width| {
            RmsNormConfig::new(width)
                .with_epsilon(self.norm_epsilon)
                .init(device)
        };
        let layer = || Layer {
            self_attn: Attention {
                q_proj: linear(self.width, self.heads * self.head_width),
                k_proj: linear(self.width, self.kv_heads * self.head_width),
                v_proj: linear(self.width, self.kv_heads * self.head_width),
                o_proj: linear(self.heads * self.head_width, self.width),
                q_norm: norm(self.head_width),
                k_norm: norm(self.head_width),
            },
            mlp: FeedForward {
                gate_proj: linear(self.width, self.feed_forward),
                up_proj: linear(self.width, self.feed_forward),
                down_proj: linear(self.feed_forward, self.width),
            },
            input_layernorm: norm(self.width),
            post_attention_layernorm: norm(self.width),
        };
        LanguageModel {
            embed_tokens: EmbeddingConfig::new(self.vocab_size, self.width).init(device),
            layers: (0..self.layers).map(|_| layer()).collect(),
            norm: norm(self.width),
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_width: self.head_width,
            rope_theta: self.rope_theta,
            positions: self.positions,
        }
    }

    /// The model from a Burnpack, as Helicon publishes it.
    ///
    /// # Errors
    ///
    /// The file can't be read, or a weight is missing, unknown or the wrong shape.
    pub fn load(&self, burnpack: Vec<u8>, device: &Device) -> Result<LanguageModel, Error> {
        let mut model = self.init(device);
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
}

/// Self-attention with grouped keys and values, and per-head norms.
#[derive(Module, Debug)]
pub struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
}

/// The SwiGLU feed-forward step.
#[derive(Module, Debug)]
pub struct FeedForward {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

/// One layer.
#[derive(Module, Debug)]
pub struct Layer {
    self_attn: Attention,
    mlp: FeedForward,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

/// A language model with its weights.
#[derive(Module, Debug)]
pub struct LanguageModel {
    embed_tokens: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    heads: usize,
    kv_heads: usize,
    head_width: usize,
    rope_theta: f64,
    positions: usize,
}

/// The keys and values of the tokens read so far, layer by layer.
#[derive(Debug, Default)]
pub struct Cache {
    layers: Vec<Option<(Tensor<4>, Tensor<4>)>>,
    read: usize,
}

impl Cache {
    /// How many tokens have been read.
    pub fn read(&self) -> usize {
        self.read
    }
}

impl LanguageModel {
    /// The last layer's normalised output for `ids` (`[batch, count]`), read after the tokens
    /// already in `cache`, which keeps their keys and values too.
    pub fn forward(&self, ids: Tensor<2, Int>, cache: &mut Cache) -> Tensor<3> {
        let first = cache.read;
        let count = ids.dims()[1];
        let (cos, sin) = rotations(
            first,
            count,
            self.head_width,
            self.rope_theta,
            &ids.device(),
        );
        let mut x = self.embed_tokens.forward(ids);
        if cache.layers.len() != self.layers.len() {
            cache.layers = self.layers.iter().map(|_| None).collect();
        }
        for (layer, kept) in self.layers.iter().zip(&mut cache.layers) {
            let attended = layer.self_attn.forward(
                layer.input_layernorm.forward(x.clone()),
                kept,
                first,
                (&cos, &sin),
                self,
            );
            x = x + attended;
            x = x.clone() + layer.mlp.forward(layer.post_attention_layernorm.forward(x));
        }
        cache.read += count;
        self.norm.forward(x)
    }

    /// The scores of every token after each position of `hidden` (`[batch, count, width]`).
    pub fn scores(&self, hidden: Tensor<3>) -> Tensor<3> {
        let [batch, count, width] = hidden.dims();
        let table = self.embed_tokens.weight.val().transpose();
        let vocab = table.dims()[1];
        hidden
            .reshape([batch * count, width])
            .matmul(table)
            .reshape([batch, count, vocab])
    }

    /// The tokens written greedily after `prompt`, up to `longest` of them, stopping after any
    /// of `stops` (which is kept).
    ///
    /// # Errors
    ///
    /// The prompt is empty or, with what's written, longer than the model reads; or the scores
    /// can't be read back from the device.
    pub fn generate(
        &self,
        prompt: &[u32],
        longest: usize,
        stops: &[u32],
        device: &Device,
    ) -> Result<Vec<u32>, Error> {
        if prompt.is_empty() || prompt.len() + longest > self.positions {
            return Err(Error::Input(format!(
                "a prompt of {} tokens and {longest} more; from 1 to {} in all are read",
                prompt.len(),
                self.positions
            )));
        }
        let mut written = Vec::new();
        if longest == 0 {
            return Ok(written);
        }
        let mut cache = Cache::default();
        let mut hidden = self.forward(ids_tensor(prompt, device), &mut cache);
        loop {
            let [_, count, width] = hidden.dims();
            let last = hidden.slice([0..1, count - 1..count, 0..width]);
            let next = self
                .scores(last)
                .argmax(2)
                .into_data()
                .convert::<i64>()
                .try_to_vec::<i64>()
                .map_err(|e| Error::Output(format!("{e:?}")))?
                .first()
                .and_then(|&t| u32::try_from(t).ok())
                .ok_or_else(|| Error::Output("no token was scored".to_owned()))?;
            written.push(next);
            if stops.contains(&next) || written.len() == longest {
                break;
            }
            hidden = self.forward(ids_tensor(&[next], device), &mut cache);
        }
        Ok(written)
    }

    /// Writes the model as a Burnpack in bfloat16, the precision it's published in, so the
    /// weights are the publisher's exactly.
    ///
    /// # Errors
    ///
    /// The file can't be written.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let mut store = BurnpackStore::from_file(path)
            .auto_extension(false)
            .with_to_adapter(FloatCastAdapter::to(DType::BF16).chain(NoParamIds));
        self.save_into(&mut store)
            .map_err(|e| Error::Weights(format!("{} can't be written: {e}", path.display())))
    }
}

impl Attention {
    /// Attention over the tokens of `x` (`[batch, count, width]`, normalised) and those whose
    /// keys and values `kept` holds, which then holds these too.
    fn forward(
        &self,
        x: Tensor<3>,
        kept: &mut Option<(Tensor<4>, Tensor<4>)>,
        first: usize,
        (cos, sin): (&Tensor<4>, &Tensor<4>),
        model: &LanguageModel,
    ) -> Tensor<3> {
        let [batch, count, _] = x.dims();
        let head = model.head_width;
        let split =
            |t: Tensor<3>, heads: usize| t.reshape([batch, count, heads, head]).swap_dims(1, 2);
        let q = self
            .q_norm
            .forward(split(self.q_proj.forward(x.clone()), model.heads));
        let k = self
            .k_norm
            .forward(split(self.k_proj.forward(x.clone()), model.kv_heads));
        let v = split(self.v_proj.forward(x), model.kv_heads);
        let q = rotate(q, cos, sin);
        let k = rotate(k, cos, sin);
        let (k, v) = match kept.take() {
            Some((before_k, before_v)) => (
                Tensor::cat(vec![before_k, k], 2),
                Tensor::cat(vec![before_v, v], 2),
            ),
            None => (k, v),
        };
        *kept = Some((k.clone(), v.clone()));
        let length = k.dims()[2];
        let group = model.heads / model.kv_heads.max(1);
        let widen = |t: Tensor<4>| {
            t.unsqueeze_dim::<5>(2)
                .expand([batch, model.kv_heads, group, length, head])
                .reshape([batch, model.heads, length, head])
        };
        #[allow(clippy::cast_precision_loss, reason = "a head is a few hundred wide")]
        let scale = (head as f64).sqrt();
        let mut scores = q.matmul(widen(k).swap_dims(2, 3)).div_scalar(scale);
        if count > 1 {
            let device = scores.device();
            let later: Vec<f32> = (0..count)
                .flat_map(|i| {
                    (0..length).map(move |j| {
                        if j > first + i {
                            f32::NEG_INFINITY
                        } else {
                            0.0
                        }
                    })
                })
                .collect();
            scores = scores
                + Tensor::<2>::from_data(TensorData::new(later, [count, length]), &device)
                    .reshape([1, 1, count, length]);
        }
        let context = softmax(scores, 3)
            .matmul(widen(v))
            .swap_dims(1, 2)
            .reshape([batch, count, model.heads * head]);
        self.o_proj.forward(context)
    }
}

impl FeedForward {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.down_proj
            .forward(silu(self.gate_proj.forward(x.clone())) * self.up_proj.forward(x))
    }
}

/// The cosines and sines turning positions `first..first + count` of heads `head` wide
/// (`[1, 1, count, head]`): angle `position / theta^(2i / head)` for the `i`th of each half's
/// numbers, the same in both halves.
pub(crate) fn rotations(
    first: usize,
    count: usize,
    head: usize,
    theta: f64,
    device: &Device,
) -> (Tensor<4>, Tensor<4>) {
    let half = head / 2;
    let mut cos = Vec::with_capacity(count * head);
    let mut sin = Vec::with_capacity(count * head);
    for position in first..first + count {
        for i in 0..head {
            #[allow(clippy::cast_precision_loss, reason = "positions and widths fit")]
            let angle = position as f64 / theta.powf(2.0 * (i % half.max(1)) as f64 / head as f64);
            #[allow(clippy::cast_possible_truncation, reason = "computed at 32 bits")]
            {
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
    }
    let table = |values: Vec<f32>| {
        Tensor::<2>::from_data(TensorData::new(values, [count, head]), device)
            .reshape([1, 1, count, head])
    };
    (table(cos), table(sin))
}

/// `x` (`[batch, heads, count, head]`) turned by its positions' `cos` and `sin`: each number
/// in the first half paired with the one half a head on.
pub(crate) fn rotate(x: Tensor<4>, cos: &Tensor<4>, sin: &Tensor<4>) -> Tensor<4> {
    let [batch, heads, count, head] = x.dims();
    let half = head / 2;
    let first = x.clone().slice([0..batch, 0..heads, 0..count, 0..half]);
    let second = x.clone().slice([0..batch, 0..heads, 0..count, half..head]);
    let turned = Tensor::cat(vec![second.neg(), first], 3);
    x * cos.clone() + turned * sin.clone()
}

/// `ids` as a batch of one.
fn ids_tensor(ids: &[u32], device: &Device) -> Tensor<2, Int> {
    let values: Vec<i64> = ids.iter().map(|&id| i64::from(id)).collect();
    Tensor::from_data(TensorData::new(values, [1, ids.len()]), device)
}

#[cfg(test)]
mod tests;
