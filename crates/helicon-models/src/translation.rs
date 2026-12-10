//! Translation: a line of text in one language into another, by an OPUS-MT model (Marian, from
//! the University of Helsinki's Language Technology group), one model for each pair of
//! languages, or by m2m100 (from Meta AI), one model for 100 languages.
//!
//! The layers are those the published models use, so their weights load as they are. The
//! encoder reads the text's tokens, their embeddings scaled by the square root of the width
//! with fixed sinusoidal positions added, through layers of self-attention and a feed-forward
//! step. The decoder reads the tokens written so far the same way, through layers of causal
//! self-attention, attention to the encoder's output and the feed-forward step, and scores the
//! next token against the token table it shares with the encoder. The two [`Family`] members
//! differ in where the layers normalise, the feed-forward step's activation, the positions'
//! angles, the token the decoder starts from and a bias on the scores.
//!
//! [`Translator::translate`] decodes greedily, one token at a time; [`text`] turns text into
//! OPUS-MT's tokens and back into text, [`languages`] m2m100's. Each layer's keys and values for the
//! source are computed once, and those for the tokens written are kept from step to step
//! ([`DecoderCache`]), so a step reads only the new token.

use std::path::Path;

use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::{relu, silu, softmax};
use burn::tensor::{Bytes, DType, Device, Int, Tensor, TensorData};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleAdapter, ModuleSnapshot};

use crate::{Error, NoParamIds};

pub mod beams;
pub mod languages;
pub mod text;

pub use beams::Search;

/// The layer norms' epsilon.
const NORM_EPSILON: f64 = 1.0e-5;

/// Which publisher's layers a translation model has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// OPUS-MT (Marian): each step added to its input and then normalised, a SiLU feed-forward
    /// step, a bias on the scores; the decoder starts from padding and never writes it.
    Marian,
    /// m2m100: each step reads its input normalised and is added to it, each stack's output
    /// normalised, a `ReLU` feed-forward step, no bias; the decoder starts from the end token,
    /// and its first token is the language to write in.
    M2m100,
}

/// A translation model's shape, as its published `config.json` gives it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslatorConfig {
    /// Whose layers the model has.
    pub family: Family,
    /// The width of every vector inside the model.
    pub width: usize,
    /// Attention heads in every layer.
    pub heads: usize,
    /// The encoder's layers.
    pub encoder_layers: usize,
    /// The decoder's layers.
    pub decoder_layers: usize,
    /// The width of each feed-forward step.
    pub feed_forward: usize,
    /// Distinct tokens, shared by both languages.
    pub vocab_size: usize,
    /// The most tokens the encoder or the decoder reads.
    pub positions: usize,
    /// The padding token, which an OPUS-MT decoder starts from and never writes.
    pub pad: u32,
    /// The token a text ends with.
    pub end: u32,
}

impl TranslatorConfig {
    /// An OPUS-MT model (Marian, CC-BY-4.0 or Apache-2.0 by pair) with a vocabulary of
    /// `vocab_size` tokens, the last of them padding: 6 encoder and 6 decoder layers, 512 wide,
    /// 8 heads, about 75M parameters.
    pub fn opus_mt(vocab_size: usize) -> Self {
        Self {
            family: Family::Marian,
            width: 512,
            heads: 8,
            encoder_layers: 6,
            decoder_layers: 6,
            feed_forward: 2048,
            vocab_size,
            positions: 512,
            pad: u32::try_from(vocab_size.saturating_sub(1)).unwrap_or(u32::MAX),
            end: 0,
        }
    }

    /// m2m100 418M (MIT): 12 encoder and 12 decoder layers, 1,024 wide, 16 heads, a vocabulary
    /// of 128,112 tokens with a token for each of its 100 languages, about 484M parameters.
    pub fn m2m100_418m() -> Self {
        Self {
            family: Family::M2m100,
            width: 1024,
            heads: 16,
            encoder_layers: 12,
            decoder_layers: 12,
            feed_forward: 4096,
            vocab_size: 128_112,
            positions: 1024,
            pad: 1,
            end: 2,
        }
    }

    /// A model of this shape with random weights, to load published weights into.
    pub fn init(&self, device: &Device) -> Translator {
        let layer = |cross: bool| Layer {
            self_attn: self.attention(device),
            self_attn_layer_norm: self.norm(device),
            encoder_attn: cross.then(|| self.attention(device)),
            encoder_attn_layer_norm: cross.then(|| self.norm(device)),
            fc1: LinearConfig::new(self.width, self.feed_forward).init(device),
            fc2: LinearConfig::new(self.feed_forward, self.width).init(device),
            final_layer_norm: self.norm(device),
        };
        let marian = self.family == Family::Marian;
        Translator {
            shared: EmbeddingConfig::new(self.vocab_size, self.width).init(device),
            final_logits_bias: marian
                .then(|| Param::from_tensor(Tensor::zeros([1, self.vocab_size], device))),
            encoder: Stack {
                layers: (0..self.encoder_layers).map(|_| layer(false)).collect(),
                layer_norm: (!marian).then(|| self.norm(device)),
            },
            decoder: Stack {
                layers: (0..self.decoder_layers).map(|_| layer(true)).collect(),
                layer_norm: (!marian).then(|| self.norm(device)),
            },
            family: self.family,
            heads: self.heads,
            positions: self.positions,
            pad: self.pad,
            end: self.end,
        }
    }

    fn attention(&self, device: &Device) -> Attention {
        let linear = || LinearConfig::new(self.width, self.width).init(device);
        Attention {
            q_proj: linear(),
            k_proj: linear(),
            v_proj: linear(),
            out_proj: linear(),
        }
    }

    fn norm(&self, device: &Device) -> LayerNorm {
        LayerNormConfig::new(self.width)
            .with_epsilon(NORM_EPSILON)
            .init(device)
    }

    /// The model from a Burnpack, as Helicon publishes it.
    ///
    /// # Errors
    ///
    /// The file can't be read, or a weight is missing, unknown or the wrong shape.
    pub fn load(&self, burnpack: Vec<u8>, device: &Device) -> Result<Translator, Error> {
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

/// Self-attention, or attention to the encoder's output.
#[derive(Module, Debug)]
pub struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
}

/// One layer: attention, then (in the decoder) attention to the source, then a feed-forward
/// step, each with its norm.
#[derive(Module, Debug)]
pub struct Layer {
    self_attn: Attention,
    self_attn_layer_norm: LayerNorm,
    encoder_attn: Option<Attention>,
    encoder_attn_layer_norm: Option<LayerNorm>,
    fc1: Linear,
    fc2: Linear,
    final_layer_norm: LayerNorm,
}

/// The encoder's or the decoder's layers, and m2m100's norm of their output.
#[derive(Module, Debug)]
pub struct Stack {
    layers: Vec<Layer>,
    layer_norm: Option<LayerNorm>,
}

/// A translation model.
#[derive(Module, Debug)]
pub struct Translator {
    shared: Embedding,
    final_logits_bias: Option<Param<Tensor<2>>>,
    encoder: Stack,
    decoder: Stack,
    #[module(skip)]
    family: Family,
    heads: usize,
    positions: usize,
    pad: u32,
    end: u32,
}

/// What the decoder keeps between the steps of one translation: each layer's keys and values
/// for the source, computed once, and for the tokens written so far.
#[derive(Debug)]
pub struct DecoderCache {
    layers: Vec<LayerCache>,
    /// The tokens read so far.
    read: usize,
}

/// One decoder layer's keys and values, each `[batch, heads, length, head width]`.
#[derive(Debug)]
struct LayerCache {
    source: Option<(Tensor<4>, Tensor<4>)>,
    tokens: Option<(Tensor<4>, Tensor<4>)>,
}

impl DecoderCache {
    /// Keeps, for each new beam, the tokens' keys and values of the beam at its place in
    /// `beams` (`[new beams]`), as a beam search carries its best continuations on.
    pub fn reorder(&mut self, beams: Tensor<1, Int>) {
        for layer in &mut self.layers {
            if let Some((k, v)) = layer.tokens.take() {
                layer.tokens = Some((k.select(0, beams.clone()), v.select(0, beams.clone())));
            }
        }
    }
}

impl Translator {
    /// The tokens of the translation of `source`, the source text's tokens as
    /// [`text::Text::source_ids`] gives them, by greedy decoding: each step writes the token
    /// scored highest (never padding, for OPUS-MT). It stops at the end token, after `longest`
    /// tokens, or at the decoder's last position. The tokens given back are the translation's
    /// alone, without the token it started from or the end.
    ///
    /// # Errors
    ///
    /// `source` is empty or longer than the encoder reads, or the scores can't be read back
    /// from the device.
    pub fn translate(
        &self,
        source: &[u32],
        longest: usize,
        device: &Device,
    ) -> Result<Vec<u32>, Error> {
        self.greedy(source, None, longest, device)
    }

    /// The tokens of the translation of `source` into the language whose token is `language`,
    /// as [`languages::ManyText`] gives both, by greedy decoding as [`Self::translate`] does,
    /// the first token written being `language`'s. The tokens given back are the translation's
    /// alone, without the language's token.
    ///
    /// # Errors
    ///
    /// As [`Self::translate`].
    pub fn translate_into(
        &self,
        source: &[u32],
        language: u32,
        longest: usize,
        device: &Device,
    ) -> Result<Vec<u32>, Error> {
        let mut written = self.greedy(source, Some(language), longest, device)?;
        if !written.is_empty() {
            written.remove(0);
        }
        Ok(written)
    }

    /// Greedy decoding, the first token written being `first` if it's given.
    fn greedy(
        &self,
        source: &[u32],
        first: Option<u32>,
        longest: usize,
        device: &Device,
    ) -> Result<Vec<u32>, Error> {
        self.check_source(source)?;
        let encoded = self.encode(ids_tensor(source, device));
        let table = self.shared.weight.val().transpose();
        let [width, vocab] = table.dims();
        let barred: Vec<f32> = (0..vocab)
            .map(|id| {
                if self.family == Family::Marian && u32::try_from(id).is_ok_and(|id| id == self.pad)
                {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect();
        let mut barred = Tensor::<2>::from_data(TensorData::new(barred, [1, vocab]), device);
        if let Some(bias) = &self.final_logits_bias {
            barred = barred + bias.val();
        }
        let mut cache = self.start_decoding(encoded);
        let mut written = Vec::new();
        let mut last = self.start();
        let room = self.positions.saturating_sub(1).min(longest);
        for step in 0..room {
            let hidden = self
                .decode_next(ids_tensor(&[last], device), &mut cache)
                .reshape([1, width]);
            let next = match first {
                Some(token) if step == 0 => token,
                _ => {
                    let scores = hidden.matmul(table.clone()) + barred.clone();
                    let next = scores
                        .argmax(1)
                        .into_data()
                        .convert::<i64>()
                        .try_to_vec::<i64>()
                        .map_err(|e| Error::Output(format!("{e:?}")))?;
                    next.first()
                        .and_then(|&t| u32::try_from(t).ok())
                        .unwrap_or(self.end)
                }
            };
            if next == self.end {
                break;
            }
            written.push(next);
            last = next;
        }
        Ok(written)
    }

    /// The token the decoder starts from: padding for OPUS-MT, the end token for m2m100.
    fn start(&self) -> u32 {
        match self.family {
            Family::Marian => self.pad,
            Family::M2m100 => self.end,
        }
    }

    /// One step of a layer, `step`, with its `norm`: OPUS-MT adds the step to its input and
    /// normalises the sum, m2m100 normalises the input for the step and adds the step to it.
    fn sublayer(
        &self,
        norm: &LayerNorm,
        x: Tensor<3>,
        step: impl FnOnce(Tensor<3>) -> Tensor<3>,
    ) -> Tensor<3> {
        match self.family {
            Family::Marian => norm.forward(x.clone() + step(x)),
            Family::M2m100 => x.clone() + step(norm.forward(x)),
        }
    }

    /// Refuses a source the encoder can't read: empty, or longer than its positions.
    fn check_source(&self, source: &[u32]) -> Result<(), Error> {
        if source.is_empty() || source.len() > self.positions {
            return Err(Error::Input(format!(
                "{} source tokens; from 1 to {} are read",
                source.len(),
                self.positions
            )));
        }
        Ok(())
    }

    /// The token embeddings of `ids` (`[batch, tokens]`) scaled, with the positions from
    /// `first` on added.
    fn embed(&self, ids: Tensor<2, Int>, first: usize) -> Tensor<3> {
        let [batch, count] = ids.dims();
        let device = ids.device();
        let width = self.shared.weight.dims()[1];
        #[allow(clippy::cast_precision_loss, reason = "a width is a few hundred")]
        let scale = (width as f64).sqrt();
        let positions = match self.family {
            Family::Marian => positions(first, count, width, &device),
            Family::M2m100 => many_positions(first, count, width, &device),
        }
        .expand([batch, count, width]);
        self.shared.forward(ids).mul_scalar(scale) + positions
    }

    /// The encoder's output for `ids` (`[batch, tokens]`, none of them padding):
    /// `[batch, tokens, width]`.
    pub fn encode(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        let mut x = self.embed(ids, 0);
        for layer in &self.encoder.layers {
            x = self.sublayer(&layer.self_attn_layer_norm, x, |h| {
                layer.self_attn.forward(h.clone(), h, false, self.heads)
            });
            x = self.sublayer(&layer.final_layer_norm, x, |h| {
                layer.feed_forward(h, self.family)
            });
        }
        finish(&self.encoder, x)
    }

    /// The decoder's output for every token of `ids` (`[batch, tokens]`, starting with
    /// the token decoding starts from), reading `encoded`, the encoder's output:
    /// `[batch, tokens, width]`.
    pub fn decode(&self, ids: Tensor<2, Int>, encoded: Tensor<3>) -> Tensor<3> {
        let mut x = self.embed(ids, 0);
        for layer in &self.decoder.layers {
            x = self.sublayer(&layer.self_attn_layer_norm, x, |h| {
                layer.self_attn.forward(h.clone(), h, true, self.heads)
            });
            if let (Some(attention), Some(norm)) =
                (&layer.encoder_attn, &layer.encoder_attn_layer_norm)
            {
                x = self.sublayer(norm, x, |h| {
                    attention.forward(h, encoded.clone(), false, self.heads)
                });
            }
            x = self.sublayer(&layer.final_layer_norm, x, |h| {
                layer.feed_forward(h, self.family)
            });
        }
        finish(&self.decoder, x)
    }

    /// The scores of every token after each of the decoder's outputs `hidden`
    /// (`[batch, tokens, width]`): `[batch, tokens, vocabulary]`.
    pub fn scores(&self, hidden: Tensor<3>) -> Tensor<3> {
        let [batch, count, width] = hidden.dims();
        let table = self.shared.weight.val().transpose();
        let vocab = table.dims()[1];
        let mut scores = hidden.reshape([batch * count, width]).matmul(table);
        if let Some(bias) = &self.final_logits_bias {
            scores = scores + bias.val();
        }
        scores.reshape([batch, count, vocab])
    }

    /// Starts decoding `encoded`, the encoder's output: each decoder layer's keys and values
    /// for it, computed once for every step.
    pub fn start_decoding(&self, encoded: Tensor<3>) -> DecoderCache {
        let layers = self
            .decoder
            .layers
            .iter()
            .map(|layer| LayerCache {
                source: layer
                    .encoder_attn
                    .as_ref()
                    .map(|attention| attention.keys_values(encoded.clone(), self.heads)),
                tokens: None,
            })
            .collect();
        DecoderCache { layers, read: 0 }
    }

    /// The decoder's output for each of `ids` (`[batch, tokens]`), the tokens after those
    /// `cache` has read, which it then holds too: what [`Self::decode`] gives for them reading
    /// every token so far, without reading the earlier ones again.
    pub fn decode_next(&self, ids: Tensor<2, Int>, cache: &mut DecoderCache) -> Tensor<3> {
        let first = cache.read;
        let count = ids.dims()[1];
        let mut x = self.embed(ids, first);
        for (layer, layer_cache) in self.decoder.layers.iter().zip(&mut cache.layers) {
            x = self.sublayer(&layer.self_attn_layer_norm, x, |h| {
                let (k, v) = layer.self_attn.keys_values(h.clone(), self.heads);
                let (k, v) = match layer_cache.tokens.take() {
                    Some((before_k, before_v)) => (
                        Tensor::cat(vec![before_k, k], 2),
                        Tensor::cat(vec![before_v, v], 2),
                    ),
                    None => (k, v),
                };
                layer_cache.tokens = Some((k.clone(), v.clone()));
                layer.self_attn.attend(h, k, v, Some(first), self.heads)
            });
            if let (Some(attention), Some(norm), Some((k, v))) = (
                &layer.encoder_attn,
                &layer.encoder_attn_layer_norm,
                &layer_cache.source,
            ) {
                x = self.sublayer(norm, x, |h| {
                    attention.attend(h, k.clone(), v.clone(), None, self.heads)
                });
            }
            x = self.sublayer(&layer.final_layer_norm, x, |h| {
                layer.feed_forward(h, self.family)
            });
        }
        cache.read += count;
        finish(&self.decoder, x)
    }

    /// Writes the model as a Burnpack: OPUS-MT at full precision, m2m100 at 16 bits. Either is
    /// read back at 32 bits. For OPUS-MT, rounding to 16 bits flips near-ties (a greedy choice
    /// the publisher's model makes by 0.0005 in log-probability goes the other way); m2m100's
    /// translations of the test texts are all the publisher's at 16 bits, and its file halves to
    /// under 1 GB.
    ///
    /// # Errors
    ///
    /// The file can't be written.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let precision = match self.family {
            Family::Marian => DType::F32,
            Family::M2m100 => DType::F16,
        };
        let mut store = BurnpackStore::from_file(path)
            .auto_extension(false)
            .with_to_adapter(FloatCastAdapter::to(precision).chain(NoParamIds));
        self.save_into(&mut store)
            .map_err(|e| Error::Weights(format!("{} can't be written: {e}", path.display())))
    }
}

/// A stack's output: normalised for m2m100, as it is for OPUS-MT.
fn finish(stack: &Stack, x: Tensor<3>) -> Tensor<3> {
    match &stack.layer_norm {
        Some(norm) => norm.forward(x),
        None => x,
    }
}

/// `ids` as a batch of one: `[1, tokens]`.
fn ids_tensor(ids: &[u32], device: &Device) -> Tensor<2, Int> {
    let values: Vec<i64> = ids.iter().map(|&id| i64::from(id)).collect();
    Tensor::from_data(TensorData::new(values, [1, ids.len()]), device)
}

/// The fixed sinusoidal positions `first` to `first + count`, `[1, count, width]`: the sines
/// of each position's angles in the first half of the width, their cosines in the second, the
/// angles falling by powers of 10,000 across the half, as Marian's models were trained.
pub fn positions(first: usize, count: usize, width: usize, device: &Device) -> Tensor<3> {
    let half = width / 2;
    let mut values = vec![0.0_f32; count * width];
    for (row, chunk) in values.chunks_mut(width.max(1)).enumerate() {
        #[allow(
            clippy::cast_precision_loss,
            reason = "positions and widths are a few hundred"
        )]
        let position = (first + row) as f64;
        let (sines, cosines) = chunk.split_at_mut(half.min(chunk.len()));
        for (i, (sine, cosine)) in sines.iter_mut().zip(cosines.iter_mut()).enumerate() {
            #[allow(clippy::cast_precision_loss, reason = "widths are a few hundred")]
            let angle = position / 10_000_f64.powf((2 * i) as f64 / width as f64);
            #[allow(clippy::cast_possible_truncation, reason = "stored as 32-bit floats")]
            {
                *sine = angle.sin() as f32;
                *cosine = angle.cos() as f32;
            }
        }
    }
    Tensor::<2>::from_data(TensorData::new(values, [count, width]), device)
        .reshape([1, count, width])
}

/// m2m100's fixed sinusoidal positions for the tokens `first` to `first + count`,
/// `[1, count, width]`: the sines of each position's angles in the first half of the width,
/// their cosines in the second, the angles falling by powers of 10,000 from the first to the
/// last of the half, as fairseq numbers them (the first token is position 2) and computes them
/// (in 32 bits).
pub fn many_positions(first: usize, count: usize, width: usize, device: &Device) -> Tensor<3> {
    /// The position of the first token.
    const OFFSET: usize = 2;
    let half = width / 2;
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "widths are a few hundred, stored as 32-bit floats as the publisher computes them"
    )]
    let step = (10_000_f64.ln() / (half.saturating_sub(1).max(1)) as f64) as f32;
    #[allow(clippy::cast_precision_loss, reason = "widths are a few hundred")]
    let rates: Vec<f32> = (0..half).map(|i| (i as f32 * -step).exp()).collect();
    let mut values = vec![0.0_f32; count * width];
    for (row, chunk) in values.chunks_mut(width.max(1)).enumerate() {
        #[allow(clippy::cast_precision_loss, reason = "positions are a few hundred")]
        let position = (first + row + OFFSET) as f32;
        let (sines, cosines) = chunk.split_at_mut(half.min(chunk.len()));
        for ((sine, cosine), rate) in sines.iter_mut().zip(cosines.iter_mut()).zip(&rates) {
            let angle = position * rate;
            *sine = angle.sin();
            *cosine = angle.cos();
        }
    }
    Tensor::<2>::from_data(TensorData::new(values, [count, width]), device)
        .reshape([1, count, width])
}

impl Layer {
    /// The feed-forward step: SiLU for OPUS-MT, `ReLU` for m2m100.
    fn feed_forward(&self, x: Tensor<3>, family: Family) -> Tensor<3> {
        let hidden = self.fc1.forward(x);
        let hidden = match family {
            Family::Marian => silu(hidden),
            Family::M2m100 => relu(hidden),
        };
        self.fc2.forward(hidden)
    }
}

impl Attention {
    /// `queries` attending to `keys` (themselves, or the source).
    fn forward(
        &self,
        queries: Tensor<3>,
        keys: Tensor<3>,
        causal: bool,
        heads: usize,
    ) -> Tensor<3> {
        let (k, v) = self.keys_values(keys, heads);
        self.attend(queries, k, v, causal.then_some(0), heads)
    }

    /// The keys and values for `keys` (`[batch, length, width]`), split into heads:
    /// `[batch, heads, length, head width]` each.
    fn keys_values(&self, keys: Tensor<3>, heads: usize) -> (Tensor<4>, Tensor<4>) {
        let [batch, length, width] = keys.dims();
        let split = |t: Tensor<3>| {
            t.reshape([batch, length, heads, width / heads])
                .swap_dims(1, 2)
        };
        (
            split(self.k_proj.forward(keys.clone())),
            split(self.v_proj.forward(keys)),
        )
    }

    /// `queries` attending to keys and values already split into heads. With `causal`, the
    /// first query sits at that position among the keys, and no query reads a key after its
    /// own.
    fn attend(
        &self,
        queries: Tensor<3>,
        k: Tensor<4>,
        v: Tensor<4>,
        causal: Option<usize>,
        heads: usize,
    ) -> Tensor<3> {
        let [batch, count, width] = queries.dims();
        let length = k.dims()[2];
        let head = width / heads;
        let q = self
            .q_proj
            .forward(queries)
            .reshape([batch, count, heads, head])
            .swap_dims(1, 2);
        #[allow(clippy::cast_precision_loss, reason = "a head is a few dozen wide")]
        let scale = (head as f64).sqrt();
        let mut scores = q.matmul(k.swap_dims(2, 3)).div_scalar(scale);
        if let Some(first) = causal
            && first + 1 < length
        {
            let later: Vec<f32> = (0..count)
                .flat_map(|i| (0..length).map(move |j| if j > first + i { -1.0e9 } else { 0.0 }))
                .collect();
            let blocked =
                Tensor::<2>::from_data(TensorData::new(later, [count, length]), &scores.device())
                    .reshape([1, 1, count, length]);
            scores = scores + blocked;
        }
        let context = softmax(scores, 3)
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([batch, count, width]);
        self.out_proj.forward(context)
    }
}

#[cfg(test)]
mod tests;
