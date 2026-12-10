//! Music split into its stems (drums, bass, other and vocals): HT-Demucs, the hybrid
//! transformer Demucs (Rouard, Massa and Défossez, 2023; code and weights under the MIT
//! licence).
//!
//! The layers are those the published model uses, so its weights load as they are. The model
//! reads a stereo segment of 7.8 seconds at 44.1 kHz two ways at once: as its spectrogram
//! ([`spectrum`], real and imaginary parts as channels) and as the sound itself. Each way passes
//! through four encoder layers (a strided convolution, GELU, a residual branch of dilated
//! convolutions, and a 1×1 convolution halved by a gated linear unit); the spectrogram's first
//! layer adds a learned embedding of each frequency. A transformer then attends within each
//! way and across the two, in turn, with sinusoidal positions. Four decoder layers mirror the
//! encoders, each adding the matching encoder's output first. The spectrogram way ends as each
//! stem's spectrogram, turned back into sound and added to the sound way's output.
//!
//! [`StemSeparator::separate`] reads a whole recording as the publisher's `Separator` does:
//! scaled to unit loudness, in segments overlapping by a quarter, each weighted by a triangle
//! where they overlap.

use std::path::Path;

use burn::module::{Module, Param};
use burn::nn::conv::{
    Conv1d, Conv1dConfig, Conv2d, Conv2dConfig, ConvTranspose1d, ConvTranspose1dConfig,
    ConvTranspose2d, ConvTranspose2dConfig,
};
use burn::nn::{
    Embedding, EmbeddingConfig, GroupNorm, GroupNormConfig, LayerNorm, LayerNormConfig, Linear,
    LinearConfig, PaddingConfig1d, PaddingConfig2d,
};
use burn::tensor::activation::{gelu, glu, softmax};
use burn::tensor::{Bytes, DType, Device, Tensor, TensorData};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleAdapter, ModuleSnapshot};

use crate::{Error, NoParamIds};

pub mod spectrum;

/// Samples a second the separator reads.
pub const SAMPLE_RATE: u32 = 44_100;

/// Channels: stereo.
pub const CHANNELS: usize = 2;

/// The stems, in the order the model gives them.
pub const STEMS: [&str; 4] = ["drums", "bass", "other", "vocals"];

/// Samples in a segment: 7.8 seconds, the length the model was trained on.
pub const SEGMENT: usize = 343_980;

/// Layers in each encoder and decoder.
const DEPTH: usize = 4;

/// The channels of the first encoder layers; each layer doubles them.
const WIDTH: usize = 48;

/// The transformer's width, its heads and its layers.
const TRANSFORMER_WIDTH: usize = 512;
const HEADS: usize = 8;
const TRANSFORMER_LAYERS: usize = 5;

/// How much the frequency embedding adds, times its own scale.
const FREQUENCY_EMBEDDING: f64 = 0.2 * 10.0;

/// A scale learned for each channel.
#[derive(Module, Debug)]
pub struct LayerScale {
    scale: Param<Tensor<1>>,
}

impl LayerScale {
    fn new(channels: usize, device: &Device) -> Self {
        Self {
            scale: Param::from_tensor(Tensor::ones([channels], device)),
        }
    }

    /// `x` with its channels (dimension 1 of `[batch, channels, time]`) scaled.
    fn channels(&self, x: Tensor<3>) -> Tensor<3> {
        let width = self.scale.dims()[0];
        x * self.scale.val().reshape([1, width, 1])
    }

    /// `x` with its last dimension scaled.
    fn last(&self, x: Tensor<3>) -> Tensor<3> {
        let width = self.scale.dims()[0];
        x * self.scale.val().reshape([1, 1, width])
    }
}

/// One step of the residual branch: a dilated convolution to fewer channels, a group norm,
/// GELU, a 1×1 convolution back to twice the channels, a group norm, a gated linear unit and a
/// learned scale.
#[derive(Module, Debug)]
pub struct BranchStep {
    conv_in: Conv1d,
    norm_in: GroupNorm,
    conv_out: Conv1d,
    norm_out: GroupNorm,
    scale: LayerScale,
}

/// The residual branch of dilated convolutions, each step added to its input.
#[derive(Module, Debug)]
pub struct Branch {
    layers: Vec<BranchStep>,
}

impl Branch {
    fn new(channels: usize, device: &Device) -> Self {
        let hidden = channels / 8;
        let layers = (0..2)
            .map(|d| {
                let dilation = 1 << d;
                BranchStep {
                    conv_in: Conv1dConfig::new(channels, hidden, 3)
                        .with_dilation(dilation)
                        .with_padding(PaddingConfig1d::Explicit(dilation, dilation))
                        .init(device),
                    norm_in: GroupNormConfig::new(1, hidden).init(device),
                    conv_out: Conv1dConfig::new(hidden, 2 * channels, 1).init(device),
                    norm_out: GroupNormConfig::new(1, 2 * channels).init(device),
                    scale: LayerScale::new(channels, device),
                }
            })
            .collect();
        Self { layers }
    }

    /// `x` is `[sequences, channels, time]`.
    fn forward(&self, mut x: Tensor<3>) -> Tensor<3> {
        for step in &self.layers {
            let y = gelu(step.norm_in.forward(step.conv_in.forward(x.clone())));
            let y = glu(step.norm_out.forward(step.conv_out.forward(y)), 1);
            x = x + step.scale.channels(y);
        }
        x
    }

    /// The branch over time for each frequency of `x` (`[batch, channels, frequencies, time]`).
    fn forward_frequencies(&self, x: Tensor<4>) -> Tensor<4> {
        let [batch, channels, frequencies, time] = x.dims();
        let y = x
            .swap_dims(1, 2)
            .reshape([batch * frequencies, channels, time]);
        self.forward(y)
            .reshape([batch, frequencies, channels, time])
            .swap_dims(1, 2)
    }
}

/// An encoder layer over frequencies.
#[derive(Module, Debug)]
pub struct FrequencyEncoder {
    conv: Conv2d,
    dconv: Branch,
    rewrite: Conv2d,
}

/// An encoder layer over time.
#[derive(Module, Debug)]
pub struct TimeEncoder {
    conv: Conv1d,
    dconv: Branch,
    rewrite: Conv1d,
}

/// A decoder layer over frequencies.
#[derive(Module, Debug)]
pub struct FrequencyDecoder {
    rewrite: Conv2d,
    dconv: Branch,
    conv_tr: ConvTranspose2d,
}

/// A decoder layer over time.
#[derive(Module, Debug)]
pub struct TimeDecoder {
    rewrite: Conv1d,
    dconv: Branch,
    conv_tr: ConvTranspose1d,
}

impl FrequencyEncoder {
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let y = gelu(self.conv.forward(x));
        let y = self.dconv.forward_frequencies(y);
        glu(self.rewrite.forward(y), 1)
    }
}

impl TimeEncoder {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [batch, channels, time] = x.dims();
        let x = match time % 4 {
            0 => x,
            rest => {
                let device = x.device();
                Tensor::cat(
                    vec![x, Tensor::zeros([batch, channels, 4 - rest], &device)],
                    2,
                )
            }
        };
        let y = gelu(self.conv.forward(x));
        let y = self.dconv.forward(y);
        glu(self.rewrite.forward(y), 1)
    }
}

impl FrequencyDecoder {
    fn forward(&self, x: Tensor<4>, skip: Tensor<4>, last: bool) -> Tensor<4> {
        let y = glu(self.rewrite.forward(x + skip), 1);
        let y = self.dconv.forward_frequencies(y);
        let z = self.conv_tr.forward(y);
        let [batch, channels, frequencies, time] = z.dims();
        let z = z.slice([0..batch, 0..channels, 2..frequencies - 2, 0..time]);
        if last { z } else { gelu(z) }
    }
}

impl TimeDecoder {
    fn forward(&self, x: Tensor<3>, skip: Tensor<3>, length: usize, last: bool) -> Tensor<3> {
        let y = glu(self.rewrite.forward(x + skip), 1);
        let y = self.dconv.forward(y);
        let z = self.conv_tr.forward(y);
        let [batch, channels, _] = z.dims();
        let z = z.slice([0..batch, 0..channels, 2..2 + length]);
        if last { z } else { gelu(z) }
    }
}

/// Multi-head attention with its projections in one matrix, as PyTorch keeps them.
#[derive(Module, Debug)]
pub struct MultiHead {
    in_proj_weight: Param<Tensor<2>>,
    in_proj_bias: Param<Tensor<1>>,
    out_proj: Linear,
}

impl MultiHead {
    fn new(device: &Device) -> Self {
        let width = TRANSFORMER_WIDTH;
        Self {
            in_proj_weight: Param::from_tensor(Tensor::zeros([3 * width, width], device)),
            in_proj_bias: Param::from_tensor(Tensor::zeros([3 * width], device)),
            out_proj: LinearConfig::new(width, width).init(device),
        }
    }

    /// The tokens of `queries` (`[batch, count, width]`) attending to those of `keys`.
    fn forward(&self, queries: Tensor<3>, keys: Tensor<3>) -> Tensor<3> {
        let [batch, count, width] = queries.dims();
        let length = keys.dims()[1];
        let head = width / HEADS;
        let weight = self.in_proj_weight.val();
        let bias = self.in_proj_bias.val();
        let project = |x: Tensor<3>, part: usize, tokens: usize| {
            let w = weight
                .clone()
                .slice([part * width..(part + 1) * width, 0..width]);
            let b = bias.clone().narrow(0, part * width, width);
            (x.matmul(w.transpose().unsqueeze::<3>()) + b.reshape([1, 1, width]))
                .reshape([batch, tokens, HEADS, head])
                .swap_dims(1, 2)
        };
        let q = project(queries, 0, count);
        let k = project(keys.clone(), 1, length);
        let v = project(keys, 2, length);
        #[allow(clippy::cast_precision_loss, reason = "a head's width")]
        let scale = (head as f64).sqrt();
        let context = softmax(q.matmul(k.swap_dims(2, 3)).div_scalar(scale), 3)
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([batch, count, width]);
        self.out_proj.forward(context)
    }
}

/// A transformer layer attending within its own tokens (norm first, scaled residuals, a group
/// norm over the whole sequence at the end).
#[derive(Module, Debug)]
pub struct SelfLayer {
    self_attn: MultiHead,
    linear1: Linear,
    linear2: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
    norm_out: GroupNorm,
    gamma_1: LayerScale,
    gamma_2: LayerScale,
}

/// A transformer layer attending from its tokens to the other way's.
#[derive(Module, Debug)]
pub struct CrossLayer {
    cross_attn: MultiHead,
    linear1: Linear,
    linear2: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
    norm3: LayerNorm,
    norm_out: GroupNorm,
    gamma_1: LayerScale,
    gamma_2: LayerScale,
}

/// A layer of the transformer, alternating between the two kinds.
#[derive(Module, Debug)]
#[allow(clippy::large_enum_variant, reason = "a handful of layers")]
pub enum TransformerLayer {
    /// Attention within the tokens.
    Plain(SelfLayer),
    /// Attention to the other way's tokens.
    Cross(CrossLayer),
}

/// `x` (`[batch, count, width]`) normalised over all its values, then scaled per channel.
fn norm_whole(norm: &GroupNorm, x: Tensor<3>) -> Tensor<3> {
    norm.forward(x.swap_dims(1, 2)).swap_dims(1, 2)
}

impl TransformerLayer {
    fn new(cross: bool, device: &Device) -> Self {
        let width = TRANSFORMER_WIDTH;
        let linear = |from, to| LinearConfig::new(from, to).init(device);
        let norm = || LayerNormConfig::new(width).init(device);
        let whole = || GroupNormConfig::new(1, width).init(device);
        if cross {
            Self::Cross(CrossLayer {
                cross_attn: MultiHead::new(device),
                linear1: linear(width, 4 * width),
                linear2: linear(4 * width, width),
                norm1: norm(),
                norm2: norm(),
                norm3: norm(),
                norm_out: whole(),
                gamma_1: LayerScale::new(width, device),
                gamma_2: LayerScale::new(width, device),
            })
        } else {
            Self::Plain(SelfLayer {
                self_attn: MultiHead::new(device),
                linear1: linear(width, 4 * width),
                linear2: linear(4 * width, width),
                norm1: norm(),
                norm2: norm(),
                norm_out: whole(),
                gamma_1: LayerScale::new(width, device),
                gamma_2: LayerScale::new(width, device),
            })
        }
    }

    /// The layer over `x`, attending to `other` if it's a cross layer.
    fn forward(&self, x: Tensor<3>, other: &Tensor<3>) -> Tensor<3> {
        match self {
            Self::Plain(l) => {
                let normed = l.norm1.forward(x.clone());
                let x = x + l.gamma_1.last(l.self_attn.forward(normed.clone(), normed));
                let ff = l
                    .linear2
                    .forward(gelu(l.linear1.forward(l.norm2.forward(x.clone()))));
                norm_whole(&l.norm_out, x + l.gamma_2.last(ff))
            }
            Self::Cross(l) => {
                let attended = l
                    .cross_attn
                    .forward(l.norm1.forward(x.clone()), l.norm2.forward(other.clone()));
                let x = x + l.gamma_1.last(attended);
                let ff = l
                    .linear2
                    .forward(gelu(l.linear1.forward(l.norm3.forward(x.clone()))));
                norm_whole(&l.norm_out, x + l.gamma_2.last(ff))
            }
        }
    }
}

/// The transformer between the encoders and the decoders.
#[derive(Module, Debug)]
pub struct CrossTransformer {
    norm_in: LayerNorm,
    norm_in_t: LayerNorm,
    layers: Vec<TransformerLayer>,
    layers_t: Vec<TransformerLayer>,
}

/// The publisher's 2D sinusoidal positions for `width` channels over `frequencies × frames`, as
/// `[1, frames × frequencies, width]`, frame by frame: the first half of the channels encode the
/// frame, the second half the frequency, sines and cosines alternating. Computed at 32 bits,
/// as the publisher's code computes them.
fn positions_2d(width: usize, frequencies: usize, frames: usize, device: &Device) -> Tensor<3> {
    let half = width / 2;
    #[allow(clippy::cast_precision_loss, reason = "a few hundred")]
    let step = -(10_000.0_f64.ln() / half as f64);
    #[allow(clippy::cast_possible_truncation, reason = "computed at 32 bits")]
    let step = step as f32;
    #[allow(clippy::cast_precision_loss, reason = "a few hundred")]
    let divisions: Vec<f32> = (0..half / 2)
        .map(|i| ((2 * i) as f32 * step).exp())
        .collect();
    let mut values = Vec::with_capacity(frames * frequencies * width);
    for t in 0..frames {
        for f in 0..frequencies {
            for c in 0..width {
                let (position, index) = if c < half { (t, c) } else { (f, c - half) };
                #[allow(clippy::cast_precision_loss, reason = "positions in a segment")]
                let angle = position as f32 * divisions.get(index / 2).copied().unwrap_or(0.0);
                values.push(if index % 2 == 0 {
                    angle.sin()
                } else {
                    angle.cos()
                });
            }
        }
    }
    Tensor::<1>::from_data(
        TensorData::new(values, [frames * frequencies * width]),
        device,
    )
    .reshape([1, frames * frequencies, width])
}

/// The publisher's 1D sinusoidal positions for `count` tokens of `width` channels
/// (`[1, count, width]`): cosines in the first half, sines in the second. Computed at 32 bits.
fn positions_1d(count: usize, width: usize, device: &Device) -> Tensor<3> {
    let half = width / 2;
    #[allow(clippy::cast_precision_loss, reason = "a few hundred")]
    let periods: Vec<f32> = (0..half)
        .map(|i| 10_000.0_f32.powf(i as f32 / (half - 1) as f32))
        .collect();
    let mut values = Vec::with_capacity(count * width);
    for p in 0..count {
        #[allow(clippy::cast_precision_loss, reason = "positions in a segment")]
        let phases = periods.iter().map(|d| p as f32 / d);
        values.extend(phases.clone().map(f32::cos));
        values.extend(phases.map(f32::sin));
    }
    Tensor::<1>::from_data(TensorData::new(values, [count * width]), device)
        .reshape([1, count, width])
}

impl CrossTransformer {
    /// `x` is the spectrogram way (`[batch, width, frequencies, frames]`), `xt` the sound way
    /// (`[batch, width, time]`); both come back in the same shapes.
    fn forward(&self, x: Tensor<4>, xt: Tensor<3>) -> (Tensor<4>, Tensor<3>) {
        let device = x.device();
        let [batch, width, frequencies, frames] = x.dims();
        let time = xt.dims()[2];
        let x = x
            .permute([0, 3, 2, 1])
            .reshape([batch, frames * frequencies, width]);
        let mut x = self.norm_in.forward(x) + positions_2d(width, frequencies, frames, &device);
        let mut xt =
            self.norm_in_t.forward(xt.swap_dims(1, 2)) + positions_1d(time, width, &device);
        for (layer, layer_t) in self.layers.iter().zip(&self.layers_t) {
            let before = x.clone();
            x = layer.forward(x, &xt);
            xt = layer_t.forward(xt, &before);
        }
        let x = x
            .reshape([batch, frames, frequencies, width])
            .permute([0, 3, 2, 1]);
        (x, xt.swap_dims(1, 2))
    }
}

/// The learned embedding of each frequency, added after the first spectrogram layer.
#[derive(Module, Debug)]
pub struct FrequencyEmbedding {
    embedding: Embedding,
}

/// HT-Demucs with its weights.
#[derive(Module, Debug)]
pub struct StemSeparator {
    encoder: Vec<FrequencyEncoder>,
    tencoder: Vec<TimeEncoder>,
    decoder: Vec<FrequencyDecoder>,
    tdecoder: Vec<TimeDecoder>,
    freq_emb: FrequencyEmbedding,
    channel_upsampler: Conv1d,
    channel_downsampler: Conv1d,
    channel_upsampler_t: Conv1d,
    channel_downsampler_t: Conv1d,
    crosstransformer: CrossTransformer,
}

/// A model with random weights, to load published weights into.
pub fn init(device: &Device) -> StemSeparator {
    // Channels into each layer: the spectrogram's real and imaginary parts of each channel,
    // or the sound's channels; then 48, 96, 192, 384.
    let into = |i: usize, spectrogram: bool| match (i, spectrogram) {
        (0, true) => 2 * CHANNELS,
        (0, false) => CHANNELS,
        (i, _) => WIDTH << (i - 1),
    };
    let out = |i: usize| WIDTH << i;
    let stems = STEMS.len();
    let encoder = (0..DEPTH)
        .map(|i| FrequencyEncoder {
            conv: Conv2dConfig::new([into(i, true), out(i)], [8, 1])
                .with_stride([4, 1])
                .with_padding(PaddingConfig2d::Explicit(2, 0, 2, 0))
                .init(device),
            dconv: Branch::new(out(i), device),
            rewrite: Conv2dConfig::new([out(i), 2 * out(i)], [1, 1]).init(device),
        })
        .collect();
    let tencoder = (0..DEPTH)
        .map(|i| TimeEncoder {
            conv: Conv1dConfig::new(into(i, false), out(i), 8)
                .with_stride(4)
                .with_padding(PaddingConfig1d::Explicit(2, 2))
                .init(device),
            dconv: Branch::new(out(i), device),
            rewrite: Conv1dConfig::new(out(i), 2 * out(i), 1).init(device),
        })
        .collect();
    // Decoders run deepest first; the last gives each stem's channels.
    let back = |i: usize, spectrogram: bool| match (i, spectrogram) {
        (0, true) => 2 * CHANNELS * stems,
        (0, false) => CHANNELS * stems,
        (i, _) => WIDTH << (i - 1),
    };
    let decoder = (0..DEPTH)
        .rev()
        .map(|i| FrequencyDecoder {
            rewrite: Conv2dConfig::new([out(i), 2 * out(i)], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            dconv: Branch::new(out(i), device),
            conv_tr: ConvTranspose2dConfig::new([out(i), back(i, true)], [8, 1])
                .with_stride([4, 1])
                .init(device),
        })
        .collect();
    let tdecoder = (0..DEPTH)
        .rev()
        .map(|i| TimeDecoder {
            rewrite: Conv1dConfig::new(out(i), 2 * out(i), 3)
                .with_padding(PaddingConfig1d::Explicit(1, 1))
                .init(device),
            dconv: Branch::new(out(i), device),
            conv_tr: ConvTranspose1dConfig::new([out(i), back(i, false)], 8)
                .with_stride(4)
                .init(device),
        })
        .collect();
    let deepest = WIDTH << (DEPTH - 1);
    let one = |from, to| Conv1dConfig::new(from, to, 1).init(device);
    StemSeparator {
        encoder,
        tencoder,
        decoder,
        tdecoder,
        freq_emb: FrequencyEmbedding {
            embedding: EmbeddingConfig::new(spectrum::BINS / 4, WIDTH).init(device),
        },
        channel_upsampler: one(deepest, TRANSFORMER_WIDTH),
        channel_downsampler: one(TRANSFORMER_WIDTH, deepest),
        channel_upsampler_t: one(deepest, TRANSFORMER_WIDTH),
        channel_downsampler_t: one(TRANSFORMER_WIDTH, deepest),
        crosstransformer: CrossTransformer {
            norm_in: LayerNormConfig::new(TRANSFORMER_WIDTH).init(device),
            norm_in_t: LayerNormConfig::new(TRANSFORMER_WIDTH).init(device),
            layers: (0..TRANSFORMER_LAYERS)
                .map(|i| TransformerLayer::new(i % 2 == 1, device))
                .collect(),
            layers_t: (0..TRANSFORMER_LAYERS)
                .map(|i| TransformerLayer::new(i % 2 == 1, device))
                .collect(),
        },
    }
}

/// The model from a Burnpack, as Helicon publishes it.
///
/// # Errors
///
/// The file can't be read, or a weight is missing, unknown or the wrong shape.
pub fn load(burnpack: Vec<u8>, device: &Device) -> Result<StemSeparator, Error> {
    let mut model = init(device);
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

/// The mean and the standard deviation (of a sample, as `torch.std` gives it) of `values`, at
/// 64 bits.
fn mean_and_deviation(values: &[f32]) -> (f64, f64) {
    #[allow(clippy::cast_precision_loss, reason = "a segment's values")]
    let count = values.len() as f64;
    let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / count.max(1.0);
    let squares: f64 = values.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum();
    (mean, (squares / (count - 1.0).max(1.0)).sqrt())
}

/// `values` shifted and scaled to `(v - mean) / (1e-5 + deviation)`, as the model normalises
/// its input.
fn normalised(values: &[f32], mean: f64, deviation: f64) -> Vec<f32> {
    values
        .iter()
        .map(|&v| {
            #[allow(clippy::cast_possible_truncation, reason = "the model reads 32 bits")]
            let v = ((f64::from(v) - mean) / (1.0e-5 + deviation)) as f32;
            v
        })
        .collect()
}

impl StemSeparator {
    /// The stems of one segment: `channels[c]` is a channel of at most [`SEGMENT`] samples
    /// (shorter ones are followed by silence, as the publisher's model pads them), and the
    /// stems come back in [`STEMS`] order, each channel as long as the input's.
    ///
    /// # Errors
    ///
    /// There aren't two channels of the same length, from 1,613 samples to a segment, or the
    /// output can't be read back from the device.
    pub fn segment(
        &self,
        channels: &[Vec<f32>],
        transforms: &spectrum::Transforms,
        device: &Device,
    ) -> Result<Vec<Vec<Vec<f32>>>, Error> {
        let length = channels.first().map_or(0, Vec::len);
        if channels.len() != CHANNELS
            || channels.iter().any(|c| c.len() != length)
            || length == 0
            || length > SEGMENT
        {
            return Err(Error::Input(format!(
                "{} channels of up to {SEGMENT} samples are read, all the same length",
                CHANNELS
            )));
        }
        let padded: Vec<Vec<f32>> = channels
            .iter()
            .map(|c| {
                let mut c = c.clone();
                c.resize(SEGMENT, 0.0);
                c
            })
            .collect();
        let frames = spectrum::frame_count(SEGMENT);
        let bins = spectrum::BINS;
        // The spectrogram way: each channel's real and imaginary parts.
        let mut spectrogram = Vec::with_capacity(2 * CHANNELS * bins * frames);
        for channel in &padded {
            let (real, imaginary) = transforms.spectrogram(channel)?;
            spectrogram.extend(real);
            spectrogram.extend(imaginary);
        }
        let (mean, deviation) = mean_and_deviation(&spectrogram);
        let x = Tensor::<1>::from_data(
            TensorData::new(
                normalised(&spectrogram, mean, deviation),
                [2 * CHANNELS * bins * frames],
            ),
            device,
        )
        .reshape([1, 2 * CHANNELS, bins, frames]);
        let sound: Vec<f32> = padded.concat();
        let (mean_t, deviation_t) = mean_and_deviation(&sound);
        let xt = Tensor::<1>::from_data(
            TensorData::new(
                normalised(&sound, mean_t, deviation_t),
                [CHANNELS * SEGMENT],
            ),
            device,
        )
        .reshape([1, CHANNELS, SEGMENT]);
        let (x, xt) = self.forward(x, xt);
        let stems = STEMS.len();
        let read = |t: Tensor<1>| {
            t.into_data()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Output(format!("{e:?}")))
        };
        let x = read(x.reshape([stems * 2 * CHANNELS * bins * frames]))?;
        let xt = read(xt.reshape([stems * CHANNELS * SEGMENT]))?;
        let plane = bins * frames;
        let mut out = Vec::with_capacity(stems);
        for stem in 0..stems {
            let mut stem_channels = Vec::with_capacity(CHANNELS);
            for channel in 0..CHANNELS {
                let first = (stem * CHANNELS + channel) * 2 * plane;
                let restore = |values: &[f32]| -> Vec<f32> {
                    values
                        .iter()
                        .map(|&v| {
                            #[allow(clippy::cast_possible_truncation, reason = "32 bits")]
                            let v = (f64::from(v) * deviation + mean) as f32;
                            v
                        })
                        .collect()
                };
                let real = restore(x.get(first..first + plane).unwrap_or_default());
                let imaginary =
                    restore(x.get(first + plane..first + 2 * plane).unwrap_or_default());
                let spectral = transforms.sound(&real, &imaginary, SEGMENT)?;
                let at = (stem * CHANNELS + channel) * SEGMENT;
                let temporal = xt.get(at..at + SEGMENT).unwrap_or_default();
                stem_channels.push(
                    spectral
                        .iter()
                        .zip(temporal)
                        .take(length)
                        .map(|(&s, &t)| {
                            #[allow(clippy::cast_possible_truncation, reason = "32 bits")]
                            let t = (f64::from(t) * deviation_t + mean_t) as f32;
                            s + t
                        })
                        .collect(),
                );
            }
            out.push(stem_channels);
        }
        Ok(out)
    }

    /// The stems of a whole recording, as the publisher's `Separator` finds them without random
    /// shifts: `channels` (two of the same length, 44.1 kHz) scaled to the mean and deviation of
    /// their average, read in segments a quarter of a segment apart that overlap by a quarter,
    /// each centred on its part of the recording (padded with silence only past the ends), and
    /// blended by triangular weights; then scaled back. The stems come back in [`STEMS`] order,
    /// each channel as long as the input's.
    ///
    /// # Errors
    ///
    /// There aren't two channels of the same length, or the output can't be read back from the
    /// device.
    pub fn separate(
        &self,
        channels: &[Vec<f32>],
        transforms: &spectrum::Transforms,
        device: &Device,
    ) -> Result<Vec<Vec<Vec<f32>>>, Error> {
        let length = channels.first().map_or(0, Vec::len);
        if channels.len() != CHANNELS || channels.iter().any(|c| c.len() != length) {
            return Err(Error::Input(format!(
                "{CHANNELS} channels are read, all the same length"
            )));
        }
        let average: Vec<f32> = (0..length)
            .map(|i| {
                let sum: f32 = channels
                    .iter()
                    .map(|c| c.get(i).copied().unwrap_or(0.0))
                    .sum();
                #[allow(clippy::cast_precision_loss, reason = "two channels")]
                let mean = sum / CHANNELS as f32;
                mean
            })
            .collect();
        let (mean, deviation) = mean_and_deviation(&average);
        let scale = deviation + 1.0e-8;
        let scaled: Vec<Vec<f32>> = channels
            .iter()
            .map(|c| {
                c.iter()
                    .map(|&v| {
                        #[allow(clippy::cast_possible_truncation, reason = "32 bits")]
                        let v = ((f64::from(v) - mean) / scale) as f32;
                        v
                    })
                    .collect()
            })
            .collect();
        let stride = SEGMENT * 3 / 4;
        let half = SEGMENT / 2;
        // The triangle: rising from 1 / half to 1 over the first half, then falling.
        #[allow(clippy::cast_precision_loss, reason = "a segment's samples")]
        let weight = |i: usize| (if i < half { i + 1 } else { SEGMENT - i }) as f64 / half as f64;
        let stems = STEMS.len();
        let mut sum = vec![vec![vec![0.0_f64; length]; CHANNELS]; stems];
        let mut total = vec![0.0_f64; length];
        for offset in (0..length).step_by(stride) {
            let part = SEGMENT.min(length - offset);
            // The segment centred on this part: `start` may fall before the recording.
            let start = offset.cast_signed() - ((SEGMENT - part) / 2).cast_signed();
            let window: Vec<Vec<f32>> = scaled
                .iter()
                .map(|c| {
                    (0..SEGMENT)
                        .map(|i| {
                            usize::try_from(start + i.cast_signed())
                                .ok()
                                .and_then(|at| c.get(at))
                                .copied()
                                .unwrap_or(0.0)
                        })
                        .collect()
                })
                .collect();
            let found = self.segment(&window, transforms, device)?;
            let skip = (SEGMENT - part) / 2;
            for (stem, stem_channels) in found.iter().enumerate() {
                for (channel, values) in stem_channels.iter().enumerate() {
                    let Some(out) = sum.get_mut(stem).and_then(|s| s.get_mut(channel)) else {
                        continue;
                    };
                    for i in 0..part {
                        if let (Some(slot), Some(&v)) =
                            (out.get_mut(offset + i), values.get(skip + i))
                        {
                            *slot += weight(i) * f64::from(v);
                        }
                    }
                }
            }
            for i in 0..part {
                if let Some(slot) = total.get_mut(offset + i) {
                    *slot += weight(i);
                }
            }
        }
        Ok(sum
            .into_iter()
            .map(|stem| {
                stem.into_iter()
                    .map(|channel| {
                        channel
                            .iter()
                            .zip(&total)
                            .map(|(s, t)| {
                                #[allow(clippy::cast_possible_truncation, reason = "32 bits")]
                                let v = (s / t * scale + mean) as f32;
                                v
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect())
    }

    /// The network: the normalised spectrogram way (`[1, 4, BINS, frames]`) and sound way
    /// (`[1, 2, SEGMENT]`) in, each stem's normalised spectrogram (`[1, 16, BINS, frames]`) and
    /// sound (`[1, 8, SEGMENT]`) out.
    pub fn forward(&self, x: Tensor<4>, xt: Tensor<3>) -> (Tensor<4>, Tensor<3>) {
        let mut x = x;
        let mut xt = xt;
        let mut saved = Vec::with_capacity(DEPTH);
        let mut saved_t = Vec::with_capacity(DEPTH);
        let mut lengths_t = Vec::with_capacity(DEPTH);
        for (i, (encode, encode_t)) in self.encoder.iter().zip(&self.tencoder).enumerate() {
            lengths_t.push(xt.dims()[2]);
            xt = encode_t.forward(xt);
            saved_t.push(xt.clone());
            x = encode.forward(x);
            if i == 0 {
                let [_, channels, frequencies, _] = x.dims();
                let table = self
                    .freq_emb
                    .embedding
                    .weight
                    .val()
                    .slice([0..frequencies, 0..channels])
                    .transpose()
                    .reshape([1, channels, frequencies, 1]);
                x = x + table.mul_scalar(FREQUENCY_EMBEDDING);
            }
            saved.push(x.clone());
        }
        let [batch, channels, frequencies, frames] = x.dims();
        let up = self
            .channel_upsampler
            .forward(x.reshape([batch, channels, frequencies * frames]))
            .reshape([batch, TRANSFORMER_WIDTH, frequencies, frames]);
        let up_t = self.channel_upsampler_t.forward(xt);
        let (x_mid, xt_mid) = self.crosstransformer.forward(up, up_t);
        x = self
            .channel_downsampler
            .forward(x_mid.reshape([batch, TRANSFORMER_WIDTH, frequencies * frames]))
            .reshape([batch, channels, frequencies, frames]);
        xt = self.channel_downsampler_t.forward(xt_mid);
        for (i, (decode, decode_t)) in self.decoder.iter().zip(&self.tdecoder).enumerate() {
            let last = i + 1 == DEPTH;
            if let (Some(skip), Some(skip_t), Some(length)) =
                (saved.pop(), saved_t.pop(), lengths_t.pop())
            {
                x = decode.forward(x, skip, last);
                xt = decode_t.forward(xt, skip_t, length, last);
            }
        }
        (x, xt)
    }

    /// Writes the model as a Burnpack in 16 bits, the precision it's published in, so the
    /// weights are the publisher's exactly.
    ///
    /// # Errors
    ///
    /// The file can't be written.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let mut store = BurnpackStore::from_file(path)
            .auto_extension(false)
            .with_to_adapter(FloatCastAdapter::to(DType::F16).chain(NoParamIds));
        self.save_into(&mut store)
            .map_err(|e| Error::Weights(format!("{} can't be written: {e}", path.display())))
    }
}

#[cfg(test)]
mod tests;
