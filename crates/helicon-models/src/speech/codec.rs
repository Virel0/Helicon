//! The speech codec's encoder: Qwen3-TTS 12 Hz's tokenizer encoder, a Mimi codec's, which
//! turns 24 kHz sound into the frames the talker reads and writes, twelve and a half a second
//! and sixteen codes a frame.
//!
//! A SEANet encoder takes the sound to 25 frames a second: a convolution to 64 channels, then
//! four stages, each a residual block (an ELU, a convolution to half the channels, an ELU and
//! a 1×1 convolution back, added to its input) followed by an ELU and a convolution with a
//! stride of 4, 5, 6 and 8 that doubles the channels, then an ELU and a convolution to the
//! transformer's width. A transformer of eight layers (a layer norm, causal self-attention
//! with rotary positions and a learned scale on what it adds; a layer norm, a GELU
//! feed-forward step and another scale) reads the frames, and a convolution with a stride of 2
//! halves them to 12.5 a second. Each frame's first code is the semantic quantizer's: the
//! frame projected to the codebooks' width and the nearest of its 2,048 entries. Its other
//! fifteen are the acoustic quantizer's, from a projection of its own: each codebook's nearest
//! entry to what the codebooks before it left.
//!
//! Every convolution is causal. It's padded on the left by its kernel less its stride and on
//! the right to a whole number of strides (with zeros, but for the halving convolution, which
//! repeats the first and last frames), so a frame reads only the sound up to its end, and a recording
//! of any length gives a frame for each 1,920 samples or part of them. The attention is causal
//! over the whole recording, as the publisher's code runs it.
//!
//! The layers keep the publisher's names, but for the SEANet encoder's, which are numbered in
//! one list there with the ELUs among them and are named here by what they do.

use std::path::Path;

use burn::module::{Module, Param};
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::{elu, gelu, softmax};
use burn::tensor::ops::PadMode;
use burn::tensor::{Bytes, DType, Device, Int, Tensor, TensorData};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleAdapter, ModuleSnapshot};

use crate::language::{rotate, rotations};
use crate::{Error, NoParamIds};

/// Samples a second the codec reads.
pub const SAMPLE_RATE: u32 = 24_000;

/// The smallest count a codebook entry's sum is divided by.
const USAGE_FLOOR: f64 = 1.0e-5;

/// The speech codec encoder's shape.
#[derive(Debug, Clone, PartialEq)]
pub struct CodecConfig {
    /// Channels of the first convolution.
    pub filters: usize,
    /// The first convolution's kernel.
    pub kernel: usize,
    /// Each stage's stride, from the sound up.
    pub strides: Vec<usize>,
    /// The residual blocks' kernel.
    pub residual_kernel: usize,
    /// How many times narrower a residual block's middle is.
    pub compress: usize,
    /// The last convolution's kernel.
    pub last_kernel: usize,
    /// The transformer's width.
    pub width: usize,
    /// Transformer layers.
    pub layers: usize,
    /// Attention heads.
    pub heads: usize,
    /// The feed-forward step's width.
    pub feed_forward: usize,
    /// The base of the rotary positions' angles.
    pub rope_theta: f64,
    /// The layer norms' epsilon.
    pub norm_epsilon: f64,
    /// The halving convolution's stride.
    pub halving: usize,
    /// Codebooks kept: the semantic quantizer's and the first acoustic ones.
    pub codebooks: usize,
    /// Entries in each codebook.
    pub entries: usize,
    /// Each entry's width.
    pub entry_width: usize,
}

impl CodecConfig {
    /// Qwen3-TTS 12 Hz's speech tokenizer, as the 1.7B Base model publishes it: its sixteen
    /// codebooks the talker reads, of thirty-two.
    pub fn qwen3_tts_12hz() -> Self {
        Self {
            filters: 64,
            kernel: 7,
            strides: vec![4, 5, 6, 8],
            residual_kernel: 3,
            compress: 2,
            last_kernel: 3,
            width: 512,
            layers: 8,
            heads: 8,
            feed_forward: 2048,
            rope_theta: 10_000.0,
            norm_epsilon: 1.0e-5,
            halving: 2,
            codebooks: 16,
            entries: 2048,
            entry_width: 256,
        }
    }

    /// Samples a frame: 1,920 for 12.5 frames a second.
    pub fn hop(&self) -> usize {
        self.strides.iter().product::<usize>() * self.halving
    }

    /// Frames for a recording of `samples`: one for each [`Self::hop`] samples or part.
    pub fn frames(&self, samples: usize) -> usize {
        samples.div_ceil(self.hop())
    }

    /// The encoder with random weights, to load published weights into.
    pub fn init(&self, device: &Device) -> CodecEncoder {
        let mut channels = self.filters;
        let mut stages = Vec::with_capacity(self.strides.len());
        for &stride in &self.strides {
            let middle = channels / self.compress;
            stages.push(Stage {
                residual: Residual {
                    narrow: conv(channels, middle, self.residual_kernel, 1, device),
                    widen: conv(middle, channels, 1, 1, device),
                },
                down: conv(channels, channels * 2, stride * 2, stride, device),
            });
            channels *= 2;
        }
        let linear = |from, to| LinearConfig::new(from, to).with_bias(false).init(device);
        let norm = || {
            LayerNormConfig::new(self.width)
                .with_epsilon(self.norm_epsilon)
                .init(device)
        };
        let scale = || Scale {
            scale: Param::from_tensor(Tensor::ones([self.width], device)),
        };
        let quantizer = |codebooks| Quantizer {
            input_proj: Conv1dConfig::new(self.width, self.entry_width, 1)
                .with_bias(false)
                .init(device),
            codebooks: (0..codebooks)
                .map(|_| Codebook {
                    embed_sum: Param::from_tensor(Tensor::zeros(
                        [self.entries, self.entry_width],
                        device,
                    )),
                    cluster_usage: Param::from_tensor(Tensor::ones([self.entries], device)),
                })
                .collect(),
        };
        CodecEncoder {
            first: conv(1, self.filters, self.kernel, 1, device),
            stages,
            last: conv(channels, self.width, self.last_kernel, 1, device),
            transformer: (0..self.layers)
                .map(|_| Layer {
                    input_layernorm: norm(),
                    self_attn: Attention {
                        q_proj: linear(self.width, self.width),
                        k_proj: linear(self.width, self.width),
                        v_proj: linear(self.width, self.width),
                        o_proj: linear(self.width, self.width),
                    },
                    self_attn_layer_scale: scale(),
                    post_attention_layernorm: norm(),
                    mlp: Mlp {
                        fc1: linear(self.width, self.feed_forward),
                        fc2: linear(self.feed_forward, self.width),
                    },
                    mlp_layer_scale: scale(),
                })
                .collect(),
            downsample: Conv1dConfig::new(self.width, self.width, self.halving * 2)
                .with_stride(self.halving)
                .with_bias(false)
                .init(device),
            semantic: quantizer(1),
            acoustic: quantizer(self.codebooks.saturating_sub(1)),
            heads: self.heads,
            rope_theta: self.rope_theta,
        }
    }

    /// The encoder from a Burnpack, as Helicon writes it, at 32 bits.
    ///
    /// # Errors
    ///
    /// The file can't be read, or a weight is missing, unknown or the wrong shape.
    pub fn load(&self, burnpack: Vec<u8>, device: &Device) -> Result<CodecEncoder, Error> {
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

/// A convolution of `kernel` and `stride`, with a bias.
fn conv(from: usize, to: usize, kernel: usize, stride: usize, device: &Device) -> Conv1d {
    Conv1dConfig::new(from, to, kernel)
        .with_stride(stride)
        .init(device)
}

/// `x` (batch × channels × frames) through `layer`, causally: padded with `mode` on the left
/// by the kernel less the stride, and on the right to a whole number of strides.
fn causal(layer: &Conv1d, x: Tensor<3>, mode: PadMode) -> Tensor<3> {
    let [_, _, length] = x.dims();
    let kernel = layer.dilation * layer.kernel_size.saturating_sub(1) + 1;
    let left = kernel.saturating_sub(layer.stride);
    let right = length.div_ceil(layer.stride) * layer.stride - length;
    let x = if left + right == 0 {
        x
    } else {
        x.pad([(left, right)], mode)
    };
    layer.forward(x)
}

/// A residual block: an ELU, a convolution to fewer channels, an ELU and a 1×1 convolution
/// back, added to its input.
#[derive(Module, Debug)]
pub struct Residual {
    narrow: Conv1d,
    widen: Conv1d,
}

impl Residual {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let zeros = PadMode::Constant(0.0);
        let y = causal(&self.narrow, elu(x.clone(), 1.0), zeros);
        x + causal(&self.widen, elu(y, 1.0), zeros)
    }
}

/// A residual block and a strided convolution that doubles the channels.
#[derive(Module, Debug)]
pub struct Stage {
    residual: Residual,
    down: Conv1d,
}

impl Stage {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let x = self.residual.forward(x);
        causal(&self.down, elu(x, 1.0), PadMode::Constant(0.0))
    }
}

/// A learned scale on each channel.
#[derive(Module, Debug)]
pub struct Scale {
    scale: Param<Tensor<1>>,
}

impl Scale {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        x * self.scale.val().unsqueeze()
    }
}

/// Causal self-attention with rotary positions.
#[derive(Module, Debug)]
pub struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
}

impl Attention {
    fn forward(
        &self,
        x: Tensor<3>,
        heads: usize,
        (cos, sin): (&Tensor<4>, &Tensor<4>),
        mask: &Tensor<4>,
    ) -> Tensor<3> {
        let [batch, count, width] = x.dims();
        let head = width / heads;
        let split = |y: Tensor<3>| y.reshape([batch, count, heads, head]).swap_dims(1, 2);
        let q = rotate(split(self.q_proj.forward(x.clone())), cos, sin);
        let k = rotate(split(self.k_proj.forward(x.clone())), cos, sin);
        let v = split(self.v_proj.forward(x));
        #[allow(clippy::cast_precision_loss, reason = "a head is 64 wide")]
        let scale = 1.0 / (head as f64).sqrt();
        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale) + mask.clone();
        let out = softmax(scores, 3)
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([batch, count, width]);
        self.o_proj.forward(out)
    }
}

/// The feed-forward step.
#[derive(Module, Debug)]
pub struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

/// A transformer layer.
#[derive(Module, Debug)]
pub struct Layer {
    input_layernorm: LayerNorm,
    self_attn: Attention,
    self_attn_layer_scale: Scale,
    post_attention_layernorm: LayerNorm,
    mlp: Mlp,
    mlp_layer_scale: Scale,
}

impl Layer {
    fn forward(
        &self,
        x: Tensor<3>,
        heads: usize,
        turns: (&Tensor<4>, &Tensor<4>),
        mask: &Tensor<4>,
    ) -> Tensor<3> {
        let attended =
            self.self_attn
                .forward(self.input_layernorm.forward(x.clone()), heads, turns, mask);
        let x = x + self.self_attn_layer_scale.forward(attended);
        let fed = self.mlp.fc2.forward(gelu(
            self.mlp
                .fc1
                .forward(self.post_attention_layernorm.forward(x.clone())),
        ));
        x + self.mlp_layer_scale.forward(fed)
    }
}

/// A codebook: each entry is its sum over the vectors it was trained on divided by their
/// count.
#[derive(Module, Debug)]
pub struct Codebook {
    embed_sum: Param<Tensor<2>>,
    cluster_usage: Param<Tensor<1>>,
}

impl Codebook {
    /// The entries (entries × width).
    fn entries(&self) -> Tensor<2> {
        self.embed_sum.val()
            / self
                .cluster_usage
                .val()
                .clamp_min(USAGE_FLOOR)
                .unsqueeze_dim(1)
    }
}

/// A residual vector quantizer: a projection to the codebooks' width, then each codebook's
/// nearest entry to what the ones before it left.
#[derive(Module, Debug)]
pub struct Quantizer {
    input_proj: Conv1d,
    codebooks: Vec<Codebook>,
}

impl Quantizer {
    /// Each codebook's code for each of `frames` (batch × width × frames): codebooks ×
    /// (batch · frames).
    fn codes(&self, frames: Tensor<3>) -> Vec<Tensor<1, Int>> {
        let projected = self.input_proj.forward(frames);
        let [batch, width, count] = projected.dims();
        let mut left = projected.swap_dims(1, 2).reshape([batch * count, width]);
        let mut codes = Vec::with_capacity(self.codebooks.len());
        for codebook in &self.codebooks {
            let entries = codebook.entries();
            // The squared distance less the frame's own square, the same for every entry.
            let distance = entries.clone().square().sum_dim(1).transpose().sub(
                left.clone()
                    .matmul(entries.clone().transpose())
                    .mul_scalar(2.0),
            );
            let code = distance.argmin(1).reshape([batch * count]);
            left = left - entries.select(0, code.clone());
            codes.push(code);
        }
        codes
    }
}

/// Qwen3-TTS 12 Hz's speech codec encoder.
#[derive(Module, Debug)]
pub struct CodecEncoder {
    first: Conv1d,
    stages: Vec<Stage>,
    last: Conv1d,
    transformer: Vec<Layer>,
    downsample: Conv1d,
    semantic: Quantizer,
    acoustic: Quantizer,
    heads: usize,
    rope_theta: f64,
}

impl CodecEncoder {
    /// The frames the quantizers read, from `samples` (batch × samples, 24 kHz mono from -1
    /// to 1): batch × width × frames.
    pub fn latent(&self, samples: Tensor<2>) -> Tensor<3> {
        let zeros = PadMode::Constant(0.0);
        let mut x = causal(&self.first, samples.unsqueeze_dim(1), zeros);
        for stage in &self.stages {
            x = stage.forward(x);
        }
        let x = causal(&self.last, elu(x, 1.0), zeros);
        let [_, width, count] = x.dims();
        let device = x.device();
        let head = width / self.heads.max(1);
        let turns = rotations(0, count, head, self.rope_theta, &device);
        let barred: Vec<f32> = (0..count * count)
            .map(|i| {
                if i % count > i / count {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect();
        let mask = Tensor::<2>::from_data(TensorData::new(barred, [count, count]), &device)
            .reshape([1, 1, count, count]);
        let mut x = x.swap_dims(1, 2);
        for layer in &self.transformer {
            x = layer.forward(x, self.heads, (&turns.0, &turns.1), &mask);
        }
        causal(&self.downsample, x.swap_dims(1, 2), PadMode::Edge)
    }

    /// The codes of `latent` (from [`Self::latent`]): batch × frames × codebooks.
    pub fn quantize(&self, latent: Tensor<3>) -> Tensor<3, Int> {
        let [batch, _, count] = latent.dims();
        let mut codes = self.semantic.codes(latent.clone());
        codes.extend(self.acoustic.codes(latent));
        let books = codes.len();
        Tensor::stack::<2>(codes, 1).reshape([batch, count, books])
    }

    /// The codes of each recording of `samples` (batch × samples, 24 kHz mono from -1 to 1,
    /// shorter ones padded at the end with silence): batch × frames × codebooks, a frame for
    /// each 1,920 samples or part of them.
    pub fn encode(&self, samples: Tensor<2>) -> Tensor<3, Int> {
        self.quantize(self.latent(samples))
    }

    /// Writes the encoder to `path` as a Burnpack, at 32 bits as the publisher stores it.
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
}

#[cfg(test)]
mod tests;
