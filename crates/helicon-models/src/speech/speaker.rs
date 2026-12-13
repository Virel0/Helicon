//! The speaker encoder: Qwen3-TTS's ECAPA-TDNN, which reads a recording of a voice and gives
//! the vector the talker reads as that speaker (in the codec channel, before the text starts;
//! a fine-tuned voice keeps it as a row of the codec table).
//!
//! A log-mel spectrogram ([`mel`]) goes through a convolution, three SE-Res2Net blocks (a
//! 1×1 convolution, a Res2Net convolution whose channel groups each read the one before, a
//! 1×1 convolution and a squeeze-and-excitation gate, around a skip), a 1×1 convolution over
//! the three blocks' outputs side by side, attentive statistics pooling (a weighted mean and
//! standard deviation over time, the weights read from each frame and the whole recording's
//! statistics), and a last 1×1 convolution. Every convolution pads by reflection to keep the
//! length, and each but the gate's and the pooling's last is followed by a ReLU.
//!
//! The layers keep the publisher's names, but for the first convolution (`blocks.0` there) and
//! the blocks after it (`blocks.1` to `blocks.3` there, numbered from 0 here).

use std::path::Path;

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::tensor::activation::{relu, sigmoid, softmax, tanh};
use burn::tensor::ops::PadMode;
use burn::tensor::{Bytes, DType, Device, Tensor, TensorData};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleAdapter, ModuleSnapshot};

use crate::{Error, NoParamIds};

pub mod mel;

/// The smallest variance the pooling takes the root of.
const VARIANCE_FLOOR: f64 = 1.0e-12;

/// The speaker encoder's shape.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerConfig {
    /// Mel bands read.
    pub bands: usize,
    /// Channels of the first convolution and of each block.
    pub channels: usize,
    /// The first convolution's kernel.
    pub first_kernel: usize,
    /// Each block's Res2Net kernel and dilation.
    pub blocks: Vec<(usize, usize)>,
    /// Channel groups in each Res2Net convolution.
    pub scale: usize,
    /// Channels of each squeeze-and-excitation gate's middle.
    pub squeeze: usize,
    /// Channels of the pooling's attention.
    pub attention: usize,
    /// The width of the speaker's vector.
    pub width: usize,
}

impl SpeakerConfig {
    /// Qwen3-TTS 12 Hz 1.7B Base's speaker encoder.
    pub fn qwen3_tts_1_7b() -> Self {
        Self {
            bands: mel::BANDS,
            channels: 512,
            first_kernel: 5,
            blocks: vec![(3, 2), (3, 3), (3, 4)],
            scale: 8,
            squeeze: 128,
            attention: 128,
            width: 2048,
        }
    }

    /// Channels of the convolution over the blocks' outputs side by side.
    fn gathered(&self) -> usize {
        self.channels * self.blocks.len()
    }

    /// The encoder with random weights, to load published weights into.
    pub fn init(&self, device: &Device) -> SpeakerEncoder {
        let gathered = self.gathered();
        let part = self.channels / self.scale;
        SpeakerEncoder {
            first: Tdnn::new(self.bands, self.channels, self.first_kernel, 1, device),
            blocks: self
                .blocks
                .iter()
                .map(|&(kernel, dilation)| Block {
                    tdnn1: Tdnn::new(self.channels, self.channels, 1, 1, device),
                    res2net_block: Res2Net {
                        blocks: (1..self.scale)
                            .map(|_| Tdnn::new(part, part, kernel, dilation, device))
                            .collect(),
                    },
                    tdnn2: Tdnn::new(self.channels, self.channels, 1, 1, device),
                    se_block: Gate {
                        conv1: conv(self.channels, self.squeeze, 1, 1, device),
                        conv2: conv(self.squeeze, self.channels, 1, 1, device),
                    },
                })
                .collect(),
            mfa: Tdnn::new(gathered, gathered, 1, 1, device),
            asp: Pooling {
                tdnn: Tdnn::new(gathered * 3, self.attention, 1, 1, device),
                conv: conv(self.attention, gathered, 1, 1, device),
            },
            fc: conv(gathered * 2, self.width, 1, 1, device),
        }
    }

    /// The encoder from a Burnpack, as Helicon writes it, at 32 bits.
    ///
    /// # Errors
    ///
    /// The file can't be read, or a weight is missing, unknown or the wrong shape.
    pub fn load(&self, burnpack: Vec<u8>, device: &Device) -> Result<SpeakerEncoder, Error> {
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

/// A convolution that keeps the length, padding by reflection.
fn conv(from: usize, to: usize, kernel: usize, dilation: usize, device: &Device) -> Conv1d {
    Conv1dConfig::new(from, to, kernel)
        .with_dilation(dilation)
        .init(device)
}

/// `x` (batch × channels × frames) through `layer`, padded by reflection to keep its length.
fn same(layer: &Conv1d, x: Tensor<3>) -> Tensor<3> {
    let total = layer.dilation * layer.kernel_size.saturating_sub(1);
    let x = if total == 0 {
        x
    } else {
        x.pad([(total / 2, total - total / 2)], PadMode::Reflect)
    };
    layer.forward(x)
}

/// A convolution and a ReLU.
#[derive(Module, Debug)]
pub struct Tdnn {
    conv: Conv1d,
}

impl Tdnn {
    fn new(from: usize, to: usize, kernel: usize, dilation: usize, device: &Device) -> Self {
        Self {
            conv: conv(from, to, kernel, dilation, device),
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        relu(same(&self.conv, x))
    }
}

/// A Res2Net convolution: the channels in groups, the first passed on as it is, each other
/// convolved with the previous group's output added.
#[derive(Module, Debug)]
pub struct Res2Net {
    blocks: Vec<Tdnn>,
}

impl Res2Net {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let parts = x.chunk(self.blocks.len() + 1, 1);
        let mut out: Vec<Tensor<3>> = Vec::with_capacity(parts.len());
        for (i, part) in parts.into_iter().enumerate() {
            let next = match (
                i.checked_sub(1).and_then(|b| self.blocks.get(b)),
                out.last(),
            ) {
                (None, _) => part,
                (Some(block), Some(previous)) if i > 1 => block.forward(part + previous.clone()),
                (Some(block), _) => block.forward(part),
            };
            out.push(next);
        }
        Tensor::cat(out, 1)
    }
}

/// A squeeze-and-excitation gate: each channel scaled by a weight read from all channels'
/// means.
#[derive(Module, Debug)]
pub struct Gate {
    conv1: Conv1d,
    conv2: Conv1d,
}

impl Gate {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let mean = x.clone().mean_dim(2);
        let weight = sigmoid(self.conv2.forward(relu(self.conv1.forward(mean))));
        x * weight
    }
}

/// An SE-Res2Net block around a skip.
#[derive(Module, Debug)]
pub struct Block {
    tdnn1: Tdnn,
    res2net_block: Res2Net,
    tdnn2: Tdnn,
    se_block: Gate,
}

impl Block {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let y = self
            .tdnn2
            .forward(self.res2net_block.forward(self.tdnn1.forward(x.clone())));
        self.se_block.forward(y) + x
    }
}

/// Attentive statistics pooling.
#[derive(Module, Debug)]
pub struct Pooling {
    tdnn: Tdnn,
    conv: Conv1d,
}

/// The mean and standard deviation over time of `x` (batch × channels × frames) with
/// `weights` that sum to 1 over time.
fn statistics(x: Tensor<3>, weights: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
    let mean = (x.clone() * weights.clone()).sum_dim(2);
    let deviation = (x - mean.clone()).powi_scalar(2);
    let std = (deviation * weights)
        .sum_dim(2)
        .clamp_min(VARIANCE_FLOOR)
        .sqrt();
    (mean, std)
}

impl Pooling {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [_, _, frames] = x.dims();
        #[allow(clippy::cast_precision_loss, reason = "a few thousand frames")]
        let even = x.zeros_like().add_scalar(1.0 / frames as f64);
        let (mean, std) = statistics(x.clone(), even);
        let context = Tensor::cat(
            vec![
                x.clone(),
                mean.repeat_dim(2, frames),
                std.repeat_dim(2, frames),
            ],
            1,
        );
        let attention = self.conv.forward(tanh(self.tdnn.forward(context)));
        let (mean, std) = statistics(x, softmax(attention, 2));
        Tensor::cat(vec![mean, std], 1)
    }
}

/// Qwen3-TTS's speaker encoder.
#[derive(Module, Debug)]
pub struct SpeakerEncoder {
    first: Tdnn,
    blocks: Vec<Block>,
    mfa: Tdnn,
    asp: Pooling,
    fc: Conv1d,
}

impl SpeakerEncoder {
    /// The speaker's vector of each spectrogram of `mels` (batch × frames × bands).
    pub fn forward(&self, mels: Tensor<3>) -> Tensor<2> {
        let mut x = self.first.forward(mels.swap_dims(1, 2));
        let mut outs = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            x = block.forward(x);
            outs.push(x.clone());
        }
        let x = self.mfa.forward(Tensor::cat(outs, 1));
        let x = self.fc.forward(self.asp.forward(x));
        let [batch, width, _] = x.dims();
        x.reshape([batch, width])
    }

    /// The speaker's vector of a recording (mono, 24 kHz, from -1 to 1).
    ///
    /// # Errors
    ///
    /// The recording is too short.
    pub fn embed(&self, samples: &[f32], device: &Device) -> Result<Tensor<1>, Error> {
        let values = mel::spectrogram(samples)?;
        let frames = values.len() / mel::BANDS;
        let mels = Tensor::from_data(TensorData::new(values, [1, frames, mel::BANDS]), device);
        let vector = self.forward(mels);
        let [_, width] = vector.dims();
        Ok(vector.reshape([width]))
    }

    /// Writes the encoder to `path` as a Burnpack, in bfloat16 as the publisher stores it.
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

#[cfg(test)]
mod tests;
