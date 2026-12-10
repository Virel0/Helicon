//! Where the beats and the bars' first beats (downbeats) fall in music: Beat This! (Foscarin,
//! Schlüter and Widmer, 2024; code and weights under the MIT licence).
//!
//! The layers are those the published model uses, so its weights load as they are. The
//! log-mel spectrogram ([`mel`]) passes through a convolution over frequency, then three blocks
//! that each attend across the frequencies of every frame and across the frames of every
//! frequency before halving the frequencies with another convolution. The frames, each a
//! vector, then pass through a transformer. Attention everywhere normalises its input to the
//! unit sphere (scaled), turns queries and keys by their positions (rotary positions, numbers
//! paired side by side) and gates each head's output. The last step scores each frame as a beat
//! and as a downbeat; a beat's score includes the downbeat's.
//!
//! A recording is read in overlapping chunks of 30 seconds, as the publisher's inference does,
//! and the beats are the frames scoring above zero that score highest within three frames
//! either side, neighbours merged, with each downbeat moved to the nearest beat (the
//! publisher's "minimal" post-processing).

use std::path::Path;

use burn::module::{Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, Linear, LinearConfig, PaddingConfig2d};
use burn::tensor::activation::{gelu, sigmoid, softmax};
use burn::tensor::{Bytes, DType, Device, Tensor, TensorData};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleAdapter, ModuleSnapshot};

use crate::{Error, NoParamIds};

pub mod mel;

/// Spectrogram frames a second, and so the scores' frames.
pub const FRAMES_PER_SECOND: usize = 50;

/// Frames read at once: 30 seconds, the length the model was trained on.
pub const CHUNK: usize = 1500;

/// Frames at each end of a chunk whose scores are left out, as the publisher's inference does;
/// chunks overlap by this much.
pub const BORDER: usize = 6;

/// The score given to frames no chunk scored, as the publisher's inference gives it.
const UNSCORED: f32 = -1000.0;

/// The width of each attention head.
const HEAD: usize = 32;

/// The base of the rotary positions' angles.
const ROTARY_THETA: f64 = 10_000.0;

/// A beat tracker's shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BeatTrackerConfig {
    /// The channels of the first convolution; each block doubles them.
    pub stem: usize,
    /// The width of the frames' vectors in the transformer.
    pub width: usize,
    /// Transformer layers.
    pub layers: usize,
}

impl BeatTrackerConfig {
    /// Beat This! (`final0`): a transformer 512 wide, about 20M parameters.
    pub fn beat_this() -> Self {
        Self {
            stem: 32,
            width: 512,
            layers: 6,
        }
    }

    /// Beat This! small (`small0`): a transformer 128 wide, about 2M parameters.
    pub fn beat_this_small() -> Self {
        Self {
            width: 128,
            ..Self::beat_this()
        }
    }

    /// A model of this shape with random weights, to load published weights into.
    pub fn init(&self, device: &Device) -> BeatTracker {
        let linear = |from, to, bias| LinearConfig::new(from, to).with_bias(bias).init(device);
        let norm = |width| UnitNorm {
            gamma: Param::from_tensor(Tensor::ones([width], device)),
        };
        let attention = |width: usize| Attention {
            rotary_embed: Rotary {
                freqs: Param::from_tensor(Tensor::from_data(
                    TensorData::new(rotary_frequencies(), [HEAD / 2]),
                    device,
                )),
            },
            norm: norm(width),
            to_qkv: linear(width, 3 * width, false),
            to_gates: linear(width, width / HEAD, true),
            to_out: linear(width, width, false),
            heads: width / HEAD,
        };
        let feed_forward = |width: usize| FeedForward {
            norm: norm(width),
            up: linear(width, 4 * width, true),
            down: linear(4 * width, width, true),
        };
        let conv = |from, to, kernel: [usize; 2], stride| {
            Conv2dConfig::new([from, to], kernel)
                .with_stride([stride, 1])
                .with_padding(PaddingConfig2d::Explicit(0, 1, 0, 1))
                .with_bias(false)
                .init(device)
        };
        let batch_norm = |width| BatchNormConfig::new(width).init(device);
        let blocks = (0..3)
            .map(|i| {
                let width = self.stem << i;
                Block {
                    partial: Partial {
                        attn_f: attention(width),
                        ff_f: feed_forward(width),
                        attn_t: attention(width),
                        ff_t: feed_forward(width),
                    },
                    conv2d: conv(width, 2 * width, [2, 3], 2),
                    norm: batch_norm(2 * width),
                }
            })
            .collect();
        // Frequencies: a quarter after the stem, then halved by each block.
        let frequencies = mel::BANDS / 4 / 8;
        BeatTracker {
            frontend: Frontend {
                stem: Stem {
                    bn1d: batch_norm(mel::BANDS),
                    conv2d: conv(1, self.stem, [4, 3], 4),
                    bn2d: batch_norm(self.stem),
                },
                blocks,
                linear: linear(8 * self.stem * frequencies, self.width, true),
            },
            transformer_blocks: Transformer {
                layers: (0..self.layers)
                    .map(|_| Layer {
                        attention: attention(self.width),
                        feed_forward: feed_forward(self.width),
                    })
                    .collect(),
                norm: norm(self.width),
            },
            task_heads: Heads {
                beat_downbeat_lin: linear(self.width, 2, true),
            },
        }
    }

    /// The model from a Burnpack, as Helicon publishes it.
    ///
    /// # Errors
    ///
    /// The file can't be read, or a weight is missing, unknown or the wrong shape.
    pub fn load(&self, burnpack: Vec<u8>, device: &Device) -> Result<BeatTracker, Error> {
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

/// The rotary angles' frequencies, `1 / theta^(2i / HEAD)`, as the publisher's checkpoints
/// store them (a model's own copy is loaded with its weights).
fn rotary_frequencies() -> Vec<f32> {
    (0..HEAD / 2)
        .map(|i| {
            #[allow(clippy::cast_precision_loss, reason = "a head's width")]
            let exponent = (2 * i) as f64 / HEAD as f64;
            #[allow(clippy::cast_possible_truncation, reason = "computed at 32 bits")]
            let f = (1.0 / ROTARY_THETA.powf(exponent)) as f32;
            f
        })
        .collect()
}

/// Normalisation to the unit sphere, scaled by the square root of the width and by a learned
/// gain per number (the publisher's `RMSNorm`).
#[derive(Module, Debug)]
pub struct UnitNorm {
    gamma: Param<Tensor<1>>,
}

impl UnitNorm {
    fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        let width = x.dims().last().copied().unwrap_or(1);
        let length = x
            .clone()
            .powi_scalar(2)
            .sum_dim(D - 1)
            .sqrt()
            .clamp_min(1.0e-12);
        #[allow(clippy::cast_precision_loss, reason = "a few hundred wide")]
        let scale = (width as f64).sqrt();
        (x / length).mul_scalar(scale) * self.gamma.val().unsqueeze::<D>()
    }
}

/// The rotary angles' frequencies.
#[derive(Module, Debug)]
pub struct Rotary {
    freqs: Param<Tensor<1>>,
}

impl Rotary {
    /// The cosines and sines turning positions `0..count` (`[1, 1, count, HEAD]`), each
    /// frequency used for a pair of numbers side by side.
    fn tables(&self, count: usize, device: &Device) -> (Tensor<4>, Tensor<4>) {
        let freqs = self.freqs.val();
        let pairs = freqs.dims()[0];
        #[allow(clippy::cast_precision_loss, reason = "positions in a chunk")]
        let positions: Vec<f32> = (0..count).map(|p| p as f32).collect();
        let angles = Tensor::<2>::from_data(TensorData::new(positions, [count, 1]), device)
            * freqs.reshape([1, pairs]);
        let angles = angles
            .unsqueeze_dim::<3>(2)
            .expand([count, pairs, 2])
            .reshape([1, 1, count, 2 * pairs]);
        (angles.clone().cos(), angles.sin())
    }
}

/// `x` (`[sequences, heads, count, HEAD]`) turned by its positions' `cos` and `sin`: each
/// number paired with its neighbour.
fn rotate(x: Tensor<4>, cos: &Tensor<4>, sin: &Tensor<4>) -> Tensor<4> {
    let [sequences, heads, count, head] = x.dims();
    let pairs = x.clone().reshape([sequences, heads, count, head / 2, 2]);
    let mut halves = pairs.chunk(2, 4).into_iter();
    let (Some(first), Some(second)) = (halves.next(), halves.next()) else {
        return x;
    };
    let turned = Tensor::cat(vec![second.neg(), first], 4).reshape([sequences, heads, count, head]);
    x * cos.clone() + turned * sin.clone()
}

/// Self-attention with gated heads.
#[derive(Module, Debug)]
pub struct Attention {
    rotary_embed: Rotary,
    norm: UnitNorm,
    to_qkv: Linear,
    to_gates: Linear,
    to_out: Linear,
    heads: usize,
}

impl Attention {
    /// Attention within each sequence of `x` (`[sequences, count, width]`).
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [sequences, count, width] = x.dims();
        let heads = self.heads;
        let x = self.norm.forward(x);
        let qkv = self
            .to_qkv
            .forward(x.clone())
            .reshape([sequences, count, 3, heads, HEAD]);
        let mut parts = qkv
            .chunk(3, 2)
            .into_iter()
            .map(|t| t.reshape([sequences, count, heads, HEAD]).swap_dims(1, 2));
        let (Some(q), Some(k), Some(v)) = (parts.next(), parts.next(), parts.next()) else {
            return x;
        };
        let (cos, sin) = self.rotary_embed.tables(count, &x.device());
        let q = rotate(q, &cos, &sin);
        let k = rotate(k, &cos, &sin);
        #[allow(clippy::cast_precision_loss, reason = "a head's width")]
        let scale = (HEAD as f64).sqrt();
        let attended = softmax(q.matmul(k.swap_dims(2, 3)).div_scalar(scale), 3).matmul(v);
        let gates = sigmoid(self.to_gates.forward(x))
            .swap_dims(1, 2)
            .unsqueeze_dim::<4>(3);
        let out = (attended * gates)
            .swap_dims(1, 2)
            .reshape([sequences, count, width]);
        self.to_out.forward(out)
    }
}

/// The feed-forward step: normalised, widened four times, GELU, narrowed back.
#[derive(Module, Debug)]
pub struct FeedForward {
    norm: UnitNorm,
    up: Linear,
    down: Linear,
}

impl FeedForward {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.down
            .forward(gelu(self.up.forward(self.norm.forward(x))))
    }
}

/// Attention and a feed-forward step across frequencies, then across frames.
#[derive(Module, Debug)]
pub struct Partial {
    attn_f: Attention,
    ff_f: FeedForward,
    attn_t: Attention,
    ff_t: FeedForward,
}

impl Partial {
    /// `x` is `[batch, channels, frequencies, frames]`, and so is what's given back.
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [batch, channels, frequencies, frames] = x.dims();
        let x = x
            .permute([0, 3, 2, 1])
            .reshape([batch * frames, frequencies, channels]);
        let x = x.clone() + self.attn_f.forward(x);
        let x = x.clone() + self.ff_f.forward(x);
        let x = x
            .reshape([batch, frames, frequencies, channels])
            .swap_dims(1, 2)
            .reshape([batch * frequencies, frames, channels]);
        let x = x.clone() + self.attn_t.forward(x);
        let x = x.clone() + self.ff_t.forward(x);
        x.reshape([batch, frequencies, frames, channels])
            .permute([0, 3, 1, 2])
    }
}

/// The first convolution, over four frequencies at a time.
#[derive(Module, Debug)]
pub struct Stem {
    bn1d: BatchNorm,
    conv2d: Conv2d,
    bn2d: BatchNorm,
}

/// A block of the front end.
#[derive(Module, Debug)]
pub struct Block {
    partial: Partial,
    conv2d: Conv2d,
    norm: BatchNorm,
}

/// The front end: spectrogram frames into vectors.
#[derive(Module, Debug)]
pub struct Frontend {
    stem: Stem,
    blocks: Vec<Block>,
    linear: Linear,
}

/// One transformer layer.
#[derive(Module, Debug)]
pub struct Layer {
    attention: Attention,
    feed_forward: FeedForward,
}

/// The transformer over frames.
#[derive(Module, Debug)]
pub struct Transformer {
    layers: Vec<Layer>,
    norm: UnitNorm,
}

/// The scores of each frame.
#[derive(Module, Debug)]
pub struct Heads {
    beat_downbeat_lin: Linear,
}

/// A beat tracker with its weights.
#[derive(Module, Debug)]
pub struct BeatTracker {
    frontend: Frontend,
    transformer_blocks: Transformer,
    task_heads: Heads,
}

/// Beat and downbeat times in seconds, earliest first.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Beats {
    /// Every beat.
    pub beats: Vec<f64>,
    /// The beats that start a bar.
    pub downbeats: Vec<f64>,
}

impl BeatTracker {
    /// The beat and downbeat scores (logits) of each frame of `spectrogram` (`[batch, frames,
    /// BANDS]`): `[batch, frames, 2]`, the beat's first.
    pub fn forward(&self, spectrogram: Tensor<3>) -> Tensor<3> {
        let device = spectrogram.device();
        let stem = &self.frontend.stem;
        let x = stem.bn1d.forward(spectrogram.swap_dims(1, 2));
        let x = stem
            .bn2d
            .forward(stem.conv2d.forward(x.unsqueeze_dim::<4>(1)));
        let mut x = gelu(x);
        for block in &self.frontend.blocks {
            x = gelu(
                block
                    .norm
                    .forward(block.conv2d.forward(block.partial.forward(x))),
            );
        }
        let [batch, channels, frequencies, frames] = x.dims();
        let mut x = self
            .frontend
            .linear
            .forward(
                x.permute([0, 3, 1, 2])
                    .reshape([batch, frames, channels * frequencies]),
            );
        for layer in &self.transformer_blocks.layers {
            x = x.clone() + layer.attention.forward(x);
            x = x.clone() + layer.feed_forward.forward(x);
        }
        let scores = self
            .task_heads
            .beat_downbeat_lin
            .forward(self.transformer_blocks.norm.forward(x));
        let mut columns = scores.chunk(2, 2).into_iter();
        match (columns.next(), columns.next()) {
            (Some(beat), Some(downbeat)) => Tensor::cat(vec![beat + downbeat.clone(), downbeat], 2),
            _ => Tensor::zeros([batch, frames, 2], &device),
        }
    }

    /// The beat and downbeat scores of every frame of `spectrogram` (`[frames, BANDS]`), read
    /// in overlapping chunks as the publisher's inference reads them: each chunk's first and
    /// last [`BORDER`] frames are left out, the first and last chunks are padded with silent
    /// frames to make up for it, the last starts early enough to end with the recording, and
    /// where chunks overlap the earlier one's scores are kept.
    ///
    /// # Errors
    ///
    /// The scores can't be read back from the device.
    pub fn scores(&self, spectrogram: &Tensor<2>) -> Result<(Vec<f32>, Vec<f32>), Error> {
        let [frames, bands] = spectrogram.dims();
        let device = spectrogram.device();
        let mut beat = vec![UNSCORED; frames];
        let mut downbeat = vec![UNSCORED; frames];
        for start in chunk_starts(frames).into_iter().rev() {
            let from = start.max(0).unsigned_abs();
            let end = start
                .saturating_add_unsigned(CHUNK)
                .max(0)
                .unsigned_abs()
                .min(frames);
            let left = start.min(0).unsigned_abs();
            let past_end = start.saturating_add_unsigned(CHUNK)
                - isize::try_from(frames).unwrap_or(isize::MAX);
            let right = past_end
                .clamp(0, isize::try_from(BORDER).unwrap_or(0))
                .unsigned_abs();
            let mut parts = Vec::with_capacity(3);
            if left > 0 {
                parts.push(Tensor::zeros([left, bands], &device));
            }
            parts.push(spectrogram.clone().slice([from..end, 0..bands]));
            if right > 0 {
                parts.push(Tensor::zeros([right, bands], &device));
            }
            let chunk = Tensor::cat(parts, 0);
            let length = chunk.dims()[0];
            let values = self
                .forward(chunk.unsqueeze_dim::<3>(0))
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Output(format!("{e:?}")))?;
            // Frame `BORDER + i` of the chunk is frame `start + BORDER + i` of the recording.
            for i in 0..length.saturating_sub(2 * BORDER) {
                let Some(at) = start
                    .checked_add_unsigned(BORDER + i)
                    .and_then(|at| usize::try_from(at).ok())
                    .filter(|&at| at < frames)
                else {
                    continue;
                };
                let row = 2 * (BORDER + i);
                if let (Some(slot), Some(&value)) = (beat.get_mut(at), values.get(row)) {
                    *slot = value;
                }
                if let (Some(slot), Some(&value)) = (downbeat.get_mut(at), values.get(row + 1)) {
                    *slot = value;
                }
            }
        }
        Ok((beat, downbeat))
    }

    /// The beats and downbeats of `samples` (22,050 Hz mono, from -1 to 1).
    ///
    /// # Errors
    ///
    /// The recording is too short to read (half a window, 23 ms), or the scores can't be read
    /// back from the device.
    pub fn beats(&self, samples: &[f32], device: &Device) -> Result<Beats, Error> {
        let spectrogram = mel::Front::new(device).spectrogram(samples, device)?;
        let (beat, downbeat) = self.scores(&spectrogram)?;
        Ok(beats_from_scores(&beat, &downbeat))
    }

    /// Writes the model as a Burnpack at full precision, as it's published.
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

/// Where each chunk of a spectrogram `frames` long starts, possibly before the first frame:
/// every `CHUNK - 2 × BORDER` frames from `-BORDER`, the last moved to end [`BORDER`] frames
/// past the recording when there is more than one chunk's worth.
pub fn chunk_starts(frames: usize) -> Vec<isize> {
    let frames = isize::try_from(frames).unwrap_or(isize::MAX);
    let (chunk, border) = (
        isize::try_from(CHUNK).unwrap_or(isize::MAX),
        isize::try_from(BORDER).unwrap_or(0),
    );
    let step = (chunk - 2 * border).unsigned_abs();
    let mut starts: Vec<isize> = (-border..frames - border).step_by(step).collect();
    if frames > chunk - 2 * border
        && let Some(last) = starts.last_mut()
    {
        *last = frames - (chunk - border);
    }
    starts
}

/// The frames of `scores` that score above zero and highest within three frames either side.
pub fn peaks(scores: &[f32]) -> Vec<usize> {
    (0..scores.len())
        .filter(|&i| {
            let around = scores
                .get(i.saturating_sub(3)..scores.len().min(i + 4))
                .unwrap_or_default();
            let top = around.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            scores.get(i).is_some_and(|&s| s == top && s > 0.0)
        })
        .collect()
}

/// `frames` (ascending) with each run of neighbours (each at most a frame after the run's
/// running mean) replaced by its mean, as the publisher's `deduplicate_peaks` does.
fn merge_neighbours(frames: &[usize]) -> Vec<f64> {
    let mut out = Vec::new();
    let mut frames = frames.iter().map(|&f| {
        #[allow(clippy::cast_precision_loss, reason = "frames of a recording")]
        let f = f as f64;
        f
    });
    let Some(mut mean) = frames.next() else {
        return out;
    };
    let mut count = 1.0;
    for frame in frames {
        if frame - mean <= 1.0 {
            count += 1.0;
            mean += (frame - mean) / count;
        } else {
            out.push(mean);
            mean = frame;
            count = 1.0;
        }
    }
    out.push(mean);
    out
}

/// The beats and downbeats in frames' `beat` and `downbeat` scores (the publisher's "minimal"
/// post-processing): their peaks, neighbours merged, in seconds; each downbeat then moved to
/// the nearest beat (the earlier of two as near), and repeats dropped.
pub fn beats_from_scores(beat: &[f32], downbeat: &[f32]) -> Beats {
    #[allow(clippy::cast_precision_loss, reason = "fifty")]
    let seconds = |frames: Vec<f64>| -> Vec<f64> {
        frames
            .into_iter()
            .map(|f| f / FRAMES_PER_SECOND as f64)
            .collect()
    };
    let beats = seconds(merge_neighbours(&peaks(beat)));
    let mut downbeats = seconds(merge_neighbours(&peaks(downbeat)));
    if !beats.is_empty() {
        for time in &mut downbeats {
            let mut nearest = f64::INFINITY;
            let mut best = *time;
            for &b in &beats {
                let distance = (b - *time).abs();
                if distance < nearest {
                    nearest = distance;
                    best = b;
                }
            }
            *time = best;
        }
    }
    downbeats.sort_by(f64::total_cmp);
    downbeats.dedup();
    Beats { beats, downbeats }
}

#[cfg(test)]
mod tests;
