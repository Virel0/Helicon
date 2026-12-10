//! Sound into a vector that says what it sounds like: the audio half of LAION's CLAP
//! (`larger_clap_music_and_speech`, Wu, Chen and others, 2023; weights under the Apache 2.0 licence),
//! trained on music, speech and other sounds with their descriptions so that sounds alike land close together, and close to
//! text that describes them.
//!
//! The layers are those the published model uses, so its weights load as they are. Ten seconds
//! of sound at 48 kHz become a log-mel spectrogram ([`mel`]), each band normalised by the
//! model's own statistics. The 1,001 frames are stretched to 1,024 by bicubic interpolation and
//! cut into four strips of 256, stacked into a 256 × 256 picture that an HTSAT encoder (a Swin
//! transformer) reads: 4 × 4 patches, then four stages of attention within 8 × 8 windows, every
//! other block with its windows shifted by half, each stage but the last merging neighbouring
//! patches in pairs of rows and columns. The last stage's patches are averaged into 1,024
//! numbers, which a small network projects to the 512 numbers of the embedding, scaled to unit
//! length.

use std::path::Path;

use burn::module::{Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::{gelu, relu, softmax};
use burn::tensor::{Bytes, DType, Device, Int, Tensor, TensorData};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleAdapter, ModuleSnapshot};

use crate::{Error, NoParamIds};

pub mod mel;

/// Numbers in an embedding.
pub const EMBEDDING: usize = 512;

/// The side of the picture the encoder reads.
const PICTURE: usize = 256;

/// The side of a patch.
const PATCH: usize = 4;

/// The channels of the first stage; each later stage doubles them.
const WIDTH: usize = 128;

/// Blocks and attention heads in each stage.
const DEPTHS: [usize; 4] = [2, 2, 12, 2];
const HEADS: [usize; 4] = [4, 8, 16, 32];

/// The side of an attention window, and how far every other block shifts the windows.
const WINDOW: usize = 8;
const SHIFT: usize = WINDOW / 2;

/// The numbers the last stage gives for each patch.
const FEATURES: usize = WIDTH << (DEPTHS.len() - 1);

/// What masked attention scores get, as the reference adds.
const MASKED: f32 = -100.0;

/// The patches' embedding: a strided convolution, then a layer norm.
#[derive(Module, Debug)]
struct PatchEmbed {
    proj: Conv2d,
    norm: LayerNorm,
}

/// Attention within windows, with a learned bias for each offset between two patches.
#[derive(Module, Debug)]
struct WindowAttention {
    relative_position_bias_table: Param<Tensor<2>>,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    heads: usize,
}

impl WindowAttention {
    /// Attention within each window of `x`, `[windows × batch, WINDOW², width]`. `mask`, with
    /// one `WINDOW² × WINDOW²` matrix for each window, keeps shifted windows' patches from
    /// attending across the picture's edges.
    fn forward(&self, x: Tensor<3>, mask: Option<Tensor<3>>) -> Tensor<3> {
        let [count, length, width] = x.dims();
        let heads = self.heads;
        let head = width / heads;
        let split = |t: Tensor<3>| t.reshape([count, length, heads, head]).swap_dims(1, 2);
        let q = split(self.query.forward(x.clone()));
        let k = split(self.key.forward(x.clone()));
        let v = split(self.value.forward(x));
        #[allow(clippy::cast_precision_loss, reason = "a head's width")]
        let scale = (head as f64).sqrt();
        let device = q.device();
        let bias = self
            .relative_position_bias_table
            .val()
            .select(0, relative_positions(&device))
            .reshape([length, length, heads])
            .permute([2, 0, 1])
            .unsqueeze_dim::<4>(0);
        let mut scores = q.matmul(k.swap_dims(2, 3)).div_scalar(scale) + bias;
        if let Some(mask) = mask {
            let windows = mask.dims().first().copied().unwrap_or(1).max(1);
            scores = (scores.reshape([count / windows, windows, heads, length, length])
                + mask.reshape([1, windows, 1, length, length]))
            .reshape([count, heads, length, length]);
        }
        let attended = softmax(scores, 3)
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([count, length, width]);
        self.output.forward(attended)
    }
}

/// For every pair of patches in a window, the row of the bias table for their offset, row by
/// row of the `WINDOW² × WINDOW²` pairs.
fn relative_positions(device: &Device) -> Tensor<1, Int> {
    let side = WINDOW;
    let span = 2 * side - 1;
    let mut rows = Vec::with_capacity(side.pow(4));
    for i in 0..side * side {
        for j in 0..side * side {
            let (ri, ci) = (i / side, i % side);
            let (rj, cj) = (j / side, j % side);
            let row = (ri + side - 1 - rj) * span + (ci + side - 1 - cj);
            rows.push(i64::try_from(row).unwrap_or(0));
        }
    }
    Tensor::from_data(TensorData::new(rows, [side.pow(4)]), device)
}

/// The mask for windows shifted by [`SHIFT`] over a `height × width` grid of patches: patches
/// that came from different parts of the grid don't attend to each other. One `WINDOW² ×
/// WINDOW²` matrix for each window, row by row of windows.
fn shift_mask(height: usize, width: usize, device: &Device) -> Tensor<3> {
    let region =
        |i: usize, side: usize| usize::from(i >= side - WINDOW) + usize::from(i >= side - SHIFT);
    let (rows, columns) = (height / WINDOW, width / WINDOW);
    let length = WINDOW * WINDOW;
    let mut out = Vec::with_capacity(rows * columns * length * length);
    for window_row in 0..rows {
        for window_column in 0..columns {
            let label = |p: usize| {
                let row = window_row * WINDOW + p / WINDOW;
                let column = window_column * WINDOW + p % WINDOW;
                region(row, height) * 3 + region(column, width)
            };
            for i in 0..length {
                for j in 0..length {
                    out.push(if label(i) == label(j) { 0.0 } else { MASKED });
                }
            }
        }
    }
    Tensor::from_data(
        TensorData::new(out, [rows * columns, length, length]),
        device,
    )
}

/// One Swin block: attention within windows, then a feed-forward step, each after a layer norm
/// and added to its input.
#[derive(Module, Debug)]
struct SwinBlock {
    layernorm_before: LayerNorm,
    attention: WindowAttention,
    layernorm_after: LayerNorm,
    intermediate: Linear,
    output: Linear,
    shifted: bool,
}

impl SwinBlock {
    /// The block over `x`, `[batch, height × width, channels]`, patches row by row.
    fn forward(&self, x: Tensor<3>, height: usize, width: usize) -> Tensor<3> {
        let [batch, _, channels] = x.dims();
        // A grid no bigger than a window is one window, never shifted.
        let shift = if self.shifted && height.min(width) > WINDOW {
            SHIFT
        } else {
            0
        };
        let signed = isize::try_from(shift).unwrap_or(0);
        let mut grid = self
            .layernorm_before
            .forward(x.clone())
            .reshape([batch, height, width, channels]);
        if shift > 0 {
            grid = grid.roll(&[-signed, -signed], &[1, 2]);
        }
        let (rows, columns) = (height / WINDOW, width / WINDOW);
        let windows = grid
            .reshape([batch, rows, WINDOW, columns, WINDOW, channels])
            .permute([0, 1, 3, 2, 4, 5])
            .reshape([batch * rows * columns, WINDOW * WINDOW, channels]);
        let device = windows.device();
        let mask = (shift > 0).then(|| shift_mask(height, width, &device));
        let mut grid = self
            .attention
            .forward(windows, mask)
            .reshape([batch, rows, columns, WINDOW, WINDOW, channels])
            .permute([0, 1, 3, 2, 4, 5])
            .reshape([batch, height, width, channels]);
        if shift > 0 {
            grid = grid.roll(&[signed, signed], &[1, 2]);
        }
        let x = x + grid.reshape([batch, height * width, channels]);
        let stepped = self.output.forward(gelu(
            self.intermediate
                .forward(self.layernorm_after.forward(x.clone())),
        ));
        x + stepped
    }
}

/// Neighbouring patches merged in pairs of rows and columns: the four side by side, a layer
/// norm, and a linear layer to twice the channels.
#[derive(Module, Debug)]
struct PatchMerging {
    reduction: Linear,
    norm: LayerNorm,
}

impl PatchMerging {
    fn forward(&self, x: Tensor<3>, height: usize, width: usize) -> Tensor<3> {
        let [batch, _, channels] = x.dims();
        // The reference's order: down the first column of each 2 × 2, then the second.
        let merged = x
            .reshape([batch, height / 2, 2, width / 2, 2, channels])
            .permute([0, 1, 3, 4, 2, 5])
            .reshape([batch, height * width / 4, 4 * channels]);
        self.reduction.forward(self.norm.forward(merged))
    }
}

/// One stage: its blocks, then (for all but the last) the merging of patches.
#[derive(Module, Debug)]
struct Stage {
    blocks: Vec<SwinBlock>,
    downsample: Option<PatchMerging>,
}

/// The projection to the embedding: a linear layer, ReLU, another.
#[derive(Module, Debug)]
pub(crate) struct Projection {
    linear1: Linear,
    linear2: Linear,
}

impl Projection {
    /// A projection from `width` numbers to an embedding, with random weights.
    pub(crate) fn init(width: usize, device: &Device) -> Self {
        Self {
            linear1: LinearConfig::new(width, EMBEDDING).init(device),
            linear2: LinearConfig::new(EMBEDDING, EMBEDDING).init(device),
        }
    }

    /// Each row of `x` projected and scaled to unit length.
    pub(crate) fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let projected = self.linear2.forward(relu(self.linear1.forward(x)));
        let length = projected
            .clone()
            .powi_scalar(2)
            .sum_dim(1)
            .sqrt()
            .clamp_min(1.0e-12);
        projected / length
    }
}

/// LAION CLAP's audio encoder and its projection.
#[derive(Module, Debug)]
pub struct SoundEncoder {
    batch_norm: BatchNorm,
    patch_embed: PatchEmbed,
    layers: Vec<Stage>,
    norm: LayerNorm,
    projection: Projection,
}

/// For each output frame of [`stretch`], the four input frames read and their weights.
fn stretch_taps() -> [(Vec<i64>, Vec<f32>); 4] {
    const A: f32 = -0.75;
    let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let far = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    let last = mel::FRAMES - 1;
    let out = 4 * PICTURE;
    #[allow(clippy::cast_precision_loss, reason = "about a thousand")]
    let scale = last as f32 / (out - 1) as f32;
    let mut taps: [(Vec<i64>, Vec<f32>); 4] = Default::default();
    for frame in 0..out {
        #[allow(clippy::cast_precision_loss, reason = "about a thousand")]
        let at = scale * frame as f32;
        let floor = at.floor();
        let t = at - floor;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a frame index"
        )]
        let base = floor as usize;
        let weights = [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)];
        for (offset, ((indices, values), weight)) in taps.iter_mut().zip(weights).enumerate() {
            let index = (base + offset).saturating_sub(1).min(last);
            indices.push(i64::try_from(index).unwrap_or(0));
            values.push(weight);
        }
    }
    taps
}

/// `x`, `[batch, FRAMES, BANDS]`, stretched to `[batch, 4 × PICTURE, BANDS]` by bicubic
/// interpolation with the corners aligned, as `torch.nn.functional.interpolate` does it.
fn stretch(x: Tensor<3>) -> Tensor<3> {
    let device = x.device();
    let out = 4 * PICTURE;
    let mut sum: Option<Tensor<3>> = None;
    for (indices, weights) in stretch_taps() {
        let indices = Tensor::<1, Int>::from_data(TensorData::new(indices, [out]), &device);
        let weights = Tensor::<3>::from_data(TensorData::new(weights, [1, out, 1]), &device);
        let term = x.clone().select(1, indices) * weights;
        sum = Some(match sum {
            Some(s) => s + term,
            None => term,
        });
    }
    sum.unwrap_or(x)
}

impl SoundEncoder {
    /// The encoder with random weights, to load published weights into.
    pub fn init(device: &Device) -> Self {
        let linear = |from, to, bias| LinearConfig::new(from, to).with_bias(bias).init(device);
        let norm = |width| LayerNormConfig::new(width).init(device);
        let layers = DEPTHS
            .iter()
            .zip(HEADS)
            .enumerate()
            .map(|(stage, (&depth, heads))| {
                let width = WIDTH << stage;
                Stage {
                    blocks: (0..depth)
                        .map(|block| SwinBlock {
                            layernorm_before: norm(width),
                            attention: WindowAttention {
                                relative_position_bias_table: Param::from_tensor(Tensor::zeros(
                                    [(2 * WINDOW - 1).pow(2), heads],
                                    device,
                                )),
                                query: linear(width, width, true),
                                key: linear(width, width, true),
                                value: linear(width, width, true),
                                output: linear(width, width, true),
                                heads,
                            },
                            layernorm_after: norm(width),
                            intermediate: linear(width, 4 * width, true),
                            output: linear(4 * width, width, true),
                            shifted: block % 2 == 1,
                        })
                        .collect(),
                    downsample: (stage + 1 < DEPTHS.len()).then(|| PatchMerging {
                        reduction: linear(4 * width, 2 * width, false),
                        norm: norm(4 * width),
                    }),
                }
            })
            .collect();
        Self {
            batch_norm: BatchNormConfig::new(mel::BANDS).init(device),
            patch_embed: PatchEmbed {
                proj: Conv2dConfig::new([1, WIDTH], [PATCH, PATCH])
                    .with_stride([PATCH, PATCH])
                    .init(device),
                norm: norm(WIDTH),
            },
            layers,
            norm: norm(FEATURES),
            projection: Projection::init(FEATURES, device),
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

    /// The encoder's 1,024 numbers for each spectrogram in `mel`, `[batch, FRAMES, BANDS]`,
    /// before the projection: the last stage's patches averaged.
    pub fn pooled(&self, mel: Tensor<3>) -> Tensor<2> {
        let [batch, _, bands] = mel.dims();
        let normalised = self.batch_norm.forward(mel.swap_dims(1, 2)).swap_dims(1, 2);
        // Four strips of 256 frames, one above the other, each with the bands down the side.
        let picture = stretch(normalised)
            .reshape([batch, 4, PICTURE, bands])
            .swap_dims(2, 3)
            .reshape([batch, 1, PICTURE, PICTURE]);
        let patches = self.patch_embed.proj.forward(picture);
        let [_, channels, mut height, mut width] = patches.dims();
        let mut x = self.patch_embed.norm.forward(
            patches
                .reshape([batch, channels, height * width])
                .swap_dims(1, 2),
        );
        for stage in &self.layers {
            for block in &stage.blocks {
                x = block.forward(x, height, width);
            }
            if let Some(merging) = &stage.downsample {
                x = merging.forward(x, height, width);
                height /= 2;
                width /= 2;
            }
        }
        self.norm.forward(x).mean_dim(1).squeeze_dim::<2>(1)
    }

    /// The embedding of each spectrogram in `mel`, `[batch, FRAMES, BANDS]`: `[batch,
    /// EMBEDDING]`, each of unit length.
    pub fn forward(&self, mel: Tensor<3>) -> Tensor<2> {
        self.projection.forward(self.pooled(mel))
    }

    /// The embedding of up to ten seconds of mono sound at 48 kHz.
    ///
    /// # Errors
    ///
    /// The recording is empty or longer than ten seconds.
    pub fn embed(&self, samples: &[f32], device: &Device) -> Result<Vec<f32>, Error> {
        let spectrogram = mel::spectrogram(samples)?;
        let mel = Tensor::<3>::from_data(
            TensorData::new(spectrogram, [1, mel::FRAMES, mel::BANDS]),
            device,
        );
        self.forward(mel)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Output(format!("{e:?}")))
    }
}

#[cfg(test)]
mod tests;
