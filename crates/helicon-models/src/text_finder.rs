//! Text finder: where the lines of text in a picture are, as boxes of four corners, for
//! reading signs and captions in video frames.
//!
//! The layers are PP-OCRv6 small's text detector, as PaddlePaddle publishes it (Apache-2.0):
//! its published inference graph, whose batch norms and re-parameterised convolutions the
//! publisher has already folded into plain convolutions with biases, so its weights load as
//! they are. A stem of convolutions and a max pool reads the picture at a quarter of its size;
//! four stages of blocks (a depthwise 3 × 3 convolution, sometimes a squeeze-and-excitation,
//! then a GELU feed-forward added back) halve it three more times; a feature pyramid brings the
//! four stages to the same width, adds each to the one above, and smooths each with a 7 × 7
//! depthwise convolution and a squeeze-and-excitation; and a head upsamples twice to a
//! probability of text for every pixel of the picture as read ([`TextFinder::probabilities`]).
//! [`boxes`] turns that map into boxes as the publisher's post-processing does.
//!
//! [`TextFinder::prepare`] reads a picture as the publisher's pre-processing does: its longest
//! side made at most [`LIMIT`] pixels, each side rounded to a multiple of 32, resized with
//! OpenCV's arithmetic ([`crate::picture`]), its colours in blue, green, red order and scaled
//! by ImageNet's means and deviations.

use std::path::Path;

use burn::module::Module;
use burn::nn::conv::{Conv2d, ConvTranspose2d, ConvTranspose2dConfig};
use burn::tensor::activation::{relu, sigmoid};
use burn::tensor::module::interpolate;
use burn::tensor::ops::{InterpolateMode, InterpolateOptions};
use burn::tensor::{Bytes, DType, Device, Tensor, TensorData};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleSnapshot};

use crate::lcnet::{Block, Kind, Squeeze, Stem, block, conv, down};
use crate::{Error, NoParamIds};

pub mod boxes;
mod geometry;
mod outline;

pub use boxes::{Found, Settings};

/// The most pixels the longer side of a picture is read at.
pub const LIMIT: usize = 960;

/// What every side of a picture as read is a multiple of: the network halves it five times.
const MULTIPLE: usize = 32;

/// Each colour's mean, from 0 to 1, in the order the model reads them: blue, green, red.
const MEAN: [f64; 3] = [0.485, 0.456, 0.406];

/// Each colour's standard deviation, in the same order.
const DEVIATION: [f64; 3] = [0.229, 0.224, 0.225];

/// The slope of the pyramid's gates, as published (0.2 in 32 bits).
const PYRAMID_GATE: f64 = 0.200_000_002_980_232_24;

/// The pyramid's width.
const PYRAMID: usize = 96;

/// The width of each pyramid level after smoothing, before they're joined.
const LEVEL: usize = 24;

/// The backbone's blocks in order; a stage ends before each block that halves the picture and
/// at the end.
const BLOCKS: [Kind; 13] = [
    block(48, true),
    block(48, false),
    down(48, [2, 2]),
    block(96, true),
    block(96, false),
    down(96, [2, 2]),
    block(192, true),
    block(192, false),
    block(192, true),
    block(192, false),
    down(192, [2, 2]),
    block(384, true),
    block(384, false),
];

/// PP-OCRv6 small's text detector. Its layers are declared in the order its published graph
/// first uses their weights, which is how the converter pairs them with the published ones.
#[derive(Module, Debug)]
pub struct TextFinder {
    stem: Stem,
    blocks: Vec<Block>,
    /// Each stage's output brought to the pyramid's width, the deepest first.
    lateral: Vec<Lateral>,
    /// Each pyramid level smoothed, the deepest first.
    smooth: Vec<Smooth>,
    head: Head,
}

/// A 1 × 1 convolution to the pyramid's width, then a squeeze-and-excitation added back.
#[derive(Module, Debug)]
struct Lateral {
    conv: Conv2d,
    squeeze: Squeeze,
}

/// A depthwise 7 × 7 convolution, a 1 × 1 convolution to a level's width, then a
/// squeeze-and-excitation added back.
#[derive(Module, Debug)]
struct Smooth {
    depthwise: Conv2d,
    conv: Conv2d,
    squeeze: Squeeze,
}

/// A 3 × 3 convolution, ReLU, then two 2 × 2 transposed convolutions that double the size, and
/// the sigmoid. The finder's gives the probability of text; training adds a second, for the
/// threshold map of differentiable binarisation.
#[derive(Module, Debug)]
pub struct Head {
    conv: Conv2d,
    up: ConvTranspose2d,
    out: ConvTranspose2d,
}

impl Head {
    /// A head with random weights.
    pub fn init(device: &Device) -> Self {
        Head {
            conv: conv([4 * LEVEL, LEVEL], 3, 1, 1, 1, true, device),
            up: transposed(LEVEL, LEVEL, device),
            out: transposed(LEVEL, 1, device),
        }
    }

    /// The head's map before the sigmoid, `[pictures, 1, height, width]` at the picture's
    /// size, from the joined pyramid ([`TextFinder::features`]).
    pub fn logits(&self, features: Tensor<4>) -> Tensor<4> {
        let x = relu(self.conv.forward(features));
        let x = relu(self.up.forward(x));
        self.out.forward(x)
    }
}

fn transposed(from: usize, to: usize, device: &Device) -> ConvTranspose2d {
    ConvTranspose2dConfig::new([from, to], [2, 2])
        .with_stride([2, 2])
        .init(device)
}

/// Repeats every pixel `times` times across and down: nearest-neighbour upsampling by a whole
/// factor. (Burn's interpolation does it many times faster than repeating by reshaping.)
fn upsample(x: Tensor<4>, times: usize) -> Tensor<4> {
    let [_, _, h, w] = x.dims();
    interpolate(
        x,
        InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([h * times, w * times]),
    )
}

impl TextFinder {
    /// The model with random weights, to load published weights into.
    pub fn init(device: &Device) -> Self {
        let stem = Stem::new(24, device);
        let blocks = BLOCKS
            .iter()
            .map(|&kind| Block::new(kind, device))
            .collect();
        let stages = [384, 192, 96, 48];
        let lateral = stages
            .iter()
            .map(|&width| Lateral {
                conv: conv([width, PYRAMID], 1, 1, 0, 1, false, device),
                squeeze: Squeeze::new(PYRAMID, PYRAMID / 4, device),
            })
            .collect();
        let smooth = stages
            .iter()
            .map(|_| Smooth {
                depthwise: conv([PYRAMID, PYRAMID], 7, 1, 3, PYRAMID, true, device),
                conv: conv([PYRAMID, LEVEL], 1, 1, 0, 1, false, device),
                squeeze: Squeeze::new(LEVEL, LEVEL / 4, device),
            })
            .collect();
        let head = Head::init(device);
        Self {
            stem,
            blocks,
            lateral,
            smooth,
            head,
        }
    }

    /// The model with its backbone (the stem and the blocks) kept out of training: only the
    /// pyramid and the head learn.
    #[must_use]
    pub fn with_backbone_fixed(self) -> Self {
        Self {
            stem: self.stem.no_grad(),
            blocks: self.blocks.into_iter().map(Module::no_grad).collect(),
            ..self
        }
    }

    /// The model from a Burnpack, as Helicon publishes it.
    ///
    /// # Errors
    ///
    /// The file can't be read, or a weight is missing, unknown or the wrong shape.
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

    /// Writes the model as a Burnpack, at full precision as published.
    ///
    /// # Errors
    ///
    /// The file can't be written.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let mut store = BurnpackStore::from_file(path)
            .auto_extension(false)
            .with_to_adapter(NoParamIds);
        self.save_into(&mut store)
            .map_err(|e| Error::Weights(format!("{} can't be written: {e}", path.display())))
    }

    /// The size a picture of `width` by `height` is read at, `(width, height)`: its longest side
    /// made at most [`LIMIT`], then each side rounded to the nearest multiple of 32 (halves to
    /// even), at least 32, as the publisher's `DetResizeForTest` does.
    pub fn input_size(width: usize, height: usize) -> (usize, usize) {
        let longest = width.max(height);
        #[allow(clippy::cast_precision_loss, reason = "picture sides")]
        let ratio = if longest > LIMIT {
            LIMIT as f64 / longest as f64
        } else {
            1.0
        };
        let side = |n: usize| {
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "picture sides, truncated as the publisher's int() does"
            )]
            let scaled = (n as f64 * ratio) as usize;
            #[allow(clippy::cast_precision_loss, reason = "picture sides")]
            let multiples = (scaled as f64 / MULTIPLE as f64).round_ties_even();
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a whole number of multiples"
            )]
            let rounded = multiples as usize * MULTIPLE;
            rounded.max(MULTIPLE)
        };
        (side(width), side(height))
    }

    /// A picture as the model reads it, from `rgb`: `width` by `height` pixels row by row, each
    /// red, green and blue from 0 to 255. Gives `[1, 3, height, width]` at the size
    /// [`TextFinder::input_size`] says, in blue, green, red order, each colour scaled as the
    /// publisher's `NormalizeImage` scales it (in 32 bits: the byte times `1 / 255 / deviation`,
    /// plus `-mean / deviation`).
    ///
    /// A picture whose sides add up to less than 64 is first padded with black to at least
    /// 32 × 32, as the publisher pads it.
    ///
    /// # Errors
    ///
    /// The size is zero, or `rgb` isn't a picture of that size.
    pub fn prepare(
        rgb: &[u8],
        width: usize,
        height: usize,
        device: &Device,
    ) -> Result<Tensor<4>, Error> {
        let (pixels, width, height) = padded(rgb, width, height)?;
        let (to_width, to_height) = Self::input_size(width, height);
        let resized = crate::picture::resize(&pixels, width, height, 3, to_width, to_height)?;
        let area = to_width * to_height;
        let mut planes = Vec::with_capacity(3 * area);
        for (plane, (mean, deviation)) in MEAN.iter().zip(DEVIATION).enumerate() {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "as the publisher, in 32 bits"
            )]
            let (scale, shift) = ((1.0 / 255.0 / deviation) as f32, (-mean / deviation) as f32);
            // Blue is the third byte of each pixel.
            planes.extend(
                resized
                    .iter()
                    .skip(2 - plane)
                    .step_by(3)
                    .map(|&v| f32::from(v) * scale + shift),
            );
        }
        Ok(Tensor::from_data(
            TensorData::new(planes, [1, 3, to_height, to_width]),
            device,
        ))
    }

    /// The probability of text at every pixel of each picture as read, `[pictures, 1, height,
    /// width]`, for pictures from [`TextFinder::prepare`].
    pub fn probabilities(&self, pictures: Tensor<4>) -> Tensor<4> {
        sigmoid(self.logits(self.features(pictures)))
    }

    /// The probability map before the sigmoid, from [`TextFinder::features`].
    pub fn logits(&self, features: Tensor<4>) -> Tensor<4> {
        self.head.logits(features)
    }

    /// The four pyramid levels smoothed and joined, `[pictures, 96, height / 4, width / 4]`:
    /// what the head reads.
    pub fn features(&self, pictures: Tensor<4>) -> Tensor<4> {
        let mut x = self.stem.forward(pictures);
        let mut stages = Vec::with_capacity(4);
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(x);
            let ends_stage = BLOCKS.get(i + 1).is_none_or(|next| next.shrinks());
            if ends_stage {
                stages.push(x.clone());
            }
        }
        // The pyramid, the deepest level first.
        let mut levels: Vec<Tensor<4>> = Vec::with_capacity(4);
        for (lateral, stage) in self.lateral.iter().zip(stages.into_iter().rev()) {
            let y = lateral.conv.forward(stage);
            let y = y.clone() + y.clone() * lateral.squeeze.gate(y, PYRAMID_GATE);
            let y = match levels.last() {
                Some(above) => y + upsample(above.clone(), 2),
                None => y,
            };
            levels.push(y);
        }
        let count = levels.len();
        let joined: Vec<Tensor<4>> = self
            .smooth
            .iter()
            .zip(levels)
            .enumerate()
            .map(|(i, (smooth, level))| {
                let y = smooth.conv.forward(smooth.depthwise.forward(level));
                let y = y.clone() + y.clone() * smooth.squeeze.gate(y, PYRAMID_GATE);
                let times = 1 << (count - 1 - i);
                if times > 1 { upsample(y, times) } else { y }
            })
            .collect();
        Tensor::cat(joined, 1)
    }
}

/// The picture padded with black to at least 32 × 32 when its sides add up to less than 64,
/// as the publisher's `DetResizeForTest` pads it, and its new size.
fn padded(rgb: &[u8], width: usize, height: usize) -> Result<(Vec<u8>, usize, usize), Error> {
    if width == 0 || height == 0 || rgb.len() != width * height * 3 {
        return Err(Error::Input(format!(
            "{} bytes aren't a {width}×{height} RGB picture",
            rgb.len()
        )));
    }
    if width + height >= 2 * MULTIPLE {
        return Ok((rgb.to_vec(), width, height));
    }
    let (wide, high) = (width.max(MULTIPLE), height.max(MULTIPLE));
    let mut out = vec![0; wide * high * 3];
    for (row, line) in rgb.chunks(width * 3).enumerate() {
        if let Some(target) = out.get_mut(row * wide * 3..row * wide * 3 + width * 3) {
            target.copy_from_slice(line);
        }
    }
    Ok((out, wide, high))
}

#[cfg(test)]
mod tests;
