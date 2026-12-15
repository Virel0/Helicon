//! Text reader: the characters on one line of text cropped from a picture, for reading signs
//! and captions found by the [text finder](crate::text_finder).
//!
//! The layers are PP-OCRv6 small's text recogniser, as PaddlePaddle publishes it (Apache-2.0):
//! its published inference graph, with the backbone's batch norms already folded into its
//! convolutions. The backbone ([`crate::lcnet`]'s, as the text finder's) reads a line 48 pixels
//! high down to 3 rows at a quarter of its width; an average pool makes that one row at an
//! eighth. A neck (SVTR's: two 1 × 1 convolutions and a 1 × 7 depthwise one, each with a batch
//! norm and swish, and two pre-norm transformer layers of 8 heads, 120 wide) reads along the
//! row, and a linear layer gives every eighth of the width a probability for each of 18,710
//! classes: the blank, the 18,708 characters of the publisher's dictionary, and a space. CTC
//! decoding ([`TextReader::decode`]) reads the text from them.
//!
//! [`TextReader::prepare`] reads a crop as the publisher's pipeline does: a crop at least one
//! and a half times as tall as it is wide is turned a quarter anticlockwise first (vertical
//! text then runs left to right), then it's resized to 48 pixels high and as wide as its shape
//! asks, at least 320 wide counting the padding, with OpenCV's arithmetic
//! ([`crate::picture`]), its colours in blue, green, red order scaled to -1 to 1. [`crop`] cuts
//! the line out of a picture from the text finder's corners as the publisher's pipeline does,
//! tilted lines straightened.

use std::path::Path;

use burn::module::Module;
use burn::nn::PaddingConfig2d;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::{silu, softmax};
use burn::tensor::module::avg_pool2d;
use burn::tensor::ops::AvgPoolOptions;
use burn::tensor::{Bytes, DType, Device, Tensor, TensorData};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleSnapshot};

mod crop;

pub use crop::{crop, crop_rectangle};

use crate::lcnet::{Block, Kind, Stem, block, down};
use crate::{Error, NoParamIds};

/// The height every line is read at.
pub const HEIGHT: usize = 48;

/// The narrowest a line is read at, padding included.
pub const MIN_WIDTH: usize = 320;

/// The widest a line is read at.
pub const MAX_WIDTH: usize = 3200;

/// How many classes each step scores: the blank, the dictionary's characters, and a space.
pub const CLASSES: usize = 18_710;

/// The neck's width.
const WIDTH: usize = 120;

/// The neck's attention heads.
const HEADS: usize = 8;

/// The scale of each head's queries, as published (15^-1/2 in 32 bits).
const QUERY_SCALE: f64 = 0.258_198_887_109_756_47;

/// The epsilon of the batch norms and the layer norms inside the neck's transformer layers.
const EPSILON: f64 = 1.0e-5;

/// The epsilon of the layer norm after them.
const FINAL_EPSILON: f64 = 1.0e-6;

/// The backbone's blocks in order.
const BLOCKS: [Kind; 13] = [
    block(96, true),
    block(96, false),
    block(96, false),
    down(96, [2, 1]),
    block(192, true),
    block(192, false),
    block(192, true),
    block(192, false),
    block(192, true),
    block(192, false),
    down(192, [2, 1]),
    block(384, true),
    block(384, false),
];

/// PP-OCRv6 small's text recogniser. Its layers are declared in the order its published graph
/// first uses their weights, which is how the converter pairs them with the published ones.
#[derive(Module, Debug)]
pub struct TextReader {
    stem: Stem,
    blocks: Vec<Block>,
    /// The way round the transformer: a 1 × 1 convolution to the neck's width.
    shortcut: Normed,
    /// Into the transformer: a 1 × 1 convolution to the neck's width, then a 1 × 7 depthwise
    /// convolution added back.
    narrow: Normed,
    mix: Normed,
    layers: Vec<Layer>,
    norm: LayerNorm,
    head: Linear,
}

/// A convolution without a bias, a batch norm and swish.
#[derive(Module, Debug)]
struct Normed {
    conv: Conv2d,
    norm: BatchNorm,
}

/// A pre-norm transformer layer: attention, then a swish feed-forward twice as wide, each
/// added back.
#[derive(Module, Debug)]
struct Layer {
    attention_norm: LayerNorm,
    qkv: Linear,
    out: Linear,
    feed_forward_norm: LayerNorm,
    up: Linear,
    down: Linear,
}

impl Normed {
    fn new(conv: Conv2dConfig, width: usize, device: &Device) -> Self {
        Self {
            conv: conv.with_bias(false).init(device),
            norm: BatchNormConfig::new(width)
                .with_epsilon(EPSILON)
                .init(device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        silu(self.norm.forward(self.conv.forward(x)))
    }
}

impl Layer {
    fn new(device: &Device) -> Self {
        let norm = || {
            LayerNormConfig::new(WIDTH)
                .with_epsilon(EPSILON)
                .init(device)
        };
        Self {
            attention_norm: norm(),
            qkv: LinearConfig::new(WIDTH, 3 * WIDTH).init(device),
            out: LinearConfig::new(WIDTH, WIDTH).init(device),
            feed_forward_norm: norm(),
            up: LinearConfig::new(WIDTH, 2 * WIDTH).init(device),
            down: LinearConfig::new(2 * WIDTH, WIDTH).init(device),
        }
    }

    /// `[lines, steps, width]` to the same.
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [lines, steps, _] = x.dims();
        let head = WIDTH / HEADS;
        // [lines, steps, 3, heads, head] → [3, lines, heads, steps, head]
        let qkv = self
            .qkv
            .forward(self.attention_norm.forward(x.clone()))
            .reshape([lines, steps, 3, HEADS, head])
            .permute([2, 0, 3, 1, 4]);
        let part = |i: usize| {
            qkv.clone()
                .narrow(0, i, 1)
                .reshape([lines, HEADS, steps, head])
        };
        let scores = (part(0) * QUERY_SCALE).matmul(part(1).swap_dims(2, 3));
        let attended = softmax(scores, 3)
            .matmul(part(2))
            .swap_dims(1, 2)
            .reshape([lines, steps, WIDTH]);
        let x = x + self.out.forward(attended);
        let y = self.down.forward(silu(
            self.up.forward(self.feed_forward_norm.forward(x.clone())),
        ));
        x + y
    }
}

impl TextReader {
    /// The model with random weights, to load published weights into.
    pub fn init(device: &Device) -> Self {
        let pointwise = |from: usize| Conv2dConfig::new([from, WIDTH], [1, 1]);
        Self {
            stem: Stem::new(48, device),
            blocks: BLOCKS
                .iter()
                .map(|&kind| Block::new(kind, device))
                .collect(),
            shortcut: Normed::new(pointwise(384), WIDTH, device),
            narrow: Normed::new(pointwise(384), WIDTH, device),
            mix: Normed::new(
                Conv2dConfig::new([WIDTH, WIDTH], [1, 7])
                    .with_padding(PaddingConfig2d::Explicit(0, 3, 0, 3))
                    .with_groups(WIDTH),
                WIDTH,
                device,
            ),
            layers: (0..2).map(|_| Layer::new(device)).collect(),
            norm: LayerNormConfig::new(WIDTH)
                .with_epsilon(FINAL_EPSILON)
                .init(device),
            head: LinearConfig::new(WIDTH, CLASSES).init(device),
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

    /// A crop as the model reads it, from `rgb`: `width` by `height` pixels row by row, each
    /// red, green and blue from 0 to 255. Gives the line `[1, 3, 48, width]`, padded with zeros
    /// to the width the publisher pads it to, and how many of those columns are the line's.
    ///
    /// # Errors
    ///
    /// The size is zero, or `rgb` isn't a picture of that size.
    pub fn prepare(
        rgb: &[u8],
        width: usize,
        height: usize,
        device: &Device,
    ) -> Result<(Tensor<4>, usize), Error> {
        let (pixels, width, height) = upright(rgb, width, height)?;
        let (resized_width, padded_width) = Self::input_size(width, height);
        let resized = crate::picture::resize(&pixels, width, height, 3, resized_width, HEIGHT)?;
        let mut planes = vec![0.0_f32; 3 * HEIGHT * padded_width];
        for (plane, colour) in [2_usize, 1, 0].into_iter().enumerate() {
            let values = resized.iter().skip(colour).step_by(3);
            for (i, &v) in values.enumerate() {
                let (y, x) = (i / resized_width, i % resized_width);
                if let Some(slot) = planes.get_mut((plane * HEIGHT + y) * padded_width + x) {
                    // In 32 bits, as the publisher's: divided by 255, less a half, over a half.
                    *slot = (f32::from(v) / 255.0 - 0.5) / 0.5;
                }
            }
        }
        Ok((
            Tensor::from_data(
                TensorData::new(planes, [1, 3, HEIGHT, padded_width]),
                device,
            ),
            resized_width,
        ))
    }

    /// The width an upright crop of `width` by `height` is resized to, and the width it's
    /// padded to, as the publisher's `OCRReisizeNormImg` works them out: 48 pixels high and as
    /// wide as its shape (rounded up), within at least 320 and at most 3,200 for the padding.
    pub fn input_size(width: usize, height: usize) -> (usize, usize) {
        #[allow(clippy::cast_precision_loss, reason = "picture sides")]
        let ratio = width as f64 / height.max(1) as f64;
        #[allow(clippy::cast_precision_loss, reason = "picture sides")]
        let widest = ratio.max(MIN_WIDTH as f64 / HEIGHT as f64);
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "truncated as the publisher's int() does"
        )]
        let padded = (HEIGHT as f64 * widest) as usize;
        if padded > MAX_WIDTH {
            return (MAX_WIDTH, MAX_WIDTH);
        }
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "rounded up as the publisher's math.ceil() does"
        )]
        let wanted = (HEIGHT as f64 * ratio).ceil() as usize;
        (wanted.min(padded).max(1), padded)
    }

    /// Each step's probabilities for every class, `[lines, steps, classes]`, for lines from
    /// [`TextReader::prepare`] (a batch's lines padded to the same width with zeros).
    pub fn probabilities(&self, lines: Tensor<4>) -> Tensor<3> {
        let mut x = self.stem.forward(lines);
        for block in &self.blocks {
            x = block.forward(x);
        }
        let x = avg_pool2d(
            x,
            AvgPoolOptions {
                kernel_size: [3, 2],
                stride: [3, 2],
                padding: [(0, 0), (0, 0)],
                count_include_pad: false,
                ceil_mode: false,
            },
        );
        let shortcut = self.shortcut.forward(x.clone());
        let narrowed = self.narrow.forward(x);
        let x = narrowed.clone() + self.mix.forward(narrowed);
        // [lines, width, 1, steps] → [lines, steps, width]
        let [lines, width, _, steps] = x.dims();
        let mut y = x.reshape([lines, width, steps]).swap_dims(1, 2);
        for layer in &self.layers {
            y = layer.forward(y);
        }
        let y = self.norm.forward(y) + shortcut.reshape([lines, width, steps]).swap_dims(1, 2);
        softmax(self.head.forward(y), 2)
    }

    /// The text and its score from one line's probabilities, `[steps, classes]` row by row, as
    /// the publisher's `CTCLabelDecode` reads them: each step's most likely class, repeats of
    /// the one before dropped, then blanks; the score is the mean probability of the classes
    /// kept, or 0 when none is. `characters` are the dictionary's, in order.
    pub fn decode(probabilities: &[f32], characters: &[String]) -> (String, f32) {
        let mut text = String::new();
        let mut kept = Vec::new();
        let mut previous = None;
        for step in probabilities.chunks(CLASSES) {
            let mut best = (0, f32::NEG_INFINITY);
            for (class, &p) in step.iter().enumerate() {
                if p > best.1 {
                    best = (class, p);
                }
            }
            let (class, p) = best;
            if previous != Some(class) && class != 0 {
                text.push_str(&character(class, characters));
                kept.push(p);
            }
            previous = Some(class);
        }
        #[allow(clippy::cast_precision_loss, reason = "a line's steps")]
        let score = if kept.is_empty() {
            0.0
        } else {
            kept.iter().sum::<f32>() / kept.len() as f32
        };
        (text, score)
    }

    /// The dictionary's characters from the file the converter writes beside the model, one a
    /// line.
    pub fn characters(text: &str) -> Vec<String> {
        text.lines().map(str::to_owned).collect()
    }
}

/// The text of `class`: the dictionary's character before it (the blank comes first), or the
/// space after them.
fn character(class: usize, characters: &[String]) -> String {
    characters
        .get(class - 1)
        .cloned()
        .unwrap_or_else(|| " ".to_owned())
}

/// The crop turned a quarter anticlockwise when it's at least one and a half times as tall as
/// it is wide, as the publisher's `get_rotate_crop_image` turns it (`np.rot90`), and its size.
/// [`TextReader::prepare`] turns crops with it; it's here for checks of what the model reads.
///
/// # Errors
///
/// The size is zero, or `rgb` isn't a picture of that size.
pub fn upright(rgb: &[u8], width: usize, height: usize) -> Result<(Vec<u8>, usize, usize), Error> {
    if width == 0 || height == 0 || rgb.len() != width * height * 3 {
        return Err(Error::Input(format!(
            "{} bytes aren't a {width}×{height} RGB picture",
            rgb.len()
        )));
    }
    #[allow(clippy::cast_precision_loss, reason = "picture sides")]
    let tall = height as f64 / width as f64 >= 1.5;
    if !tall {
        return Ok((rgb.to_vec(), width, height));
    }
    // The turned picture is `height` wide and `width` high; its pixel (x, y) is the crop's
    // (width - 1 - y, x).
    let mut out = Vec::with_capacity(rgb.len());
    for y in 0..width {
        for x in 0..height {
            let from = (x * width + (width - 1 - y)) * 3;
            out.extend_from_slice(rgb.get(from..from + 3).unwrap_or(&[0, 0, 0]));
        }
    }
    Ok((out, height, width))
}

#[cfg(test)]
mod tests;
