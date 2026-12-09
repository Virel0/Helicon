//! Image encoder: a picture into 1,280 numbers that say what's in it, for the small classifiers
//! each server trains on top (credits over pictures first).
//!
//! The layers are MobileNetV4 conv small's, as timm trained it on ImageNet-1k (Apache-2.0), so its
//! published weights load as they are: a stem convolution, five stages of plain convolutions and
//! universal inverted bottlenecks (an optional depthwise convolution, a pointwise expansion, an
//! optional depthwise convolution, a pointwise projection), the mean over the picture, and a
//! 1×1 convolution to 1,280 numbers. Every convolution is followed by a batch norm, read with
//! its running statistics. ImageNet's 1,000-class classifier is kept for checks. It's all
//! convolutions, so a picture of any size is read; it was trained on [`SIZE`]-pixel squares.

use std::path::Path;

use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, Linear, LinearConfig, PaddingConfig2d};
use burn::tensor::activation::relu;
use burn::tensor::{Bytes, DType, Device, Tensor, TensorData};
use burn_store::{
    BurnpackStore, FloatCastAdapter, HalfPrecisionAdapter, ModuleAdapter, ModuleSnapshot,
};

use crate::{Error, NoParamIds};

/// The width and height of the pictures the model was trained on.
pub const SIZE: usize = 224;

/// The numbers [`ImageEncoder::features`] gives for a picture.
pub const FEATURES: usize = 1280;

/// The numbers [`ImageEncoder::pooled`] gives for a picture: the last stage's width.
pub const POOLED: usize = 960;

/// ImageNet's classes, the classifier's outputs.
pub const CLASSES: usize = 1000;

/// Each colour's mean over ImageNet, from 0 to 1, in the order red, green, blue.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];

/// Each colour's standard deviation over ImageNet.
const DEVIATION: [f32; 3] = [0.229, 0.224, 0.225];

/// The stem's width.
const STEM: usize = 32;

/// The batch norms' epsilon, as trained.
const EPSILON: f64 = 1e-5;

/// One block of the network, as published.
#[derive(Clone, Copy)]
enum Kind {
    /// A convolution, a batch norm and ReLU.
    Conv {
        out: usize,
        kernel: usize,
        stride: usize,
    },
    /// A universal inverted bottleneck; a kernel of 0 leaves that depthwise convolution out.
    Bottleneck {
        out: usize,
        start: usize,
        middle: usize,
        stride: usize,
        expand: usize,
    },
}

const fn conv(out: usize, kernel: usize, stride: usize) -> Kind {
    Kind::Conv {
        out,
        kernel,
        stride,
    }
}

const fn bottleneck(out: usize, start: usize, middle: usize, stride: usize, expand: usize) -> Kind {
    Kind::Bottleneck {
        out,
        start,
        middle,
        stride,
        expand,
    }
}

/// MobileNetV4 conv small's five stages.
const STAGES: [&[Kind]; 5] = [
    &[conv(32, 3, 2), conv(32, 1, 1)],
    &[conv(96, 3, 2), conv(64, 1, 1)],
    &[
        bottleneck(96, 5, 5, 2, 3),
        bottleneck(96, 0, 3, 1, 2),
        bottleneck(96, 0, 3, 1, 2),
        bottleneck(96, 0, 3, 1, 2),
        bottleneck(96, 0, 3, 1, 2),
        bottleneck(96, 3, 0, 1, 4),
    ],
    &[
        bottleneck(128, 3, 3, 2, 6),
        bottleneck(128, 5, 5, 1, 4),
        bottleneck(128, 0, 5, 1, 4),
        bottleneck(128, 0, 5, 1, 3),
        bottleneck(128, 0, 3, 1, 4),
        bottleneck(128, 0, 3, 1, 4),
    ],
    &[conv(POOLED, 1, 1)],
];

/// MobileNetV4 conv small.
#[derive(Module, Debug)]
pub struct ImageEncoder {
    conv_stem: Conv2d,
    bn1: BatchNorm,
    /// Each stage's blocks.
    blocks: Vec<Vec<Block>>,
    conv_head: Conv2d,
    norm_head: BatchNorm,
    classifier: Linear,
}

#[derive(Module, Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "14 blocks, built once; Burn's modules can't be boxed"
)]
enum Block {
    Conv(ConvBlock),
    Bottleneck(Bottleneck),
}

/// A convolution, a batch norm and ReLU.
#[derive(Module, Debug)]
struct ConvBlock {
    conv: Conv2d,
    bn1: BatchNorm,
}

/// A convolution and a batch norm.
#[derive(Module, Debug)]
struct ConvNorm {
    conv: Conv2d,
    bn: BatchNorm,
}

#[derive(Module, Debug)]
struct Bottleneck {
    /// A depthwise convolution before the expansion, without ReLU.
    dw_start: Option<ConvNorm>,
    /// The pointwise expansion, with ReLU.
    pw_exp: ConvNorm,
    /// A depthwise convolution after the expansion, with ReLU.
    dw_mid: Option<ConvNorm>,
    /// The pointwise projection, without ReLU.
    pw_proj: ConvNorm,
    /// Whether the block's input is added to its output: when it keeps the width and size.
    residual: bool,
}

/// A convolution without bias, padded by half its kernel; `groups` is the input's width for a
/// depthwise one, else 1.
fn conv2d(
    from: usize,
    to: usize,
    kernel: usize,
    stride: usize,
    groups: usize,
    device: &Device,
) -> Conv2d {
    let pad = kernel / 2;
    Conv2dConfig::new([from, to], [kernel, kernel])
        .with_stride([stride, stride])
        .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
        .with_groups(groups)
        .with_bias(false)
        .init(device)
}

fn norm(width: usize, device: &Device) -> BatchNorm {
    BatchNormConfig::new(width)
        .with_epsilon(EPSILON)
        .init(device)
}

impl ConvNorm {
    fn new(
        from: usize,
        to: usize,
        kernel: usize,
        stride: usize,
        groups: usize,
        device: &Device,
    ) -> Self {
        Self {
            conv: conv2d(from, to, kernel, stride, groups, device),
            bn: norm(to, device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.bn.forward(self.conv.forward(x))
    }
}

impl Block {
    fn new(kind: Kind, from: usize, device: &Device) -> Self {
        match kind {
            Kind::Conv {
                out,
                kernel,
                stride,
            } => Self::Conv(ConvBlock {
                conv: conv2d(from, out, kernel, stride, 1, device),
                bn1: norm(out, device),
            }),
            Kind::Bottleneck {
                out,
                start,
                middle,
                stride,
                expand,
            } => {
                let wide = from * expand;
                // The stride is the middle convolution's when there is one, else the first's.
                let start_stride = if middle > 0 { 1 } else { stride };
                Self::Bottleneck(Bottleneck {
                    dw_start: (start > 0)
                        .then(|| ConvNorm::new(from, from, start, start_stride, from, device)),
                    pw_exp: ConvNorm::new(from, wide, 1, 1, 1, device),
                    dw_mid: (middle > 0)
                        .then(|| ConvNorm::new(wide, wide, middle, stride, wide, device)),
                    pw_proj: ConvNorm::new(wide, out, 1, 1, 1, device),
                    residual: from == out && stride == 1,
                })
            }
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        match self {
            Self::Conv(block) => relu(block.bn1.forward(block.conv.forward(x))),
            Self::Bottleneck(block) => {
                let input = x.clone();
                let x = match &block.dw_start {
                    Some(start) => start.forward(x),
                    None => x,
                };
                let x = relu(block.pw_exp.forward(x));
                let x = match &block.dw_mid {
                    Some(middle) => relu(middle.forward(x)),
                    None => x,
                };
                let x = block.pw_proj.forward(x);
                if block.residual { x + input } else { x }
            }
        }
    }
}

impl ImageEncoder {
    /// The model with random weights, to load published weights into.
    pub fn init(device: &Device) -> Self {
        let mut from = STEM;
        let blocks = STAGES
            .iter()
            .map(|stage| {
                stage
                    .iter()
                    .map(|&kind| {
                        let block = Block::new(kind, from, device);
                        from = match kind {
                            Kind::Conv { out, .. } | Kind::Bottleneck { out, .. } => out,
                        };
                        block
                    })
                    .collect()
            })
            .collect();
        Self {
            conv_stem: conv2d(3, STEM, 3, 2, 1, device),
            bn1: norm(STEM, device),
            blocks,
            conv_head: conv2d(POOLED, FEATURES, 1, 1, 1, device),
            norm_head: norm(FEATURES, device),
            classifier: LinearConfig::new(FEATURES, CLASSES).init(device),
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

    /// Writes the model as a Burnpack: convolutions and the classifier at 16-bit precision, the
    /// batch norms at full precision, since their running variances are too small for 16 bits.
    ///
    /// # Errors
    ///
    /// The file can't be written.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let mut store = BurnpackStore::from_file(path)
            .auto_extension(false)
            .with_to_adapter(HalfPrecisionAdapter::new().chain(NoParamIds));
        self.save_into(&mut store)
            .map_err(|e| Error::Weights(format!("{} can't be written: {e}", path.display())))
    }

    /// Pictures as the model reads them, from `rgb`: one or more pictures of `width` by `height`
    /// pixels back to back, each row by row, each pixel red, green and blue from 0 to 255. Gives
    /// `[pictures, 3, height, width]`, each colour scaled as ImageNet's were.
    ///
    /// # Errors
    ///
    /// The size is zero, or `rgb` isn't a whole number of pictures of that size.
    pub fn pixels(
        rgb: &[u8],
        width: usize,
        height: usize,
        device: &Device,
    ) -> Result<Tensor<4>, Error> {
        let area = width * height;
        if area == 0 || rgb.is_empty() || !rgb.len().is_multiple_of(3 * area) {
            return Err(Error::Input(format!(
                "{} bytes aren't whole {width}×{height} RGB pictures",
                rgb.len()
            )));
        }
        let pictures = rgb.len() / (3 * area);
        let mut planes = Vec::with_capacity(rgb.len());
        for picture in rgb.chunks(3 * area) {
            for (colour, (mean, deviation)) in MEAN.iter().zip(DEVIATION).enumerate() {
                planes.extend(
                    picture
                        .iter()
                        .skip(colour)
                        .step_by(3)
                        .map(|&v| (f32::from(v) / 255.0 - mean) / deviation),
                );
            }
        }
        Ok(Tensor::from_data(
            TensorData::new(planes, [pictures, 3, height, width]),
            device,
        ))
    }

    /// The last stage's mean over each picture: `[pictures, 960]`.
    pub fn pooled(&self, images: Tensor<4>) -> Tensor<2> {
        let x = relu(self.bn1.forward(self.conv_stem.forward(images)));
        let x = self
            .blocks
            .iter()
            .flatten()
            .fold(x, |x, block| block.forward(x));
        let [pictures, width, _, _] = x.dims();
        x.mean_dim(3).mean_dim(2).reshape([pictures, width])
    }

    /// The numbers the classifiers read: `[pictures, 1280]`.
    pub fn features(&self, images: Tensor<4>) -> Tensor<2> {
        let pooled = self.pooled(images);
        let [pictures, width] = pooled.dims();
        let x = self
            .conv_head
            .forward(pooled.reshape([pictures, width, 1, 1]));
        relu(self.norm_head.forward(x)).reshape([pictures, FEATURES])
    }

    /// ImageNet's classes, before softmax: `[pictures, 1000]`.
    pub fn logits(&self, images: Tensor<4>) -> Tensor<2> {
        self.classifier.forward(self.features(images))
    }
}

#[cfg(test)]
mod tests;
