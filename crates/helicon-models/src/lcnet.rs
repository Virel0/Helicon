//! PP-LCNetV4, the backbone PP-OCRv6's small text detector and recogniser share, as their
//! published graphs run it (batch norms and re-parameterised branches already folded into
//! plain convolutions with biases): a stem of convolutions and a max pool that quarters the
//! picture, then blocks of a depthwise 3 × 3 convolution, sometimes a squeeze-and-excitation,
//! and a GELU feed-forward, added back unless the block shrinks the picture.

use burn::module::Module;
use burn::nn::PaddingConfig2d;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::tensor::activation::{gelu, hard_sigmoid, relu};
use burn::tensor::ops::PadMode;
use burn::tensor::{Device, Tensor};

/// The slope of the backbone's squeeze-and-excitation gates, as published (1/6 in 32 bits).
pub(crate) const BACKBONE_GATE: f64 = 0.166_666_701_436_042_79;

/// One block of the backbone, as published: its width in and out, its stride, and whether it
/// has a squeeze-and-excitation.
#[derive(Clone, Copy)]
pub(crate) struct Kind {
    from: usize,
    to: usize,
    /// The depthwise convolution's stride, down and across.
    stride: [usize; 2],
    squeeze: bool,
}

impl Kind {
    /// Whether the block shrinks the picture.
    pub(crate) const fn shrinks(self) -> bool {
        self.stride[0] > 1 || self.stride[1] > 1
    }
}

/// A block that keeps the picture's size and width, its feed-forward added back.
pub(crate) const fn block(width: usize, squeeze: bool) -> Kind {
    Kind {
        from: width,
        to: width,
        stride: [1, 1],
        squeeze,
    }
}

/// A block that shrinks the picture by `stride` and doubles the width.
pub(crate) const fn down(from: usize, stride: [usize; 2]) -> Kind {
    Kind {
        from,
        to: 2 * from,
        stride,
        squeeze: false,
    }
}

/// The stem: a convolution that halves the picture, then two ways side by side (a 2 × 2 max
/// pool, and two 2 × 2 convolutions) joined and halved again.
#[derive(Module, Debug)]
pub(crate) struct Stem {
    first: Conv2d,
    left_a: Conv2d,
    left_b: Conv2d,
    merge: Conv2d,
    widen: Conv2d,
}

/// A squeeze-and-excitation: the mean over the picture, narrowed, ReLU, widened, a hard
/// sigmoid with the given slope as each channel's gate.
#[derive(Module, Debug)]
pub(crate) struct Squeeze {
    reduce: Conv2d,
    expand: Conv2d,
}

/// One block of the backbone.
#[derive(Module, Debug)]
pub(crate) struct Block {
    /// The depthwise 3 × 3 convolution, with the block's stride.
    mixer: Conv2d,
    squeeze: Option<Squeeze>,
    /// The feed-forward: twice as wide, GELU, and back (or twice as wide again when shrinking).
    expand: Conv2d,
    project: Conv2d,
    /// Whether the feed-forward's output is added to its input: when the block keeps the size.
    residual: bool,
}

/// A convolution with a square kernel and padding on every side.
pub(crate) fn conv(
    [from, to]: [usize; 2],
    kernel: usize,
    stride: usize,
    pad: usize,
    groups: usize,
    bias: bool,
    device: &Device,
) -> Conv2d {
    Conv2dConfig::new([from, to], [kernel, kernel])
        .with_stride([stride, stride])
        .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
        .with_groups(groups)
        .with_bias(bias)
        .init(device)
}

/// A 1 × 1 convolution with a bias.
pub(crate) fn pointwise(from: usize, to: usize, device: &Device) -> Conv2d {
    conv([from, to], 1, 1, 0, 1, true, device)
}

/// A 2 × 2 convolution padded by one after, as the publisher's `SAME` padding pads it.
fn same2(from: usize, to: usize, device: &Device) -> Conv2d {
    Conv2dConfig::new([from, to], [2, 2])
        .with_padding(PaddingConfig2d::Explicit(0, 0, 1, 1))
        .init(device)
}

impl Squeeze {
    pub(crate) fn new(width: usize, narrow: usize, device: &Device) -> Self {
        Self {
            reduce: pointwise(width, narrow, device),
            expand: pointwise(narrow, width, device),
        }
    }

    /// Each channel's gate, `[pictures, width, 1, 1]`.
    pub(crate) fn gate(&self, x: Tensor<4>, slope: f64) -> Tensor<4> {
        let pooled = x.mean_dim(3).mean_dim(2);
        let narrowed = relu(self.reduce.forward(pooled));
        hard_sigmoid(self.expand.forward(narrowed), slope, 0.5)
    }
}

impl Block {
    pub(crate) fn new(kind: Kind, device: &Device) -> Self {
        Self {
            mixer: Conv2dConfig::new([kind.from, kind.from], [3, 3])
                .with_stride(kind.stride)
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_groups(kind.from)
                .init(device),
            squeeze: kind
                .squeeze
                .then(|| Squeeze::new(kind.from, kind.from / 4, device)),
            expand: pointwise(kind.from, 2 * kind.from, device),
            project: pointwise(2 * kind.from, kind.to, device),
            residual: !kind.shrinks(),
        }
    }

    pub(crate) fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = self.mixer.forward(x);
        let x = match &self.squeeze {
            Some(squeeze) => x.clone() * squeeze.gate(x, BACKBONE_GATE),
            None => x,
        };
        let y = self.project.forward(gelu(self.expand.forward(x.clone())));
        if self.residual { x + y } else { y }
    }
}

impl Stem {
    /// The stem for a backbone `width` wide after its first convolution: 3 colours to
    /// `width`, halved; `width / 2` and back in the 2 × 2 convolutions; joined, halved to
    /// `width`, and widened to twice that.
    pub(crate) fn new(width: usize, device: &Device) -> Self {
        Self {
            first: conv([3, width], 3, 2, 1, 1, true, device),
            left_a: same2(width, width / 2, device),
            left_b: same2(width / 2, width, device),
            merge: conv([2 * width, width], 3, 2, 1, 1, true, device),
            widen: pointwise(width, 2 * width, device),
        }
    }

    pub(crate) fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = relu(self.first.forward(x));
        let right = relu(self.left_b.forward(relu(self.left_a.forward(x.clone()))));
        // A 2 × 2 max pool with a stride of 1, padded by one after; the input is past ReLU, so
        // padding with zeros changes no maximum.
        let [n, c, h, w] = x.dims();
        let padded = x.pad((0, 1, 0, 1), PadMode::Constant(0.0));
        let at = |dy: usize, dx: usize| padded.clone().slice([0..n, 0..c, dy..dy + h, dx..dx + w]);
        let pooled = at(0, 0)
            .max_pair(at(0, 1))
            .max_pair(at(1, 0).max_pair(at(1, 1)));
        let x = Tensor::cat(vec![pooled, right], 1);
        relu(self.widen.forward(relu(self.merge.forward(x))))
    }
}
