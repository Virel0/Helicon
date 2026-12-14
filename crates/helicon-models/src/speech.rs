//! Speech: Qwen3-TTS 12 Hz's talker and code predictor, which write a line of text as the
//! codes of a speech codec, twelve and a half frames a second and sixteen codes a frame.
//!
//! The talker is a decoder-only transformer of the same layers as [`crate::language`]: causal
//! self-attention with grouped keys and values, per-head norms and rotary positions, and a
//! SwiGLU feed-forward step. It reads text and codec tokens side by side ([`batch`]), the text's
//! embeddings passed through a small feed-forward step (`text_projection`) to the talker's
//! width, and scores each frame's first code. The code predictor, a smaller transformer of the
//! same layers, reads the talker's state before a frame and the frame's codes so far, and
//! scores each of the other fifteen codebooks in turn.
//!
//! The layers keep the publisher's names, so the weights load as they are. A model can be kept
//! at the precision it's stored in (bfloat16 for the published one) and worked out at 32 bits:
//! each weight is widened where it's used, which is how fine-tuning holds the model and its
//! optimiser's state in one GPU.

use std::path::Path;

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::tensor::activation::{log_softmax, silu, softmax};
use burn::tensor::{Bytes, DType, Device, FloatDType, Int, Tensor, TensorData};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleAdapter, ModuleSnapshot};

use crate::language::{rotate, rotations};
use crate::{Error, NoParamIds};

pub mod batch;
pub mod codec;
pub mod speaker;

pub use batch::{Batch, Line};
pub use codec::{CodecConfig, CodecEncoder};
pub use speaker::{SpeakerConfig, SpeakerEncoder};

/// Codebooks in a frame: the talker scores the first, the code predictor the others.
pub const GROUPS: usize = 16;

/// The shape of a stack of transformer layers.
#[derive(Debug, Clone, PartialEq)]
pub struct Stack {
    /// The width of the vectors between layers.
    pub width: usize,
    /// Layers.
    pub layers: usize,
    /// Query heads in each layer.
    pub heads: usize,
    /// Key and value heads, each serving `heads / kv_heads` query heads.
    pub kv_heads: usize,
    /// The width of each head.
    pub head_width: usize,
    /// The width of each feed-forward step.
    pub feed_forward: usize,
}

/// The ids the layout puts around a line, as the publisher's `config.json` gives them.
#[derive(Debug, Clone, PartialEq)]
pub struct Specials {
    /// Text padding.
    pub text_pad: u32,
    /// The text starts.
    pub text_start: u32,
    /// The text ends.
    pub text_end: u32,
    /// Codec padding.
    pub codec_pad: u32,
    /// The codec starts.
    pub codec_start: u32,
    /// The codec ends: the line is spoken.
    pub codec_end: u32,
    /// No thinking.
    pub no_thinking: u32,
    /// Thinking starts.
    pub thinking_start: u32,
    /// Thinking ends.
    pub thinking_end: u32,
}

/// A speech model's shape.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechConfig {
    /// The talker's layers.
    pub talker: Stack,
    /// The code predictor's layers.
    pub predictor: Stack,
    /// Distinct text tokens.
    pub text_vocab: usize,
    /// The width of the text's embeddings, before `text_projection`.
    pub text_width: usize,
    /// Distinct codec tokens the talker reads and scores: the first codebook's codes and the
    /// specials.
    pub codec_vocab: usize,
    /// Codes in each codebook.
    pub code_vocab: usize,
    /// The base of the rotary positions' angles.
    pub rope_theta: f64,
    /// The RMS norms' epsilon.
    pub norm_epsilon: f64,
    /// The ids the layout puts around a line.
    pub specials: Specials,
}

/// The precision a model's weights are kept at, and its matrices multiplied at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// Widened to 32 bits as they're loaded.
    Full,
    /// As the file stores them, widened only where they're used.
    Stored,
    /// As the file stores them, and multiplied at that precision with 32-bit sums; everything
    /// else is worked out at 32 bits. This is how the publisher's training reads the model, and
    /// on a GPU with matrix units it's several times faster than widening each weight.
    Mixed,
}

impl SpeechConfig {
    /// Qwen3-TTS 12 Hz 1.7B (Apache-2.0): a talker of 28 layers, 2,048 wide, and a code
    /// predictor of 5 layers, 1,024 wide, each with 16 query and 8 key and value heads of 128.
    pub fn qwen3_tts_1_7b() -> Self {
        Self {
            talker: Stack {
                width: 2048,
                layers: 28,
                heads: 16,
                kv_heads: 8,
                head_width: 128,
                feed_forward: 6144,
            },
            predictor: Stack {
                width: 1024,
                layers: 5,
                heads: 16,
                kv_heads: 8,
                head_width: 128,
                feed_forward: 3072,
            },
            text_vocab: 151_936,
            text_width: 2048,
            codec_vocab: 3072,
            code_vocab: 2048,
            rope_theta: 1_000_000.0,
            norm_epsilon: 1.0e-6,
            specials: Specials {
                text_pad: 151_671,
                text_start: 151_672,
                text_end: 151_673,
                codec_pad: 2148,
                codec_start: 2149,
                codec_end: 2150,
                no_thinking: 2155,
                thinking_start: 2156,
                thinking_end: 2157,
            },
        }
    }

    /// A model of this shape with random weights, to load published weights into.
    pub fn init(&self, device: &Device) -> Speech {
        let talker = &self.talker;
        let predictor = &self.predictor;
        let linear = |from, to| LinearConfig::new(from, to).with_bias(false).init(device);
        let biased = |from, to| LinearConfig::new(from, to).init(device);
        let embedding = |count, width| EmbeddingConfig::new(count, width).init(device);
        Speech {
            talker: Talker {
                model: TalkerModel {
                    layers: (0..talker.layers)
                        .map(|_| self.layer(talker, device))
                        .collect(),
                    norm: self.norm(talker.width, device),
                    codec_embedding: embedding(self.codec_vocab, talker.width),
                    text_embedding: embedding(self.text_vocab, self.text_width),
                },
                text_projection: Resize {
                    linear_fc1: biased(self.text_width, self.text_width),
                    linear_fc2: biased(self.text_width, talker.width),
                },
                codec_head: linear(talker.width, self.codec_vocab),
                code_predictor: CodePredictor {
                    model: PredictorModel {
                        layers: (0..predictor.layers)
                            .map(|_| self.layer(predictor, device))
                            .collect(),
                        norm: self.norm(predictor.width, device),
                        codec_embedding: (1..GROUPS)
                            .map(|_| embedding(self.code_vocab, talker.width))
                            .collect(),
                    },
                    lm_head: (1..GROUPS)
                        .map(|_| linear(predictor.width, self.code_vocab))
                        .collect(),
                    small_to_mtp_projection: biased(talker.width, predictor.width),
                },
            },
            talker_heads: Heads::of(talker),
            predictor_heads: Heads::of(predictor),
            rope_theta: self.rope_theta,
            mixed: false,
        }
    }

    fn norm(&self, width: usize, device: &Device) -> RmsNorm {
        RmsNormConfig::new(width)
            .with_epsilon(self.norm_epsilon)
            .init(device)
    }

    fn layer(&self, stack: &Stack, device: &Device) -> Layer {
        let linear = |from, to| LinearConfig::new(from, to).with_bias(false).init(device);
        Layer {
            self_attn: Attention {
                q_proj: linear(stack.width, stack.heads * stack.head_width),
                k_proj: linear(stack.width, stack.kv_heads * stack.head_width),
                v_proj: linear(stack.width, stack.kv_heads * stack.head_width),
                o_proj: linear(stack.heads * stack.head_width, stack.width),
                q_norm: self.norm(stack.head_width, device),
                k_norm: self.norm(stack.head_width, device),
            },
            mlp: FeedForward {
                gate_proj: linear(stack.width, stack.feed_forward),
                up_proj: linear(stack.width, stack.feed_forward),
                down_proj: linear(stack.feed_forward, stack.width),
            },
            input_layernorm: self.norm(stack.width, device),
            post_attention_layernorm: self.norm(stack.width, device),
        }
    }

    /// The model from a Burnpack, as Helicon writes it, kept at `precision`.
    ///
    /// # Errors
    ///
    /// The file can't be read, or a weight is missing, unknown or the wrong shape.
    pub fn load(
        &self,
        burnpack: Vec<u8>,
        device: &Device,
        precision: Precision,
    ) -> Result<Speech, Error> {
        let mut model = self.init(device);
        let store = BurnpackStore::from_bytes(Some(Bytes::from_bytes_vec(burnpack)));
        let mut store = match precision {
            Precision::Full => store.with_from_adapter(FloatCastAdapter::to(DType::F32)),
            Precision::Stored | Precision::Mixed => store,
        };
        model.mixed = precision == Precision::Mixed;
        let applied = model
            .load_from(&mut store)
            .map_err(|e| Error::Weights(e.to_string()))?;
        if !applied.errors.is_empty() || !applied.missing.is_empty() || !applied.unused.is_empty() {
            return Err(Error::Weights(applied.to_string()));
        }
        Ok(model)
    }
}

/// How a stack's attention splits into heads.
#[derive(Module, Debug)]
pub struct Heads {
    heads: usize,
    kv_heads: usize,
    head_width: usize,
}

impl Heads {
    fn of(stack: &Stack) -> Self {
        Self {
            heads: stack.heads,
            kv_heads: stack.kv_heads,
            head_width: stack.head_width,
        }
    }
}

/// Self-attention with grouped keys and values, and per-head norms.
#[derive(Module, Debug)]
pub struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
}

/// The SwiGLU feed-forward step.
#[derive(Module, Debug)]
pub struct FeedForward {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

/// One layer.
#[derive(Module, Debug)]
pub struct Layer {
    self_attn: Attention,
    mlp: FeedForward,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

/// The feed-forward step that widens the text's embeddings to the talker's.
#[derive(Module, Debug)]
pub struct Resize {
    linear_fc1: Linear,
    linear_fc2: Linear,
}

/// The talker's layers and embeddings.
#[derive(Module, Debug)]
pub struct TalkerModel {
    layers: Vec<Layer>,
    norm: RmsNorm,
    codec_embedding: Embedding,
    text_embedding: Embedding,
}

/// The code predictor's layers and the embeddings of codebooks 1 to 15.
#[derive(Module, Debug)]
pub struct PredictorModel {
    layers: Vec<Layer>,
    norm: RmsNorm,
    codec_embedding: Vec<Embedding>,
}

/// The code predictor: its layers, a head for each of codebooks 1 to 15, and the step that
/// narrows the talker's vectors to its width.
#[derive(Module, Debug)]
pub struct CodePredictor {
    model: PredictorModel,
    lm_head: Vec<Linear>,
    small_to_mtp_projection: Linear,
}

/// The talker, with its text projection, its head and the code predictor.
#[derive(Module, Debug)]
pub struct Talker {
    model: TalkerModel,
    text_projection: Resize,
    codec_head: Linear,
    code_predictor: CodePredictor,
}

/// A speech model with its weights.
#[derive(Module, Debug)]
pub struct Speech {
    talker: Talker,
    talker_heads: Heads,
    predictor_heads: Heads,
    rope_theta: f64,
    /// Matrices are multiplied at the weights' stored precision ([`Precision::Mixed`]).
    mixed: bool,
}

/// What the model makes of a [`Batch`].
#[derive(Debug, Clone)]
pub struct Read {
    /// The first code's scores after each position, `[rows, length, codec_vocab]`.
    pub scores: Tensor<3>,
    /// Each frame's scores for codebooks 1 to 15, `[frames, 15, code_vocab]`, frames in the
    /// order of [`Batch::frames`].
    pub residual: Tensor<3>,
}

/// The codec's embedding tables, widened to 32 bits once for a reading: the talker's, and
/// codebooks 1 to 15's. Both the talker's inputs and the code predictor's read them, and a
/// weight kept at 16 bits must be widened once, so training adds its two gradients at 32
/// bits; GPUs that store bfloat16 needn't add it.
#[derive(Debug, Clone)]
pub struct Tables {
    codec: Tensor<2>,
    residual: Vec<Tensor<2>>,
}

/// The losses fine-tuning lowers.
#[derive(Debug, Clone)]
pub struct Losses {
    /// The talker's: how unlikely each next first code is, the end included, averaged.
    pub talker: Tensor<1>,
    /// The code predictor's: how unlikely each frame's other codes are, averaged.
    pub residual: Tensor<1>,
}

impl Speech {
    /// The codec's embedding tables, widened once for a reading.
    pub fn tables(&self) -> Tables {
        Tables {
            codec: full(self.talker.model.codec_embedding.weight.val()),
            residual: self
                .talker
                .code_predictor
                .model
                .codec_embedding
                .iter()
                .map(|table| full(table.weight.val()))
                .collect(),
        }
    }

    /// The same model with the text's embedding table frozen: fine-tuning leaves it as it is.
    /// It holds every text token's row, most of which a voice's lines never read.
    #[must_use]
    pub fn freeze_text_table(mut self) -> Self {
        self.talker.model.text_embedding = self.talker.model.text_embedding.freeze();
        self
    }

    /// The same model with `vector` (`[width]`) as the talker's codec token `row`: how a
    /// fine-tuned voice keeps its speaker, read as that token instead of a recording's vector.
    ///
    /// # Errors
    ///
    /// The row is past the codec's tokens, or the vector isn't the talker's width.
    pub fn with_codec_row(mut self, row: usize, vector: Tensor<1>) -> Result<Self, Error> {
        let table = &self.talker.model.codec_embedding;
        let [rows, width] = table.weight.dims();
        if row >= rows || vector.dims() != [width] {
            return Err(Error::Input(format!(
                "row {row} of {rows}, a vector of {:?} for {width}",
                vector.dims()
            )));
        }
        let dtype = table.weight.val().dtype();
        let embedding = self.talker.model.codec_embedding;
        let weight = embedding.weight.map(|w| {
            full(w)
                .slice_assign([row..row + 1, 0..width], full(vector).reshape([1, width]))
                .cast(dtype)
        });
        self.talker.model.codec_embedding = Embedding { weight };
        Ok(self)
    }

    /// The talker's inputs for `batch`, `[rows, length, width]`, with `speaker`'s vector
    /// (`[width]`) where the layout puts it.
    pub fn inputs(
        &self,
        tables: &Tables,
        batch: &Batch,
        speaker: Tensor<1>,
        device: &Device,
    ) -> Tensor<3> {
        let cells = batch.rows * batch.length;
        let model = &self.talker.model;
        let ids =
            |v: &[i64]| Tensor::<1, Int>::from_data(TensorData::new(v.to_vec(), [cells]), device);
        let on =
            |v: &[f32]| Tensor::<2>::from_data(TensorData::new(v.to_vec(), [cells, 1]), device);
        // The text's table is frozen in training: only the rows read are widened.
        let text = full(
            model
                .text_embedding
                .weight
                .val()
                .select(0, ids(&batch.text)),
        );
        let text = self.talker.text_projection.forward(text, self.mixed) * on(&batch.text_on);
        let codec = tables.codec.clone().select(0, ids(&batch.codec));
        let mut x =
            text + codec * on(&batch.codec_on) + on(&batch.speaker_on) * full(speaker).unsqueeze();
        let frame_on = on(&batch.frame_on);
        for (table, codes) in tables.residual.iter().zip(&batch.residual) {
            x = x + table.clone().select(0, ids(codes)) * frame_on.clone();
        }
        let width = x.dims()[1];
        x.reshape([batch.rows, batch.length, width])
    }

    /// The talker's last normalised output for `inputs` (`[rows, length, width]`).
    pub fn talker_states(&self, inputs: Tensor<3>) -> Tensor<3> {
        let model = &self.talker.model;
        stack(
            &model.layers,
            &model.norm,
            inputs,
            (&self.talker_heads, self.mixed),
            self.rope_theta,
        )
    }

    /// The first code's scores after each of `states` (`[rows, length, width]`).
    pub fn codec_scores(&self, states: Tensor<3>) -> Tensor<3> {
        linear(&self.talker.codec_head, states, self.mixed)
    }

    /// Codebooks 1 to 15's scores for frames whose codes are `frames` (`[count, 16]`), each read
    /// after the talker's state before it (`before`, `[count, width]`).
    pub fn residual_scores(
        &self,
        tables: &Tables,
        before: Tensor<2>,
        frames: Tensor<2, Int>,
    ) -> Tensor<3> {
        let [count, _] = frames.dims();
        let predictor = &self.talker.code_predictor;
        let column = |g: usize| frames.clone().slice([0..count, g..g + 1]).reshape([count]);
        let mut parts = vec![before, tables.codec.clone().select(0, column(0))];
        for (g, table) in tables.residual.iter().take(GROUPS - 2).enumerate() {
            parts.push(table.clone().select(0, column(g + 1)));
        }
        let x = linear(
            &predictor.small_to_mtp_projection,
            Tensor::stack(parts, 1),
            self.mixed,
        );
        let h = stack(
            &predictor.model.layers,
            &predictor.model.norm,
            x,
            (&self.predictor_heads, self.mixed),
            self.rope_theta,
        );
        let width = h.dims()[2];
        let scores: Vec<Tensor<2>> = predictor
            .lm_head
            .iter()
            .enumerate()
            .map(|(g, head)| {
                linear(
                    head,
                    h.clone()
                        .slice([0..count, g + 1..g + 2, 0..width])
                        .reshape([count, width]),
                    self.mixed,
                )
            })
            .collect();
        Tensor::stack(scores, 1)
    }

    /// The talker's and the code predictor's scores for `batch`, read with `speaker`'s vector.
    pub fn read(&self, batch: &Batch, speaker: Tensor<1>, device: &Device) -> Read {
        let tables = self.tables();
        let states = self.talker_states(self.inputs(&tables, batch, speaker, device));
        let [rows, length, width] = states.dims();
        let frames = batch.frames();
        let before = states.clone().reshape([rows * length, width]).select(
            0,
            Tensor::<1, Int>::from_data(TensorData::new(batch.before.clone(), [frames]), device),
        );
        let codes: Vec<i64> = (0..frames)
            .flat_map(|k| {
                batch
                    .frames
                    .iter()
                    .map(move |g| g.get(k).copied().unwrap_or(0))
            })
            .collect();
        let codes = Tensor::<2, Int>::from_data(TensorData::new(codes, [frames, GROUPS]), device);
        Read {
            scores: self.codec_scores(states),
            residual: self.residual_scores(&tables, before, codes),
        }
    }

    /// The losses of `read`, `batch`'s: the talker's for every position with a next code, and
    /// the code predictor's for every frame's codebooks 1 to 15, each averaged.
    pub fn losses(read: &Read, batch: &Batch, device: &Device) -> Losses {
        let [rows, length, vocab] = read.scores.dims();
        let cells = rows * length;
        let next =
            Tensor::<2, Int>::from_data(TensorData::new(batch.next.clone(), [cells, 1]), device);
        let next_on =
            Tensor::<2>::from_data(TensorData::new(batch.next_on.clone(), [cells, 1]), device);
        let count: f32 = batch.next_on.iter().sum();
        let talker = log_softmax(read.scores.clone().reshape([cells, vocab]), 1)
            .gather(1, next)
            .mul(next_on)
            .sum()
            .div_scalar(count.max(1.0))
            .neg();
        let [frames, groups, codes] = read.residual.dims();
        let targets: Vec<i64> = (0..frames)
            .flat_map(|k| {
                batch
                    .frames
                    .iter()
                    .skip(1)
                    .map(move |g| g.get(k).copied().unwrap_or(0))
            })
            .collect();
        let targets =
            Tensor::<2, Int>::from_data(TensorData::new(targets, [frames * groups, 1]), device);
        let residual = log_softmax(read.residual.clone().reshape([frames * groups, codes]), 1)
            .gather(1, targets)
            .mean()
            .neg();
        Losses { talker, residual }
    }

    /// Writes the model as a Burnpack in bfloat16, the precision it's published in.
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

impl Resize {
    fn forward(&self, x: Tensor<2>, mixed: bool) -> Tensor<2> {
        linear(
            &self.linear_fc2,
            silu(linear(&self.linear_fc1, x, mixed)),
            mixed,
        )
    }
}

/// `t` at 32 bits; unchanged if it is.
fn full<const D: usize>(t: Tensor<D>) -> Tensor<D> {
    t.cast(FloatDType::F32)
}

/// `x` through `layer`: its weights widened to 32 bits, or, if `mixed`, `x` narrowed to the
/// weights' precision for the product and the result widened, the bias added at 32 bits.
///
/// Only the product and the casts are worked out at the narrow precision. Each call narrows its
/// own copy of `x`, so no narrow tensor is read twice and no narrow gradients are ever added:
/// Burn's Vulkan backend multiplies bfloat16 matrices correctly but doesn't add or scale
/// bfloat16 tensors correctly.
fn linear<const D: usize>(layer: &Linear, x: Tensor<D>, mixed: bool) -> Tensor<D> {
    let bias = layer.bias.as_ref().map(|b| full(b.val()));
    if !mixed {
        return burn::tensor::module::linear(x, full(layer.weight.val()), bias);
    }
    let x = x.cast(FloatDType::from(layer.weight.val().dtype()));
    let product = full(burn::tensor::module::linear(x, layer.weight.val(), None));
    match bias {
        Some(bias) => product + bias.unsqueeze(),
        None => product,
    }
}

/// `x` divided by the root of its mean square along its last dimension, then scaled by `norm`'s
/// weights widened to 32 bits.
fn rms<const D: usize>(norm: &RmsNorm, x: Tensor<D>) -> Tensor<D> {
    let root = x
        .clone()
        .square()
        .mean_dim(D - 1)
        .add_scalar(norm.epsilon)
        .sqrt();
    x / root * full(norm.gamma.val()).unsqueeze()
}

/// `x` (`[rows, count, width]`) through `layers` and the final `norm`, every row's positions
/// counted from 0, each reading only those before it.
fn stack(
    layers: &[Layer],
    norm: &RmsNorm,
    mut x: Tensor<3>,
    (heads, mixed): (&Heads, bool),
    theta: f64,
) -> Tensor<3> {
    let device = x.device();
    let count = x.dims()[1];
    let (cos, sin) = rotations(0, count, heads.head_width, theta, &device);
    let later: Vec<f32> = (0..count)
        .flat_map(|i| (0..count).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
        .collect();
    let mask = Tensor::<2>::from_data(TensorData::new(later, [count, count]), &device)
        .reshape([1, 1, count, count]);
    for layer in layers {
        let attended = layer.self_attn.forward(
            rms(&layer.input_layernorm, x.clone()),
            (&cos, &sin),
            &mask,
            (heads, mixed),
        );
        x = x + attended;
        x = x.clone()
            + layer
                .mlp
                .forward(rms(&layer.post_attention_layernorm, x), mixed);
    }
    rms(norm, x)
}

impl Attention {
    /// Causal attention over the positions of `x` (`[rows, count, width]`, normalised).
    fn forward(
        &self,
        x: Tensor<3>,
        (cos, sin): (&Tensor<4>, &Tensor<4>),
        mask: &Tensor<4>,
        (heads, mixed): (&Heads, bool),
    ) -> Tensor<3> {
        let [rows, count, _] = x.dims();
        let head = heads.head_width;
        let split = |t: Tensor<3>, n: usize| t.reshape([rows, count, n, head]).swap_dims(1, 2);
        let q = rms(
            &self.q_norm,
            split(linear(&self.q_proj, x.clone(), mixed), heads.heads),
        );
        let k = rms(
            &self.k_norm,
            split(linear(&self.k_proj, x.clone(), mixed), heads.kv_heads),
        );
        let v = split(linear(&self.v_proj, x, mixed), heads.kv_heads);
        let q = rotate(q, cos, sin);
        let k = rotate(k, cos, sin);
        let group = heads.heads / heads.kv_heads.max(1);
        let widen = |t: Tensor<4>| {
            t.unsqueeze_dim::<5>(2)
                .expand([rows, heads.kv_heads, group, count, head])
                .reshape([rows, heads.heads, count, head])
        };
        #[allow(clippy::cast_precision_loss, reason = "a head is a few hundred wide")]
        let scale = (head as f64).sqrt();
        let scores = q.matmul(widen(k).swap_dims(2, 3)).div_scalar(scale) + mask.clone();
        let context = softmax(scores, 3)
            .matmul(widen(v))
            .swap_dims(1, 2)
            .reshape([rows, count, heads.heads * head]);
        linear(&self.o_proj, context, mixed)
    }
}

impl FeedForward {
    fn forward(&self, x: Tensor<3>, mixed: bool) -> Tensor<3> {
        linear(
            &self.down_proj,
            silu(linear(&self.gate_proj, x.clone(), mixed)) * linear(&self.up_proj, x, mixed),
            mixed,
        )
    }
}

#[cfg(test)]
mod tests;
