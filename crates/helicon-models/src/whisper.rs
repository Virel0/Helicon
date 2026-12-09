//! Whisper (OpenAI): speech into text, and which language is spoken. Here, which language: given
//! up to 30 seconds of 16 kHz audio, the probability of each of the 99 languages it knows.
//!
//! The layers are those the published models use, so their weights load as they are. The
//! recording becomes a log-mel spectrogram ([`mel`]); two convolutions with GELU halve its
//! frames, positions are added, and pre-norm self-attention layers make the encoder's output.
//! The decoder reads tokens with learned positions through pre-norm layers of causal
//! self-attention, attention to the encoder's output and a feed-forward step, and scores the
//! next token against its own token table. Its first step, after the start-of-transcript token,
//! scores the language tokens: that is how Whisper names the language.
//!
//! [`WhisperConfig::tiny`] is the preset Helicon uses.

use std::path::Path;

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{
    Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d,
};
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Bytes, DType, Device, Int, Tensor, TensorData};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleSnapshot};

use crate::Error;

pub mod mel;

/// The languages Whisper knows, in the order of their tokens, the first being
/// [`FIRST_LANGUAGE`].
pub const LANGUAGES: [&str; 99] = [
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su",
];

/// The token of the first language, English; the others follow in [`LANGUAGES`]' order.
pub const FIRST_LANGUAGE: u32 = 50_259;

/// The token a transcript starts with.
pub const START: u32 = 50_258;

/// A Whisper model's shape, as its published `config.json` gives it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WhisperConfig {
    /// Mel bands of the spectrogram.
    pub mel_bands: usize,
    /// The width of every vector inside the model.
    pub width: usize,
    /// Attention heads in every layer.
    pub heads: usize,
    /// The encoder's layers.
    pub encoder_layers: usize,
    /// The decoder's layers.
    pub decoder_layers: usize,
    /// The width of each feed-forward step.
    pub feed_forward: usize,
    /// Distinct tokens.
    pub vocab_size: usize,
    /// The encoder's positions: half the spectrogram's frames.
    pub audio_positions: usize,
    /// The decoder's positions.
    pub text_positions: usize,
}

/// The layer norms' epsilon.
const NORM_EPSILON: f64 = 1.0e-5;

impl WhisperConfig {
    /// Whisper tiny (OpenAI; Apache-2.0 on Hugging Face, MIT in OpenAI's release): 4 encoder
    /// and 4 decoder layers, 384 wide, 6 heads, 39M parameters.
    pub fn tiny() -> Self {
        Self {
            mel_bands: 80,
            width: 384,
            heads: 6,
            encoder_layers: 4,
            decoder_layers: 4,
            feed_forward: 1536,
            vocab_size: 51_865,
            audio_positions: 1500,
            text_positions: 448,
        }
    }

    /// A model of this shape with random weights, to load published weights into.
    pub fn init(&self, device: &Device) -> Whisper {
        let width = self.width;
        let conv = |from, stride| {
            Conv1dConfig::new(from, width, 3)
                .with_stride(stride)
                .with_padding(PaddingConfig1d::Explicit(1, 1))
                .init(device)
        };
        let block = |cross: bool| Block {
            self_attn: self.attention(device),
            self_attn_layer_norm: self.norm(device),
            encoder_attn: cross.then(|| self.attention(device)),
            encoder_attn_layer_norm: cross.then(|| self.norm(device)),
            fc1: LinearConfig::new(width, self.feed_forward).init(device),
            fc2: LinearConfig::new(self.feed_forward, width).init(device),
            final_layer_norm: self.norm(device),
        };
        Whisper {
            encoder: Encoder {
                conv1: conv(self.mel_bands, 1),
                conv2: conv(width, 2),
                embed_positions: EmbeddingConfig::new(self.audio_positions, width).init(device),
                layers: (0..self.encoder_layers).map(|_| block(false)).collect(),
                layer_norm: self.norm(device),
            },
            decoder: Decoder {
                embed_tokens: EmbeddingConfig::new(self.vocab_size, width).init(device),
                embed_positions: EmbeddingConfig::new(self.text_positions, width).init(device),
                layers: (0..self.decoder_layers).map(|_| block(true)).collect(),
                layer_norm: self.norm(device),
            },
            heads: self.heads,
            mel_bands: self.mel_bands,
        }
    }

    fn attention(&self, device: &Device) -> Attention {
        let linear = |bias| {
            LinearConfig::new(self.width, self.width)
                .with_bias(bias)
                .init(device)
        };
        Attention {
            q_proj: linear(true),
            k_proj: linear(false),
            v_proj: linear(true),
            out_proj: linear(true),
        }
    }

    fn norm(&self, device: &Device) -> LayerNorm {
        LayerNormConfig::new(self.width)
            .with_epsilon(NORM_EPSILON)
            .init(device)
    }

    /// The model from a Burnpack, as Helicon publishes it.
    ///
    /// # Errors
    ///
    /// The file can't be read, or a weight is missing, unknown or the wrong shape.
    pub fn load(&self, burnpack: Vec<u8>, device: &Device) -> Result<Whisper, Error> {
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

/// Self-attention, or attention to the encoder's output.
#[derive(Module, Debug)]
pub struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
}

/// One layer: attention, then (in the decoder) attention to the audio, then a feed-forward
/// step, each normalised first and added back to its input.
#[derive(Module, Debug)]
pub struct Block {
    self_attn: Attention,
    self_attn_layer_norm: LayerNorm,
    encoder_attn: Option<Attention>,
    encoder_attn_layer_norm: Option<LayerNorm>,
    fc1: Linear,
    fc2: Linear,
    final_layer_norm: LayerNorm,
}

/// The audio encoder.
#[derive(Module, Debug)]
pub struct Encoder {
    conv1: Conv1d,
    conv2: Conv1d,
    embed_positions: Embedding,
    layers: Vec<Block>,
    layer_norm: LayerNorm,
}

/// The text decoder.
#[derive(Module, Debug)]
pub struct Decoder {
    embed_tokens: Embedding,
    embed_positions: Embedding,
    layers: Vec<Block>,
    layer_norm: LayerNorm,
}

/// Whisper's encoder and decoder.
#[derive(Module, Debug)]
pub struct Whisper {
    encoder: Encoder,
    decoder: Decoder,
    heads: usize,
    mel_bands: usize,
}

impl Whisper {
    /// The probability of each of [`LANGUAGES`], in that order, that `samples` (16 kHz, from -1
    /// to 1; only the first 30 seconds are read) are spoken in.
    ///
    /// # Errors
    ///
    /// The probabilities can't be read back from the device.
    pub fn languages(&self, samples: &[f32], device: &Device) -> Result<Vec<f32>, Error> {
        let spectrogram = mel::Front::new(self.mel_bands, device).spectrogram(samples, device);
        let audio = self.encode(spectrogram);
        let start =
            Tensor::<2, Int>::from_data(TensorData::new(vec![i64::from(START)], [1, 1]), device);
        let hidden = self.decode(start, audio);
        let languages: Vec<i64> = (0..LANGUAGES.len())
            .map(|i| i64::from(FIRST_LANGUAGE) + i64::try_from(i).unwrap_or(0))
            .collect();
        let rows =
            Tensor::<1, Int>::from_data(TensorData::new(languages, [LANGUAGES.len()]), device);
        let table = self.decoder.embed_tokens.weight.val().select(0, rows);
        let width = hidden.dims()[2];
        let scores = hidden.reshape([1, width]).matmul(table.transpose());
        softmax(scores, 1)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Output(format!("{e:?}")))
    }

    /// The encoder's output for a batch of spectrograms (`[batch, mel bands, 3000]`):
    /// `[batch, 1500, width]`.
    pub fn encode(&self, spectrogram: Tensor<3>) -> Tensor<3> {
        let e = &self.encoder;
        let x = gelu(e.conv1.forward(spectrogram));
        let x = gelu(e.conv2.forward(x)).swap_dims(1, 2);
        let [batch, frames, width] = x.dims();
        let positions = e
            .embed_positions
            .weight
            .val()
            .narrow(0, 0, frames)
            .reshape([1, frames, width]);
        let mut x = x + positions.expand([batch, frames, width]);
        for layer in &e.layers {
            x = layer.forward(x, None, false, self.heads);
        }
        e.layer_norm.forward(x)
    }

    /// The decoder's last hidden state for each token of `tokens` (`[batch, tokens]`), reading
    /// `audio`, the encoder's output: `[batch, tokens, width]`. Scores for the next token are
    /// these against the token table.
    pub fn decode(&self, tokens: Tensor<2, Int>, audio: Tensor<3>) -> Tensor<3> {
        let d = &self.decoder;
        let [batch, count] = tokens.dims();
        let device = tokens.device();
        let positions = Tensor::<1, Int>::arange(0..i64::try_from(count).unwrap_or(0), &device)
            .reshape([1, count])
            .expand([batch, count]);
        let mut x = d.embed_tokens.forward(tokens) + d.embed_positions.forward(positions);
        for layer in &d.layers {
            x = layer.forward(x, Some(audio.clone()), true, self.heads);
        }
        d.layer_norm.forward(x)
    }

    /// Writes the model as a Burnpack at 16-bit precision.
    ///
    /// # Errors
    ///
    /// The file can't be written.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let mut store = BurnpackStore::from_file(path)
            .auto_extension(false)
            .with_to_adapter(FloatCastAdapter::to(DType::F16));
        self.save_into(&mut store)
            .map_err(|e| Error::Weights(format!("{} can't be written: {e}", path.display())))
    }
}

impl Block {
    fn forward(
        &self,
        x: Tensor<3>,
        audio: Option<Tensor<3>>,
        causal: bool,
        heads: usize,
    ) -> Tensor<3> {
        let normed = self.self_attn_layer_norm.forward(x.clone());
        let mut x = x + self
            .self_attn
            .forward(normed.clone(), normed, causal, heads);
        if let (Some(attention), Some(norm), Some(audio)) =
            (&self.encoder_attn, &self.encoder_attn_layer_norm, audio)
        {
            let normed = norm.forward(x.clone());
            x = x + attention.forward(normed, audio, false, heads);
        }
        let normed = self.final_layer_norm.forward(x.clone());
        x + self.fc2.forward(gelu(self.fc1.forward(normed)))
    }
}

impl Attention {
    /// `queries` attending to `keys` (themselves, or the audio).
    fn forward(
        &self,
        queries: Tensor<3>,
        keys: Tensor<3>,
        causal: bool,
        heads: usize,
    ) -> Tensor<3> {
        let [batch, count, width] = queries.dims();
        let length = keys.dims()[1];
        let head = width / heads;
        let split = |t: Tensor<3>, n: usize| t.reshape([batch, n, heads, head]).swap_dims(1, 2);
        let q = split(self.q_proj.forward(queries), count);
        let k = split(self.k_proj.forward(keys.clone()), length);
        let v = split(self.v_proj.forward(keys), length);
        #[allow(clippy::cast_precision_loss, reason = "a head is a few dozen wide")]
        let scale = (head as f64).sqrt();
        let mut scores = q.matmul(k.swap_dims(2, 3)).div_scalar(scale);
        if causal && count > 1 {
            let later: Vec<f32> = (0..count)
                .flat_map(|i| (0..length).map(move |j| if j > i { -1.0e9 } else { 0.0 }))
                .collect();
            let blocked =
                Tensor::<2>::from_data(TensorData::new(later, [count, length]), &scores.device())
                    .reshape([1, 1, count, length]);
            scores = scores + blocked;
        }
        let context = softmax(scores, 3)
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([batch, count, width]);
        self.out_proj.forward(context)
    }
}

#[cfg(test)]
mod tests;
