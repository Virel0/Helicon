//! Whisper (OpenAI): speech into text, and which language is spoken. Here, which language: given
//! up to 30 seconds of 16 kHz audio, the probability of each of the 99 languages it knows (100
//! for large-v3 and its turbo, which add Cantonese).
//!
//! The layers are those the published models use, so their weights load as they are. The
//! recording becomes a log-mel spectrogram ([`mel`]); two convolutions with GELU halve its
//! frames, positions are added, and pre-norm self-attention layers make the encoder's output.
//! The decoder reads tokens with learned positions through pre-norm layers of causal
//! self-attention, attention to the encoder's output and a feed-forward step, and scores the
//! next token against its own token table. Its first step, after the start-of-transcript token,
//! scores the language tokens: that is how Whisper names the language.
//!
//! [`Whisper::transcribe`] decodes greedily, one token at a time, after the start, language,
//! transcribe and no-timestamps tokens; [`text`] turns the tokens into text. Each layer's keys
//! and values for the audio are computed once, and those for the tokens are kept from step to
//! step ([`DecoderCache`]), so a step reads only the new token.
//!
//! [`WhisperConfig::tiny`] identifies languages; [`WhisperConfig::large_v3_turbo`] is for speech
//! to text.

use std::path::Path;

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{
    Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d,
};
use burn::tensor::activation::{gelu, gelu_approximate, softmax};
use burn::tensor::{Bytes, DType, Device, Int, Tensor, TensorData};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleAdapter, ModuleSnapshot};

use crate::{Error, NoParamIds};

pub mod mel;
pub mod segments;
pub mod text;

/// The languages every multilingual Whisper knows, in the order of their tokens, the first being
/// [`FIRST_LANGUAGE`]. Large-v3 and its turbo know [`CANTONESE`] too, after them.
pub const LANGUAGES: [&str; 99] = [
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su",
];

/// The language large-v3 added, after [`LANGUAGES`].
pub const CANTONESE: &str = "yue";

/// The token of the first language, English; the others follow in [`LANGUAGES`]' order.
pub const FIRST_LANGUAGE: u32 = 50_259;

/// The token a transcript starts with.
pub const START: u32 = 50_258;

/// The token a transcript ends with; every token from it on is special.
pub const END: u32 = 50_257;

/// The token asking for a transcript in the language spoken, in a model that knows `languages`:
/// the task tokens follow the languages', translation first.
#[allow(
    clippy::cast_possible_truncation,
    reason = "a model knows about a hundred languages"
)]
pub const fn transcribe_token(languages: usize) -> u32 {
    FIRST_LANGUAGE + languages as u32 + 1
}

/// The token asking for text without timestamps, in a model that knows `languages`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "a model knows about a hundred languages"
)]
pub const fn no_timestamps_token(languages: usize) -> u32 {
    FIRST_LANGUAGE + languages as u32 + 5
}

/// The code of the language at `place` in a model's list: [`LANGUAGES`], then [`CANTONESE`].
pub fn language_code(place: usize) -> Option<&'static str> {
    LANGUAGES
        .get(place)
        .copied()
        .or((place == LANGUAGES.len()).then_some(CANTONESE))
}

/// A space alone, never the first token written.
pub const BLANK: u32 = 220;

/// The most tokens written for one 30 seconds: half the decoder's positions, as OpenAI's
/// decoder allows.
pub const LONGEST: usize = 224;

/// Tokens Whisper never writes in a transcript: symbols and marks that aren't speech, and the
/// task tokens, as the multilingual models' `suppress_tokens` list them.
pub const NON_SPEECH: [u32; 88] = [
    1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63, 90, 91, 92, 93, 359,
    503, 522, 542, 873, 893, 902, 918, 922, 931, 1350, 1853, 1982, 2460, 2627, 3246, 3253, 3268,
    3536, 3846, 3961, 4183, 4667, 6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938, 12033, 12331,
    12562, 13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956, 20075, 21675, 22520,
    26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470, 36865, 42863, 47425, 49870, 50254,
    50258, 50358, 50359, 50360, 50361, 50362,
];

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
    /// Whether GELU is the tanh approximation rather than exact. Whisper was trained with the
    /// exact one; the approximation is there to compare with implementations that use it.
    pub approximate_gelu: bool,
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
            approximate_gelu: false,
        }
    }

    /// Whisper large-v3 turbo (OpenAI, MIT): large-v3's encoder, 32 layers, with 4 decoder
    /// layers rather than 32, 1280 wide, 20 heads, 128 mel bands, 809M parameters.
    pub fn large_v3_turbo() -> Self {
        Self {
            mel_bands: 128,
            width: 1280,
            heads: 20,
            encoder_layers: 32,
            decoder_layers: 4,
            feed_forward: 5120,
            vocab_size: 51_866,
            audio_positions: 1500,
            text_positions: 448,
            approximate_gelu: false,
        }
    }

    /// The languages the model knows, as OpenAI counts them: the tokens past the 51,765 of
    /// text and the end, 99 for the first multilingual models and 100 for large-v3.
    pub fn languages(&self) -> usize {
        self.vocab_size.saturating_sub(51_766)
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
            text_positions: self.text_positions,
            approximate_gelu: self.approximate_gelu,
            languages: self.languages(),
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
    text_positions: usize,
    approximate_gelu: bool,
    /// The languages it knows: [`LANGUAGES`], then [`CANTONESE`] for large-v3.
    languages: usize,
}

/// What the decoder keeps between the steps of one transcript: each layer's keys and values
/// for the audio, computed once, and for the tokens read so far.
#[derive(Debug)]
pub struct DecoderCache {
    layers: Vec<LayerCache>,
    /// The tokens read so far.
    read: usize,
}

/// One decoder layer's keys and values, each `[batch, heads, length, head width]`.
#[derive(Debug)]
struct LayerCache {
    audio: Option<(Tensor<4>, Tensor<4>)>,
    tokens: Option<(Tensor<4>, Tensor<4>)>,
}

impl Whisper {
    /// The languages the model knows, in the order [`Self::languages`] gives them.
    pub fn language_codes(&self) -> Vec<&'static str> {
        (0..self.languages).filter_map(language_code).collect()
    }

    /// The probability of each of [`Self::language_codes`], in that order, that `samples` (16 kHz, from -1
    /// to 1; only the first 30 seconds are read) are spoken in.
    ///
    /// # Errors
    ///
    /// The probabilities can't be read back from the device.
    pub fn languages(&self, samples: &[f32], device: &Device) -> Result<Vec<f32>, Error> {
        let spectrogram = mel::Front::new(self.mel_bands, device).spectrogram(samples, device);
        self.languages_of(self.encode(spectrogram), device)
    }

    /// The probability of each language for `audio`, the encoder's output for one recording.
    fn languages_of(&self, audio: Tensor<3>, device: &Device) -> Result<Vec<f32>, Error> {
        let start =
            Tensor::<2, Int>::from_data(TensorData::new(vec![i64::from(START)], [1, 1]), device);
        let hidden = self.decode(start, audio);
        let languages: Vec<i64> = (0..self.languages)
            .map(|i| i64::from(FIRST_LANGUAGE) + i64::try_from(i).unwrap_or(0))
            .collect();
        let rows =
            Tensor::<1, Int>::from_data(TensorData::new(languages, [self.languages]), device);
        let table = self.decoder.embed_tokens.weight.val().select(0, rows);
        let width = hidden.dims()[2];
        let scores = hidden.reshape([1, width]).matmul(table.transpose());
        softmax(scores, 1)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Output(format!("{e:?}")))
    }

    /// The tokens of what is said in `samples` (16 kHz, from -1 to 1; only the first 30 seconds
    /// are read), in `language` (its place in [`Self::language_codes`]) or else the most likely one, by
    /// greedy decoding: each step writes the token scored highest, leaving out
    /// [`NON_SPEECH`] and every special token but [`END`], and at the first step also
    /// [`BLANK`] and [`END`]. It stops at [`END`], after [`LONGEST`] tokens, or at the
    /// decoder's last position. The tokens given
    /// back are the text's alone, without the ones it started from or the end.
    ///
    /// # Errors
    ///
    /// The scores can't be read back from the device.
    pub fn transcribe(
        &self,
        samples: &[f32],
        language: Option<usize>,
        device: &Device,
    ) -> Result<Vec<u32>, Error> {
        let spectrogram = mel::Front::new(self.mel_bands, device).spectrogram(samples, device);
        let audio = self.encode(spectrogram);
        let language = match language {
            Some(language) => language,
            None => most_likely(&self.languages_of(audio.clone(), device)?),
        };
        let language = FIRST_LANGUAGE + u32::try_from(language).unwrap_or(0);
        let mut tokens = vec![
            START,
            language,
            transcribe_token(self.languages),
            no_timestamps_token(self.languages),
        ];
        let prompt = tokens.len();
        let table = self.decoder.embed_tokens.weight.val().transpose();
        let [width, vocab] = table.dims();
        let left_out = |first: bool| {
            let values: Vec<f32> = (0..vocab)
                .map(|id| {
                    let id = u32::try_from(id).unwrap_or(u32::MAX);
                    let barred = (id > END)
                        || NON_SPEECH.contains(&id)
                        || (first && (id == BLANK || id == END));
                    if barred { f32::NEG_INFINITY } else { 0.0 }
                })
                .collect();
            Tensor::<2>::from_data(TensorData::new(values, [1, vocab]), device)
        };
        let (at_first, after) = (left_out(true), left_out(false));
        let room = self.text_positions.saturating_sub(prompt).min(LONGEST);
        let mut cache = self.start_decoding(audio);
        // Each step reads only the tokens the cache hasn't: the prompt, then the last one.
        let mut unread = tokens.clone();
        for step in 0..room {
            let count = unread.len();
            let ids: Vec<i64> = unread.iter().map(|&t| i64::from(t)).collect();
            let ids = Tensor::<2, Int>::from_data(TensorData::new(ids, [1, count]), device);
            let last = self
                .decode_next(ids, &mut cache)
                .narrow(1, count - 1, 1)
                .reshape([1, width]);
            let barred = if step == 0 {
                at_first.clone()
            } else {
                after.clone()
            };
            let scores = last.matmul(table.clone()) + barred;
            let next = scores
                .argmax(1)
                .into_data()
                .convert::<i64>()
                .try_to_vec::<i64>()
                .map_err(|e| Error::Output(format!("{e:?}")))?;
            let next = next
                .first()
                .and_then(|&t| u32::try_from(t).ok())
                .unwrap_or(END);
            if next == END {
                break;
            }
            tokens.push(next);
            unread = vec![next];
        }
        Ok(tokens.split_off(prompt))
    }

    /// The encoder's output for a batch of spectrograms (`[batch, mel bands, 3000]`):
    /// `[batch, 1500, width]`.
    pub fn encode(&self, spectrogram: Tensor<3>) -> Tensor<3> {
        let e = &self.encoder;
        let act = |x| activation(x, self.approximate_gelu);
        let x = act(e.conv1.forward(spectrogram));
        let x = act(e.conv2.forward(x)).swap_dims(1, 2);
        let [batch, frames, width] = x.dims();
        let positions = e
            .embed_positions
            .weight
            .val()
            .narrow(0, 0, frames)
            .reshape([1, frames, width]);
        let mut x = x + positions.expand([batch, frames, width]);
        for layer in &e.layers {
            x = layer.forward(x, None, false, self);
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
            x = layer.forward(x, Some(audio.clone()), true, self);
        }
        d.layer_norm.forward(x)
    }

    /// Starts decoding `audio`, the encoder's output: each decoder layer's keys and values for
    /// it, computed once for every step.
    pub fn start_decoding(&self, audio: Tensor<3>) -> DecoderCache {
        let layers = self
            .decoder
            .layers
            .iter()
            .map(|layer| LayerCache {
                audio: layer
                    .encoder_attn
                    .as_ref()
                    .map(|attention| attention.keys_values(audio.clone(), self.heads)),
                tokens: None,
            })
            .collect();
        DecoderCache { layers, read: 0 }
    }

    /// The decoder's last hidden state for each of `tokens` (`[batch, tokens]`), the tokens
    /// after those `cache` has read, which it then holds too: what [`Self::decode`] gives for
    /// them reading every token so far, without reading the earlier ones again.
    pub fn decode_next(&self, tokens: Tensor<2, Int>, cache: &mut DecoderCache) -> Tensor<3> {
        let d = &self.decoder;
        let [batch, count] = tokens.dims();
        let device = tokens.device();
        let first = cache.read;
        let from = i64::try_from(first).unwrap_or(0);
        let positions =
            Tensor::<1, Int>::arange(from..from + i64::try_from(count).unwrap_or(0), &device)
                .reshape([1, count])
                .expand([batch, count]);
        let mut x = d.embed_tokens.forward(tokens) + d.embed_positions.forward(positions);
        for (layer, layer_cache) in d.layers.iter().zip(&mut cache.layers) {
            x = layer.forward_cached(x, layer_cache, first, self);
        }
        cache.read += count;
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
            .with_to_adapter(FloatCastAdapter::to(DType::F16).chain(NoParamIds));
        self.save_into(&mut store)
            .map_err(|e| Error::Weights(format!("{} can't be written: {e}", path.display())))
    }
}

/// The place of the highest of `probabilities`.
fn most_likely(probabilities: &[f32]) -> usize {
    probabilities
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(at, _)| at)
}

impl Block {
    fn forward(
        &self,
        x: Tensor<3>,
        audio: Option<Tensor<3>>,
        causal: bool,
        model: &Whisper,
    ) -> Tensor<3> {
        let heads = model.heads;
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
        self.feed_forward(x, model)
    }

    /// One decoder layer over the tokens after those `cache` holds, which it then holds too.
    fn forward_cached(
        &self,
        x: Tensor<3>,
        cache: &mut LayerCache,
        first: usize,
        model: &Whisper,
    ) -> Tensor<3> {
        let heads = model.heads;
        let normed = self.self_attn_layer_norm.forward(x.clone());
        let (k, v) = self.self_attn.keys_values(normed.clone(), heads);
        let (k, v) = match cache.tokens.take() {
            Some((before_k, before_v)) => (
                Tensor::cat(vec![before_k, k], 2),
                Tensor::cat(vec![before_v, v], 2),
            ),
            None => (k, v),
        };
        cache.tokens = Some((k.clone(), v.clone()));
        let mut x = x + self.self_attn.attend(normed, k, v, Some(first), heads);
        if let (Some(attention), Some(norm), Some((k, v))) = (
            &self.encoder_attn,
            &self.encoder_attn_layer_norm,
            &cache.audio,
        ) {
            let normed = norm.forward(x.clone());
            x = x + attention.attend(normed, k.clone(), v.clone(), None, heads);
        }
        self.feed_forward(x, model)
    }

    /// The feed-forward step, normalised first and added back to its input.
    fn feed_forward(&self, x: Tensor<3>, model: &Whisper) -> Tensor<3> {
        let normed = self.final_layer_norm.forward(x.clone());
        let fed = activation(self.fc1.forward(normed), model.approximate_gelu);
        x + self.fc2.forward(fed)
    }
}

/// GELU, exact or by the tanh approximation.
fn activation<const D: usize>(x: Tensor<D>, approximate: bool) -> Tensor<D> {
    if approximate {
        gelu_approximate(x)
    } else {
        gelu(x)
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
        let (k, v) = self.keys_values(keys, heads);
        self.attend(queries, k, v, causal.then_some(0), heads)
    }

    /// The keys and values for `keys` (`[batch, length, width]`), split into heads:
    /// `[batch, heads, length, head width]` each.
    fn keys_values(&self, keys: Tensor<3>, heads: usize) -> (Tensor<4>, Tensor<4>) {
        let [batch, length, width] = keys.dims();
        let split = |t: Tensor<3>| {
            t.reshape([batch, length, heads, width / heads])
                .swap_dims(1, 2)
        };
        (
            split(self.k_proj.forward(keys.clone())),
            split(self.v_proj.forward(keys)),
        )
    }

    /// `queries` attending to keys and values already split into heads. With `causal`, the
    /// first query sits at that position among the keys, and no query reads a key after its
    /// own.
    fn attend(
        &self,
        queries: Tensor<3>,
        k: Tensor<4>,
        v: Tensor<4>,
        causal: Option<usize>,
        heads: usize,
    ) -> Tensor<3> {
        let [batch, count, width] = queries.dims();
        let length = k.dims()[2];
        let head = width / heads;
        let q = self
            .q_proj
            .forward(queries)
            .reshape([batch, count, heads, head])
            .swap_dims(1, 2);
        #[allow(clippy::cast_precision_loss, reason = "a head is a few dozen wide")]
        let scale = (head as f64).sqrt();
        let mut scores = q.matmul(k.swap_dims(2, 3)).div_scalar(scale);
        if let Some(first) = causal
            && first + 1 < length
        {
            let later: Vec<f32> = (0..count)
                .flat_map(|i| (0..length).map(move |j| if j > first + i { -1.0e9 } else { 0.0 }))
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
