//! The models Melete runs, defined in Burn. Each is given numbers and gives numbers back: no
//! files are opened, nothing is fetched, nothing is printed. The app loads a model's published
//! file, checked against `models.toml`, and picks the device it runs on.
//!
//! - [`text_encoder`]: text into vectors, for search by description and titles like one.
//! - [`tokens`]: text into the token ids a text encoder reads.
//! - [`title`]: the text a text encoder reads for a title.
//! - [`image_encoder`]: a picture into numbers that say what's in it, for small classifiers.
//! - [`voice_activity`]: how likely each 32 ms of a recording is to be speech.
//! - [`whisper`]: which language a recording is spoken in.
//! - [`translation`]: a line of text in one language into another.
//! - [`beats`]: where the beats and the bars' first beats fall in music.
//! - [`stems`]: music split into drums, bass, vocals and the rest.
//! - [`sound_encoder`]: sound into a vector that says what it sounds like.
//! - [`speech`]: a line of text into the codes of a speech codec, for reading aloud.
//! - [`description_encoder`]: a description of a sound into the same kind of vector.
//! - [`mix_rules`]: a mix description's vector into the genres, years, song length and
//!   listening history a smart playlist's rules should ask for.
//! - [`text_finder`]: where the lines of text are in a picture.
//! - [`text_reader`]: the characters on one line of text.
//! - [`picture`]: pictures resized the way the publishers' references resize them.

#![forbid(unsafe_code)]

pub mod beats;
pub mod bpe;
pub mod description_encoder;
pub mod image_encoder;
pub mod language;
mod lcnet;
pub mod mix_rules;
pub mod picture;
pub mod sound_encoder;
pub mod speech;
pub mod stems;
pub mod taste;
pub mod text_encoder;
pub mod text_finder;
pub mod text_reader;
pub mod title;
pub mod tokens;
pub mod translation;
pub mod voice_activity;
pub mod whisper;

pub use beats::{BeatTracker, BeatTrackerConfig, Beats};
pub use bpe::Bpe;
pub use description_encoder::DescriptionEncoder;
pub use image_encoder::ImageEncoder;
pub use language::{LanguageModel, LanguageModelConfig};
pub use mix_rules::MixRules;
pub use sound_encoder::SoundEncoder;
pub use speech::{SpeakerConfig, SpeakerEncoder, Speech, SpeechConfig};
pub use stems::StemSeparator;
pub use text_encoder::{Pooling, Positions, TextEncoder, TextEncoderConfig};
pub use text_finder::TextFinder;
pub use text_reader::TextReader;
pub use title::title_text;
pub use tokens::Tokens;
pub use translation::{Family, Translator, TranslatorConfig};
pub use voice_activity::VoiceActivity;
pub use whisper::{Whisper, WhisperConfig};

/// Leaves out each weight's parameter id. Burn draws them at random and only training needs
/// them, so without them the same weights always save to the same bytes and checksum.
#[derive(Clone)]
pub(crate) struct NoParamIds;

impl burn_store::ModuleAdapter for NoParamIds {
    fn adapt(
        &self,
        mut tensor: burn_store::burn_pack::Tensor,
        _ctx: burn_store::ModuleContext<'_>,
    ) -> burn_store::burn_pack::Tensor {
        tensor.param_id = None;
        tensor
    }

    fn clone_box(&self) -> Box<dyn burn_store::ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// Why a model couldn't give an answer.
#[derive(Debug)]
pub enum Error {
    /// The input doesn't fit what the model reads.
    Input(String),
    /// The tokenizer couldn't be read, or couldn't read a text.
    Tokens(String),
    /// The model's output couldn't be read back from the device.
    Output(String),
    /// A model's weights couldn't be read, or don't fit its shape.
    Weights(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Input(why) => write!(f, "the input doesn't fit the model: {why}"),
            Error::Tokens(why) => write!(f, "the tokenizer failed: {why}"),
            Error::Output(why) => write!(f, "the model's output couldn't be read: {why}"),
            Error::Weights(why) => write!(f, "the model's weights couldn't be loaded: {why}"),
        }
    }
}

impl std::error::Error for Error {}
