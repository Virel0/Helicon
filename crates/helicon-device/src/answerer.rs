//! Mixes from a mood and music by a sentence, answered on the device as the server answers
//! them: the text encoder reads the phrase and the library's genre names, the mix-rules head
//! reads those vectors, and the shared answers (`helicon_answers`) turn the reading and the
//! words into a mix's rules or a search's filters. The models are loaded when asked, every
//! file checked first, and dropped when the app says; each genre name's vector is kept once
//! made, beside the encoder it came from.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;

use burn::tensor::Device;
use helicon_answers::mix::{Asked, Mix, asked};
use helicon_answers::music_search::MusicFilters;
use helicon_models::{MixRules, TextEncoder, TextEncoderConfig, Tokens};

use crate::files::{FileState, ModelSpec, plain_name, plain_sha256, read_checked};

/// The most characters a phrase may have, as on the server.
pub const MAX_PHRASE: usize = 300;

/// The most genres read, the first given: the server reads the 300 with the most tracks, so an
/// app gives its genres most tracks first.
pub const MAX_GENRES: usize = 300;

/// How many texts the encoder reads at once, as on the server.
const BATCH: usize = 16;

/// The most genre names' vectors kept; past it they're made again as needed.
const MOST_KEPT: usize = 4096;

/// Why an answer couldn't be given.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A model id whose architecture this library doesn't know: the app needs updating.
    UnknownModel(String),
    /// A model's listing can't be used: a name that isn't a plain file name, a checksum not
    /// written as one, or a file the model needs missing from it.
    Listing(String),
    /// A file isn't the one the server gave; it's never loaded.
    File {
        /// Its name.
        name: String,
        /// How it stands.
        state: FileState,
    },
    /// The files are the ones given, but the model couldn't be made from them or run.
    Model(String),
    /// What was asked can't be answered: an empty or too long phrase, or a request that isn't
    /// one.
    Request(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownModel(id) => write!(f, "this app doesn't know the model {id}"),
            Self::Listing(why) => write!(f, "the model listing can't be used: {why}"),
            Self::File { name, state } => write!(f, "the model file {name} is {state:?}"),
            Self::Model(why) => write!(f, "the model couldn't be run: {why}"),
            Self::Request(why) => write!(f, "{why}"),
        }
    }
}

impl std::error::Error for Error {}

/// The encoder a model id is, when this library knows it.
fn encoder_config(id: &str) -> Option<TextEncoderConfig> {
    match id {
        "text-encoder-1" => Some(TextEncoderConfig::granite_107m_multilingual()),
        _ => None,
    }
}

/// Whether this library knows a model id as a mix-rules head.
fn known_head(id: &str) -> bool {
    id == "mix-rules-1"
}

/// The loaded models.
struct Loaded {
    encoder: TextEncoder,
    tokens: Tokens,
    head: MixRules,
    device: Device,
}

/// Answers mixes and music by a sentence from the models in one folder.
pub struct Answerer {
    folder: PathBuf,
    encoder: ModelSpec,
    config: TextEncoderConfig,
    head: ModelSpec,
    loaded: Option<Loaded>,
    genres: HashMap<String, Vec<f32>>,
}

impl Answerer {
    /// Answers from the text encoder `encoder` and the mix-rules head `head`, as the server
    /// lists them, with their files in `folder`. Nothing is read until an answer or
    /// [`Answerer::load`].
    ///
    /// # Errors
    ///
    /// [`Error::UnknownModel`] for a model this library doesn't know, [`Error::Listing`] for a
    /// listing that can't be used.
    pub fn new(
        folder: impl Into<PathBuf>,
        encoder: ModelSpec,
        head: ModelSpec,
    ) -> Result<Self, Error> {
        let config =
            encoder_config(&encoder.id).ok_or_else(|| Error::UnknownModel(encoder.id.clone()))?;
        if !known_head(&head.id) {
            return Err(Error::UnknownModel(head.id));
        }
        Self::with_config(folder.into(), encoder, config, head)
    }

    /// Answers from an encoder of the shape `config` describes.
    fn with_config(
        folder: PathBuf,
        encoder: ModelSpec,
        config: TextEncoderConfig,
        head: ModelSpec,
    ) -> Result<Self, Error> {
        for model in [&encoder, &head] {
            listed(model)?;
            weights_of(model)?;
        }
        tokenizer_of(&encoder)?;
        Ok(Self {
            folder,
            encoder,
            config,
            head,
            loaded: None,
            genres: HashMap::new(),
        })
    }

    /// Answers from an encoder of any shape, for tests with a tiny one.
    #[cfg(test)]
    pub(crate) fn for_tests(
        folder: PathBuf,
        encoder: ModelSpec,
        config: TextEncoderConfig,
        head: ModelSpec,
    ) -> Result<Self, Error> {
        Self::with_config(folder, encoder, config, head)
    }

    /// Whether the models are loaded.
    pub fn is_loaded(&self) -> bool {
        self.loaded.is_some()
    }

    /// Loads the models, unless they are: every file of both checked by size and SHA-256 first,
    /// and the models made from the bytes checked.
    ///
    /// # Errors
    ///
    /// [`Error::File`] for the first file that isn't the one given, [`Error::Model`] when the
    /// models can't be made from them.
    pub fn load(&mut self) -> Result<(), Error> {
        if self.loaded.is_some() {
            return Ok(());
        }
        let mut encoder = self.read_files(&self.encoder)?;
        let mut head = self.read_files(&self.head)?;
        let model = |e: helicon_models::Error| Error::Model(e.to_string());
        let weights = take(&mut encoder, weights_of(&self.encoder)?);
        let tokenizer = take(&mut encoder, tokenizer_of(&self.encoder)?);
        let head_weights = take(&mut head, weights_of(&self.head)?);
        let device = Device::flex();
        let loaded = Loaded {
            encoder: self.config.load(weights, &device).map_err(model)?,
            tokens: Tokens::from_bytes(&tokenizer, self.config.longest()).map_err(model)?,
            head: MixRules::load(self.config.hidden_size, head_weights, &device).map_err(model)?,
            device,
        };
        self.loaded = Some(loaded);
        Ok(())
    }

    /// Drops the models, freeing their memory; the genre names' vectors are kept. The next
    /// answer loads them again, checking every file again.
    pub fn unload(&mut self) {
        self.loaded = None;
    }

    /// Forgets the genre names' vectors kept.
    pub fn forget_genres(&mut self) {
        self.genres.clear();
    }

    /// `description` as a mix over a library whose genres are `genres` (most tracks first),
    /// as the server's `POST /api/v1/ai/music/mix` gives it. Loads the models if they aren't.
    ///
    /// # Errors
    ///
    /// [`Error::Request`] for an empty or too long description; otherwise as
    /// [`Answerer::load`], or [`Error::Model`] when the models can't be run.
    pub fn mix(&mut self, description: &str, genres: &[String]) -> Result<Mix, Error> {
        let description = phrase(description)?;
        let genres = genres.get(..MAX_GENRES).unwrap_or(genres);
        let asked = self.read(description, genres)?;
        // The rules come from a closed set of fields and operators that every app's store runs,
        // and the server's own check accepts every rule set they make (Melete's tests check
        // it), so nothing is refused here either.
        Ok(helicon_answers::mix::rules(
            &asked,
            description,
            genres,
            |_| Ok(()),
        ))
    }

    /// `phrase` as filters over a library whose genres are `genres` (most tracks first) and
    /// whose artists are `artists`, in `this_year`, as the server's
    /// `POST /api/v1/ai/music/search` gives them. Loads the models if they aren't.
    ///
    /// # Errors
    ///
    /// As [`Answerer::mix`].
    pub fn music_search(
        &mut self,
        phrase: &str,
        genres: &[String],
        artists: &[String],
        this_year: i64,
    ) -> Result<MusicFilters, Error> {
        let phrase = self::phrase(phrase)?;
        let genres = genres.get(..MAX_GENRES).unwrap_or(genres);
        let asked = self.read(phrase, genres)?;
        Ok(helicon_answers::music_search::filters(
            &asked, phrase, genres, artists, this_year,
        ))
    }

    /// What the head reads of `phrase` over a library whose genres are `genres`: the phrase and
    /// any genre name not read before go through the encoder together, then the head scores
    /// them.
    fn read(&mut self, phrase: &str, genres: &[String]) -> Result<Asked, Error> {
        let genres = genres.get(..MAX_GENRES).unwrap_or(genres);
        self.load()?;
        if self.genres.len() + genres.len() > MOST_KEPT {
            self.genres.clear();
        }
        let mut texts = vec![phrase.to_owned()];
        texts.extend(
            genres
                .iter()
                .filter(|g| !self.genres.contains_key(*g))
                .cloned(),
        );
        let Some(loaded) = self.loaded.as_ref() else {
            return Err(Error::Model("the models weren't kept".to_owned()));
        };
        let mut vectors = embed(loaded, &texts)?.into_iter();
        let said = vectors.next().unwrap_or_default();
        self.genres.extend(texts.into_iter().skip(1).zip(vectors));
        let library: Vec<&[f32]> = genres
            .iter()
            .filter_map(|g| self.genres.get(g).map(Vec::as_slice))
            .collect();
        if library.len() != genres.len() {
            return Err(Error::Model("a genre name has no vector".to_owned()));
        }
        let reading = loaded
            .head
            .read(&said, &library, &loaded.device)
            .map_err(|e| Error::Model(e.to_string()))?;
        Ok(asked(&reading.wish, genres))
    }

    /// Every file of `model`, read and checked, in the listing's order.
    fn read_files(&self, model: &ModelSpec) -> Result<Vec<Vec<u8>>, Error> {
        model
            .files
            .iter()
            .map(|file| {
                read_checked(&self.folder, file).map_err(|state| Error::File {
                    name: file.name.clone(),
                    state,
                })
            })
            .collect()
    }
}

/// `text` trimmed, when it's a phrase that can be answered: 1 to [`MAX_PHRASE`] characters.
fn phrase(text: &str) -> Result<&str, Error> {
    let text = text.trim();
    if text.is_empty() || text.chars().count() > MAX_PHRASE {
        return Err(Error::Request(format!(
            "describe what you're after in 1 to {MAX_PHRASE} characters"
        )));
    }
    Ok(text)
}

/// One unit-length vector for each text as written, with no prefix, [`BATCH`] at a time: how
/// the server reads the texts the head was trained on.
fn embed(loaded: &Loaded, texts: &[String]) -> Result<Vec<Vec<f32>>, Error> {
    let model = |e: helicon_models::Error| Error::Model(e.to_string());
    let mut vectors = Vec::with_capacity(texts.len());
    for batch in texts.chunks(BATCH) {
        let ids = batch
            .iter()
            .map(|text| loaded.tokens.ids(text))
            .collect::<Result<Vec<_>, _>>()
            .map_err(model)?;
        vectors.extend(loaded.encoder.encode(&ids, &loaded.device).map_err(model)?);
    }
    Ok(vectors)
}

/// Checks that every file of `model` is listed plainly.
fn listed(model: &ModelSpec) -> Result<(), Error> {
    for file in &model.files {
        if !plain_name(&file.name) {
            return Err(Error::Listing(format!("{:?} isn't a file name", file.name)));
        }
        if !plain_sha256(&file.sha256) {
            return Err(Error::Listing(format!(
                "the checksum of {} isn't a SHA-256",
                file.name
            )));
        }
    }
    Ok(())
}

/// The place of the file of `model` named `<id><suffix>`.
fn file_of(model: &ModelSpec, suffix: &str, what: &str) -> Result<usize, Error> {
    let name = format!("{}{suffix}", model.id);
    model
        .files
        .iter()
        .position(|f| f.name == name)
        .ok_or_else(|| Error::Listing(format!("{} has no {what} ({name})", model.id)))
}

/// The place of a model's weights, `<id>.bpk`.
fn weights_of(model: &ModelSpec) -> Result<usize, Error> {
    file_of(model, ".bpk", "weights")
}

/// The place of an encoder's tokenizer, `<id>-tokenizer.json`.
fn tokenizer_of(model: &ModelSpec) -> Result<usize, Error> {
    file_of(model, "-tokenizer.json", "tokenizer")
}

/// The bytes read at `place`, taken out.
fn take(read: &mut [Vec<u8>], place: usize) -> Vec<u8> {
    read.get_mut(place).map(std::mem::take).unwrap_or_default()
}

#[cfg(test)]
mod tests;
