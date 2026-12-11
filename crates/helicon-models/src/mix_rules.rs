//! A mix description ("rainy Sunday jazz", "musique pour courir", "late-night 80s synth,
//! nothing over 5 minutes") into what a smart playlist's rules should ask: which of a
//! library's genres fit, a range of years, a limit on a song's length, and which part of the
//! listening history. Names of artists and albums are left to the app's own rules.
//!
//! A small head reads the description's vector from the text encoder. Genres are scored from
//! the genre names' own vectors, by the same encoder: the score is the likeness of the two
//! vectors, weighted, plus a learned low-rank comparison of them, so any genre a library
//! has gets a score, names never seen in training included. Years are read as the decades a
//! description fits, length and history as one class each. Thresholds are part of the
//! weights: an output is chosen when its probability passes one half.

use std::path::Path;

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::{relu, sigmoid, softmax};
use burn::tensor::{Bytes, DType, Device, Tensor, TensorData};
use burn_store::{BurnpackStore, FloatCastAdapter, ModuleAdapter, ModuleSnapshot};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{Error, NoParamIds};

/// The first year a year range may start at; the first decade read is the one it starts.
pub const FIRST_YEAR: i32 = 1900;

/// Decades read, from [`FIRST_YEAR`]'s on: up to the 2020s.
pub const DECADES: usize = 13;

/// The width of the learned comparison of a description with a genre name.
pub const RANK: usize = 64;

/// The width of the layer the years, length and history are read from.
pub const HIDDEN: usize = 128;

/// A limit on how long each song may be, in whole minutes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Length {
    /// No limit.
    Any,
    /// Shorter than this many minutes.
    Under(u32),
    /// Longer than this many minutes.
    Over(u32),
}

impl Length {
    /// Every limit the head can give, in the order of its outputs.
    pub const ALL: [Length; 9] = [
        Length::Any,
        Length::Under(3),
        Length::Under(4),
        Length::Under(5),
        Length::Under(6),
        Length::Under(8),
        Length::Over(5),
        Length::Over(7),
        Length::Over(10),
    ];

    /// The limit nearest to a wish for songs `under` some minutes or `over` some (`under`
    /// first when both are given): the closest the head can give, a tie to the shorter.
    pub fn nearest(under: Option<f64>, over: Option<f64>) -> Length {
        let closest = |wanted: f64, make: fn(u32) -> Length| {
            let mut best: Option<(f64, u32)> = None;
            for length in Length::ALL {
                let minutes = match (length, make(0)) {
                    (Length::Under(m), Length::Under(_)) | (Length::Over(m), Length::Over(_)) => m,
                    _ => continue,
                };
                let off = (f64::from(minutes) - wanted).abs();
                if best.is_none_or(|(o, _)| off < o) {
                    best = Some((off, minutes));
                }
            }
            best.map_or(Length::Any, |(_, m)| make(m))
        };
        match (under, over) {
            (Some(under), _) => closest(under, Length::Under),
            (None, Some(over)) => closest(over, Length::Over),
            (None, None) => Length::Any,
        }
    }

    /// Its place among [`Length::ALL`].
    pub fn index(self) -> usize {
        Length::ALL.iter().position(|l| *l == self).unwrap_or(0)
    }
}

/// Which part of the listening history a mix draws on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum History {
    /// Any of it.
    Any,
    /// The songs the listener likes.
    Favourites,
    /// Songs played only a few times.
    RarelyPlayed,
    /// Songs not played in the last six months.
    NotLately,
    /// Songs never played.
    NeverPlayed,
}

impl History {
    /// Every wish the head can give, in the order of its outputs.
    pub const ALL: [History; 5] = [
        History::Any,
        History::Favourites,
        History::RarelyPlayed,
        History::NotLately,
        History::NeverPlayed,
    ];

    /// Its place among [`History::ALL`].
    pub fn index(self) -> usize {
        History::ALL.iter().position(|h| *h == self).unwrap_or(0)
    }
}

/// What a description asks of a mix, as the head reads it or as a label gives it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Wish {
    /// The genres that fit, by their place in the genre names given, likeliest first.
    pub genres: Vec<usize>,
    /// The first and last year of the songs, both included; none for any year.
    pub years: Option<(i32, i32)>,
    /// How long each song may be.
    pub length: Length,
    /// Which part of the listening history.
    pub history: History,
}

/// The head's training and test set, as `helicon-teach mix-collect` writes it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixSet {
    /// Genre names, each with its vector.
    pub genres: Vec<SetGenre>,
    /// Descriptions, each with its vector and what it asks.
    pub descriptions: Vec<SetDescription>,
}

/// A genre name in a [`MixSet`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetGenre {
    /// The name.
    pub name: String,
    /// Whether it's kept from training, to score names the head has never seen.
    pub held_back: bool,
    /// Its vector from the text encoder.
    pub vector: Vec<f32>,
}

/// A description in a [`MixSet`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetDescription {
    /// Its id.
    pub id: String,
    /// The language it's written in, as an ISO 639-1 code.
    pub language: String,
    /// What someone typed.
    pub text: String,
    /// Whether it's kept from training, for scoring.
    pub held_back: bool,
    /// What it asks, its genres by their place in the set's.
    pub wish: Wish,
    /// Genres neither right nor wrong for it: those only one of its two labels chose.
    #[serde(default)]
    pub unsure: Vec<usize>,
    /// Its vector from the text encoder.
    pub vector: Vec<f32>,
}

/// The decades a year range touches, from [`FIRST_YEAR`]'s; none for no range. Years before
/// the first decade count as it, years after the last as it.
pub fn decades_of(years: Option<(i32, i32)>) -> [bool; DECADES] {
    let mut out = [false; DECADES];
    let Some((from, to)) = years else {
        return out;
    };
    let last = i32::try_from(DECADES).unwrap_or(1) - 1;
    let decade = |year: i32| ((year - FIRST_YEAR).div_euclid(10)).clamp(0, last);
    for d in decade(from.min(to))..=decade(from.max(to)) {
        if let Some(slot) = usize::try_from(d).ok().and_then(|d| out.get_mut(d)) {
            *slot = true;
        }
    }
    out
}

/// The year range from the first decade chosen to the last; none when none is chosen.
pub fn years_of(decades: &[bool]) -> Option<(i32, i32)> {
    let first = decades.iter().position(|&d| d)?;
    let last = decades.iter().rposition(|&d| d)?;
    let start = |d: usize| FIRST_YEAR + 10 * i32::try_from(d).unwrap_or(0);
    Some((start(first), start(last) + 9))
}

/// The head's weights.
#[derive(Module, Debug)]
pub struct MixRules {
    /// The description's side of the learned comparison with a genre name.
    phrase: Linear,
    /// The genre name's side of it.
    genre: Linear,
    /// How much the likeness of the two vectors counts, and the genres' threshold.
    likeness: Param<Tensor<1>>,
    /// The layer the years, length and history are read from.
    hidden: Linear,
    /// Each decade's score.
    decades: Linear,
    /// Each length limit's score.
    length: Linear,
    /// Each history wish's score.
    history: Linear,
}

/// Every score the head gives for a batch of descriptions.
pub struct Scores {
    /// Each genre's, `[descriptions, genres]`, before the sigmoid.
    pub genres: Tensor<2>,
    /// Each decade's, `[descriptions, DECADES]`, before the sigmoid.
    pub decades: Tensor<2>,
    /// Each length limit's, `[descriptions, 9]`, before the softmax.
    pub length: Tensor<2>,
    /// Each history wish's, `[descriptions, 5]`, before the softmax.
    pub history: Tensor<2>,
}

impl MixRules {
    /// A head for vectors `width` wide, with random weights: the genres are scored by the
    /// plain likeness of the vectors until it's trained.
    pub fn init(width: usize, device: &Device) -> Self {
        let linear = |from, to, bias| LinearConfig::new(from, to).with_bias(bias).init(device);
        let mut head = Self {
            phrase: linear(width, RANK, false),
            genre: linear(width, RANK, false),
            likeness: Param::from_tensor(Tensor::from_data(
                TensorData::new(vec![10.0_f32, -5.0], [2]),
                device,
            )),
            hidden: linear(width, HIDDEN, true),
            decades: linear(HIDDEN, DECADES, true),
            length: linear(HIDDEN, Length::ALL.len(), true),
            history: linear(HIDDEN, History::ALL.len(), true),
        };
        // The learned comparison starts at nothing, so training starts from the likeness.
        head.genre.weight = head.genre.weight.map(|w| w.mul_scalar(0.0));
        head
    }

    /// The head with the weights in `burnpack`, a file `save` wrote.
    ///
    /// # Errors
    ///
    /// When `burnpack` isn't a Burnpack, or its weights don't fit the head for `width`-wide
    /// vectors exactly.
    pub fn load(width: usize, burnpack: Vec<u8>, device: &Device) -> Result<Self, Error> {
        let mut head = Self::init(width, device);
        let mut store = BurnpackStore::from_bytes(Some(Bytes::from_bytes_vec(burnpack)))
            .with_from_adapter(FloatCastAdapter::to(DType::F32));
        let applied = head
            .load_from(&mut store)
            .map_err(|e| Error::Weights(e.to_string()))?;
        if !applied.errors.is_empty() || !applied.missing.is_empty() || !applied.unused.is_empty() {
            return Err(Error::Weights(applied.to_string()));
        }
        Ok(head)
    }

    /// Writes the weights to `path` as a Burnpack file, at 32 bits, without the random
    /// parameter ids only training uses.
    ///
    /// # Errors
    ///
    /// When the file can't be written.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let mut store = BurnpackStore::from_file(path)
            .auto_extension(false)
            .with_to_adapter(FloatCastAdapter::to(DType::F32).chain(NoParamIds));
        self.save_into(&mut store)
            .map_err(|e| Error::Weights(format!("{} can't be written: {e}", path.display())))
    }

    /// Every score for `phrases`, `[descriptions, width]`, against `genres`, `[genres,
    /// width]`, both unit vectors from the text encoder.
    pub fn forward(&self, phrases: Tensor<2>, genres: Tensor<2>) -> Scores {
        let likeness = self.likeness.val();
        let weight = likeness.clone().narrow(0, 0, 1).unsqueeze::<2>();
        let bias = likeness.narrow(0, 1, 1).unsqueeze::<2>();
        let plain = phrases.clone().matmul(genres.clone().transpose());
        let learned = self
            .phrase
            .forward(phrases.clone())
            .matmul(self.genre.forward(genres).transpose());
        let hidden = relu(self.hidden.forward(phrases));
        Scores {
            genres: plain * weight + learned + bias,
            decades: self.decades.forward(hidden.clone()),
            length: self.length.forward(hidden.clone()),
            history: self.history.forward(hidden),
        }
    }

    /// Moves each threshold so that what passed at `genres` and `decades` (probabilities)
    /// passes at one half: the head stores its thresholds in its biases.
    #[must_use]
    pub fn with_thresholds(mut self, genres: f32, decades: f32) -> Self {
        let logit = |p: f32| {
            let p = p.clamp(1.0e-4, 1.0 - 1.0e-4);
            (p / (1.0 - p)).ln()
        };
        let (g, d) = (logit(genres), logit(decades));
        let likeness = self.likeness.val();
        let device = likeness.device();
        let shift = Tensor::<1>::from_data(TensorData::new(vec![0.0_f32, -g], [2]), &device);
        self.likeness = Param::from_tensor(likeness + shift);
        if let Some(bias) = self.decades.bias.take() {
            self.decades.bias = Some(bias.map(|b| b.sub_scalar(d)));
        }
        self
    }

    /// What `phrase` (a unit vector from the text encoder) asks of a mix from a library whose
    /// genre names have the vectors `genres`: the genres whose probability passes one half,
    /// likeliest first, with their probabilities.
    ///
    /// # Errors
    ///
    /// When a vector's width isn't the head's, or the scores can't be read back.
    pub fn read(
        &self,
        phrase: &[f32],
        genres: &[&[f32]],
        device: &Device,
    ) -> Result<Reading, Error> {
        let width = phrase.len();
        if genres.iter().any(|g| g.len() != width) {
            return Err(Error::Input("genre vectors differ in width".to_owned()));
        }
        let phrases = Tensor::<2>::from_data(TensorData::new(phrase.to_vec(), [1, width]), device);
        let flat: Vec<f32> = genres.iter().flat_map(|g| g.iter().copied()).collect();
        let names = Tensor::<2>::from_data(TensorData::new(flat, [genres.len(), width]), device);
        let scores = self.forward(phrases, names);
        let read = |t: Tensor<2>| {
            t.into_data()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Output(format!("{e:?}")))
        };
        let genre_p = if genres.is_empty() {
            Vec::new()
        } else {
            read(sigmoid(scores.genres))?
        };
        let decade_p = read(sigmoid(scores.decades))?;
        let length_p = read(softmax(scores.length, 1))?;
        let history_p = read(softmax(scores.history, 1))?;
        Ok(Reading::from_probabilities(
            &genre_p, &decade_p, &length_p, &history_p,
        ))
    }
}

/// What the head read from one description.
#[derive(Debug, Clone, PartialEq)]
pub struct Reading {
    /// The genres that fit, by their place in the names given, likeliest first, with each
    /// one's probability.
    pub genres: Vec<(usize, f32)>,
    /// Every genre's probability, in the order given.
    pub genre_probabilities: Vec<f32>,
    /// What it asks, as a [`Wish`].
    pub wish: Wish,
}

impl Reading {
    /// The reading from the head's probabilities: genres and decades chosen past one half,
    /// the likeliest length and history.
    pub fn from_probabilities(
        genres: &[f32],
        decades: &[f32],
        length: &[f32],
        history: &[f32],
    ) -> Self {
        let mut chosen: Vec<(usize, f32)> = genres
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, p)| *p > 0.5)
            .collect();
        chosen.sort_by(|a, b| b.1.total_cmp(&a.1));
        let decades: Vec<bool> = decades.iter().map(|p| *p > 0.5).collect();
        let likeliest = |p: &[f32]| {
            p.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i)
        };
        Self {
            genre_probabilities: genres.to_vec(),
            wish: Wish {
                genres: chosen.iter().map(|(i, _)| *i).collect(),
                years: years_of(&decades),
                length: Length::ALL
                    .get(likeliest(length))
                    .copied()
                    .unwrap_or(Length::Any),
                history: History::ALL
                    .get(likeliest(history))
                    .copied()
                    .unwrap_or(History::Any),
            },
            genres: chosen,
        }
    }
}

/// The most genres a rule set names.
pub const MOST_GENRES: usize = 5;

/// `wish` as a smart playlist's rule set, `{match, rules}`, with the fields and operators
/// Melete's mixes use, for a library whose genres are `names`.
///
/// Rules are either all met or any met, never grouped. Several genres alone are any of them;
/// with a year, length or history rule as well, every rule must hold, so only the likeliest
/// genre is kept. A wish of nothing is an empty rule set that every song meets.
pub fn rules(wish: &Wish, names: &[String]) -> Value {
    let genres: Vec<&String> = wish
        .genres
        .iter()
        .filter_map(|&g| names.get(g))
        .take(MOST_GENRES)
        .collect();
    let mut others = Vec::new();
    if let Some((from, to)) = wish.years {
        others.push(json!({ "field": "year", "op": "greaterThan", "value": from - 1 }));
        others.push(json!({ "field": "year", "op": "lessThan", "value": to + 1 }));
    }
    let minutes = |m: u32| i64::from(m) * 60_000;
    match wish.length {
        Length::Any => {}
        Length::Under(m) => {
            others.push(json!({ "field": "duration_ms", "op": "lessThan", "value": minutes(m) }));
        }
        Length::Over(m) => {
            others
                .push(json!({ "field": "duration_ms", "op": "greaterThan", "value": minutes(m) }));
        }
    }
    match wish.history {
        History::Any => {}
        History::Favourites => others.push(json!({ "field": "liked", "op": "is", "value": true })),
        History::RarelyPlayed => {
            others.push(json!({ "field": "play_count", "op": "lessThan", "value": 3 }));
        }
        History::NotLately => {
            others.push(json!({ "field": "last_played", "op": "notInTheLast", "value": "-6m" }));
        }
        History::NeverPlayed => {
            others.push(json!({ "field": "play_count", "op": "is", "value": 0 }));
        }
    }
    let genre = |name: &String| json!({ "field": "genre", "op": "is", "value": name });
    if others.is_empty() && genres.len() > 1 {
        let rules: Vec<Value> = genres.into_iter().map(genre).collect();
        return json!({ "match": "any", "rules": rules });
    }
    let mut rules: Vec<Value> = genres.first().map(|g| genre(g)).into_iter().collect();
    rules.extend(others);
    json!({ "match": "all", "rules": rules })
}

#[cfg(test)]
mod tests;
