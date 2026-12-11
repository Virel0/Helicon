//! A mix description ("rainy Sunday jazz", "musique pour courir", "late-night 80s synth,
//! nothing over 5 minutes") into what a smart playlist's rules should ask: which of a
//! library's genres fit, a range of years, a limit on a song's length, and which part of the
//! listening history. Names of artists and albums are left to the app's own rules.
//!
//! This holds what a description asks, as a [`Wish`], and the set of described mixes the
//! head that reads them is trained and scored on, as `helicon-teach mix-collect` writes it.

use serde::{Deserialize, Serialize};

/// The first year a year range may start at; the first decade read is the one it starts.
pub const FIRST_YEAR: i32 = 1900;

/// Decades read, from [`FIRST_YEAR`]'s on: up to the 2020s.
pub const DECADES: usize = 13;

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

#[cfg(test)]
mod tests;
