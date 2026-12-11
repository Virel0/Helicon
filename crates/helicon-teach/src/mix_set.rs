//! The mix head's set: every labelled description and genre name, each with its vector, one
//! description in seven and one genre name in six held back for scoring, and training
//! descriptions too like a held-back one dropped, so the scores measure reading descriptions,
//! not remembering them.

use std::collections::BTreeMap;
use std::path::Path;

use helicon_models::mix_rules::{Length, MixSet, SetDescription, SetGenre};

use crate::encode::Encoder;
use crate::mixes::{self, Described};

/// A training description at least this close to a held-back one is dropped.
pub const DESCRIPTION_LIMIT: f32 = 0.95;

/// Gathers the labelled descriptions in `folder`, encodes them and the genre names with the
/// encoder in `encoder`, and writes the set to `out`.
pub fn run(folder: &Path, encoder: &Path, out: &Path) -> Result<String, String> {
    if out.exists() {
        return Err(format!("{} exists; nothing was overwritten", out.display()));
    }
    let names = mixes::genre_names(folder)?;
    let descriptions = mixes::described(folder)?;
    let (wishes, labels) = mixes::wishes(folder, &descriptions, &names)?;
    let labelled: Vec<&Described> = descriptions
        .iter()
        .filter(|d| wishes.contains_key(&d.id))
        .collect();
    let encoder = Encoder::open(encoder)?;
    let name_texts: Vec<&str> = names.iter().map(String::as_str).collect();
    let genre_vectors = encoder.encode(&name_texts)?;
    let texts: Vec<&str> = labelled.iter().map(|d| d.text.as_str()).collect();
    let vectors = encoder.encode(&texts)?;
    let genres: Vec<SetGenre> = names
        .iter()
        .zip(genre_vectors)
        .map(|(name, vector)| SetGenre {
            name: name.clone(),
            held_back: mixes::genre_held_back(name),
            vector,
        })
        .collect();
    let mut set = MixSet {
        genres,
        descriptions: Vec::new(),
    };
    for (d, vector) in labelled.iter().zip(vectors) {
        let Some(agreed) = wishes.get(&d.id) else {
            continue;
        };
        set.descriptions.push(SetDescription {
            id: d.id.clone(),
            language: d.language.to_owned(),
            text: d.text.clone(),
            held_back: mixes::description_held_back(&d.id),
            wish: agreed.wish.clone(),
            unsure: agreed.unsure.clone(),
            vector,
        });
    }
    let dropped = screen(&mut set);
    let text = serde_json::to_string(&set).map_err(|e| e.to_string())?;
    std::fs::write(out, text).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(format!(
        "{labels}\n{} descriptions labelled; {dropped} training ones dropped as too like a \
         held-back one\n{}",
        labelled.len(),
        describe(&set)
    ))
}

/// Drops every training description at least [`DESCRIPTION_LIMIT`] like a held-back one;
/// how many were dropped.
pub fn screen(set: &mut MixSet) -> usize {
    let held: Vec<Vec<f32>> = set
        .descriptions
        .iter()
        .filter(|d| d.held_back)
        .map(|d| d.vector.clone())
        .collect();
    let before = set.descriptions.len();
    set.descriptions.retain(|d| {
        d.held_back
            || held.iter().all(|h| {
                let likeness: f32 = h.iter().zip(&d.vector).map(|(a, b)| a * b).sum();
                likeness < DESCRIPTION_LIMIT
            })
    });
    before - set.descriptions.len()
}

/// How many descriptions and genres there are, by part, language and what they ask.
fn describe(set: &MixSet) -> String {
    let held_genres = set.genres.iter().filter(|g| g.held_back).count();
    let mut out = format!(
        "genres: {} to train on, {held_genres} held back\n",
        set.genres.len() - held_genres
    );
    for held in [false, true] {
        let part: Vec<&SetDescription> = set
            .descriptions
            .iter()
            .filter(|d| d.held_back == held)
            .collect();
        let mut languages: BTreeMap<&str, usize> = BTreeMap::new();
        let mut lengths = [0_usize; Length::ALL.len()];
        let mut histories = [0_usize; 5];
        for d in &part {
            *languages.entry(d.language.as_str()).or_default() += 1;
            if let Some(n) = lengths.get_mut(d.wish.length.index()) {
                *n += 1;
            }
            if let Some(n) = histories.get_mut(d.wish.history.index()) {
                *n += 1;
            }
        }
        let with = |f: &dyn Fn(&SetDescription) -> bool| part.iter().filter(|d| f(d)).count();
        out.push_str(&format!(
            "{}: {} descriptions; {} with genres, {} with years; lengths {lengths:?}; \
             histories {histories:?}\n  languages {languages:?}\n",
            if held { "held back" } else { "to train on" },
            part.len(),
            with(&|d| !d.wish.genres.is_empty()),
            with(&|d| d.wish.years.is_some()),
        ));
    }
    out
}

#[cfg(test)]
mod tests;
