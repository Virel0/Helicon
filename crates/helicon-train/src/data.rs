//! The training set as pairs of a search and the title it should find, split into the pairs
//! trained on and a few titles held back to check on, and dealt into batches.

use std::collections::HashSet;
use std::path::Path;

use helicon_models::Tokens;
use serde::Deserialize;

/// One title in twenty, picked by its id, is held back: its searches are never trained on,
/// and how well they find it is checked as training goes.
const HELD_BACK_ONE_IN: u64 = 20;

/// The training set as `helicon-teach collect` writes it.
#[derive(Deserialize)]
struct File {
    titles: Vec<FileTitle>,
    searches: Vec<FileSearch>,
    #[serde(default)]
    moods: Vec<FileMood>,
}

#[derive(Deserialize)]
struct FileTitle {
    id: String,
    name: String,
    #[serde(default)]
    genres: Vec<String>,
    #[serde(default)]
    keywords: Vec<String>,
    description: String,
}

#[derive(Deserialize)]
struct FileSearch {
    finds: String,
    #[serde(rename = "type")]
    kind: String,
    text: String,
}

#[derive(Deserialize)]
struct FileMood {
    text: String,
    fits: Vec<String>,
    unsure: Vec<String>,
    not: Vec<String>,
}

/// What a search is to titles besides the one it finds, by their place in its part: for a
/// mood that suits several, the others it suits, those neither right nor wrong for it, and
/// those shown with it that don't suit it. Empty for a search that finds one title.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Links {
    /// Other titles it finds as rightly as its own.
    pub also: Vec<usize>,
    /// Titles that are neither right nor wrong for it.
    pub unsure: Vec<usize>,
    /// Titles judged not to suit it.
    pub not: Vec<usize>,
}

/// Each search's links, in the order of its part's searches.
#[derive(Debug, Default)]
pub struct Linked {
    /// One per training search.
    pub train: Vec<Links>,
    /// One per held-back search.
    pub held_back: Vec<Links>,
}

/// A search: its tokens, the title it should find, and how it's phrased.
pub type Search = (Vec<u32>, usize, String);

/// Titles and searches, as token ids.
pub struct Part {
    /// Each title's tokens: its name and description, as the test set's are encoded.
    pub titles: Vec<Vec<u32>>,
    /// Each search: its tokens, the title it should find, and how it's phrased.
    pub searches: Vec<(Vec<u32>, usize, String)>,
}

/// The pairs trained on, and the titles held back.
pub struct Split {
    /// What training sees.
    pub train: Part,
    /// What it never sees, to check on.
    pub held_back: Part,
}

/// Reads the training set at `path`, cut into tokens by `tokens`, with each search's links.
pub fn read(path: &Path, tokens: &Tokens) -> Result<(Split, Linked), String> {
    let text = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file: File = serde_json::from_slice(&text).map_err(|e| e.to_string())?;
    let mut train = Part {
        titles: Vec::new(),
        searches: Vec::new(),
    };
    let mut held_back = Part {
        titles: Vec::new(),
        searches: Vec::new(),
    };
    let mut linked = Linked::default();
    // Where each title went: held back or not, and its place there.
    let mut placed = std::collections::HashMap::new();
    for title in &file.titles {
        let ids = tokens
            .ids(&helicon_models::title_text(
                &title.name,
                &title.genres,
                &title.keywords,
                &title.description,
            ))
            .map_err(|e| e.to_string())?;
        let back = held(&title.id);
        let part = if back { &mut held_back } else { &mut train };
        placed.insert(title.id.as_str(), (back, part.titles.len()));
        part.titles.push(ids);
    }
    for search in &file.searches {
        let Some(&(back, at)) = placed.get(search.finds.as_str()) else {
            return Err(format!(
                "a search finds {:?}, which isn't a title",
                search.finds
            ));
        };
        let ids = tokens.ids(&search.text).map_err(|e| e.to_string())?;
        let part = if back { &mut held_back } else { &mut train };
        part.searches.push((ids, at, search.kind.clone()));
        let links = if back {
            &mut linked.held_back
        } else {
            &mut linked.train
        };
        links.push(Links::default());
    }
    // A mood goes where the first title it suits went; the titles it names on the other
    // side of the split are left out of its links, so training never sees a held-back one.
    for mood in &file.moods {
        let Some((back, at, links)) = mood_links(&placed, &mood.fits, &mood.unsure, &mood.not)?
        else {
            continue;
        };
        let ids = tokens.ids(&mood.text).map_err(|e| e.to_string())?;
        let part = if back { &mut held_back } else { &mut train };
        part.searches.push((ids, at, "mood".to_owned()));
        let all = if back {
            &mut linked.held_back
        } else {
            &mut linked.train
        };
        all.push(links);
    }
    Ok((Split { train, held_back }, linked))
}

/// Where a mood goes, by where `placed` put the first title in `fits`, and its links there:
/// titles on the other side of the split are left out of them. None when it suits no title.
fn mood_links(
    placed: &std::collections::HashMap<&str, (bool, usize)>,
    fits: &[String],
    unsure: &[String],
    not: &[String],
) -> Result<Option<(bool, usize, Links)>, String> {
    let place = |id: &String| {
        placed
            .get(id.as_str())
            .copied()
            .ok_or_else(|| format!("a mood names {id:?}, which isn't a title"))
    };
    let Some(first) = fits.first() else {
        return Ok(None);
    };
    let (back, at) = place(first)?;
    let same_side = |ids: &[String]| -> Result<Vec<usize>, String> {
        let mut out = Vec::new();
        for id in ids {
            let (side, i) = place(id)?;
            if side == back {
                out.push(i);
            }
        }
        Ok(out)
    };
    let links = Links {
        also: same_side(fits.get(1..).unwrap_or_default())?,
        unsure: same_side(unsure)?,
        not: same_side(not)?,
    };
    Ok(Some((back, at, links)))
}

/// Whether the title with `id` is held back.
fn held(id: &str) -> bool {
    seed(id).is_multiple_of(HELD_BACK_ONE_IN)
}

/// The training searches in batches of at most `size`, in an order `round` shuffles: no batch
/// holds two searches for the same title, since each search's other titles in its batch are
/// taken as titles it should not find.
pub fn batches(searches: &[(Vec<u32>, usize, String)], size: usize, round: u64) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..searches.len()).collect();
    let mut state = round;
    for i in (1..order.len()).rev() {
        state = mix(state);
        let j = usize::try_from(state % (i as u64 + 1)).unwrap_or(0);
        order.swap(i, j);
    }
    let mut waiting: Vec<usize> = order;
    let mut batches = Vec::new();
    while !waiting.is_empty() {
        let mut batch = Vec::with_capacity(size);
        let mut titles = HashSet::new();
        let mut later = Vec::new();
        for i in waiting {
            let title = searches.get(i).map_or(usize::MAX, |s| s.1);
            if batch.len() < size && titles.insert(title) {
                batch.push(i);
            } else {
                later.push(i);
            }
        }
        batches.push(batch);
        waiting = later;
    }
    batches
}

/// A number from `text` that is the same on every machine and run (64-bit FNV-1a), as
/// `helicon-teach` seeds its requests.
fn seed(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// `state` stirred into an unrelated number (splitmix64).
pub(crate) fn mix(state: u64) -> u64 {
    let mut z = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests;
