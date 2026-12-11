//! The rounds that teach the mix head: music genre names as libraries tag them, invented
//! descriptions of mixes in many languages, and what each description asks of a mix (which
//! genres, which years, how long a song may be, which part of the listening history). Each
//! round is written from the answers to the rounds before, the same way every time.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use helicon_models::mix_rules::{FIRST_YEAR, History, Length, Wish, decades_of};
use serde_json::{Value, json};

use crate::collect::normal;
use crate::exchange::{self, Stage};
use crate::prompts::Language;
use crate::stages::{listed, summary, weighted};

/// The broad areas of music the teacher lists genre names within.
pub const AREAS: &[&str] = &[
    "rock and alternative",
    "metal, punk and hardcore",
    "pop",
    "electronic and dance music",
    "hip-hop and rap",
    "R&B, soul, funk and gospel",
    "jazz and blues",
    "classical music, opera and choral music",
    "folk, country and Americana",
    "Latin American and Caribbean music",
    "music of Africa and the Middle East",
    "music of Asia",
    "European folk, regional and traditional music",
    "film, game and stage music, ambient and new age",
    "easy listening, lounge, oldies and novelty music",
    "experimental, avant-garde and noise",
    "children's, holiday, religious and spoken word recordings",
    "the broadest genre tags found across music libraries of every kind",
    "relaxing, chill-out and downtempo music",
];

/// Genre names asked for in each area.
pub const GENRES_PER_AREA: usize = 14;

/// One genre name in this many is held back from training entirely, to score genre names the
/// head has never seen.
pub const HELD_BACK_GENRES: u64 = 6;

/// One description in this many is held back from training, for scoring.
pub const HELD_BACK_DESCRIPTIONS: u64 = 7;

/// What a description asks for, so the descriptions cover every output and plenty of
/// moods, places and occasions besides.
pub const ANGLES: &[&str] = &[
    "a mood or feeling",
    "an activity someone does while listening",
    "a place or setting",
    "a time of day, a season or the weather",
    "a social occasion or gathering",
    "an era or decade of music, said the way people say it",
    "a style of music, said casually rather than as a catalogue would",
    "how long the songs should be, such as nothing too long or only long pieces",
    "which songs from the listener's own history: their favourites, ones they rarely play, \
     ones not heard in a long while, or ones they have never played",
    "a mix of two or three of these: a mood, an activity, an era, a style, a song length, the \
     listener's history",
    "the scene or atmosphere of an imagined film, game or story, without naming any real one",
    "an energy level or tempo",
];

/// How long each description is.
pub const LENGTHS: &[&str] = &[
    "two to four words",
    "five to twelve words",
    "one full sentence of twelve to twenty-five words",
    "a rambling request of twenty-five to forty-five words, as someone thinking aloud types it",
];

/// Descriptions asked for in each request.
pub const DESCRIPTIONS_PER_REQUEST: usize = 8;

/// Requests for descriptions.
pub const DESCRIPTION_REQUESTS: usize = 560;

/// Descriptions labelled in each request.
pub const LABELS_PER_REQUEST: usize = 6;

/// The most genres a description is labelled with.
pub const MOST_GENRES: usize = 6;

/// The languages descriptions are written in, and how often: English most, then the languages
/// most libraries' other listeners speak.
pub const MIX_LANGUAGES: &[Language] = &[
    lang("en", "English", 36),
    lang("fr", "French", 8),
    lang("de", "German", 8),
    lang("es", "Spanish", 8),
    lang("it", "Italian", 6),
    lang("ja", "Japanese", 6),
    lang("pt", "Portuguese", 6),
    lang("nl", "Dutch", 5),
    lang("ko", "Korean", 3),
    lang("zh", "Chinese", 3),
    lang("sv", "Swedish", 3),
    lang("pl", "Polish", 3),
    lang("cs", "Czech", 2),
    lang("tr", "Turkish", 2),
    lang("ar", "Arabic", 2),
];

const fn lang(code: &'static str, name: &'static str, weight: u64) -> Language {
    Language { code, name, weight }
}

/// The most tokens one area's genre names take.
const GENRES_TOKENS: u32 = 600;

/// The most tokens a request's descriptions take, in a language that spends many tokens a word.
const DESCRIPTIONS_TOKENS: u32 = 2_500;

/// The most tokens a request's labels take.
const LABELS_TOKENS: u32 = 1_500;

/// The latest year a label may name: the year the data was made.
pub const THIS_YEAR: i32 = 2026;

/// The history wishes as the prompt names them, in [`History`]'s order.
pub const HISTORY_NAMES: [&str; 5] = [
    "none",
    "favourites",
    "rarely played",
    "not heard lately",
    "never played",
];

/// Writes the requests for the genre names in each area.
pub fn ask_genres(folder: &Path) -> Result<String, String> {
    let requests: Vec<(String, Value)> = AREAS
        .iter()
        .enumerate()
        .map(|(i, area)| {
            let id = format!("a{i:02}");
            let prompt = format!(
                "List {GENRES_PER_AREA} distinct genre names within {area}, as the genre tags of \
                 a home music library's files commonly read: from broad to narrow, each the name \
                 the genre is usually known by (in English, or in its own language where that is \
                 how it is known), one to four words, no two the same genre."
            );
            let schema = object(&[("genres", strings(GENRES_PER_AREA, GENRES_PER_AREA))]);
            (
                id.clone(),
                exchange::request(&id, &prompt, schema, GENRES_TOKENS),
            )
        })
        .collect();
    Stage::new(folder, "genres").write(&requests)?;
    Ok(format!("{} requests for genre names", requests.len()))
}

/// Writes the requests for invented descriptions of mixes.
pub fn ask_descriptions(folder: &Path) -> Result<String, String> {
    let requests: Vec<(String, Value)> = (0..DESCRIPTION_REQUESTS)
        .map(|i| {
            let id = format!("d{i:04}");
            let (angle, length, language) = description_request(&id, i);
            let prompt = format!(
                "Invent {DESCRIPTIONS_PER_REQUEST} different requests people type into a music \
                 app to get a playlist made from their own music library. Each describes the mix \
                 they want through {angle}. Write them in {}, as people really type them, each \
                 {length}. Vary the wording and the details from one to the next; do not name \
                 real artists, albums, songs, films or games.",
                language.name
            );
            let schema = object(&[(
                "requests",
                strings(DESCRIPTIONS_PER_REQUEST, DESCRIPTIONS_PER_REQUEST),
            )]);
            (
                id.clone(),
                exchange::request(&id, &prompt, schema, DESCRIPTIONS_TOKENS),
            )
        })
        .collect();
    Stage::new(folder, "descriptions").write(&requests)?;
    Ok(format!("{} requests for descriptions", requests.len()))
}

/// The angle, length and language of description request `id`, the `i`th.
pub fn description_request(id: &str, i: usize) -> (&'static str, &'static str, &'static Language) {
    let seed = exchange::seed(id);
    let angle = ANGLES.get(i % ANGLES.len()).copied().unwrap_or("a mood");
    let length = LENGTHS
        .get(usize::try_from(seed % LENGTHS.len() as u64).unwrap_or(0))
        .copied()
        .unwrap_or("five to twelve words");
    (angle, length, weighted(MIX_LANGUAGES, seed / 7))
}

/// A description the teacher invented.
#[derive(Debug, Clone)]
pub struct Described {
    /// Its id: its request's, and its place in the answer.
    pub id: String,
    /// The language it's written in.
    pub language: &'static str,
    /// What someone typed.
    pub text: String,
}

/// The distinct genre names listed, in the order of their areas, each once however it's
/// spelled.
pub fn genre_names(folder: &Path) -> Result<Vec<String>, String> {
    let answers = Stage::new(folder, "genres").answers()?;
    let mut seen = HashSet::new();
    let mut names = Vec::new();
    for answer in answers.usable.values() {
        for name in listed(answer, "genres").iter().filter_map(Value::as_str) {
            let name = name.trim();
            if !name.is_empty() && seen.insert(squashed(name)) {
                names.push(name.to_owned());
            }
        }
    }
    Ok(names)
}

/// A genre name with case and everything but letters and digits taken out, so that spellings
/// of one genre ("Synth-pop", "synthpop") meet.
pub fn squashed(name: &str) -> String {
    name.chars()
        .flat_map(char::to_lowercase)
        .filter(|c| c.is_alphanumeric())
        .collect()
}

/// Whether the genre called `name` is held back from training.
pub fn genre_held_back(name: &str) -> bool {
    exchange::seed(&format!("genre {}", squashed(name))).is_multiple_of(HELD_BACK_GENRES)
}

/// Whether description `id` is held back from training.
pub fn description_held_back(id: &str) -> bool {
    exchange::seed(&format!("mix {id}")).is_multiple_of(HELD_BACK_DESCRIPTIONS)
}

/// The descriptions invented so far, each typed once (ignoring case and punctuation).
pub fn described(folder: &Path) -> Result<Vec<Described>, String> {
    let answers = Stage::new(folder, "descriptions").answers()?;
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (i, (id, answer)) in answers.usable.iter().enumerate() {
        let index = id
            .strip_prefix('d')
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(i);
        let (_, _, language) = description_request(id, index);
        for (k, text) in listed(answer, "requests")
            .iter()
            .filter_map(Value::as_str)
            .enumerate()
        {
            let text = text.trim();
            if text.is_empty() || !seen.insert(normal(text)) {
                continue;
            }
            out.push(Described {
                id: format!("{id}-{k}"),
                language: language.code,
                text: text.to_owned(),
            });
        }
    }
    Ok(out)
}

/// Writes the requests for what each description asks of a mix, a few descriptions at a
/// time, against every genre name listed, held-back ones included: which are held back is
/// decided after, so the teacher labels every genre the same way.
pub fn ask_labels(folder: &Path) -> Result<String, String> {
    let genres = genre_names(folder)?;
    if genres.is_empty() {
        return Err("no genre names yet: post the genres round first".to_owned());
    }
    let descriptions = described(folder)?;
    let mut count = 0;
    for (stage, prefix) in LABEL_STAGES {
        let requests: Vec<(String, Value)> = descriptions
            .chunks(LABELS_PER_REQUEST)
            .enumerate()
            .map(|(i, chunk)| {
                let id = format!("{prefix}{i:04}");
                let texts: Vec<&str> = chunk.iter().map(|d| d.text.as_str()).collect();
                let body = exchange::request(
                    &id,
                    &labels_prompt(&texts, &genres),
                    labels_schema(texts.len(), &genres),
                    LABELS_TOKENS,
                );
                (id, body)
            })
            .collect();
        Stage::new(folder, stage).write(&requests)?;
        count = requests.len();
    }
    Ok(format!(
        "{} genre names, {} descriptions\n{count} requests for labels, and as many again for \
         relabels",
        genres.len(),
        descriptions.len(),
    ))
}

/// The two rounds of labels, asked alike and answered apart, each with the letter its ids
/// start with: a description is kept only where the two agree.
pub const LABEL_STAGES: [(&str, char); 2] = [("labels", 'l'), ("relabels", 'r')];

/// What both labels of a description agree it asks: the genres both chose, and those only
/// one chose, which are neither right nor wrong for it.
#[derive(Debug, Clone, PartialEq)]
pub struct Agreed {
    /// What it asks, with the genres both chose.
    pub wish: Wish,
    /// The genres only one label chose.
    pub unsure: Vec<usize>,
}

/// The two labels as one, or none when they differ on years (to the decade), length or
/// history.
pub fn agree(first: Wish, second: &Wish) -> Option<Agreed> {
    let same = decades_of(first.years) == decades_of(second.years)
        && first.length == second.length
        && first.history == second.history;
    if !same {
        return None;
    }
    let both: Vec<usize> = first
        .genres
        .iter()
        .copied()
        .filter(|g| second.genres.contains(g))
        .collect();
    let unsure: Vec<usize> = first
        .genres
        .iter()
        .chain(&second.genres)
        .copied()
        .filter(|g| !both.contains(g))
        .collect();
    Some(Agreed {
        wish: Wish {
            genres: both,
            ..first
        },
        unsure,
    })
}

/// The prompt asking what each of `texts` asks of a mix drawn from a library tagged with
/// `genres`.
pub fn labels_prompt(texts: &[&str], genres: &[String]) -> String {
    let numbered: String = texts
        .iter()
        .enumerate()
        .map(|(i, text)| format!("{}. {text}\n", i + 1))
        .collect();
    format!(
        "A music app turns each request below into playlist rules over the listener's own \
         library. For each request, in order, say what its rules should be.\n\n\
         Requests:\n{numbered}\n\
         - genres: the genres from the list below whose songs would suit the request, most \
         fitting first, up to {MOST_GENRES} but only those that clearly fit; an empty list when \
         the request says nothing about the kind of music or its mood.\n\
         - asks_years: true only when the request itself names or plainly implies when the \
         music was released (a decade, a year, an era, oldies, new releases); then from_year \
         and to_year give that range (a decade is its ten years; new music ends at {THIS_YEAR}), \
         null for an end left open. When false, both are null.\n\
         - asks_length: true only when the request itself says how long the songs or pieces \
         should be; then shorter_than_minutes is the most minutes a song may last, or \
         longer_than_minutes the fewest, the other null. When false, both are null.\n\
         - asks_history: true only when the request itself says which songs from the \
         listener's own listening it wants; then history is \"favourites\" for songs they love \
         or play most, \"rarely played\" for ones they seldom play, \"not heard lately\" for \
         ones they haven't heard in a long while, or \"never played\" for music new to them. \
         When false, history is \"none\".\n\n\
         Most requests ask for none of years, length or history: do not invent them.\n\n\
         The genres in the library: {}",
        genres.join(", ")
    )
}

/// The shape of the labels for `count` descriptions.
pub fn labels_schema(count: usize, genres: &[String]) -> Value {
    let label = object(&[
        (
            "genres",
            json!({
                "type": "array",
                "items": { "type": "string", "enum": genres },
                "maxItems": MOST_GENRES,
            }),
        ),
        ("asks_years", json!({ "type": "boolean" })),
        ("from_year", json!({ "type": ["integer", "null"] })),
        ("to_year", json!({ "type": ["integer", "null"] })),
        ("asks_length", json!({ "type": "boolean" })),
        (
            "shorter_than_minutes",
            json!({ "type": ["number", "null"] }),
        ),
        ("longer_than_minutes", json!({ "type": ["number", "null"] })),
        ("asks_history", json!({ "type": "boolean" })),
        (
            "history",
            json!({ "type": "string", "enum": HISTORY_NAMES }),
        ),
    ]);
    object(&[(
        "labels",
        json!({ "type": "array", "items": label, "minItems": count, "maxItems": count }),
    )])
}

/// Each description with what both its labels agree it asks, by the description's id, and a
/// report. Genre names are given by their place in `genres`; labels naming a genre not in it,
/// a year out of range or a history wish not listed are read as asking nothing of that
/// output.
pub fn wishes(
    folder: &Path,
    descriptions: &[Described],
    genres: &[String],
) -> Result<(BTreeMap<String, Agreed>, String), String> {
    let [(first_stage, first), (second_stage, second)] = LABEL_STAGES;
    let one = Stage::new(folder, first_stage).answers()?;
    let two = Stage::new(folder, second_stage).answers()?;
    let index: BTreeMap<String, usize> = genres
        .iter()
        .enumerate()
        .map(|(i, g)| (squashed(g), i))
        .collect();
    let mut found = BTreeMap::new();
    let mut differ = 0;
    for (i, chunk) in descriptions.chunks(LABELS_PER_REQUEST).enumerate() {
        let (Some(a), Some(b)) = (
            one.usable.get(&format!("{first}{i:04}")),
            two.usable.get(&format!("{second}{i:04}")),
        ) else {
            continue;
        };
        let (a, b) = (listed(a, "labels"), listed(b, "labels"));
        if a.len() != chunk.len() || b.len() != chunk.len() {
            continue;
        }
        for ((description, a), b) in chunk.iter().zip(a).zip(b) {
            match agree(wish(a, &index), &wish(b, &index)) {
                Some(agreed) => {
                    found.insert(description.id.clone(), agreed);
                }
                None => differ += 1,
            }
        }
    }
    Ok((
        found,
        format!(
            "labels: {}\nrelabels: {}\n{differ} descriptions dropped as their labels differ on \
             years, length or history",
            summary(&one),
            summary(&two)
        ),
    ))
}

/// One label as a [`Wish`]: years, length and history only where the label says the
/// description asks for them.
pub fn wish(label: &Value, index: &BTreeMap<String, usize>) -> Wish {
    let mut genres = Vec::new();
    for name in listed(label, "genres").iter().filter_map(Value::as_str) {
        if let Some(&i) = index.get(&squashed(name))
            && !genres.contains(&i)
        {
            genres.push(i);
        }
    }
    let asks = |field: &str| label.get(field).and_then(Value::as_bool) == Some(true);
    let year = |field: &str| {
        label
            .get(field)
            .filter(|_| asks("asks_years"))
            .and_then(Value::as_i64)
            .and_then(|y| i32::try_from(y).ok())
            .filter(|y| (FIRST_YEAR..=THIS_YEAR).contains(y))
    };
    let years = match (year("from_year"), year("to_year")) {
        (None, None) => None,
        (from, to) => {
            let from = from.unwrap_or(FIRST_YEAR);
            let to = to.unwrap_or(THIS_YEAR);
            Some((from.min(to), from.max(to)))
        }
    };
    let minutes = |field: &str| {
        label
            .get(field)
            .filter(|_| asks("asks_length"))
            .and_then(Value::as_f64)
            .filter(|m| m.is_finite() && *m > 0.0)
    };
    let length = Length::nearest(
        minutes("shorter_than_minutes"),
        minutes("longer_than_minutes"),
    );
    let history = label
        .get("history")
        .filter(|_| asks("asks_history"))
        .and_then(Value::as_str)
        .and_then(|h| HISTORY_NAMES.iter().position(|n| *n == h))
        .and_then(|i| History::ALL.get(i).copied())
        .unwrap_or(History::Any);
    Wish {
        genres,
        years,
        length,
        history,
    }
}

/// A JSON object with exactly these fields.
fn object(fields: &[(&str, Value)]) -> Value {
    let properties: serde_json::Map<String, Value> = fields
        .iter()
        .map(|(name, schema)| ((*name).to_owned(), schema.clone()))
        .collect();
    let required: Vec<&str> = fields.iter().map(|(name, _)| *name).collect();
    json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": false,
    })
}

/// A list of between `fewest` and `most` strings.
fn strings(fewest: usize, most: usize) -> Value {
    json!({
        "type": "array",
        "items": { "type": "string" },
        "minItems": fewest,
        "maxItems": most,
    })
}

#[cfg(test)]
mod tests;
