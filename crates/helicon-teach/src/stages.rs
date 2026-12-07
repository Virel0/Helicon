//! The three rounds of requests: the topics within each group, invented titles about each
//! topic, and the searches that should find each title. Each round is written from the answers
//! to the round before, the same way every time.

use std::collections::HashSet;
use std::path::Path;

use serde_json::Value;

use crate::exchange::{self, Answers, Stage};
use crate::prompts::{self, LANGUAGES, Language};

/// The most tokens a list of topics takes.
const TOPICS_TOKENS: u32 = 1_000;

/// The most tokens five titles take, in a language that spends many tokens a word.
const TITLES_TOKENS: u32 = 3_000;

/// The most tokens one title's searches take.
const SEARCHES_TOKENS: u32 = 2_000;

/// The kinds of title invented about each topic.
const KINDS: [&str; 2] = ["film", "series"];

/// A request for titles: about which topic, of which kind, in which language.
pub struct TitleRequest {
    /// Its id, which the titles it brings keep.
    pub id: String,
    /// What the titles are about.
    pub topic: String,
    /// A film or a series.
    pub kind: &'static str,
    /// The language they're written in.
    pub language: &'static Language,
}

/// A title the teacher invented.
pub struct Invented {
    /// Its id: its request's, and its place in the answer.
    pub id: String,
    /// A film or a series.
    pub kind: &'static str,
    /// What it's about, as the teacher listed it.
    pub topic: String,
    /// The language of its name and description.
    pub language: &'static Language,
    /// Its name.
    pub name: String,
    /// Its catalogue description.
    pub description: String,
}

/// Writes the requests for the topics within each group.
pub fn ask_topics(folder: &Path) -> Result<String, String> {
    let requests: Vec<(String, Value)> = prompts::GROUPS
        .iter()
        .enumerate()
        .map(|(i, group)| {
            let id = format!("g{i:02}");
            let body = exchange::request(
                &id,
                &prompts::topics(group),
                prompts::topics_schema(),
                TOPICS_TOKENS,
            );
            (id, body)
        })
        .collect();
    Stage::new(folder, "topics").write(&requests)?;
    Ok(format!("{} requests for topics", requests.len()))
}

/// Writes the requests for titles about each topic listed so far.
pub fn ask_titles(folder: &Path) -> Result<String, String> {
    let (wanted, answers) = title_requests(folder)?;
    let requests: Vec<(String, Value)> = wanted
        .iter()
        .map(|w| {
            let prompt = prompts::titles(w.kind, &w.topic, w.language.name);
            let body = exchange::request(&w.id, &prompt, prompts::titles_schema(), TITLES_TOKENS);
            (w.id.clone(), body)
        })
        .collect();
    Stage::new(folder, "titles").write(&requests)?;
    Ok(format!(
        "topics: {}\n{} requests for titles",
        summary(&answers),
        requests.len()
    ))
}

/// Writes the requests for the searches that should find each title invented so far.
pub fn ask_searches(folder: &Path) -> Result<String, String> {
    let (titles, answers) = invented(folder)?;
    let requests: Vec<(String, Value)> = titles
        .iter()
        .map(|t| {
            let other = other_language(t.language, exchange::seed(&t.id));
            let prompt =
                prompts::searches(t.kind, &t.name, &t.description, t.language.name, other.name);
            let body =
                exchange::request(&t.id, &prompt, prompts::searches_schema(), SEARCHES_TOKENS);
            (t.id.clone(), body)
        })
        .collect();
    Stage::new(folder, "searches").write(&requests)?;
    Ok(format!(
        "titles: {}\n{} requests for searches",
        summary(&answers),
        requests.len()
    ))
}

/// The requests for titles, from the topics listed, each topic once; with the topics'
/// answers.
pub fn title_requests(folder: &Path) -> Result<(Vec<TitleRequest>, Answers), String> {
    let answers = Stage::new(folder, "topics").answers()?;
    let mut seen = HashSet::new();
    let mut wanted = Vec::new();
    for (group, answer) in &answers.usable {
        for (i, topic) in listed(answer, "topics").iter().enumerate() {
            let Some(topic) = topic.as_str().map(str::trim).filter(|t| !t.is_empty()) else {
                continue;
            };
            if !seen.insert(topic.to_lowercase()) {
                continue;
            }
            for kind in KINDS {
                let id = format!("{group}-t{i:02}-{kind}");
                let language = language(exchange::seed(&id));
                wanted.push(TitleRequest {
                    id,
                    topic: topic.to_owned(),
                    kind,
                    language,
                });
            }
        }
    }
    Ok((wanted, answers))
}

/// The titles invented so far; with the titles' answers.
pub fn invented(folder: &Path) -> Result<(Vec<Invented>, Answers), String> {
    let (wanted, _) = title_requests(folder)?;
    let answers = Stage::new(folder, "titles").answers()?;
    let mut titles = Vec::new();
    for request in wanted {
        let Some(answer) = answers.usable.get(&request.id) else {
            continue;
        };
        for (i, title) in listed(answer, "titles").iter().enumerate() {
            let text = |field: &str| {
                title
                    .get(field)
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|t| !t.is_empty())
                    .map(str::to_owned)
            };
            let (Some(name), Some(description)) = (text("name"), text("description")) else {
                continue;
            };
            titles.push(Invented {
                id: format!("{}-{i}", request.id),
                kind: request.kind,
                topic: request.topic.clone(),
                language: request.language,
                name,
                description,
            });
        }
    }
    Ok((titles, answers))
}

/// The list in `answer`'s `field`, or none.
pub fn listed<'a>(answer: &'a Value, field: &str) -> &'a [Value] {
    answer
        .get(field)
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

/// How many of a round's requests have usable answers.
pub fn summary(answers: &Answers) -> String {
    format!(
        "{} of {} answered, {} not yet, {} unusable",
        answers.usable.len(),
        answers.requests,
        answers.missing,
        answers.unusable.len()
    )
}

/// The language `seed` picks, each as often as its weight says.
pub fn language(seed: u64) -> &'static Language {
    let total: u64 = LANGUAGES.iter().map(|l| l.weight).sum();
    let mut left = mix(seed) % total.max(1);
    for language in LANGUAGES {
        if left < language.weight {
            return language;
        }
        left -= language.weight;
    }
    &ENGLISH
}

/// Another language for a title in `language`: for an English title any of the others
/// equally; for any other, English seven times in ten, as most cross-language searches are.
pub fn other_language(language: &Language, seed: u64) -> &'static Language {
    let others: Vec<&'static Language> = LANGUAGES
        .iter()
        .filter(|l| l.code != language.code && l.code != "en")
        .collect();
    let roll = mix(seed);
    if language.code != "en" && roll % 10 < 7 {
        return &ENGLISH;
    }
    let count = u64::try_from(others.len()).unwrap_or(1).max(1);
    usize::try_from((roll / 10) % count)
        .ok()
        .and_then(|i| others.get(i).copied())
        .unwrap_or(&ENGLISH)
}

/// English, when a pick finds nothing else.
const ENGLISH: Language = Language {
    code: "en",
    name: "English",
    weight: 0,
};

/// `seed` stirred so neighbouring seeds pick unrelated values (splitmix64's finaliser).
fn mix(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests;
