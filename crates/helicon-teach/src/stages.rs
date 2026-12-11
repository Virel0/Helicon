//! The rounds of requests: the topics within each group, invented titles about each topic,
//! the searches that should find each title, the same in another language, each title's genres
//! and keywords, and the moods that suit several titles. Each round is written from the answers to the rounds before, the same
//! way every time.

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

/// The most tokens a group's moods take.
const MOODS_TOKENS: u32 = 1_000;

/// The most tokens the judgements on a group's moods take.
const JUDGE_TOKENS: u32 = 400;

/// How many groups each title is shown in when asking for moods.
const MOOD_PASSES: u64 = 3;

/// The most tokens one title's searches in another language take.
const ACROSS_TOKENS: u32 = 800;

/// The most tokens one title's genres and keywords take.
const FACTS_TOKENS: u32 = 300;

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

/// Titles shown together when asking for moods: which, and the language the moods are asked
/// in.
pub struct MoodGroup {
    /// Its id, the same in the moods round and the judging round.
    pub id: String,
    /// Its titles, by their place among the invented titles.
    pub titles: Vec<usize>,
    /// The language its moods are typed in.
    pub language: &'static Language,
}

/// Writes the requests for moods that each suit several titles of a group.
pub fn ask_moods(folder: &Path) -> Result<String, String> {
    let (titles, answers) = invented(folder)?;
    let requests: Vec<(String, Value)> = mood_groups(&titles)
        .iter()
        .map(|g| {
            let prompt = prompts::moods(&shown(&titles, g), g.language.name);
            let schema = prompts::moods_schema(g.titles.len());
            let body = exchange::request(&g.id, &prompt, schema, MOODS_TOKENS);
            (g.id.clone(), body)
        })
        .collect();
    Stage::new(folder, "moods").write(&requests)?;
    Ok(format!(
        "titles: {}\n{} requests for moods",
        summary(&answers),
        requests.len()
    ))
}

/// Writes the requests for a second opinion on each group's moods: which of its titles each
/// suits, asked without the first answer.
pub fn ask_judge(folder: &Path) -> Result<String, String> {
    let (titles, _) = invented(folder)?;
    let answers = Stage::new(folder, "moods").answers()?;
    let mut requests = Vec::new();
    for g in mood_groups(&titles) {
        let Some(answer) = answers.usable.get(&g.id) else {
            continue;
        };
        let moods = moods_of(answer, g.titles.len());
        if moods.is_empty() {
            continue;
        }
        let texts: Vec<&str> = moods.iter().map(|(text, _)| text.as_str()).collect();
        let prompt = prompts::judge(&shown(&titles, &g), &texts);
        let schema = prompts::judge_schema(g.titles.len(), texts.len());
        requests.push((
            g.id.clone(),
            exchange::request(&g.id, &prompt, schema, JUDGE_TOKENS),
        ));
    }
    Stage::new(folder, "judge").write(&requests)?;
    Ok(format!(
        "moods: {}\n{} requests for judging",
        summary(&answers),
        requests.len()
    ))
}

/// Writes the requests for each title's searches in a language other than its own.
pub fn ask_across(folder: &Path) -> Result<String, String> {
    let (titles, answers) = invented(folder)?;
    let requests: Vec<(String, Value)> = titles
        .iter()
        .map(|t| {
            let prompt = prompts::across(t.kind, &t.name, &t.description, across_language(t).name);
            let body = exchange::request(&t.id, &prompt, prompts::across_schema(), ACROSS_TOKENS);
            (t.id.clone(), body)
        })
        .collect();
    Stage::new(folder, "across").write(&requests)?;
    Ok(format!(
        "titles: {}\n{} requests for searches in another language",
        summary(&answers),
        requests.len()
    ))
}

/// Writes the requests for each title's genres and keywords.
pub fn ask_facts(folder: &Path) -> Result<String, String> {
    let (titles, answers) = invented(folder)?;
    let requests: Vec<(String, Value)> = titles
        .iter()
        .map(|t| {
            let prompt = prompts::facts(t.kind, &t.name, &t.description);
            let body =
                exchange::request(&t.id, &prompt, prompts::facts_schema(t.kind), FACTS_TOKENS);
            (t.id.clone(), body)
        })
        .collect();
    Stage::new(folder, "facts").write(&requests)?;
    Ok(format!(
        "titles: {}\n{} requests for genres and keywords",
        summary(&answers),
        requests.len()
    ))
}

/// The language a title's searches in another language are typed in: picked apart from the
/// one its own searches round asked for.
pub fn across_language(title: &Invented) -> &'static Language {
    other_language(
        title.language,
        exchange::seed(&format!("{} across", title.id)),
    )
}

/// The groups of titles moods are asked for, the same way every time: each pass deals every
/// title into groups of [`prompts::MOOD_GROUP`] in a shuffled order, so a title meets
/// different others in each, and titles of every topic are mixed.
pub fn mood_groups(titles: &[Invented]) -> Vec<MoodGroup> {
    let mut groups = Vec::new();
    for pass in 0..MOOD_PASSES {
        let mut order: Vec<usize> = (0..titles.len()).collect();
        let mut state = exchange::seed(&format!("moods {pass}"));
        for i in (1..order.len()).rev() {
            state = mix(state);
            let j = usize::try_from(state % (i as u64 + 1)).unwrap_or(0);
            order.swap(i, j);
        }
        for (k, chunk) in order.chunks(prompts::MOOD_GROUP).enumerate() {
            // Too few left over to suit a few each and not the rest.
            if chunk.len() < prompts::MOOD_GROUP / 2 {
                continue;
            }
            let id = format!("m{pass}-{k:04}");
            let language = language(exchange::seed(&id));
            groups.push(MoodGroup {
                id,
                titles: chunk.to_vec(),
                language,
            });
        }
    }
    groups
}

/// A group's titles as the prompts show them: kind, name and description.
fn shown<'a>(titles: &'a [Invented], group: &MoodGroup) -> Vec<(&'a str, &'a str, &'a str)> {
    group
        .titles
        .iter()
        .filter_map(|&i| titles.get(i))
        .map(|t| (t.kind, t.name.as_str(), t.description.as_str()))
        .collect()
}

/// The moods in an answer: each one's text, and the titles it suits by their place in the
/// group (from 0), each once.
pub fn moods_of(answer: &Value, count: usize) -> Vec<(String, Vec<usize>)> {
    listed(answer, "moods")
        .iter()
        .filter_map(|mood| {
            let text = mood.get("text")?.as_str()?.trim();
            let fits = places(mood.get("fits")?, count);
            (!text.is_empty()).then(|| (text.to_owned(), fits))
        })
        .collect()
}

/// The numbers in `list` (from 1, up to `count`) as places from 0, each once, in order.
pub fn places(list: &Value, count: usize) -> Vec<usize> {
    let mut out: Vec<usize> = list
        .as_array()
        .map_or(&[][..], Vec::as_slice)
        .iter()
        .filter_map(Value::as_u64)
        .filter_map(|n| usize::try_from(n).ok())
        .filter(|&n| (1..=count).contains(&n))
        .map(|n| n - 1)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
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
    weighted(LANGUAGES, seed)
}

/// The language of `languages` that `seed` picks, each as often as its weight says.
pub fn weighted(languages: &'static [Language], seed: u64) -> &'static Language {
    let total: u64 = languages.iter().map(|l| l.weight).sum();
    let mut left = mix(seed) % total.max(1);
    for language in languages {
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
