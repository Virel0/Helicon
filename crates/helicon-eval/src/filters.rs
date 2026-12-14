//! `helicon-eval filters`: how well the language model turns phrases into music search filters,
//! the first thing Melete would ask of it.
//!
//! Each phrase in the fixtures (`fixtures/music-filters/phrases.json`) goes to the model as
//! Melete's music search sends it: Melete's instructions, carrying the fixtures' genres, as
//! the system's message and the phrase as the user's, in Qwen's chat format without its
//! thinking step. The model writes greedily, and its answer is read as Melete reads one: the
//! JSON object in it, genres the library has (ignoring case), years from 1860 to 2100 with a
//! reversed range put right, and a known ordering. Each field the fixtures give is scored.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use burn::tensor::Device;
use helicon_models::{Bpe, LanguageModelConfig};
use serde::Deserialize;
use serde_json::Value;

/// Tokens written for each answer, at most.
const WRITTEN: usize = 96;

/// The orderings Melete knows, the first its default.
const ORDERINGS: [&str; 5] = [
    "by_name",
    "most_played",
    "newest_first",
    "random",
    "recently_played",
];

/// The fixtures.
#[derive(Deserialize)]
struct Fixtures {
    genres: Vec<String>,
    phrases: Vec<Phrase>,
}

/// A phrase and the filters it should become.
#[derive(Deserialize)]
struct Phrase {
    phrase: String,
    want: BTreeMap<String, Value>,
}

/// Melete's instructions for music search, with the library's `genres`.
fn instructions(genres: &[String]) -> String {
    let orderings: Vec<String> = ORDERINGS.iter().map(|o| format!("\"{o}\"")).collect();
    format!(
        "You translate a listener's description of music into search filters. You never \
         choose songs; you only produce filters, and the music server selects.\n\n\
         Answer with JSON only, no other text, in exactly this shape:\n\
         {{\"search_term\": string|null, \"genres\": string[], \"from_year\": number|null, \
         \"to_year\": number|null, \"liked_only\": boolean, \"ordering\": {}}}\n\n\
         Rules:\n\
         - genres MUST be chosen from this library's genres, spelled exactly as given. If none \
         apply, answer an empty array. Never invent a genre.\n\
         - from_year and to_year express a period: \"the nineties\" is 1990 to 1999.\n\
         - search_term is a song, album or artist name if the description names one.\n\
         - liked_only is true only for favourites, liked, loved or starred music.\n\
         - ordering is \"by_name\" unless the listener asked for something else.\n\n\
         This library's genres: {}",
        orderings.join("|"),
        genres.join(", "),
    )
}

/// The filters in `answer` as Melete keeps them, as JSON fields, or `None` without a JSON
/// object.
fn filters(answer: &str, genres: &[String]) -> Option<BTreeMap<String, Value>> {
    let start = answer.find('{')?;
    let end = answer.rfind('}')?;
    let value: Value = serde_json::from_str(answer.get(start..=end)?).ok()?;
    let field = |key: &str| value.get(key).unwrap_or(&Value::Null);
    let mut found: Vec<String> = Vec::new();
    for wanted in field("genres").as_array().into_iter().flatten() {
        let Some(wanted) = wanted.as_str().map(str::to_lowercase) else {
            continue;
        };
        if let Some(genre) = genres.iter().find(|g| g.to_lowercase() == wanted)
            && !found.contains(genre)
        {
            found.push(genre.clone());
        }
    }
    found.sort();
    #[allow(clippy::cast_possible_truncation, reason = "a year")]
    let year = |v: &Value| {
        let year = v
            .as_f64()
            .map(|y| y.trunc() as i64)
            .or_else(|| v.as_str()?.trim().get(..4)?.parse().ok())?;
        (1860..=2100).contains(&year).then_some(year)
    };
    let (from, to) = match (year(field("from_year")), year(field("to_year"))) {
        (Some(a), Some(b)) => (Some(a.min(b)), Some(a.max(b))),
        other => other,
    };
    let term = field("search_term")
        .as_str()
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_lowercase);
    let ordering = field("ordering")
        .as_str()
        .filter(|o| ORDERINGS.contains(o))
        .unwrap_or(ORDERINGS[0]);
    Some(BTreeMap::from([
        ("genres".to_owned(), found.into()),
        ("from_year".to_owned(), from.into()),
        ("to_year".to_owned(), to.into()),
        ("search_term".to_owned(), term.into()),
        (
            "liked_only".to_owned(),
            field("liked_only").as_bool().unwrap_or(false).into(),
        ),
        ("ordering".to_owned(), ordering.into()),
    ]))
}

/// What the fixtures want for `field`, in the form [`filters`] gives it.
fn wanted(field: &str, value: &Value) -> Value {
    match (field, value) {
        ("genres", Value::Array(genres)) => {
            let mut genres: Vec<String> = genres
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect();
            genres.sort();
            genres.into()
        }
        ("search_term", Value::String(term)) => term.to_lowercase().into(),
        _ => value.clone(),
    }
}

/// Scores the converted `file`, with the tokenizer in `source`, on the fixtures, on `device`.
pub fn run(source: &Path, file: &Path, fixtures: &Path, device: &Device) -> Result<(), String> {
    let read = |path: &Path| {
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let fixtures: Fixtures =
        serde_json::from_slice(&read(fixtures)?).map_err(|e| format!("the fixtures: {e}"))?;
    let started = Instant::now();
    let model = LanguageModelConfig::qwen3_0_6b()
        .load(read(file)?, device)
        .map_err(|e| e.to_string())?;
    println!("loaded in {:.1} s", started.elapsed().as_secs_f64());
    let tokens =
        Bpe::from_bytes(&read(&source.join("tokenizer.json"))?).map_err(|e| e.to_string())?;
    let special = |name: &str| tokens.special(name).ok_or(format!("no {name} token"));
    let (start, end) = (special("<|im_start|>")?, special("<|im_end|>")?);
    let (think, thought) = (special("<think>")?, special("</think>")?);
    let stops = [end, special("<|endoftext|>")?];
    let text = |t: &str| tokens.ids(t).map_err(|e| e.to_string());
    let system = instructions(&fixtures.genres);

    let mut fields: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let (mut parsed, mut whole) = (0, 0);
    let (mut prompt_tokens, mut written, mut seconds) = (0, 0, 0.0);
    for phrase in &fixtures.phrases {
        let mut prompt = vec![start];
        prompt.extend(text(&format!("system\n{system}"))?);
        prompt.push(end);
        prompt.extend(text("\n")?);
        prompt.push(start);
        prompt.extend(text(&format!("user\n{}", phrase.phrase))?);
        prompt.push(end);
        prompt.extend(text("\n")?);
        prompt.push(start);
        prompt.extend(text("assistant\n")?);
        prompt.push(think);
        prompt.extend(text("\n\n")?);
        prompt.push(thought);
        prompt.extend(text("\n\n")?);
        let started = Instant::now();
        let answer = model
            .generate(&prompt, WRITTEN, &stops, device)
            .map_err(|e| e.to_string())?;
        seconds += started.elapsed().as_secs_f64();
        prompt_tokens += prompt.len();
        written += answer.len();
        let answer: Vec<u32> = answer.into_iter().filter(|t| !stops.contains(t)).collect();
        let answer = tokens.text(&answer);
        let got = filters(&answer, &fixtures.genres);
        let mut wrong = Vec::new();
        if got.is_some() {
            parsed += 1;
        }
        for (field, value) in &phrase.want {
            let tally = fields.entry(field.clone()).or_default();
            tally.1 += 1;
            let ours = got.as_ref().and_then(|g| g.get(field));
            if ours == Some(&wanted(field, value)) {
                tally.0 += 1;
            } else {
                wrong.push(field.as_str());
            }
        }
        if got.is_some() && wrong.is_empty() {
            whole += 1;
        }
        println!(
            "{:<45} {}  {}",
            format!("{:?}", phrase.phrase),
            if wrong.is_empty() {
                "right".to_owned()
            } else {
                format!("WRONG {}", wrong.join(","))
            },
            answer.replace('\n', " ")
        );
    }
    let count = fixtures.phrases.len();
    println!("JSON read from {parsed} of {count} answers; every field right in {whole}");
    for (field, (right, of)) in &fields {
        println!("  {field:<12} {right} of {of}");
    }
    #[allow(clippy::cast_precision_loss, reason = "a few thousand tokens")]
    let (each, rate) = (
        seconds / count.max(1) as f64,
        written as f64 / seconds.max(1e-9),
    );
    println!(
        "{prompt_tokens} prompt tokens and {written} written in {seconds:.1} s: {each:.2} s an answer, {rate:.1} tokens written a second with the prompt read in the time"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "a test stops at the first surprise")]

    use super::*;

    #[test]
    fn an_answer_is_read_as_melete_reads_it() {
        let genres = ["Jazz".to_owned(), "Blues".to_owned()];
        let answer = "Here: {\"search_term\": \" Kind of Blue \", \"genres\": [\"blues\", \"Film\", \
                      \"Blues\"], \"from_year\": 1969, \"to_year\": \"1960s\", \"liked_only\": true, \
                      \"ordering\": \"loudest\"} done";
        let got = filters(answer, &genres).unwrap();
        assert_eq!(got["genres"], Value::from(vec!["Blues"]));
        assert_eq!(got["from_year"], Value::from(1960));
        assert_eq!(got["to_year"], Value::from(1969));
        assert_eq!(got["search_term"], Value::from("kind of blue"));
        assert_eq!(got["liked_only"], Value::from(true));
        assert_eq!(got["ordering"], Value::from("by_name"));
        assert!(filters("no JSON here", &genres).is_none());
        let wanted_genres = wanted("genres", &serde_json::json!(["Jazz", "Blues"]));
        assert_eq!(wanted_genres, Value::from(vec!["Blues", "Jazz"]));
        assert_eq!(
            wanted("search_term", &Value::from("Kind of Blue")),
            Value::from("kind of blue")
        );
        assert_eq!(wanted("to_year", &Value::Null), Value::Null);
    }
}
