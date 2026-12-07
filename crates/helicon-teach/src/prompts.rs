//! What the teacher is asked, and the shape its answers must take.
//!
//! The prompts give no example titles or searches: everything in the training data is the
//! teacher's own writing, and nothing in it is copied from the test set.

use serde_json::{Value, json};

/// The broad areas a home library's films and series fall in. The teacher lists the topics
/// within each.
pub const GROUPS: &[&str] = &[
    "drama",
    "comedy",
    "crime and thrillers",
    "science fiction",
    "fantasy",
    "horror",
    "romance",
    "action and adventure",
    "war and history",
    "family and children's",
    "animation and anime",
    "documentaries",
    "reality and competition shows",
    "music and musicals",
    "sport",
];

/// Topics asked for in each group.
pub const TOPICS_PER_GROUP: usize = 30;

/// Titles asked for in each request.
pub const TITLES_PER_REQUEST: usize = 5;

/// A language titles and searches are written in, and how often.
pub struct Language {
    /// Its ISO 639-1 code.
    pub code: &'static str,
    /// Its English name, as the prompt says it.
    pub name: &'static str,
    /// Its share of titles, out of the sum of every language's.
    pub weight: u64,
}

/// The languages written in: English most, as in most libraries, and the test set's other
/// eleven equally.
pub const LANGUAGES: &[Language] = &[
    Language {
        code: "en",
        name: "English",
        weight: 56,
    },
    Language {
        code: "de",
        name: "German",
        weight: 4,
    },
    Language {
        code: "es",
        name: "Spanish",
        weight: 4,
    },
    Language {
        code: "fr",
        name: "French",
        weight: 4,
    },
    Language {
        code: "it",
        name: "Italian",
        weight: 4,
    },
    Language {
        code: "ja",
        name: "Japanese",
        weight: 4,
    },
    Language {
        code: "ko",
        name: "Korean",
        weight: 4,
    },
    Language {
        code: "nl",
        name: "Dutch",
        weight: 4,
    },
    Language {
        code: "pt",
        name: "Portuguese",
        weight: 4,
    },
    Language {
        code: "zh",
        name: "Chinese",
        weight: 4,
    },
    Language {
        code: "ar",
        name: "Arabic",
        weight: 4,
    },
    Language {
        code: "cs",
        name: "Czech",
        weight: 4,
    },
];

/// The kinds of search asked for for each title, with how many of each. Mood and short
/// searches come three at a time: they are what the encoder does worst at.
pub const SEARCHES: &[(&str, usize, &str)] = &[
    (
        "mood",
        3,
        "searches for the feeling, occasion or audience it suits rather than its story, as someone in the mood for it would type them, each fitting it better than most other titles",
    ),
    (
        "short",
        3,
        "searches of two to four words naming what is most distinctive about its subject",
    ),
    (
        "paraphrase",
        1,
        "search retelling its premise in other words",
    ),
    (
        "recollection",
        1,
        "search by someone who saw it long ago and half remembers it, unsure of one detail",
    ),
    (
        "detail",
        1,
        "search naming one specific detail of its story",
    ),
    ("long", 1, "rambling search of 25 to 45 words"),
];

/// The prompt asking for the topics in `group`.
pub fn topics(group: &str) -> String {
    format!(
        "List {TOPICS_PER_GROUP} distinct genres or subject areas within {group}, for the films, \
         series and documentaries a home media library might hold. Each is a short English \
         phrase of two to six words, narrow enough that two titles in it would feel alike, and \
         different from every other one in the list."
    )
}

/// The shape of a list of topics.
pub fn topics_schema() -> Value {
    object(&[("topics", strings(TOPICS_PER_GROUP))])
}

/// The prompt asking for invented titles of `kind` about `topic`, written in `language`.
pub fn titles(kind: &str, topic: &str, language: &str) -> String {
    let kinds = if kind == "film" { "films" } else { "series" };
    format!(
        "Invent {TITLES_PER_REQUEST} {kinds} that do not exist, about: {topic}.\n\
         Write their names and descriptions in {language}.\n\
         For each, give a name and a catalogue description of two or three sentences such as a \
         streaming service shows: who it is about, where and when, and what happens. Make them \
         differ from one another in setting, period, characters and tone. Do not use the names \
         of real films, series, books, people or companies."
    )
}

/// The shape of a list of invented titles.
pub fn titles_schema() -> Value {
    let title = object(&[
        ("name", json!({ "type": "string" })),
        ("description", json!({ "type": "string" })),
    ]);
    object(&[(
        "titles",
        json!({
            "type": "array",
            "items": title,
            "minItems": TITLES_PER_REQUEST,
            "maxItems": TITLES_PER_REQUEST,
        }),
    )])
}

/// The prompt asking for the searches that should find one title, in `language`, plus one in
/// `other`.
pub fn searches(kind: &str, name: &str, description: &str, language: &str, other: &str) -> String {
    let mut prompt = format!(
        "Here is a {kind} in a home media library.\n\
         Name: {name}\n\
         Description: {description}\n\n\
         Write the searches different people might type into the library's search box to find \
         it, as people really type them, in {language}. None may contain its name.\n"
    );
    for (field, count, what) in SEARCHES {
        let what = if *count == 1 {
            format!("1 {what}")
        } else {
            format!("{count} {what}")
        };
        prompt.push_str(&format!("- {field}: {what}\n"));
    }
    prompt.push_str(&format!(
        "- other: 1 search of any of these kinds, in {other}\n"
    ));
    prompt
}

/// The shape of a title's searches.
pub fn searches_schema() -> Value {
    let mut fields: Vec<(&str, Value)> = SEARCHES
        .iter()
        .map(|(field, count, _)| (*field, strings(*count)))
        .collect();
    fields.push(("other", strings(1)));
    object(&fields)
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

/// A list of exactly `count` strings.
fn strings(count: usize) -> Value {
    json!({
        "type": "array",
        "items": { "type": "string" },
        "minItems": count,
        "maxItems": count,
    })
}
