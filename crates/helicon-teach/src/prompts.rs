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

/// Titles shown together when asking for moods, so that each mood can suit several of them.
pub const MOOD_GROUP: usize = 12;

/// Moods asked for from each group of titles.
pub const MOODS_PER_GROUP: usize = 4;

/// The fewest and most titles of a group a mood should suit.
pub const MOOD_FITS: (usize, usize) = (2, 4);

/// `titles` as a numbered list, from 1, each with its kind, name and description.
fn numbered(titles: &[(&str, &str, &str)]) -> String {
    titles
        .iter()
        .enumerate()
        .map(|(i, (kind, name, description))| {
            format!("{}. [{kind}] {name}: {description}\n", i + 1)
        })
        .collect()
}

/// The prompt asking for moods that each suit a few of `titles` (kind, name, description), in
/// `language`.
pub fn moods(titles: &[(&str, &str, &str)], language: &str) -> String {
    let (fewest, most) = MOOD_FITS;
    format!(
        "Here are {} titles in a home media library.\n\n{}\n\
         Write {MOODS_PER_GROUP} searches someone might type into the library's search box when \
         in the mood for something, in {language}, as people really type them. Each asks for a \
         feeling, an occasion or an audience, such as something cozy for a rainy night or a \
         film to watch with grandparents; none names a place, a period, a character, a plot \
         or a title. Each must suit between {fewest} and {most} of these titles clearly better \
         than the others, and the {MOODS_PER_GROUP} must differ from one another. For each, \
         give the search and the numbers of the titles it suits.",
        titles.len(),
        numbered(titles)
    )
}

/// The shape of a group's moods.
pub fn moods_schema(count: usize) -> Value {
    let (fewest, most) = MOOD_FITS;
    let mood = object(&[
        ("text", json!({ "type": "string" })),
        ("fits", numbers(count, fewest, most)),
    ]);
    object(&[(
        "moods",
        json!({
            "type": "array",
            "items": mood,
            "minItems": MOODS_PER_GROUP,
            "maxItems": MOODS_PER_GROUP,
        }),
    )])
}

/// The prompt asking, for each of `searches`, which of `titles` suit it: a second opinion on
/// the moods, which doesn't see the first.
pub fn judge(titles: &[(&str, &str, &str)], searches: &[&str]) -> String {
    let asked: String = searches
        .iter()
        .enumerate()
        .map(|(i, s)| format!("{}. {s}\n", i + 1))
        .collect();
    format!(
        "Here are {} titles in a home media library.\n\n{}\n\
         Here are {} searches people typed into its search box.\n\n{asked}\n\
         For each search, in order, give the numbers of every title that suits it well: one \
         someone typing it would be glad to find. A title may suit several searches, or none; \
         a search may be suited by none.",
        titles.len(),
        numbered(titles),
        searches.len()
    )
}

/// The shape of the judgements on `searches` searches over `count` titles.
pub fn judge_schema(count: usize, searches: usize) -> Value {
    object(&[(
        "fits",
        json!({
            "type": "array",
            "items": numbers(count, 0, count),
            "minItems": searches,
            "maxItems": searches,
        }),
    )])
}

/// The searches asked for each title in a language other than its own, with how many of
/// each. Short searches aren't asked for: one naming a genre for a single title pulls against
/// moods, which name what several titles share.
pub const ACROSS: &[(&str, usize, &str)] = &[
    (
        "paraphrase",
        1,
        "search retelling its premise in other words",
    ),
    (
        "detail",
        1,
        "search naming one specific detail of its story",
    ),
];

/// The prompt asking for searches for one title typed by someone who speaks `language`, which
/// isn't the language of its name and description.
pub fn across(kind: &str, name: &str, description: &str, language: &str) -> String {
    let mut prompt = format!(
        "Here is a {kind} in a home media library.\n\
         Name: {name}\n\
         Description: {description}\n\n\
         Write the searches someone who speaks {language} might type into the library's search \
         box to find it, in {language}, as people really type them. None may contain its \
         name.\n"
    );
    for (field, count, what) in ACROSS {
        prompt.push_str(&format!("- {field}: {count} {what}\n"));
    }
    prompt
}

/// The shape of a title's searches in another language.
pub fn across_schema() -> Value {
    let fields: Vec<(&str, Value)> = ACROSS
        .iter()
        .map(|(field, count, _)| (*field, strings(*count)))
        .collect();
    object(&fields)
}

/// The genres a catalogue lists for films, as TMDB names them.
pub const FILM_GENRES: &[&str] = &[
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "History",
    "Horror",
    "Music",
    "Mystery",
    "Romance",
    "Science Fiction",
    "TV Movie",
    "Thriller",
    "War",
    "Western",
];

/// The genres a catalogue lists for series, as TMDB names them.
pub const SERIES_GENRES: &[&str] = &[
    "Action & Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Kids",
    "Mystery",
    "News",
    "Reality",
    "Sci-Fi & Fantasy",
    "Soap",
    "Talk",
    "War & Politics",
    "Western",
];

/// The genres a title of `kind` may have.
pub fn genres_for(kind: &str) -> &'static [&'static str] {
    if kind == "film" {
        FILM_GENRES
    } else {
        SERIES_GENRES
    }
}

/// The fewest and most genres a title is given.
pub const GENRES: (usize, usize) = (1, 3);

/// The fewest and most keywords a title is given.
pub const KEYWORDS: (usize, usize) = (4, 8);

/// The prompt asking for a title's genres and keywords as a catalogue lists them.
pub fn facts(kind: &str, name: &str, description: &str) -> String {
    let (fewest_genres, most_genres) = GENRES;
    let (fewest_keywords, most_keywords) = KEYWORDS;
    format!(
        "Here is a {kind} in a home media library.\n\
         Name: {name}\n\
         Description: {description}\n\n\
         List it as a movie database would.\n\
         - genres: {fewest_genres} to {most_genres} of: {}; most fitting first\n\
         - keywords: {fewest_keywords} to {most_keywords} keywords in lowercase English, the way a \
         catalogue's keyword list reads: subjects, settings and places, periods, professions, plot \
         elements, source material. At most one tone or style keyword, and only when an editor \
         plainly would add one. None may contain its name, and each must be supported by the \
         description.",
        genres_for(kind).join(", ")
    )
}

/// The shape of a title's genres and keywords, its genres from those of `kind`.
pub fn facts_schema(kind: &str) -> Value {
    let (fewest_genres, most_genres) = GENRES;
    let (fewest_keywords, most_keywords) = KEYWORDS;
    object(&[
        (
            "genres",
            json!({
                "type": "array",
                "items": { "type": "string", "enum": genres_for(kind) },
                "minItems": fewest_genres,
                "maxItems": most_genres,
            }),
        ),
        (
            "keywords",
            json!({
                "type": "array",
                "items": { "type": "string" },
                "minItems": fewest_keywords,
                "maxItems": most_keywords,
            }),
        ),
    ])
}

/// A list of between `fewest` and `most` numbers from 1 to `count`. That they differ isn't
/// part of the schema, which the teacher's grammar can't hold; a repeat is read once.
fn numbers(count: usize, fewest: usize, most: usize) -> Value {
    json!({
        "type": "array",
        "items": { "type": "integer", "minimum": 1, "maximum": count },
        "minItems": fewest,
        "maxItems": most,
    })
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
