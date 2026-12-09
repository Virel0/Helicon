//! The training set: every invented title and its searches, less anything close to the test
//! set, so that what the test set measures after training is still search, not memory.

use std::collections::HashSet;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::exchange::Stage;
use crate::prompts::{ACROSS, SEARCHES};
use crate::stages::{self, Invented};

/// A title whose description is at least this close to a test title's is dropped, with its
/// searches.
pub const DESCRIPTION_LIMIT: f32 = 0.9;

/// A search at least this close to a test search is dropped.
pub const SEARCH_LIMIT: f32 = 0.95;

/// How many of the kept candidates closest to the test set the report shows, to check the
/// limits by eye.
const CLOSEST: usize = 5;

/// The invented titles and searches kept.
#[derive(Debug, Serialize, Deserialize)]
pub struct TrainingSet {
    /// The titles.
    pub titles: Vec<Title>,
    /// The searches, each naming the title it should find.
    pub searches: Vec<Search>,
    /// Moods that each suit several titles.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub moods: Vec<MoodSet>,
}

/// A mood, and which titles shown with it suit it, as both the teacher's answers agree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoodSet {
    /// The language it's typed in.
    pub language: String,
    /// What someone types.
    pub text: String,
    /// The titles both answers said suit it.
    pub fits: Vec<String>,
    /// The titles one answer said suit it and the other didn't: neither right nor wrong.
    pub unsure: Vec<String>,
    /// The titles shown with it that neither answer said suit it.
    pub not: Vec<String>,
}

/// Why moods were dropped, and how close the kept ones came to the test set.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct MoodReport {
    /// Moods the two answers agreed on fewer than two kept titles for.
    pub too_few: usize,
    /// Moods typed as a test search is.
    pub same_search: usize,
    /// Moods too like a test search.
    pub close_search: usize,
    /// Moods containing the name of a title they suit.
    pub naming: usize,
    /// Moods repeating a word rare among the titles from the description of one they suit.
    pub telling: usize,
    /// Moods typed as an earlier one is.
    pub repeated: usize,
    /// Kept moods by their closest test search: below 0.6, then by tenths of cosine.
    pub nearest: [usize; 5],
    /// The first few moods dropped for a rare word, and the word, to check the screen by eye.
    pub telling_shown: Vec<(String, String)>,
}

/// An invented title.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Title {
    /// Its id, which searches name.
    pub id: String,
    /// A film or a series.
    pub kind: String,
    /// What it's about, as the teacher listed it.
    pub topic: String,
    /// The language of its name and description.
    pub language: String,
    /// Its name.
    pub name: String,
    /// Its genres, from the catalogue's list for its kind.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub genres: Vec<String>,
    /// Its keywords, as a catalogue lists them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keywords: Vec<String>,
    /// Its catalogue description.
    pub description: String,
}

/// A search and the title it should find.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Search {
    /// The title's id.
    pub finds: String,
    /// How it's phrased: one of the test set's types, `other` for the one asked for in
    /// another language with its own searches, or `across` for those asked for apart.
    #[serde(rename = "type")]
    pub kind: String,
    /// The language it's typed in.
    pub language: String,
    /// What someone types.
    pub text: String,
}

/// The parts of the test set screened against.
#[derive(Deserialize)]
struct TestSet {
    #[serde(rename = "title")]
    titles: Vec<TestTitle>,
    #[serde(rename = "query")]
    queries: Vec<TestQuery>,
}

#[derive(Deserialize)]
struct TestTitle {
    name: String,
    description: String,
}

#[derive(Deserialize)]
struct TestQuery {
    text: String,
}

/// What the screen compares: the candidates' vectors and the test set's, row by row.
pub struct Vectors {
    /// One per candidate title's description.
    pub titles: Vec<Vec<f32>>,
    /// One per candidate search.
    pub searches: Vec<Vec<f32>>,
    /// One per test title's description.
    pub test_titles: Vec<Vec<f32>>,
    /// One per test search.
    pub test_searches: Vec<Vec<f32>>,
}

/// The test set's names and searches, normalised.
pub struct TestTexts {
    /// Every test title's name.
    pub names: HashSet<String>,
    /// Every test search.
    pub searches: HashSet<String>,
    /// Each test title as the report shows it, in the order of its vectors.
    pub shown_titles: Vec<String>,
    /// Each test search as the report shows it, in the order of its vectors.
    pub shown_searches: Vec<String>,
}

/// A kept candidate and the test title or search closest to it.
#[derive(Debug, PartialEq, Eq)]
pub struct Pair {
    /// Their cosine, in thousandths.
    pub thousandths: i32,
    /// The candidate, as shown.
    pub kept: String,
    /// The test title or search, as shown.
    pub test: String,
}

/// Why candidates were dropped, and how close the kept ones came to the test set.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Titles named as a test title is.
    pub same_name: usize,
    /// Titles named as an earlier candidate is.
    pub repeated_name: usize,
    /// Titles described too like a test title.
    pub close_title: usize,
    /// Searches of dropped titles.
    pub of_dropped: usize,
    /// Searches typed as a test search is.
    pub same_search: usize,
    /// Searches too like a test search.
    pub close_search: usize,
    /// Searches containing their title's name.
    pub naming: usize,
    /// Searches typed as an earlier one for the same title is.
    pub repeated_search: usize,
    /// Kept titles by their closest test title: below 0.6, then by tenths of cosine.
    pub title_nearest: [usize; 5],
    /// Kept searches by their closest test search: below 0.6, then by tenths of cosine.
    pub search_nearest: [usize; 5],
    /// The kept titles closest to a test title, closest first.
    pub closest_titles: Vec<Pair>,
    /// The kept searches closest to a test search, closest first.
    pub closest_searches: Vec<Pair>,
}

/// Reads every answer in `folder`, screens it against the test set at `test_set` with the
/// encoder in `encoder` (`model.bpk` and `tokenizer.json`), and writes the training set to
/// `out`.
pub fn run(folder: &Path, test_set: &Path, encoder: &Path, out: &Path) -> Result<String, String> {
    let (invented, title_answers) = stages::invented(folder)?;
    let search_answers = Stage::new(folder, "searches").answers()?;
    let (mut titles, mut searches) = candidates(&invented, &search_answers.usable);
    let facts_answers = Stage::new(folder, "facts").answers()?;
    let facts_report = add_facts(&mut titles, &facts_answers.usable);
    let across_answers = Stage::new(folder, "across").answers()?;
    searches.extend(across_searches(&invented, &across_answers.usable));
    let test: TestSet = std::fs::read_to_string(test_set)
        .map_err(|e| format!("{}: {e}", test_set.display()))
        .and_then(|text| toml::from_str(&text).map_err(|e| e.to_string()))?;
    let encoder = crate::encode::Encoder::open(encoder)?;
    let texts = |items: Vec<&str>| encoder.encode(&items);
    let vectors = Vectors {
        titles: texts(titles.iter().map(|t| t.description.as_str()).collect())?,
        searches: texts(searches.iter().map(|s| s.text.as_str()).collect())?,
        test_titles: texts(test.titles.iter().map(|t| t.description.as_str()).collect())?,
        test_searches: texts(test.queries.iter().map(|q| q.text.as_str()).collect())?,
    };
    let test_texts = TestTexts {
        names: test.titles.iter().map(|t| normal(&t.name)).collect(),
        searches: test.queries.iter().map(|q| normal(&q.text)).collect(),
        shown_titles: test
            .titles
            .iter()
            .map(|t| format!("{}: {}", t.name, t.description))
            .collect(),
        shown_searches: test.queries.iter().map(|q| q.text.clone()).collect(),
    };
    let (mut kept, report) = screen(titles, searches, &vectors, &test_texts);
    let (sets, mood_rounds) = mood_sets(folder, &invented)?;
    let set_vectors = texts(sets.iter().map(|m| m.text.as_str()).collect())?;
    let (moods, mood_report) = screen_moods(
        sets,
        &set_vectors,
        &vectors.test_searches,
        &kept.titles,
        &test_texts,
    );
    kept.moods = moods;
    let json = serde_json::to_vec_pretty(&kept).map_err(|e| e.to_string())?;
    std::fs::write(out, json).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(format!(
        "titles: {}\nsearches: {}\nacross: {}\nfacts: {}\n{}\n{mood_rounds}\n{}\n{}\nkept {} titles, {} searches and {} moods",
        stages::summary(&title_answers),
        stages::summary(&search_answers),
        stages::summary(&across_answers),
        stages::summary(&facts_answers),
        describe_facts(&facts_report),
        describe(&report),
        describe_moods(&mood_report),
        kept.titles.len(),
        kept.searches.len(),
        kept.moods.len(),
    ))
}

/// Every mood the moods and judging rounds answered, with the titles of its group sorted by
/// the two answers: suiting it in both, in one, or in neither. With a line on the rounds.
pub fn mood_sets(folder: &Path, invented: &[Invented]) -> Result<(Vec<MoodSet>, String), String> {
    let moods = Stage::new(folder, "moods").answers()?;
    let judged = Stage::new(folder, "judge").answers()?;
    let mut sets = Vec::new();
    for group in stages::mood_groups(invented) {
        let (Some(first), Some(second)) =
            (moods.usable.get(&group.id), judged.usable.get(&group.id))
        else {
            continue;
        };
        let count = group.titles.len();
        let second = stages::listed(second, "fits");
        for (i, (text, fits)) in stages::moods_of(first, count).into_iter().enumerate() {
            let Some(again) = second.get(i).map(|list| stages::places(list, count)) else {
                continue;
            };
            let id = |place: &usize| {
                group
                    .titles
                    .get(*place)
                    .and_then(|&t| invented.get(t))
                    .map(|t| t.id.clone())
            };
            let pick = |keep: &dyn Fn(bool, bool) -> bool| -> Vec<String> {
                (0..count)
                    .filter(|p| keep(fits.contains(p), again.contains(p)))
                    .filter_map(|p| id(&p))
                    .collect()
            };
            sets.push(MoodSet {
                language: group.language.code.to_owned(),
                text,
                fits: pick(&|a, b| a && b),
                unsure: pick(&|a, b| a != b),
                not: pick(&|a, b| !a && !b),
            });
        }
    }
    let line = format!(
        "moods: {}\njudged: {}",
        stages::summary(&moods),
        stages::summary(&judged)
    );
    Ok((sets, line))
}

/// The moods kept: each with at least two kept titles both answers say suit it, none
/// searching like a test search, none naming a title it suits or repeating a word of one's
/// description that few titles in the mood's language use, and no repeats. Dropped titles leave every list.
/// `vectors` holds one vector per mood, `test_vectors` one per test search.
pub fn screen_moods(
    sets: Vec<MoodSet>,
    vectors: &[Vec<f32>],
    test_vectors: &[Vec<f32>],
    kept_titles: &[Title],
    test: &TestTexts,
) -> (Vec<MoodSet>, MoodReport) {
    let mut report = MoodReport::default();
    let titles: std::collections::HashMap<&str, &Title> =
        kept_titles.iter().map(|t| (t.id.as_str(), t)).collect();
    let rare = rare_words(kept_titles);
    let mut typed = HashSet::new();
    let mut kept = Vec::new();
    for (mut set, vector) in sets.into_iter().zip(vectors) {
        for list in [&mut set.fits, &mut set.unsure, &mut set.not] {
            list.retain(|id| titles.contains_key(id.as_str()));
        }
        let text = normal(&set.text);
        let (nearest, _) = nearest(vector, test_vectors);
        let suited: Vec<&Title> = set
            .fits
            .iter()
            .filter_map(|id| titles.get(id.as_str()).copied())
            .collect();
        let rare_here = rare.get(&set.language);
        let telling = text.split(' ').find(|w| {
            rare_here.is_some_and(|r| r.contains(*w))
                && suited
                    .iter()
                    .any(|t| words(&format!("{} {}", t.name, t.description)).contains(*w))
        });
        if suited.len() < 2 {
            report.too_few += 1;
        } else if test.searches.contains(&text) {
            report.same_search += 1;
        } else if nearest >= SEARCH_LIMIT {
            report.close_search += 1;
        } else if suited.iter().any(|t| names_title(&text, &normal(&t.name))) {
            report.naming += 1;
        } else if let Some(word) = telling {
            report.telling += 1;
            if report.telling_shown.len() < CLOSEST * 2 {
                report
                    .telling_shown
                    .push((set.text.clone(), word.to_owned()));
            }
        } else if !typed.insert(text) {
            report.repeated += 1;
        } else {
            tally(&mut report.nearest, nearest);
            kept.push(set);
        }
    }
    (kept, report)
}

/// A word in fewer than one title in this many tells which titles it comes from.
const RARE: usize = 100;

/// By language, the words of four or more letters fewer than one title in [`RARE`] in that
/// language uses, in its name or description: counted within a language, so that a common word
/// of a language few titles are in doesn't look rare.
fn rare_words(titles: &[Title]) -> std::collections::HashMap<String, HashSet<String>> {
    let mut uses: std::collections::HashMap<
        &str,
        (usize, std::collections::HashMap<String, usize>),
    > = std::collections::HashMap::new();
    for t in titles {
        let (count, words_used) = uses.entry(t.language.as_str()).or_default();
        *count += 1;
        for word in words(&format!("{} {}", t.name, t.description)) {
            *words_used.entry(word).or_default() += 1;
        }
    }
    uses.into_iter()
        .map(|(language, (count, words_used))| {
            let rare = words_used
                .into_iter()
                .filter(|(_, n)| n.saturating_mul(RARE) < count)
                .map(|(word, _)| word)
                .collect();
            (language.to_owned(), rare)
        })
        .collect()
}

/// The normalised words of `text` with four or more letters, each once.
fn words(text: &str) -> HashSet<String> {
    normal(text)
        .split(' ')
        .filter(|w| w.chars().count() >= 4)
        .map(str::to_owned)
        .collect()
}

/// The mood report as lines of text.
fn describe_moods(r: &MoodReport) -> String {
    let shown: Vec<String> = r
        .telling_shown
        .iter()
        .map(|(text, word)| format!("  {text}  ({word})"))
        .collect();
    format!(
        "dropped moods: {} with fewer than 2 titles agreed, {} typed as a test search, {} like \
         a test search (cosine >= {SEARCH_LIMIT}), {} naming a title, {} with a rare word of a \
         title's, {} repeated\n\
         closest test search, kept moods (<0.6 / 0.6 / 0.7 / 0.8 / 0.9+): {}\n\
         moods dropped for a rare word:\n{}",
        r.too_few,
        r.same_search,
        r.close_search,
        r.naming,
        r.telling,
        r.repeated,
        buckets(&r.nearest),
        shown.join("\n"),
    )
}

/// Every search answered for a title in a language other than its own, in order, typed
/// `across`.
pub fn across_searches(
    invented: &[Invented],
    answers: &std::collections::BTreeMap<String, Value>,
) -> Vec<Search> {
    let mut searches = Vec::new();
    for t in invented {
        let Some(answer) = answers.get(&t.id) else {
            continue;
        };
        let language = stages::across_language(t).code;
        for (field, _, _) in ACROSS {
            for text in stages::listed(answer, field) {
                let Some(text) = text.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                    continue;
                };
                searches.push(Search {
                    finds: t.id.clone(),
                    kind: "across".to_owned(),
                    language: language.to_owned(),
                    text: text.to_owned(),
                });
            }
        }
    }
    searches
}

/// What [`add_facts`] did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct FactsReport {
    /// Titles given genres or keywords.
    pub titles: usize,
    /// Genres dropped as not on the list for the title's kind, or repeated.
    pub genres_dropped: usize,
    /// Keywords dropped as naming the title, or repeated.
    pub keywords_dropped: usize,
}

/// Gives each title the genres and keywords answered for it: genres only from the list for
/// its kind, keywords lower-cased and none containing its name, each once and no more than
/// asked for.
pub fn add_facts(
    titles: &mut [Title],
    answers: &std::collections::BTreeMap<String, Value>,
) -> FactsReport {
    let mut report = FactsReport::default();
    for title in titles {
        let Some(answer) = answers.get(&title.id) else {
            continue;
        };
        let allowed = crate::prompts::genres_for(&title.kind);
        let name = normal(&title.name);
        for text in stages::listed(answer, "genres") {
            let Some(genre) = text.as_str().map(str::trim) else {
                continue;
            };
            if allowed.contains(&genre)
                && !title.genres.iter().any(|g| g == genre)
                && title.genres.len() < crate::prompts::GENRES.1
            {
                title.genres.push(genre.to_owned());
            } else {
                report.genres_dropped += 1;
            }
        }
        for text in stages::listed(answer, "keywords") {
            let Some(keyword) = text.as_str().map(|k| k.trim().to_lowercase()) else {
                continue;
            };
            if keyword.is_empty() {
                continue;
            }
            if names_title(&normal(&keyword), &name)
                || title.keywords.contains(&keyword)
                || title.keywords.len() >= crate::prompts::KEYWORDS.1
            {
                report.keywords_dropped += 1;
            } else {
                title.keywords.push(keyword);
            }
        }
        if !title.genres.is_empty() || !title.keywords.is_empty() {
            report.titles += 1;
        }
    }
    report
}

/// The genres and keywords report as a line of text.
fn describe_facts(r: &FactsReport) -> String {
    format!(
        "genres and keywords for {} titles; dropped {} genres not on the list or repeated, {} \
         keywords naming the title or repeated",
        r.titles, r.genres_dropped, r.keywords_dropped
    )
}

/// Every invented title, and every search answered for one, in order.
pub fn candidates(
    invented: &[Invented],
    answers: &std::collections::BTreeMap<String, Value>,
) -> (Vec<Title>, Vec<Search>) {
    let mut titles = Vec::new();
    let mut searches = Vec::new();
    for t in invented {
        titles.push(Title {
            id: t.id.clone(),
            kind: t.kind.to_owned(),
            topic: t.topic.clone(),
            language: t.language.code.to_owned(),
            name: t.name.clone(),
            genres: Vec::new(),
            keywords: Vec::new(),
            description: t.description.clone(),
        });
        let Some(answer) = answers.get(&t.id) else {
            continue;
        };
        let other = stages::other_language(t.language, crate::exchange::seed(&t.id));
        let fields = SEARCHES
            .iter()
            .map(|(field, _, _)| (*field, t.language.code))
            .chain([("other", other.code)]);
        for (field, language) in fields {
            for text in stages::listed(answer, field) {
                let Some(text) = text.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                    continue;
                };
                searches.push(Search {
                    finds: t.id.clone(),
                    kind: field.to_owned(),
                    language: language.to_owned(),
                    text: text.to_owned(),
                });
            }
        }
    }
    (titles, searches)
}

/// The candidates kept: none named or described like a test title, none searching like a
/// test search, none naming the title it should find, and no repeats.
pub fn screen(
    titles: Vec<Title>,
    searches: Vec<Search>,
    vectors: &Vectors,
    test: &TestTexts,
) -> (TrainingSet, Report) {
    let mut report = Report::default();
    let mut names = HashSet::new();
    let mut kept_titles = Vec::new();
    let mut kept_ids = std::collections::HashMap::new();
    for (title, vector) in titles.into_iter().zip(&vectors.titles) {
        let name = normal(&title.name);
        let (nearest, at) = nearest(vector, &vectors.test_titles);
        if test.names.contains(&name) {
            report.same_name += 1;
        } else if !names.insert(name) {
            report.repeated_name += 1;
        } else if nearest >= DESCRIPTION_LIMIT {
            report.close_title += 1;
        } else {
            tally(&mut report.title_nearest, nearest);
            let shown = format!("{}: {}", title.name, title.description);
            keep_closest(
                &mut report.closest_titles,
                nearest,
                shown,
                &test.shown_titles,
                at,
            );
            kept_ids.insert(title.id.clone(), title.name.clone());
            kept_titles.push(title);
        }
    }
    let mut typed = HashSet::new();
    let mut kept_searches = Vec::new();
    for (search, vector) in searches.into_iter().zip(&vectors.searches) {
        let text = normal(&search.text);
        let (nearest, at) = nearest(vector, &vectors.test_searches);
        let Some(name) = kept_ids.get(&search.finds) else {
            report.of_dropped += 1;
            continue;
        };
        if test.searches.contains(&text) {
            report.same_search += 1;
        } else if nearest >= SEARCH_LIMIT {
            report.close_search += 1;
        } else if names_title(&text, &normal(name)) {
            report.naming += 1;
        } else if !typed.insert((search.finds.clone(), text)) {
            report.repeated_search += 1;
        } else {
            tally(&mut report.search_nearest, nearest);
            let shown = search.text.clone();
            keep_closest(
                &mut report.closest_searches,
                nearest,
                shown,
                &test.shown_searches,
                at,
            );
            kept_searches.push(search);
        }
    }
    let kept = TrainingSet {
        titles: kept_titles,
        searches: kept_searches,
        moods: Vec::new(),
    };
    (kept, report)
}

/// `text` lower-cased, with anything but letters and digits made one space.
pub fn normal(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars().flat_map(char::to_lowercase) {
        if c.is_alphanumeric() {
            out.push(c);
        } else if !out.ends_with(' ') {
            out.push(' ');
        }
    }
    out.trim().to_owned()
}

/// Whether a normalised search contains a normalised name: as whole words, or anywhere for a
/// name in a script written without spaces.
fn names_title(search: &str, name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let spaced = name.contains(' ') || name.is_ascii();
    if spaced {
        format!(" {search} ").contains(&format!(" {name} "))
    } else {
        search.contains(name)
    }
}

/// The highest cosine between `vector` and any of `others` (all unit vectors), and which
/// one; -1 when there are none.
fn nearest(vector: &[f32], others: &[Vec<f32>]) -> (f32, usize) {
    others
        .iter()
        .map(|o| o.iter().zip(vector).map(|(a, b)| a * b).sum::<f32>())
        .enumerate()
        .fold(
            (-1.0, 0),
            |best, (i, cosine)| {
                if cosine > best.0 { (cosine, i) } else { best }
            },
        )
}

/// Adds `kept` to `closest` if it is among the [`CLOSEST`] nearest the test set so far.
fn keep_closest(closest: &mut Vec<Pair>, cosine: f32, kept: String, shown: &[String], at: usize) {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a cosine is within -1 and 1"
    )]
    let thousandths = (cosine * 1000.0).round() as i32;
    if closest.len() >= CLOSEST && closest.last().is_some_and(|p| p.thousandths >= thousandths) {
        return;
    }
    let test = shown.get(at).cloned().unwrap_or_default();
    closest.push(Pair {
        thousandths,
        kept,
        test,
    });
    closest.sort_by_key(|p| std::cmp::Reverse(p.thousandths));
    closest.truncate(CLOSEST);
}

/// Counts `cosine` below 0.6, or in its tenth from 0.6 up.
fn tally(buckets: &mut [usize; 5], cosine: f32) {
    let tenth = ((cosine - 0.5) * 10.0).floor();
    let i = if tenth.is_nan() || tenth < 0.0 {
        0
    } else {
        // A cosine of 1 or a little over, from rounding, counts with 0.9.
        (tenth as usize).min(4)
    };
    if let Some(b) = buckets.get_mut(i) {
        *b += 1;
    }
}

/// The report as lines of text.
fn describe(r: &Report) -> String {
    format!(
        "dropped titles: {} named as a test title, {} repeated names, {} described like a \
         test title (cosine >= {DESCRIPTION_LIMIT})\n\
         dropped searches: {} of dropped titles, {} typed as a test search, {} like a test \
         search (cosine >= {SEARCH_LIMIT}), {} naming the title, {} repeated\n\
         closest test title, kept titles (<0.6 / 0.6 / 0.7 / 0.8 / 0.9+): {}\n\
         closest test search, kept searches (<0.6 / 0.6 / 0.7 / 0.8 / 0.9+): {}\n\
         kept titles closest to a test title:\n{}\n\
         kept searches closest to a test search:\n{}",
        r.same_name,
        r.repeated_name,
        r.close_title,
        r.of_dropped,
        r.same_search,
        r.close_search,
        r.naming,
        r.repeated_search,
        buckets(&r.title_nearest),
        buckets(&r.search_nearest),
        pairs(&r.closest_titles),
        pairs(&r.closest_searches),
    )
}

/// Pairs as lines of text, each side cut short.
fn pairs(pairs: &[Pair]) -> String {
    let cut = |text: &str| -> String {
        let short: String = text.chars().take(90).collect();
        if short.len() < text.len() {
            format!("{short}…")
        } else {
            short
        }
    };
    let lines: Vec<String> = pairs
        .iter()
        .map(|p| {
            let cosine = f64::from(p.thousandths) / 1000.0;
            format!("  {cosine:.3}  {}\n         {}", cut(&p.kept), cut(&p.test))
        })
        .collect();
    lines.join("\n")
}

/// A tally's buckets.
fn buckets(b: &[usize; 5]) -> String {
    let [low, six, seven, eight, nine] = *b;
    format!("{low} / {six} / {seven} / {eight} / {nine}")
}

#[cfg(test)]
mod tests;
