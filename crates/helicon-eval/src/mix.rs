//! Scores the mix head on the held-back descriptions of its set, against a way with no
//! training: genres by the plain likeness of the description's vector and each genre name's,
//! chosen past the threshold that does best on the training descriptions; years, song length
//! and history by keyword rules, which give none when no keyword is found. It also scores
//! giving nothing at all, and the head with the keyword rules' years, length and history
//! wherever a keyword was found.
//!
//! Genres are scored against every genre name in the set, those held back from training
//! included, and reported for the genre names trained on and those never seen apart. A genre
//! only one of a description's two labels chose is neither right nor wrong for it, and isn't
//! counted.

use std::collections::BTreeMap;
use std::path::Path;

use burn::tensor::activation::{sigmoid, softmax};
use burn::tensor::{Device, Tensor, TensorData};
use helicon_models::MixRules;
use helicon_models::mix_rules::{
    History, Length, MixSet, Reading, SetDescription, Wish, decades_of, years_of,
};

/// How many of the likeliest genres recall is counted in.
pub const TOP: usize = 5;

/// What one way of reading descriptions gives for each: every genre's score, and the wish.
pub struct Read {
    /// Each genre's score, in the set's order; higher fits better.
    pub scores: Vec<f32>,
    /// What it reads the description to ask.
    pub wish: Wish,
}

/// Scores the head in `head` on the set in `set`.
pub fn run(set: &Path, head: &Path) -> Result<(), String> {
    let text = std::fs::read(set).map_err(|e| format!("{}: {e}", set.display()))?;
    let set: MixSet =
        serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", set.display()))?;
    let width = set
        .genres
        .first()
        .map(|g| g.vector.len())
        .ok_or("the set has no genres")?;
    let device = Device::flex();
    let bytes = std::fs::read(head).map_err(|e| format!("{}: {e}", head.display()))?;
    let head = MixRules::load(width, bytes, &device).map_err(|e| e.to_string())?;
    let held: Vec<&SetDescription> = set.descriptions.iter().filter(|d| d.held_back).collect();
    let trained: Vec<&SetDescription> = set.descriptions.iter().filter(|d| !d.held_back).collect();
    let threshold = plain_threshold(&set, &trained);
    let plain: Vec<Read> = held
        .iter()
        .map(|d| plain_read(&set, d, threshold))
        .collect();
    let learned = head_reads(&head, &set, &held, &device)?;
    let seen: Vec<bool> = set.genres.iter().map(|g| !g.held_back).collect();
    println!(
        "{} held-back descriptions; {} genre names, {} never trained on; plain likeness \
         threshold {threshold:.2} (best on the training descriptions)\n",
        held.len(),
        set.genres.len(),
        seen.iter().filter(|s| !**s).count()
    );
    let none: Vec<Read> = held
        .iter()
        .map(|_| Read {
            scores: vec![0.0; set.genres.len()],
            wish: nothing(),
        })
        .collect();
    let both: Vec<Read> = learned
        .iter()
        .zip(&plain)
        .map(|(head, rules)| with_keywords(head, rules))
        .collect();
    let ways = [
        ("no training", &plain),
        ("nothing", &none),
        ("head", &learned),
        ("head+rules", &both),
    ];
    println!("{}", table(&held, &seen, &ways));
    println!("By language (genre F1 over every genre; years exact; length; history):");
    let mut languages: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, d) in held.iter().enumerate() {
        languages.entry(d.language.as_str()).or_default().push(i);
    }
    for (language, rows) in languages {
        let part: Vec<&SetDescription> =
            rows.iter().filter_map(|&i| held.get(i).copied()).collect();
        let mut line = format!("{language:>3} ({:>3})", part.len());
        for (name, reads) in [("no training", &plain), ("head", &learned)] {
            let reads: Vec<&Read> = rows.iter().filter_map(|&i| reads.get(i)).collect();
            let s = Scores::of(&part, &reads, &vec![true; set.genres.len()]);
            line.push_str(&format!(
                "  {name}: {:.3} {:.3} {:.3} {:.3}",
                s.f1, s.years_exact, s.length, s.history
            ));
        }
        println!("{line}");
    }
    Ok(())
}

/// The head's reading, with the keyword rules' years, length and history wherever a
/// keyword was found.
pub fn with_keywords(head: &Read, rules: &Read) -> Read {
    let (h, r) = (&head.wish, &rules.wish);
    Read {
        scores: head.scores.clone(),
        wish: Wish {
            genres: h.genres.clone(),
            years: r.years.or(h.years),
            length: if r.length == Length::Any {
                h.length
            } else {
                r.length
            },
            history: if r.history == History::Any {
                h.history
            } else {
                r.history
            },
        },
    }
}

/// A wish for nothing in particular.
fn nothing() -> Wish {
    Wish {
        genres: Vec::new(),
        years: None,
        length: Length::Any,
        history: History::Any,
    }
}

/// The likeness of two vectors.
fn likeness(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The plain likeness threshold with the best F1 over the training descriptions and the
/// genre names trained on.
pub fn plain_threshold(set: &MixSet, trained: &[&SetDescription]) -> f32 {
    let mut pairs: Vec<(f32, bool)> = Vec::new();
    for d in trained {
        for (g, genre) in set.genres.iter().enumerate() {
            if !genre.held_back && !d.unsure.contains(&g) {
                pairs.push((
                    likeness(&d.vector, &genre.vector),
                    d.wish.genres.contains(&g),
                ));
            }
        }
    }
    best_threshold(&mut pairs)
}

/// The threshold with the best F1 over `(score, fits)` pairs: chosen are those above it.
pub fn best_threshold(pairs: &mut [(f32, bool)]) -> f32 {
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let wanted = pairs.iter().filter(|p| p.1).count();
    let (mut hits, mut best, mut at) = (0_usize, -1.0_f32, 1.0_f32);
    for (i, (score, fits)) in pairs.iter().enumerate() {
        hits += usize::from(*fits);
        #[allow(clippy::cast_precision_loss, reason = "counts of pairs")]
        let f1 = 2.0 * hits as f32 / (i + 1 + wanted) as f32;
        if f1 > best {
            best = f1;
            let next = pairs.get(i + 1).map_or(*score - 1.0, |p| p.0);
            at = f32::midpoint(*score, next);
        }
    }
    at
}

/// Higher scores first, then lower places.
fn by_score(scores: &[f32], a: usize, b: usize) -> std::cmp::Ordering {
    let score = |i: usize| scores.get(i).copied().unwrap_or(f32::NEG_INFINITY);
    score(b).total_cmp(&score(a)).then(a.cmp(&b))
}

/// The way with no training's reading of `d`.
fn plain_read(set: &MixSet, d: &SetDescription, threshold: f32) -> Read {
    let scores: Vec<f32> = set
        .genres
        .iter()
        .map(|g| likeness(&d.vector, &g.vector))
        .collect();
    let mut genres: Vec<usize> = (0..scores.len())
        .filter(|&g| scores.get(g).is_some_and(|s| *s > threshold))
        .collect();
    genres.sort_by(|a, b| by_score(&scores, *a, *b));
    Read {
        wish: Wish {
            genres,
            years: keyword_years(&d.text),
            length: keyword_length(&d.text),
            history: keyword_history(&d.text),
        },
        scores,
    }
}

/// The head's readings of `held`, against every genre in the set.
fn head_reads(
    head: &MixRules,
    set: &MixSet,
    held: &[&SetDescription],
    device: &Device,
) -> Result<Vec<Read>, String> {
    let width = set.genres.first().map_or(0, |g| g.vector.len());
    let matrix = |rows: Vec<&[f32]>| {
        let count = rows.len();
        let flat: Vec<f32> = rows.into_iter().flatten().copied().collect();
        Tensor::<2>::from_data(TensorData::new(flat, [count, width]), device)
    };
    let scores = head.forward(
        matrix(held.iter().map(|d| d.vector.as_slice()).collect()),
        matrix(set.genres.iter().map(|g| g.vector.as_slice()).collect()),
    );
    let read = |t: Tensor<2>| {
        t.into_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("{e:?}"))
    };
    let genres = read(sigmoid(scores.genres))?;
    let decades = read(sigmoid(scores.decades))?;
    let length = read(softmax(scores.length, 1))?;
    let history = read(softmax(scores.history, 1))?;
    let rows = |v: &[f32]| v.len() / held.len().max(1);
    let chunk = |v: &[f32], i: usize| {
        let w = rows(v);
        v.get(i * w..(i + 1) * w).unwrap_or(&[]).to_vec()
    };
    Ok((0..held.len())
        .map(|i| {
            let r = Reading::from_probabilities(
                &chunk(&genres, i),
                &chunk(&decades, i),
                &chunk(&length, i),
                &chunk(&history, i),
            );
            Read {
                scores: r.genre_probabilities,
                wish: r.wish,
            }
        })
        .collect())
}

/// Every score of one way, on one group of genres.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Scores {
    /// Genres chosen that fit, of those chosen.
    pub precision: f32,
    /// Genres that fit that were chosen, of those that fit.
    pub recall: f32,
    /// The two's harmonic mean.
    pub f1: f32,
    /// Genres that fit among the [`TOP`] likeliest of every genre counted, of those that fit.
    pub recall_top: f32,
    /// Year ranges exactly right, to the decade, none for none included.
    pub years_exact: f32,
    /// Of the descriptions asking for years, those given a range that overlaps theirs.
    pub years_overlap: f32,
    /// Of the descriptions asking for no years, those given none.
    pub years_none: f32,
    /// Length limits exactly right.
    pub length: f32,
    /// Length limits right as none, shorter or longer.
    pub length_kind: f32,
    /// History wishes right.
    pub history: f32,
    /// Of the descriptions asking for a length limit, those given exactly theirs.
    pub length_asked: f32,
    /// Of the descriptions asking for a history wish, those given theirs.
    pub history_asked: f32,
}

impl Scores {
    /// The scores of `reads` on `held`, counting genres only where `group` is true.
    pub fn of(held: &[&SetDescription], reads: &[&Read], group: &[bool]) -> Self {
        let in_group = |g: &usize| group.get(*g).copied().unwrap_or(false);
        let (mut hit, mut chosen, mut wanted, mut top_hit) = (0, 0, 0, 0);
        let mut years = [0_usize; 5];
        let (mut length, mut kind, mut history) = (0, 0, 0);
        let mut asked = [0_usize; 4];
        for (d, r) in held.iter().zip(reads) {
            let counted = |g: &usize| in_group(g) && !d.unsure.contains(g);
            let want: Vec<usize> = d.wish.genres.iter().copied().filter(counted).collect();
            let got: Vec<usize> = r.wish.genres.iter().copied().filter(counted).collect();
            hit += got.iter().filter(|g| want.contains(g)).count();
            chosen += got.len();
            wanted += want.len();
            let mut order: Vec<usize> = (0..r.scores.len())
                .filter(|g| !d.unsure.contains(g))
                .collect();
            order.sort_by(|a, b| by_score(&r.scores, *a, *b));
            top_hit += order.iter().take(TOP).filter(|g| want.contains(g)).count();
            let decade_years = years_of(&decades_of(d.wish.years));
            years[0] += usize::from(decade_years == r.wish.years);
            match (d.wish.years, r.wish.years) {
                (Some((a, b)), Some((c, e))) => {
                    years[1] += 1;
                    years[2] += usize::from(a <= e && c <= b);
                }
                (Some(_), None) => years[1] += 1,
                (None, found) => {
                    years[3] += 1;
                    years[4] += usize::from(found.is_none());
                }
            }
            length += usize::from(d.wish.length == r.wish.length);
            kind += usize::from(kind_of(d.wish.length) == kind_of(r.wish.length));
            history += usize::from(d.wish.history == r.wish.history);
            if d.wish.length != Length::Any {
                asked[0] += 1;
                asked[1] += usize::from(d.wish.length == r.wish.length);
            }
            if d.wish.history != History::Any {
                asked[2] += 1;
                asked[3] += usize::from(d.wish.history == r.wish.history);
            }
        }
        #[allow(clippy::cast_precision_loss, reason = "counts of a few thousand")]
        let share = |a: usize, b: usize| {
            if b == 0 {
                f32::NAN
            } else {
                a as f32 / b as f32
            }
        };
        let n = held.len();
        Scores {
            precision: share(hit, chosen),
            recall: share(hit, wanted),
            f1: share(2 * hit, chosen + wanted),
            recall_top: share(top_hit, wanted),
            years_exact: share(years[0], n),
            years_overlap: share(years[2], years[1]),
            years_none: share(years[4], years[3]),
            length: share(length, n),
            length_kind: share(kind, n),
            history: share(history, n),
            length_asked: share(asked[1], asked[0]),
            history_asked: share(asked[3], asked[2]),
        }
    }
}

/// None, shorter or longer.
fn kind_of(length: Length) -> u8 {
    match length {
        Length::Any => 0,
        Length::Under(_) => 1,
        Length::Over(_) => 2,
    }
}

/// The scores of each way as a table, genres on seen and unseen names apart.
fn table(held: &[&SetDescription], seen: &[bool], ways: &[(&str, &Vec<Read>)]) -> String {
    let unseen: Vec<bool> = seen.iter().map(|s| !s).collect();
    let every = vec![true; seen.len()];
    let mut out = format!("{:<34}", "");
    for (name, _) in ways {
        out.push_str(&format!("{name:>12}"));
    }
    out.push('\n');
    let all: Vec<(Scores, Scores, Scores)> = ways
        .iter()
        .map(|(_, reads)| {
            let reads: Vec<&Read> = reads.iter().collect();
            (
                Scores::of(held, &reads, seen),
                Scores::of(held, &reads, &unseen),
                Scores::of(held, &reads, &every),
            )
        })
        .collect();
    let mut row = |label: &str, pick: &dyn Fn(&(Scores, Scores, Scores)) -> f32| {
        out.push_str(&format!("{label:<34}"));
        for s in &all {
            out.push_str(&format!("{:>12.3}", pick(s)));
        }
        out.push('\n');
    };
    row("genres seen: precision", &|s| s.0.precision);
    row("genres seen: recall", &|s| s.0.recall);
    row("genres seen: F1", &|s| s.0.f1);
    row("genres seen: recall@5", &|s| s.0.recall_top);
    row("genres unseen: precision", &|s| s.1.precision);
    row("genres unseen: recall", &|s| s.1.recall);
    row("genres unseen: F1", &|s| s.1.f1);
    row("genres unseen: recall@5", &|s| s.1.recall_top);
    row("genres all: F1", &|s| s.2.f1);
    row("years: exact (decades)", &|s| s.2.years_exact);
    row("years: overlap, when asked", &|s| s.2.years_overlap);
    row("years: none, when not asked", &|s| s.2.years_none);
    row("length: exact", &|s| s.2.length);
    row("length: none/shorter/longer", &|s| s.2.length_kind);
    row("length: exact, when asked", &|s| s.2.length_asked);
    row("history", &|s| s.2.history);
    row("history: right, when asked", &|s| s.2.history_asked);
    out
}

/// Words after a number of minutes that make it a least length rather than a most.
const LONGER: &[&str] = &[
    "at least",
    "longer than",
    "more than",
    "over ",
    "plus de",
    "au moins",
    "mindestens",
    "länger als",
    "mehr als",
    "almeno",
    "più di",
    "al menos",
    "más de",
    "pelo menos",
    "mais de",
    "minstens",
    "langer dan",
    "meer dan",
    "以上",
    "より長い",
];

/// Words for minutes, in the languages of the set.
const MINUTES: &[&str] = &["min", "分", "분", "dakika", "دقائق", "دقيقة"];

/// Phrases that ask for each history wish, by [`History`]'s order from favourites on.
const HISTORY_WORDS: [&[&str]; 4] = [
    &[
        "favourite",
        "favorite",
        "favori",
        "préféré",
        "lieblings",
        "preferit",
        "favorit",
        "お気に入り",
        "liked",
        "loved",
        "most played",
        "j'aime",
        "好き",
    ],
    &[
        "rarely",
        "seldom",
        "rarement",
        "selten",
        "raramente",
        "zelden",
        "rzadko",
    ],
    &[
        "haven't heard",
        "not heard",
        "haven't listened",
        "in ages",
        "in a while",
        "forgotten",
        "rediscover",
        "longtemps",
        "lange nicht",
        "tanto tempo",
        "hace tiempo",
        "faz tempo",
        "lang niet",
        "久しぶり",
        "redécouvr",
        "wiederentdeck",
        "riscopr",
        "redescubr",
    ],
    &[
        "never heard",
        "never played",
        "new to me",
        "never listened",
        "jamais écouté",
        "noch nie",
        "mai ascoltat",
        "nunca escuch",
        "nunca ouvi",
        "nooit gehoord",
        "聴いたことない",
        "découvr",
        "entdeck",
        "scopri",
        "descubr",
        "ontdek",
    ],
];

/// The years a text names: decades ("80s", "1980s", "années 80", "80er", "80年代") and years
/// (1900 to 2026), from the first to the last named; none when it names none.
pub fn keyword_years(text: &str) -> Option<(i32, i32)> {
    let lower = text.to_lowercase();
    let chars: Vec<char> = lower.chars().collect();
    let mut found: Vec<(i32, i32)> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if !chars.get(i).is_some_and(char::is_ascii_digit) {
            i += 1;
            continue;
        }
        let start = i;
        while chars.get(i).is_some_and(char::is_ascii_digit) {
            i += 1;
        }
        let number: String = chars.get(start..i).unwrap_or(&[]).iter().collect();
        let after: String = chars
            .get(i..(i + 3).min(chars.len()))
            .unwrap_or(&[])
            .iter()
            .collect();
        let before: String = chars
            .get(start.saturating_sub(8)..start)
            .unwrap_or(&[])
            .iter()
            .collect();
        let decade_mark = after.starts_with('s')
            || after.starts_with("'s")
            || after.starts_with("’s")
            || after.starts_with("er")
            || after.starts_with("年代")
            || ["années ", "anni ", "años ", "anos ", "jaren ", "lata "]
                .iter()
                .any(|w| before.ends_with(w));
        let Ok(value) = number.parse::<i32>() else {
            continue;
        };
        match number.len() {
            4 if (1900..=2026).contains(&value) => {
                found.push(if decade_mark && value % 10 == 0 {
                    (value, value + 9)
                } else {
                    (value, value)
                });
            }
            2 if decade_mark && value % 10 == 0 => {
                let year = if value < 30 {
                    2000 + value
                } else {
                    1900 + value
                };
                found.push((year, year + 9));
            }
            _ => {}
        }
    }
    let from = found.iter().map(|f| f.0).min()?;
    let to = found.iter().map(|f| f.1).max()?;
    Some((from, to))
}

/// A limit on song length a text names: a number of minutes, the most unless words for "at
/// least" come before it.
pub fn keyword_length(text: &str) -> Length {
    let lower = text.to_lowercase();
    let found = MINUTES
        .iter()
        .flat_map(|unit| lower.match_indices(unit).map(|(at, _)| at));
    for at in found {
        let before = lower.get(..at).unwrap_or("").trim_end();
        let digits: String = before
            .chars()
            .rev()
            .take_while(char::is_ascii_digit)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let Ok(minutes) = digits.parse::<f64>() else {
            continue;
        };
        let longer = LONGER.iter().any(|w| before.contains(w))
            && !["nothing over", "not over", "no more than", "rien de plus"]
                .iter()
                .any(|w| before.contains(w));
        return if longer {
            Length::nearest(None, Some(minutes))
        } else {
            Length::nearest(Some(minutes), None)
        };
    }
    Length::Any
}

/// The history wish a text names, by keywords; none when it names none.
pub fn keyword_history(text: &str) -> History {
    let lower = text.to_lowercase();
    let order = [3, 2, 0, 1];
    for i in order {
        if HISTORY_WORDS
            .get(i)
            .is_some_and(|words| words.iter().any(|w| lower.contains(w)))
        {
            return History::ALL.get(i + 1).copied().unwrap_or(History::Any);
        }
    }
    History::Any
}

#[cfg(test)]
mod tests;
