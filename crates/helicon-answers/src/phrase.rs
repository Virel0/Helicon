//! What a phrase asks besides its subject, read with plain rules in English and French: the
//! years ("90s", "the nineties", "after 2010", "entre 1995 et 2000"), a length ("under two
//! hours", "nothing over 5 minutes", "moins de 90 minutes") and genres as a library names
//! them ("comedies", "du rap").
//!
//! A year is read only with a word saying how ("in 1999", "since 2010"), never alone, as many
//! titles have one in their name. Genres are loose (any of those named), as a genre word often
//! describes rather than sorts ("a family drama").

use std::sync::LazyLock;

use regex::{Captures, Regex};

use crate::words::{comparable, holds};

/// A year from 1900 to 2099.
const YEAR: &str = r"((?:19|20)\d\d)";

/// The pattern, which is one of those below, each valid as written (a test checks them all);
/// one that weren't would read nothing rather than stop the app.
fn regex(pattern: &str) -> Option<Regex> {
    Regex::new(pattern).ok()
}

type Pattern = LazyLock<Option<Regex>>;

static BETWEEN: Pattern = LazyLock::new(|| {
    regex(&format!(
        r"(?:\b(?:between|from|entre|de)\s+)?\b{YEAR}\s*(?:-|–|\band\b|\bto\b|\bet\b|\bà\b)\s*{YEAR}\b"
    ))
});
static BEFORE: Pattern = LazyLock::new(|| regex(&format!(r"\b(?:before|avant)\s+{YEAR}\b")));
static UNTIL: Pattern =
    LazyLock::new(|| regex(&format!(r"(?:\buntil|\bup to|\bjusqu['’]en)\s+{YEAR}\b")));
static AFTER: Pattern =
    LazyLock::new(|| regex(&format!(r"(?:\bafter|\baprès|\bapres)\s+{YEAR}\b")));
static SINCE: Pattern = LazyLock::new(|| regex(&format!(r"\b(?:since|depuis)\s+{YEAR}\b")));
static IN: Pattern = LazyLock::new(|| regex(&format!(r"\b(?:in|from|of|en|de)\s+{YEAR}\b")));
// A decade: in full ("1990s", "années 1990") with its century, or short ("90s", "'90s",
// "années 90").
static DECADE: Pattern = LazyLock::new(|| {
    regex(
        r"\b(?P<century>19|20)(?P<full>\d)0['’]?s\b|(?:^|[^\w'’])['’]?(?P<short>\d)0['’]?s\b|\bann[ée]es\s+(?:(?P<fr_century>19|20)(?P<fr_full>\d)0|(?P<fr_short>\d)0)\b",
    )
});

// A decade in words: "the nineties", "les années quatre-vingt-dix". Not "twenties", which is as
// often someone's age as the 1920s.
static SPELLED: Pattern = LazyLock::new(|| {
    regex(
        r"\b(?P<en>forties|fifties|sixties|seventies|eighties|nineties|noughties)\b|\bann[ée]es\s+(?P<fr>quarante|cinquante|soixante[- ]dix|soixante|quatre[- ]vingts?[- ]dix|quatre[- ]vingts?)\b",
    )
});

/// The text of group `i` of `c`, empty when it took no part.
fn group<'t>(c: &Captures<'t>, i: usize) -> &'t str {
    c.get(i).map_or("", |m| m.as_str())
}

/// The text of the group named `name` of `c`, empty when it took no part.
fn named<'t>(c: &Captures<'t>, name: &str) -> &'t str {
    c.name(name).map_or("", |m| m.as_str())
}

/// The first year of a decade read by [`SPELLED`].
fn spelled(c: &Captures) -> Option<i64> {
    if let Some(en) = c.name("en") {
        return Some(match en.as_str() {
            "forties" => 1940,
            "fifties" => 1950,
            "sixties" => 1960,
            "seventies" => 1970,
            "eighties" => 1980,
            "nineties" => 1990,
            _ => 2000,
        });
    }
    let fr: String = c
        .name("fr")?
        .as_str()
        .chars()
        .filter(char::is_ascii_alphabetic)
        .collect();
    Some(match fr.as_str() {
        "quarante" => 1940,
        "cinquante" => 1950,
        "soixante" => 1960,
        "soixantedix" => 1970,
        "quatrevingtdix" | "quatrevingtsdix" => 1990,
        _ => 1980,
    })
}

/// The first year of a decade read by [`DECADE`]. A short one from 00 to 20 is this century's
/// ("20s" is the 2020s; the 1920s are asked for in full), the rest the last's.
fn decade(c: &Captures) -> Option<i64> {
    let digit = |name: &str| c.name(name)?.as_str().parse::<i64>().ok();
    if let Some(d) = digit("full").or_else(|| digit("fr_full")) {
        let century = digit("century").or_else(|| digit("fr_century"))?;
        return Some(century * 100 + d * 10);
    }
    let d = digit("short").or_else(|| digit("fr_short"))?;
    Some(if d <= 2 { 2000 } else { 1900 } + d * 10)
}

/// The years `phrase` asks for, from and to, each when it says.
pub fn years(phrase: &str) -> (Option<i64>, Option<i64>) {
    let text = phrase.to_lowercase();
    let year = |s: &str| s.parse::<i64>().ok();
    if let Some(c) = BETWEEN.as_ref().and_then(|re| re.captures(&text)) {
        let (a, b) = (year(group(&c, 1)), year(group(&c, 2)));
        if let (Some(a), Some(b)) = (a, b) {
            return (Some(a.min(b)), Some(a.max(b)));
        }
    }
    let first = |re: &Pattern| {
        re.as_ref()
            .and_then(|re| re.captures(&text))
            .and_then(|c| year(group(&c, 1)))
    };
    let from = first(&AFTER).map(|y| y + 1).or_else(|| first(&SINCE));
    let to = first(&BEFORE).map(|y| y - 1).or_else(|| first(&UNTIL));
    if from.is_some() || to.is_some() {
        return (from, to);
    }
    if let Some(y) = first(&IN) {
        return (Some(y), Some(y));
    }
    let decades: Vec<i64> = DECADE
        .iter()
        .flat_map(|re| re.captures_iter(&text))
        .filter_map(|c| decade(&c))
        .chain(
            SPELLED
                .iter()
                .flat_map(|re| re.captures_iter(&text))
                .filter_map(|c| spelled(&c)),
        )
        .collect();
    match (decades.iter().min(), decades.iter().max()) {
        (Some(first), Some(last)) => (Some(*first), Some(last + 9)),
        _ => (None, None),
    }
}

static LENGTH: Pattern = LazyLock::new(|| {
    regex(
        r"(?x)
        (?P<cmp>under|less\ than|shorter\ than|below|at\ most|no\ more\ than|max(?:imum)?|within
           |nothing\ over|not\ over|no\ longer\ than
           |moins\ d['’e]|pas\ plus\ d['’e]|au\ plus
           |over|more\ than|longer\ than|above|at\ least|plus\ d['’e]|au\ moins)
        \s*
        (?P<n>\d+(?:[.,]\d+)?|an?|one|two|three|four|une?|deux|trois|quatre)
        \s*
        (?:h(?P<extra>\d{1,2})|(?P<unit>hours?|hrs?|h|heures?|minutes?|mins?|min|mn))\b
        (?P<half>\s*(?:and\ a\ half|et\ demie))?",
    )
});

/// The words that say a length is at most so long; the others say at least.
const AT_MOST: [&str; 14] = [
    "under",
    "less",
    "shorter",
    "below",
    "at most",
    "no more",
    "max",
    "within",
    "nothing over",
    "not over",
    "no longer",
    "moins",
    "pas plus",
    "au plus",
];

/// The length `phrase` asks for, in minutes (a film's running time, or each song's): at
/// least, and at most, each when it says.
pub fn minutes(phrase: &str) -> (Option<i64>, Option<i64>) {
    let text = phrase.to_lowercase();
    let (mut shortest, mut longest) = (None, None);
    for c in LENGTH.iter().flat_map(|re| re.captures_iter(&text)) {
        let n = match named(&c, "n") {
            "a" | "an" | "one" | "un" | "une" => 1.0,
            "two" | "deux" => 2.0,
            "three" | "trois" => 3.0,
            "four" | "quatre" => 4.0,
            digits => match digits.replace(',', ".").parse::<f64>() {
                Ok(n) => n,
                Err(_) => continue,
            },
        };
        let extra = c.name("extra");
        let hours = extra.is_some() || c.name("unit").is_some_and(|u| u.as_str().starts_with('h'));
        let mut total = if hours { n * 60.0 } else { n };
        if let Some(extra) = extra {
            total += extra.as_str().parse::<f64>().unwrap_or(0.0);
        }
        if c.name("half").is_some() {
            total += if hours { 30.0 } else { 0.5 };
        }
        #[allow(
            clippy::cast_possible_truncation,
            reason = "a length asked for is a few hundred minutes"
        )]
        let total = total.round() as i64;
        let cmp = named(&c, "cmp");
        if AT_MOST.iter().any(|w| cmp.starts_with(w)) {
            longest = Some(total);
        } else {
            shortest = Some(total);
        }
    }
    (shortest, longest)
}

/// The ways a genre may be written in a phrase, compared: as it's named, in the plural, and a
/// few common other names.
fn forms(genre: &str) -> Vec<String> {
    let named = comparable(genre);
    let mut forms = vec![format!("{named}s")];
    if let Some(stem) = named.strip_suffix('y') {
        forms.push(format!("{stem}ies"));
    }
    let others: &[&str] = match named.as_str() {
        "science fiction" => &["sci fi", "scifi"],
        "sci fi and fantasy" => &["sci fi", "scifi", "science fiction", "fantasy"],
        "animation" => &["animated", "cartoon", "cartoons"],
        "romance" => &["romantic"],
        "action and adventure" => &["action", "adventure", "adventures"],
        "war and politics" => &["war"],
        "documentaire" => &["documentaires"],
        "hip hop" => &["rap", "hiphop"],
        "electronic" => &["electro", "electronique"],
        "classical" => &["classique"],
        _ => &[],
    };
    forms.extend(others.iter().map(|o| (*o).to_owned()));
    forms.push(named);
    forms
}

/// The genres of `known` that `phrase` names.
pub fn genres(phrase: &str, known: &[String]) -> Vec<String> {
    let words = format!(" {} ", comparable(phrase));
    known
        .iter()
        .filter(|g| forms(g).iter().any(|f| holds(&words, f)))
        .cloned()
        .collect()
}

/// Genre names that are everyday words too: after one of [`POINTERS`] they're the word, as in
/// "cleaning the house".
const EVERYDAY: &[&str] = &["house", "garage", "country", "soul"];

/// The words that make an everyday word after them itself, not a genre.
const POINTERS: &[&str] = &["the", "my", "our", "your"];

/// The genres of `known` that `phrase` asks for by name, in the order given: as [`genres`], but
/// a name inside a longer one named isn't taken ("indie rock" isn't Rock), nor an everyday word
/// said as one ("cleaning the house" isn't House).
pub fn named_genres(phrase: &str, known: &[String]) -> Vec<String> {
    let mut words = format!(" {} ", comparable(phrase));
    for word in EVERYDAY {
        for pointer in POINTERS {
            words = words.replace(&format!(" {pointer} {word} "), " | ");
        }
    }
    let mut written: Vec<(usize, String)> = known
        .iter()
        .enumerate()
        .flat_map(|(i, g)| forms(g).into_iter().map(move |f| (i, f)))
        .collect();
    // Longest first, each taken out of the phrase once every genre written that way is found.
    written.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.1.cmp(&b.1)));
    let mut found = vec![false; known.len()];
    for same in written.chunk_by(|a, b| a.1 == b.1) {
        let Some((_, form)) = same.first() else {
            continue;
        };
        if !holds(&words, form) {
            continue;
        }
        for (i, _) in same {
            if let Some(slot) = found.get_mut(*i) {
                *slot = true;
            }
        }
        words = words.replace(&format!(" {form} "), " | ");
    }
    known
        .iter()
        .zip(found)
        .filter(|(_, found)| *found)
        .map(|(g, _)| g.clone())
        .collect()
}

#[cfg(test)]
mod tests;
