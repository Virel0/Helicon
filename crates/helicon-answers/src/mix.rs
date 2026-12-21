//! Mixes from a mood: what the mix-rules head read of a description, and the description's own
//! words, as smart-playlist rules in the format Aoide's apps run against their own store.
//! Years come from the words ([`crate::phrase::years`]), which read a decade or a year as well
//! as the head does, and so does a song length stated in so many words
//! ([`crate::phrase::minutes`]), which the head sometimes reads the wrong way round. A genre
//! the words name ([`crate::phrase::named_genres`]) is taken over the head's, which often
//! misses it. The head finds no names of artists or albums, so a mix made here names none.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// How many songs a mix holds.
pub const LIMIT: i64 = 40;

/// The most genres a mix of genres alone is any of.
pub const MOST_GENRES: usize = 3;

/// A limit on each song's length, in whole minutes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Length {
    /// Shorter than this.
    Under(u32),
    /// Longer than this.
    Over(u32),
}

/// Which part of the listening history a mix draws on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum History {
    /// The songs the listener likes.
    Favourites,
    /// Songs played only a few times.
    RarelyPlayed,
    /// Songs not played in the last six months.
    NotLately,
    /// Songs never played.
    NeverPlayed,
}

/// What the head read from a description.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Asked {
    /// The library's genres that fit, as it spells them, likeliest first.
    pub genres: Vec<String>,
    /// A limit on each song's length, when one was asked for.
    pub length: Option<Length>,
    /// The part of the listening history asked for, when one was.
    pub history: Option<History>,
}

/// What a description became, in the shape every engine's mix takes.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Mix {
    /// Artists, albums, bands, games, films or shows it named, as they were spelled: the half
    /// of a description a rule can't say. A mix made here names none.
    pub names: Vec<String>,
    /// The rule set, `{match, limit, rules}` (limit null for no cap), with only rules the apps
    /// can evaluate; none when it asked for any of no usable rules, which could only ever be
    /// empty.
    pub rules: Option<Value>,
    /// Each rule left out, and why.
    pub rejected: Vec<String>,
}

/// What [`rules`] says when nothing could be read: no genre, years, length or history.
pub const NOTHING_READ: &str = "Nothing in the description could be read as a rule.";

/// `asked`, with the years, any song length and any genre of `genres` (the library's, most
/// tracks first) that `description` names, as a mix: genres named are the mix's, and the
/// head's only when none is. Its rules are ones every app can run, each and then the whole set passed through `check` (the app's own check of a rule
/// set, giving its reason for refusing one), and no names. A rule that fails the check is left
/// out with its reason, never kept to match nothing. When no rule is left the mix has none, and
/// says why, rather than being every song.
pub fn rules(
    asked: &Asked,
    description: &str,
    genres: &[String],
    check: impl Fn(&Value) -> Result<(), String>,
) -> Mix {
    let mut others = Vec::new();
    let (from, to) = crate::phrase::years(description);
    if let Some(from) = from {
        others.push(json!({ "field": "year", "op": "greaterThan", "value": from - 1 }));
    }
    if let Some(to) = to {
        others.push(json!({ "field": "year", "op": "lessThan", "value": to + 1 }));
    }
    others.extend(length_rules(asked.length, description));
    others.extend(asked.history.map(history_rule));
    let named = crate::phrase::named_genres(description, genres);
    let fitting = if named.is_empty() {
        &asked.genres
    } else {
        &named
    };
    let (any, mut wanted) = genre_rules(fitting, !others.is_empty());
    wanted.extend(others);
    let mut mix = Mix::default();
    let mut kept = Vec::new();
    for rule in wanted {
        match check(&json!({ "match": "all", "rules": [&rule] })) {
            Ok(()) => kept.push(rule),
            Err(why) => mix.rejected.push(why),
        }
    }
    if kept.is_empty() {
        mix.rejected.push(NOTHING_READ.to_owned());
        return mix;
    }
    let set = json!({ "match": if any { "any" } else { "all" }, "limit": LIMIT, "rules": kept });
    match check(&set) {
        Ok(()) => mix.rules = Some(set),
        Err(why) => mix.rejected.push(why),
    }
    mix
}

/// The song-length rules: those `description` states in so many words
/// ([`crate::phrase::minutes`]: at most is shorter than, at least is longer than), else the
/// head's.
fn length_rules(head: Option<Length>, description: &str) -> Vec<Value> {
    let rule = |op: &str, minutes: i64| json!({ "field": "duration_ms", "op": op, "value": minutes.saturating_mul(60_000) });
    let (shortest, longest) = crate::phrase::minutes(description);
    if shortest.is_some() || longest.is_some() {
        let over = shortest.map(|m| rule("greaterThan", m));
        return over
            .into_iter()
            .chain(longest.map(|m| rule("lessThan", m)))
            .collect();
    }
    match head {
        Some(Length::Under(m)) => vec![rule("lessThan", i64::from(m))],
        Some(Length::Over(m)) => vec![rule("greaterThan", i64::from(m))],
        None => Vec::new(),
    }
}

/// The rule for a part of the listening history.
fn history_rule(history: History) -> Value {
    match history {
        History::Favourites => json!({ "field": "liked", "op": "is", "value": true }),
        History::RarelyPlayed => json!({ "field": "play_count", "op": "lessThan", "value": 3 }),
        History::NotLately => {
            json!({ "field": "last_played", "op": "notInTheLast", "value": "-6m" })
        }
        History::NeverPlayed => json!({ "field": "play_count", "op": "is", "value": 0 }),
    }
}

/// Whether a mix of `genres` (likeliest first) matches any of its rules, and its genre rules.
/// Alone, the genres are any of up to [`MOST_GENRES`]. Beside other rules every rule must
/// hold, and a rule set can't group "any of these genres and the rest", so only the likeliest
/// genre is kept.
fn genre_rules(genres: &[String], with_others: bool) -> (bool, Vec<Value>) {
    let rule = |genre: &String| json!({ "field": "genre", "op": "is", "value": genre });
    if with_others || genres.is_empty() {
        return (false, genres.first().map(rule).into_iter().collect());
    }
    (true, genres.iter().take(MOST_GENRES).map(rule).collect())
}

/// The head's reading with its genres by name, from `names` in the order they were scored.
#[cfg(feature = "wish")]
pub fn asked(wish: &helicon_models::mix_rules::Wish, names: &[String]) -> Asked {
    use helicon_models::mix_rules;
    Asked {
        genres: wish
            .genres
            .iter()
            .filter_map(|&g| names.get(g).cloned())
            .collect(),
        length: match wish.length {
            mix_rules::Length::Any => None,
            mix_rules::Length::Under(m) => Some(Length::Under(m)),
            mix_rules::Length::Over(m) => Some(Length::Over(m)),
        },
        history: match wish.history {
            mix_rules::History::Any => None,
            mix_rules::History::Favourites => Some(History::Favourites),
            mix_rules::History::RarelyPlayed => Some(History::RarelyPlayed),
            mix_rules::History::NotLately => Some(History::NotLately),
            mix_rules::History::NeverPlayed => Some(History::NeverPlayed),
        },
    }
}

#[cfg(test)]
mod tests;
