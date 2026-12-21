use serde_json::{Value, json};

use super::*;

fn genres(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| (*n).to_owned()).collect()
}

/// A check that accepts every rule set, as an app's own check accepts every one a mix makes
/// (Melete's tests check that with its own).
fn accept(_: &Value) -> Result<(), String> {
    Ok(())
}

/// The mix for `asked` and `description`, after checking it has no names and refused nothing.
fn made(asked: &Asked, description: &str) -> Value {
    let mix = rules(asked, description, &[], accept);
    assert!(mix.names.is_empty());
    assert_eq!(mix.rejected, Vec::<String>::new());
    mix.rules.expect("a mix always has rules")
}

#[test]
fn genres_alone_are_any_of_the_three_likeliest() {
    let asked = Asked {
        genres: genres(&["Jazz", "Lo-Fi", "Soul", "Funk"]),
        ..Asked::default()
    };
    assert_eq!(
        made(&asked, "rainy Sunday"),
        json!({ "match": "any", "limit": LIMIT, "rules": [
            { "field": "genre", "op": "is", "value": "Jazz" },
            { "field": "genre", "op": "is", "value": "Lo-Fi" },
            { "field": "genre", "op": "is", "value": "Soul" },
        ] })
    );
    let one = Asked {
        genres: genres(&["Ambient"]),
        ..Asked::default()
    };
    assert_eq!(
        made(&one, "music to sleep to"),
        json!({ "match": "any", "limit": LIMIT, "rules": [
            { "field": "genre", "op": "is", "value": "Ambient" },
        ] })
    );
}

#[test]
fn beside_other_rules_only_the_likeliest_genre_is_kept() {
    // The head read this as over 5 minutes; the words say at most 5, and they win.
    let asked = Asked {
        genres: genres(&["Synthpop", "New Wave"]),
        length: Some(Length::Over(5)),
        history: None,
    };
    assert_eq!(
        made(&asked, "late-night 80s synth, nothing over 5 minutes"),
        json!({ "match": "all", "limit": LIMIT, "rules": [
            { "field": "genre", "op": "is", "value": "Synthpop" },
            { "field": "year", "op": "greaterThan", "value": 1979 },
            { "field": "year", "op": "lessThan", "value": 1990 },
            { "field": "duration_ms", "op": "lessThan", "value": 300_000 },
        ] })
    );
}

#[test]
fn a_genre_the_words_name_is_taken_over_the_heads() {
    let library = genres(&["Rock", "Indie Rock", "Metal", "Hip-Hop", "Surf"]);
    let asked = Asked {
        genres: genres(&["Surf", "Rock"]),
        ..Asked::default()
    };
    let named = |description: &str| {
        let mix = rules(&asked, description, &library, accept);
        mix.rules.expect("a mix always has rules")["rules"].clone()
    };
    let rule = |g: &str| json!({ "field": "genre", "op": "is", "value": g });
    assert_eq!(
        named("angry metal for a long drive"),
        json!([rule("Metal")])
    );
    assert_eq!(
        named("metal and hip hop"),
        json!([rule("Metal"), rule("Hip-Hop")])
    );
    // Beside another rule one genre is kept: the one named, not the shorter name inside it.
    assert_eq!(
        named("indie rock since 2010"),
        json!([rule("Indie Rock"), { "field": "year", "op": "greaterThan", "value": 2009 }])
    );
    // None named, so the head's stand.
    assert_eq!(named("a long drive"), json!([rule("Surf"), rule("Rock")]));
}

#[test]
fn years_come_from_the_words_and_never_from_the_head() {
    let nothing = Asked::default();
    assert_eq!(
        made(&nothing, "songs between 1995 and 2000")["rules"],
        json!([
            { "field": "year", "op": "greaterThan", "value": 1994 },
            { "field": "year", "op": "lessThan", "value": 2001 },
        ])
    );
    assert_eq!(
        made(&nothing, "chansons depuis 2010")["rules"],
        json!([{ "field": "year", "op": "greaterThan", "value": 2009 }])
    );
    // A year alone may be part of a name, so it asks nothing.
    assert_eq!(rules(&nothing, "1999 by Prince", &[], accept).rules, None);
}

#[test]
fn a_length_in_so_many_words_is_kept_to_rather_than_the_heads() {
    let head = |length| Asked {
        length: Some(length),
        ..Asked::default()
    };
    let rule = |op: &str, ms: i64| json!({ "field": "duration_ms", "op": op, "value": ms });
    assert_eq!(
        made(&head(Length::Over(10)), "songs no longer than 4 minutes")["rules"],
        json!([rule("lessThan", 240_000)])
    );
    assert_eq!(
        made(&head(Length::Under(3)), "des morceaux de plus de 8 minutes")["rules"],
        json!([rule("greaterThan", 480_000)])
    );
    assert_eq!(
        made(&Asked::default(), "at least 3 minutes and under 6 minutes")["rules"],
        json!([rule("greaterThan", 180_000), rule("lessThan", 360_000)])
    );
    // Without a length in the words, the head's stands.
    assert_eq!(
        made(&head(Length::Over(7)), "long instrumental journeys")["rules"],
        json!([rule("greaterThan", 420_000)])
    );
}

#[test]
fn each_length_and_part_of_the_history_is_its_rule() {
    let cases = [
        (
            Some(Length::Under(3)),
            None,
            json!({ "field": "duration_ms", "op": "lessThan", "value": 180_000 }),
        ),
        (
            Some(Length::Over(10)),
            None,
            json!({ "field": "duration_ms", "op": "greaterThan", "value": 600_000 }),
        ),
        (
            None,
            Some(History::Favourites),
            json!({ "field": "liked", "op": "is", "value": true }),
        ),
        (
            None,
            Some(History::RarelyPlayed),
            json!({ "field": "play_count", "op": "lessThan", "value": 3 }),
        ),
        (
            None,
            Some(History::NotLately),
            json!({ "field": "last_played", "op": "notInTheLast", "value": "-6m" }),
        ),
        (
            None,
            Some(History::NeverPlayed),
            json!({ "field": "play_count", "op": "is", "value": 0 }),
        ),
    ];
    for (length, history, rule) in cases {
        let asked = Asked {
            genres: genres(&["Rock", "Metal"]),
            length,
            history,
        };
        assert_eq!(
            made(&asked, "something"),
            json!({ "match": "all", "limit": LIMIT, "rules": [
                { "field": "genre", "op": "is", "value": "Rock" },
                rule,
            ] })
        );
    }
}

#[test]
fn reading_nothing_gives_no_rules_and_says_why() {
    let mix = rules(&Asked::default(), "something nice", &[], accept);
    assert_eq!(mix.rules, None);
    assert!(mix.names.is_empty());
    assert_eq!(mix.rejected, [NOTHING_READ]);
    let favourites = Asked {
        history: Some(History::Favourites),
        ..Asked::default()
    };
    assert_eq!(
        made(&favourites, "my favourites")["rules"],
        json!([{ "field": "liked", "op": "is", "value": true }])
    );
}

#[test]
fn the_genre_rules_switch_on_whether_other_rules_come_too() {
    let names = genres(&["Jazz", "Soul"]);
    let rule = |g: &str| json!({ "field": "genre", "op": "is", "value": g });
    assert_eq!(
        genre_rules(&names, false),
        (true, vec![rule("Jazz"), rule("Soul")])
    );
    assert_eq!(genre_rules(&names, true), (false, vec![rule("Jazz")]));
    assert_eq!(genre_rules(&[], false), (false, vec![]));
    assert_eq!(genre_rules(&[], true), (false, vec![]));
}

#[cfg(feature = "wish")]
#[test]
fn the_heads_reading_is_named_from_the_librarys_genres() {
    use helicon_models::mix_rules::{self, Wish};
    let names = genres(&["Jazz", "Soul"]);
    let wish = Wish {
        // A genre the library doesn't have can't be named.
        genres: vec![1, 7, 0],
        years: Some((1980, 1989)),
        length: mix_rules::Length::Over(7),
        history: mix_rules::History::NotLately,
    };
    assert_eq!(
        asked(&wish, &names),
        Asked {
            genres: genres(&["Soul", "Jazz"]),
            length: Some(Length::Over(7)),
            history: Some(History::NotLately),
        }
    );
    let nothing = Wish {
        genres: Vec::new(),
        years: None,
        length: mix_rules::Length::Any,
        history: mix_rules::History::Any,
    };
    assert_eq!(asked(&nothing, &names), Asked::default());
}

#[test]
fn a_rule_the_check_refuses_is_left_out_with_its_reason() {
    let asked = Asked {
        genres: genres(&["Rock"]),
        length: Some(Length::Under(4)),
        history: Some(History::Favourites),
    };
    let no_length = |set: &Value| {
        if set.to_string().contains("duration_ms") {
            Err("no lengths here".to_owned())
        } else {
            Ok(())
        }
    };
    let mix = rules(&asked, "something", &[], no_length);
    assert_eq!(mix.rejected, ["no lengths here"]);
    assert_eq!(
        mix.rules,
        Some(json!({ "match": "all", "limit": LIMIT, "rules": [
            { "field": "genre", "op": "is", "value": "Rock" },
            { "field": "liked", "op": "is", "value": true },
        ] }))
    );
    // Every rule refused is no rules at all, and says why.
    let mix = rules(&asked, "something", &[], |_: &Value| Err("no".to_owned()));
    assert_eq!(mix.rules, None);
    assert_eq!(mix.rejected, ["no", "no", "no", NOTHING_READ]);
}

#[test]
fn a_mix_reads_as_the_apps_read_it() {
    let mix = rules(&Asked::default(), "songs since 2010", &[], accept);
    assert_eq!(
        serde_json::to_value(&mix).unwrap(),
        json!({ "names": [], "rejected": [], "rules": { "match": "all", "limit": LIMIT, "rules": [
            { "field": "year", "op": "greaterThan", "value": 2009 },
        ] } })
    );
}
