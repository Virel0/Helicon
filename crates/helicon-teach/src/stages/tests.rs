use serde_json::json;

use super::*;

fn folder(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("helicon-teach-{name}-{}", std::process::id()))
}

fn answer(content: &serde_json::Value) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "choices": [{ "finish_reason": "stop", "message": { "content": content.to_string() } }]
    }))
    .unwrap()
}

#[test]
fn every_language_is_picked_about_as_often_as_its_weight() {
    let mut counts = std::collections::HashMap::new();
    for seed in 0..100_000 {
        *counts.entry(language(seed).code).or_insert(0) += 1;
    }
    for l in LANGUAGES {
        let share = f64::from(counts[l.code]) / 100_000.0;
        assert!(
            (share - l.weight as f64 / 100.0).abs() < 0.01,
            "{} {share}",
            l.code
        );
    }
}

#[test]
fn the_other_language_is_never_the_titles_own() {
    for l in LANGUAGES {
        let mut english = 0;
        for seed in 0..1_000 {
            let other = other_language(l, seed);
            assert_ne!(other.code, l.code);
            english += usize::from(other.code == "en");
        }
        if l.code != "en" {
            assert!((650..750).contains(&english), "{} {english}", l.code);
        }
    }
}

#[test]
fn titles_and_searches_follow_from_the_answers() {
    let folder = folder("rounds");
    ask_topics(&folder).unwrap();
    let topics = folder.join("topics/answers");
    let listed =
        json!({ "topics": ["Lighthouse keepers", "lighthouse keepers ", "Canal boats", " "] });
    std::fs::write(topics.join("g00.json"), answer(&listed)).unwrap();
    ask_titles(&folder).unwrap();
    let (wanted, _) = title_requests(&folder).unwrap();
    // A topic listed twice or blank is asked about once or not at all, as a film and a series.
    let ids: Vec<&str> = wanted.iter().map(|w| w.id.as_str()).collect();
    assert_eq!(
        ids,
        [
            "g00-t00-film",
            "g00-t00-series",
            "g00-t02-film",
            "g00-t02-series"
        ]
    );
    let titles = json!({ "titles": [
        { "name": "The Lamp", "description": "A keeper alone." },
        { "name": "", "description": "No name." },
    ] });
    std::fs::write(
        folder.join("titles/answers/g00-t00-film.json"),
        answer(&titles),
    )
    .unwrap();
    let report = ask_searches(&folder).unwrap();
    let (invented, _) = invented(&folder).unwrap();
    let written: Vec<_> = std::fs::read_dir(folder.join("searches/requests"))
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    std::fs::remove_dir_all(&folder).unwrap();
    assert_eq!(invented.len(), 1);
    assert_eq!(invented[0].id, "g00-t00-film-0");
    assert_eq!(invented[0].topic, "Lighthouse keepers");
    assert_eq!(written, ["g00-t00-film-0.json"]);
    assert!(report.contains("1 of 4 answered, 3 not yet"), "{report}");
}
