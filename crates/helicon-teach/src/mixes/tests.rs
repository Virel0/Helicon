use serde_json::json;

use super::*;

fn folder(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("helicon-teach-mix-{name}-{}", std::process::id()))
}

fn answer(content: &Value) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "choices": [{ "finish_reason": "stop", "message": { "content": content.to_string() } }]
    }))
    .unwrap()
}

fn index(names: &[&str]) -> BTreeMap<String, usize> {
    names
        .iter()
        .enumerate()
        .map(|(i, n)| (squashed(n), i))
        .collect()
}

fn label(fields: Value) -> Value {
    let mut base = json!({
        "genres": [], "asks_years": false, "from_year": null, "to_year": null,
        "asks_length": false, "shorter_than_minutes": null, "longer_than_minutes": null,
        "asks_history": false, "history": "none",
    });
    for (k, v) in fields.as_object().unwrap() {
        base[k] = v.clone();
    }
    base
}

#[test]
fn spellings_of_one_genre_meet() {
    assert_eq!(squashed("Synth-pop"), squashed("synthpop"));
    assert_eq!(squashed("R&B"), "rb");
    assert_ne!(squashed("Rock"), squashed("Pop Rock"));
}

#[test]
fn about_one_genre_in_six_and_one_description_in_seven_are_held_back() {
    let genres = (0..6_000)
        .filter(|i| genre_held_back(&format!("genre {i}")))
        .count();
    assert!((800..1_200).contains(&genres), "{genres}");
    let descriptions = (0..7_000)
        .filter(|i| description_held_back(&format!("d{i:04}-3")))
        .count();
    assert!((800..1_200).contains(&descriptions), "{descriptions}");
    // However a genre is spelled, the same choice.
    assert_eq!(genre_held_back("Synth-pop"), genre_held_back("synthpop"));
}

#[test]
fn a_label_asks_only_what_it_says_the_description_asks() {
    let names = index(&["Jazz", "Synth-pop", "Bossa Nova"]);
    let invented = label(json!({
        "genres": ["synthpop", "Polka", "Jazz", "Synth-Pop"],
        "asks_years": false, "from_year": 1980, "to_year": 1989,
        "asks_length": false, "shorter_than_minutes": 5,
        "asks_history": false, "history": "favourites",
    }));
    let w = wish(&invented, &names);
    assert_eq!(w.genres, [1, 0]);
    assert_eq!(
        (w.years, w.length, w.history),
        (None, Length::Any, History::Any)
    );
    let asked = label(json!({
        "asks_years": true, "from_year": 1989, "to_year": 1980,
        "asks_length": true, "longer_than_minutes": 9.5,
        "asks_history": true, "history": "not heard lately",
    }));
    let w = wish(&asked, &names);
    assert_eq!(w.years, Some((1980, 1989)));
    assert_eq!(w.length, Length::Over(10));
    assert_eq!(w.history, History::NotLately);
}

#[test]
fn an_open_or_impossible_year_is_read_as_such() {
    let names = index(&[]);
    let since = label(json!({ "asks_years": true, "from_year": 2015 }));
    assert_eq!(wish(&since, &names).years, Some((2015, THIS_YEAR)));
    let until = label(json!({ "asks_years": true, "to_year": 1969 }));
    assert_eq!(wish(&until, &names).years, Some((FIRST_YEAR, 1969)));
    let future = label(json!({ "asks_years": true, "from_year": 2090, "to_year": 3000 }));
    assert_eq!(wish(&future, &names).years, None);
    let unknown = label(json!({ "asks_history": true, "history": "loud" }));
    assert_eq!(wish(&unknown, &names).history, History::Any);
}

#[test]
fn the_labels_schema_asks_for_every_field_and_only_listed_genres() {
    let genres = vec!["Jazz".to_owned(), "Soul".to_owned()];
    let schema = labels_schema(3, &genres);
    assert_eq!(schema["properties"]["labels"]["minItems"], 3);
    assert_eq!(schema["properties"]["labels"]["maxItems"], 3);
    let item = &schema["properties"]["labels"]["items"];
    assert_eq!(item["properties"]["genres"]["items"]["enum"], json!(genres));
    assert_eq!(item["properties"]["history"]["enum"], json!(HISTORY_NAMES));
    assert_eq!(item["required"].as_array().unwrap().len(), 9);
    assert_eq!(item["additionalProperties"], false);
    let prompt = labels_prompt(&["rainy jazz", "fast songs"], &genres);
    assert!(prompt.contains("1. rainy jazz\n2. fast songs\n"));
    assert!(prompt.ends_with("Jazz, Soul"));
}

#[test]
fn descriptions_and_labels_follow_from_the_answers() {
    let folder = folder("rounds");
    ask_genres(&folder).unwrap();
    let genres = folder.join("genres/answers");
    let listed = json!({ "genres": ["Jazz", "Soul", "jazz", "Synth-pop"] });
    std::fs::write(genres.join("a00.json"), answer(&listed)).unwrap();
    let more = json!({ "genres": ["synthpop", "Bossa Nova"] });
    std::fs::write(genres.join("a01.json"), answer(&more)).unwrap();
    assert_eq!(
        genre_names(&folder).unwrap(),
        ["Jazz", "Soul", "Synth-pop", "Bossa Nova"]
    );
    ask_descriptions(&folder).unwrap();
    let answers = folder.join("descriptions/answers");
    let texts: Vec<String> = (0..7).map(|i| format!("mix number {i}")).collect();
    let mut first = texts.clone();
    first.push("Mix number 0!".to_owned());
    std::fs::write(
        answers.join("d0000.json"),
        answer(&json!({ "requests": first })),
    )
    .unwrap();
    let described = described(&folder).unwrap();
    // The repeat, typed differently, is read once.
    assert_eq!(described.len(), 7);
    assert_eq!(described[3].id, "d0000-3");
    assert_eq!(described[3].text, "mix number 3");
    ask_labels(&folder).unwrap();
    let requests: Vec<_> = std::fs::read_dir(folder.join("labels/requests"))
        .unwrap()
        .collect();
    assert_eq!(requests.len(), 2);
    let again: Vec<_> = std::fs::read_dir(folder.join("relabels/requests"))
        .unwrap()
        .collect();
    assert_eq!(again.len(), 2);
    let labels: Vec<Value> = (0..6)
        .map(|i| label(json!({ "genres": if i == 2 { json!(["Soul"]) } else { json!([]) } })))
        .collect();
    std::fs::write(
        folder.join("labels/answers/l0000.json"),
        answer(&json!({ "labels": labels })),
    )
    .unwrap();
    let mut again = labels.clone();
    again[2] = label(json!({ "genres": ["Soul", "Jazz"] }));
    again[4] = label(json!({ "asks_history": true, "history": "favourites" }));
    std::fs::write(
        folder.join("relabels/answers/r0000.json"),
        answer(&json!({ "labels": again })),
    )
    .unwrap();
    // A label for the wrong number of descriptions is not read.
    for (stage, id) in [("labels", "l0001"), ("relabels", "r0001")] {
        std::fs::write(
            folder.join(format!("{stage}/answers/{id}.json")),
            answer(&json!({ "labels": [label(json!({})), label(json!({}))] })),
        )
        .unwrap();
    }
    let names = genre_names(&folder).unwrap();
    let (wishes, _) = wishes(&folder, &described, &names).unwrap();
    // The fifth's labels differ on history, so it's dropped.
    assert_eq!(wishes.len(), 5);
    assert!(!wishes.contains_key("d0000-4"));
    assert_eq!(wishes["d0000-2"].wish.genres, [1]);
    assert_eq!(wishes["d0000-2"].unsure, [0]);
    assert!(!wishes.contains_key("d0000-6"));
    std::fs::remove_dir_all(&folder).ok();
}

#[test]
fn each_description_request_says_its_angle_length_and_language() {
    let (angle, length, language) = description_request("d0005", 5);
    assert_eq!(angle, ANGLES[5]);
    assert!(LENGTHS.contains(&length));
    assert!(MIX_LANGUAGES.iter().any(|l| l.code == language.code));
    let english = (0..10_000)
        .filter(|i| description_request(&format!("d{i:04}"), *i).2.code == "en")
        .count();
    assert!((3_200..4_000).contains(&english), "{english}");
}

#[test]
fn two_labels_agree_on_the_genres_both_chose() {
    let w = |genres: Vec<usize>, years, history| Wish {
        genres,
        years,
        length: Length::Any,
        history,
    };
    let agreed = agree(
        w(vec![3, 1, 4], Some((1981, 1985)), History::Any),
        &w(vec![4, 3, 2], Some((1980, 1989)), History::Any),
    )
    .unwrap();
    assert_eq!(agreed.wish.genres, [3, 4]);
    assert_eq!(agreed.wish.years, Some((1981, 1985)));
    assert_eq!(agreed.unsure, [1, 2]);
    assert!(
        agree(
            w(vec![], None, History::Any),
            &w(vec![], Some((1990, 1999)), History::Any)
        )
        .is_none()
    );
    assert!(
        agree(
            w(vec![], None, History::Any),
            &w(vec![], None, History::Favourites)
        )
        .is_none()
    );
}
