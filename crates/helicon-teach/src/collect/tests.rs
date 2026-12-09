use super::*;

fn title(id: &str, name: &str) -> Title {
    Title {
        id: id.to_owned(),
        kind: "film".to_owned(),
        topic: "topic".to_owned(),
        language: "en".to_owned(),
        name: name.to_owned(),
        genres: Vec::new(),
        keywords: Vec::new(),
        description: "description".to_owned(),
    }
}

fn search(finds: &str, text: &str) -> Search {
    Search {
        finds: finds.to_owned(),
        kind: "mood".to_owned(),
        language: "en".to_owned(),
        text: text.to_owned(),
    }
}

/// A unit vector at `angle` radians in the plane: cosines between them are easy to set.
fn at(angle: f32) -> Vec<f32> {
    vec![angle.cos(), angle.sin()]
}

#[test]
fn the_screen_drops_what_is_close_to_the_test_set() {
    let far = at(1.5);
    let titles = vec![
        title("a", "Harbour Lights"),
        title("b", "Ballast"),          // a test title's name
        title("c", "harbour  lights!"), // a repeat
        title("d", "Glasshouse"),       // described like a test title
        title("e", "Night Ferry"),
    ];
    let searches = vec![
        search("a", "cosy film for a foggy night"),
        search("b", "cargo heist"),                 // its title is dropped
        search("a", "Hospital in space"),           // a test search
        search("a", "something near a test one"),   // close to a test search
        search("a", "harbour lights fishing"),      // names its title
        search("a", "Cosy film for a foggy night"), // a repeat
        search("e", "cosy film for a foggy night"), // the same words for another title
    ];
    let vectors = Vectors {
        titles: vec![far.clone(), far.clone(), far.clone(), at(0.1), at(0.5)],
        searches: vec![
            far.clone(),
            far.clone(),
            far.clone(),
            at(0.05),
            far.clone(),
            far.clone(),
            far.clone(),
        ],
        test_titles: vec![at(0.0)],
        test_searches: vec![at(0.0)],
    };
    let test = TestTexts {
        names: ["ballast".to_owned()].into(),
        searches: ["hospital in space".to_owned()].into(),
        shown_titles: vec!["Ballast: a heist".to_owned()],
        shown_searches: vec!["hospital in space".to_owned()],
    };
    let (kept, report) = screen(titles, searches, &vectors, &test);
    let ids: Vec<&str> = kept.titles.iter().map(|t| t.id.as_str()).collect();
    assert_eq!(ids, ["a", "e"]);
    let found: Vec<(&str, &str)> = kept
        .searches
        .iter()
        .map(|s| (s.finds.as_str(), s.text.as_str()))
        .collect();
    assert_eq!(
        found,
        [
            ("a", "cosy film for a foggy night"),
            ("e", "cosy film for a foggy night")
        ]
    );
    assert_eq!(
        report,
        Report {
            same_name: 1,
            repeated_name: 1,
            close_title: 1,
            of_dropped: 1,
            same_search: 1,
            close_search: 1,
            naming: 1,
            repeated_search: 1,
            // cos 1.5 is 0.07; cos 0.5 is 0.88.
            title_nearest: [1, 0, 0, 1, 0],
            search_nearest: [2, 0, 0, 0, 0],
            closest_titles: vec![
                Pair {
                    thousandths: 878,
                    kept: "Night Ferry: description".to_owned(),
                    test: "Ballast: a heist".to_owned(),
                },
                Pair {
                    thousandths: 71,
                    kept: "Harbour Lights: description".to_owned(),
                    test: "Ballast: a heist".to_owned(),
                },
            ],
            closest_searches: vec![
                Pair {
                    thousandths: 71,
                    kept: "cosy film for a foggy night".to_owned(),
                    test: "hospital in space".to_owned(),
                },
                Pair {
                    thousandths: 71,
                    kept: "cosy film for a foggy night".to_owned(),
                    test: "hospital in space".to_owned(),
                },
            ],
        }
    );
}

#[test]
fn a_name_counts_as_whole_words_or_anywhere_without_spaces() {
    assert!(names_title("old harbour lights film", "harbour lights"));
    assert!(!names_title("ballasted ship", "ballast"));
    assert!(names_title("关于灯塔守护者的电影", "灯塔守护者"));
    assert!(!names_title("anything", ""));
}

#[test]
fn normal_keeps_letters_and_digits_only() {
    assert_eq!(normal("  The Lamp: Part 2! "), "the lamp part 2");
    assert_eq!(normal("Ça va—très bien"), "ça va très bien");
}

fn answer(content: &serde_json::Value) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "choices": [{ "finish_reason": "stop", "message": { "content": content.to_string() } }]
    }))
    .unwrap()
}

#[test]
fn each_mood_sorts_its_groups_titles_by_both_answers() {
    use serde_json::json;
    let folder = std::env::temp_dir().join(format!("helicon-teach-moods-{}", std::process::id()));
    stages::ask_topics(&folder).unwrap();
    let topics = json!({ "topics": ["Lighthouse keepers", "Canal boats"] });
    std::fs::write(folder.join("topics/answers/g00.json"), answer(&topics)).unwrap();
    stages::ask_titles(&folder).unwrap();
    let five: Vec<serde_json::Value> = (0..5)
        .map(|i| json!({ "name": format!("Title {i}"), "description": "A story." }))
        .collect();
    for id in ["g00-t00-film", "g00-t00-series", "g00-t01-film"] {
        let path = folder.join(format!("titles/answers/{id}.json"));
        std::fs::write(path, answer(&json!({ "titles": five }))).unwrap();
    }
    stages::ask_moods(&folder).unwrap();
    let (invented, _) = stages::invented(&folder).unwrap();
    // Fifteen titles: one group of twelve a pass, three left over.
    let groups = stages::mood_groups(&invented);
    assert_eq!(groups.len(), 3);
    let group = &groups[0];
    let moods = json!({ "moods": [
        { "text": "something cozy", "fits": [1, 2, 3] },
        { "text": "something scary", "fits": [4, 5] },
    ] });
    let name = format!("{}.json", group.id);
    std::fs::write(folder.join("moods/answers").join(&name), answer(&moods)).unwrap();
    stages::ask_judge(&folder).unwrap();
    let asked: Vec<_> = std::fs::read_dir(folder.join("judge/requests"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(asked, std::slice::from_ref(&name));
    let judged = json!({ "fits": [[2, 3, 7], [4, 13]] });
    std::fs::write(folder.join("judge/answers").join(&name), answer(&judged)).unwrap();
    let (sets, line) = mood_sets(&folder, &invented).unwrap();
    std::fs::remove_dir_all(&folder).unwrap();
    let id = |place: usize| invented[group.titles[place]].id.clone();
    assert_eq!(sets.len(), 2);
    assert_eq!(sets[0].text, "something cozy");
    assert_eq!(sets[0].language, group.language.code);
    assert_eq!(sets[0].fits, [id(1), id(2)]);
    assert_eq!(sets[0].unsure, [id(0), id(6)]);
    assert_eq!(sets[0].not.len(), 8);
    assert!(!sets[0].not.contains(&id(1)) && !sets[0].not.contains(&id(0)));
    assert_eq!(sets[1].fits, [id(3)]);
    assert_eq!(sets[1].unsure, [id(4)]);
    assert!(line.contains("judged: 1 of 1 answered"), "{line}");
}

fn mood(text: &str, fits: &[&str]) -> MoodSet {
    MoodSet {
        language: "en".to_owned(),
        text: text.to_owned(),
        fits: fits.iter().map(|&f| f.to_owned()).collect(),
        unsure: vec!["gone".to_owned(), "c".to_owned()],
        not: vec!["gone".to_owned(), "d".to_owned()],
    }
}

#[test]
fn the_mood_screen_keeps_moods_that_suit_several_titles_in_their_own_words() {
    let mut titles = vec![
        title("a", "Harbour Lights"),
        title("b", "Night Ferry"),
        title("c", "Glasshouse"),
        title("d", "Quiet Lane"),
    ];
    titles[1].description = "A ferry crosses to the lighthouse island.".to_owned();
    // Enough other titles that a word only one uses is rare.
    titles.extend((0..200).map(|i| title(&format!("x{i}"), &format!("Other {i}"))));
    let far = at(1.5);
    let sets = vec![
        mood("something cozy for a rainy day", &["a", "b"]),
        mood("something for one", &["a"]),
        mood("one left after the screen", &["a", "gone"]),
        mood("Hospital in space", &["a", "b"]),
        mood("near a test search", &["a", "b"]),
        mood("cozy like harbour lights", &["a", "b"]),
        mood("calm film about a lighthouse", &["a", "b"]),
        mood("Something cozy for a rainy day!", &["c", "d"]),
        mood("a gentle description", &["c", "d"]),
    ];
    let mut vectors = vec![far.clone(); sets.len()];
    vectors[4] = at(0.05);
    let test = TestTexts {
        names: HashSet::new(),
        searches: ["hospital in space".to_owned()].into(),
        shown_titles: Vec::new(),
        shown_searches: vec!["hospital in space".to_owned()],
    };
    let (kept, report) = screen_moods(sets, &vectors, &[at(0.0)], &titles, &test);
    let texts: Vec<&str> = kept.iter().map(|m| m.text.as_str()).collect();
    // "description" is every title's word, so it tells nothing.
    assert_eq!(
        texts,
        ["something cozy for a rainy day", "a gentle description"]
    );
    assert_eq!(kept[0].unsure, ["c"]);
    assert_eq!(kept[0].not, ["d"]);
    assert_eq!(
        report,
        MoodReport {
            too_few: 2,
            same_search: 1,
            close_search: 1,
            naming: 1,
            telling: 1,
            repeated: 1,
            nearest: [2, 0, 0, 0, 0],
            telling_shown: vec![(
                "calm film about a lighthouse".to_owned(),
                "lighthouse".to_owned()
            )],
        }
    );
}

#[test]
fn a_word_is_rare_by_the_titles_in_its_own_language() {
    let mut titles: Vec<Title> = (0..200)
        .map(|i| title(&format!("x{i}"), &format!("Other {i}")))
        .collect();
    let mut dutch = |id: &str, description: &str| {
        let mut t = title(id, id);
        t.language = "nl".to_owned();
        t.description = description.to_owned();
        titles.push(t);
    };
    // "voor" is in every Dutch title, though in under one title in a hundred overall.
    dutch("a", "Een film voor de hele familie.");
    dutch("b", "Een serie voor de zondag.");
    let rare = rare_words(&titles);
    assert!(!rare["nl"].contains("voor"));
    assert!(rare["nl"].is_empty());
    assert!(rare["en"].is_empty());
}

fn invented(id: &str, language: usize) -> Invented {
    Invented {
        id: id.to_owned(),
        kind: "film",
        topic: "topic".to_owned(),
        language: &crate::prompts::LANGUAGES[language],
        name: format!("Name {id}"),
        description: "A story.".to_owned(),
    }
}

#[test]
fn searches_in_another_language_are_typed_across_in_the_language_asked() {
    use serde_json::json;
    let titles = [invented("t1", 0), invented("t2", 3)];
    let answers: std::collections::BTreeMap<String, serde_json::Value> = [(
        "t2".to_owned(),
        json!({ "short": ["not asked"], "paraphrase": ["one", " "], "detail": ["two"] }),
    )]
    .into();
    let found = across_searches(&titles, &answers);
    let texts: Vec<&str> = found.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(texts, ["one", "two"]);
    let asked = stages::across_language(&titles[1]).code;
    assert_ne!(asked, titles[1].language.code);
    assert!(
        found
            .iter()
            .all(|s| s.finds == "t2" && s.kind == "across" && s.language == asked)
    );
}

#[test]
fn a_title_keeps_only_listed_genres_and_keywords_that_dont_name_it() {
    use serde_json::json;
    let mut titles = [title("t1", "Pearl Street"), title("t2", "Other")];
    titles[1].kind = "series".to_owned();
    let answers: std::collections::BTreeMap<String, serde_json::Value> = [
        (
            "t1".to_owned(),
            json!({
                "genres": ["Crime", "Space Western", "Crime", "Drama", "History", "Music"],
                "keywords": ["Bank Robbery", "pearl street bank", " ", "1920s", "bank robbery"],
            }),
        ),
        (
            "t2".to_owned(),
            json!({ "genres": ["Science Fiction", "Sci-Fi & Fantasy"], "keywords": ["robot"] }),
        ),
    ]
    .into();
    let report = add_facts(&mut titles, &answers);
    assert_eq!(titles[0].genres, ["Crime", "Drama", "History"]);
    assert_eq!(titles[0].keywords, ["bank robbery", "1920s"]);
    assert_eq!(titles[1].genres, ["Sci-Fi & Fantasy"]);
    assert_eq!(titles[1].keywords, ["robot"]);
    assert_eq!(
        report,
        FactsReport {
            titles: 2,
            genres_dropped: 4,
            keywords_dropped: 2,
        }
    );
}
