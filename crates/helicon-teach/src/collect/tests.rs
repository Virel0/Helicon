use super::*;

fn title(id: &str, name: &str) -> Title {
    Title {
        id: id.to_owned(),
        kind: "film".to_owned(),
        topic: "topic".to_owned(),
        language: "en".to_owned(),
        name: name.to_owned(),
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
