use helicon_models::mix_rules::SetGenre;

use super::*;

fn described(
    genres: Vec<usize>,
    years: Option<(i32, i32)>,
    length: Length,
    history: History,
) -> SetDescription {
    SetDescription {
        id: String::new(),
        language: "en".to_owned(),
        text: String::new(),
        held_back: true,
        wish: Wish {
            genres,
            years,
            length,
            history,
        },
        unsure: Vec::new(),
        vector: Vec::new(),
    }
}

#[test]
fn years_are_found_in_decades_and_years_in_several_languages() {
    assert_eq!(keyword_years("late-night 80s synth"), Some((1980, 1989)));
    assert_eq!(keyword_years("'90s and 2000s hits"), Some((1990, 2009)));
    assert_eq!(keyword_years("chanson des années 60"), Some((1960, 1969)));
    assert_eq!(keyword_years("80er Jahre Party"), Some((1980, 1989)));
    assert_eq!(keyword_years("70年代のフォーク"), Some((1970, 1979)));
    assert_eq!(keyword_years("songs from 1994 to 1997"), Some((1994, 1997)));
    assert_eq!(keyword_years("the 1970s"), Some((1970, 1979)));
    assert_eq!(keyword_years("top 40 songs, 3 hours"), None);
    assert_eq!(keyword_years("rainy sunday jazz"), None);
}

#[test]
fn a_number_of_minutes_is_a_most_unless_it_says_at_least() {
    assert_eq!(keyword_length("nothing over 5 minutes"), Length::Under(5));
    assert_eq!(
        keyword_length("minimal techno under 4 min"),
        Length::Under(4)
    );
    assert_eq!(keyword_length("at least 8 minutes each"), Length::Over(7));
    assert_eq!(
        keyword_length("morceaux de plus de 10 minutes"),
        Length::Over(10)
    );
    assert_eq!(keyword_length("3分以内の曲"), Length::Under(3));
    assert_eq!(keyword_length("minimal techno for focus"), Length::Any);
}

#[test]
fn history_wishes_are_found_by_their_words() {
    assert_eq!(keyword_history("my favourite songs"), History::Favourites);
    assert_eq!(
        keyword_history("stuff I rarely play"),
        History::RarelyPlayed
    );
    assert_eq!(
        keyword_history("songs I haven't heard in ages"),
        History::NotLately
    );
    assert_eq!(
        keyword_history("music I've never heard"),
        History::NeverPlayed
    );
    assert_eq!(keyword_history("musique à découvrir"), History::NeverPlayed);
    assert_eq!(keyword_history("rainy day jazz"), History::Any);
}

#[test]
fn the_best_threshold_lies_between_the_scores_it_parts() {
    let mut pairs = vec![(0.9, true), (0.8, true), (0.7, false), (0.2, false)];
    let t = best_threshold(&mut pairs);
    assert!(t > 0.7 && t < 0.8, "{t}");
    let mut pairs = vec![(0.9, true), (0.8, false), (0.7, true), (0.2, false)];
    let t = best_threshold(&mut pairs);
    assert!(t > 0.2 && t < 0.7, "{t}");
}

#[test]
fn scores_count_genres_by_group_and_every_other_output() {
    let held = [
        described(
            vec![0, 2],
            Some((1985, 1987)),
            Length::Under(5),
            History::Any,
        ),
        described(vec![1], None, Length::Any, History::Favourites),
    ];
    let held: Vec<&SetDescription> = held.iter().collect();
    let reads = [
        Read {
            scores: vec![0.9, 0.1, 0.2, 0.8],
            wish: Wish {
                genres: vec![0, 3],
                years: Some((1980, 1989)),
                length: Length::Under(4),
                history: History::Any,
            },
        },
        Read {
            scores: vec![0.1, 0.9, 0.0, 0.0],
            wish: Wish {
                genres: vec![1],
                years: Some((1990, 1999)),
                length: Length::Any,
                history: History::NotLately,
            },
        },
    ];
    let reads: Vec<&Read> = reads.iter().collect();
    let seen = [true, true, false, true];
    let s = Scores::of(&held, &reads, &seen);
    // Seen: chose 0, 3 and 1; 0 and 1 fit.
    assert!((s.precision - 2.0 / 3.0).abs() < 1e-6);
    assert!((s.recall - 1.0).abs() < 1e-6);
    assert!((s.f1 - 0.8).abs() < 1e-6);
    assert!((s.years_exact - 0.5).abs() < 1e-6);
    assert!((s.years_overlap - 1.0).abs() < 1e-6);
    assert!(s.years_none.abs() < 1e-6);
    assert!((s.length - 0.5).abs() < 1e-6);
    assert!((s.length_kind - 1.0).abs() < 1e-6);
    assert!((s.history - 0.5).abs() < 1e-6);
    // Only the first asks for a length, and gets the wrong one; only the second asks for a
    // history wish, and gets the wrong one.
    assert!(s.length_asked.abs() < 1e-6);
    assert!(s.history_asked.abs() < 1e-6);
    let unseen = Scores::of(&held, &reads, &[false, false, true, false]);
    // Genre 2 fits the first and wasn't chosen, but is among its five likeliest.
    assert!(unseen.recall.abs() < 1e-6);
    assert!((unseen.recall_top - 1.0).abs() < 1e-6);
    assert!(unseen.precision.is_nan());
}

#[test]
fn the_plain_threshold_is_set_on_trained_genres_only() {
    let set = MixSet {
        genres: vec![
            SetGenre {
                name: "a".into(),
                held_back: false,
                vector: vec![1.0, 0.0],
            },
            SetGenre {
                name: "b".into(),
                held_back: true,
                vector: vec![0.0, 1.0],
            },
        ],
        descriptions: Vec::new(),
    };
    let mut d = described(vec![0], None, Length::Any, History::Any);
    d.vector = vec![0.8, 0.6];
    let mut e = described(vec![1], None, Length::Any, History::Any);
    e.vector = vec![0.6, 0.8];
    // Only genre a counts: fits d at 0.8, not e at 0.6.
    let t = plain_threshold(&set, &[&d, &e]);
    assert!(t > 0.6 && t < 0.8, "{t}");
}

#[test]
fn a_genre_only_one_label_chose_is_not_counted() {
    let mut d = described(vec![0], None, Length::Any, History::Any);
    d.unsure = vec![1];
    let read = Read {
        scores: vec![0.5, 0.9, 0.1, 0.0, 0.0, 0.0, 0.0],
        wish: Wish {
            genres: vec![1, 0],
            years: None,
            length: Length::Any,
            history: History::Any,
        },
    };
    let s = Scores::of(&[&d], &[&read], &[true; 7]);
    assert!((s.precision - 1.0).abs() < 1e-6);
    assert!((s.recall - 1.0).abs() < 1e-6);
    // Without it, six genres are left to rank, and the one that fits is first.
    assert!((s.recall_top - 1.0).abs() < 1e-6);
}

#[test]
fn keywords_found_win_over_the_head() {
    let read = |years, length, history| Read {
        scores: vec![0.3],
        wish: Wish {
            genres: vec![0],
            years,
            length,
            history,
        },
    };
    let head = read(Some((1990, 1999)), Length::Under(4), History::Favourites);
    let rules = read(Some((1980, 1989)), Length::Any, History::Any);
    let both = with_keywords(&head, &rules);
    assert_eq!(both.wish.years, Some((1980, 1989)));
    assert_eq!(both.wish.length, Length::Under(4));
    assert_eq!(both.wish.history, History::Favourites);
    assert_eq!(both.wish.genres, [0]);
    let none = with_keywords(
        &read(None, Length::Any, History::Any),
        &read(None, Length::Over(7), History::NeverPlayed),
    );
    assert_eq!(none.wish.length, Length::Over(7));
    assert_eq!(none.wish.history, History::NeverPlayed);
}
