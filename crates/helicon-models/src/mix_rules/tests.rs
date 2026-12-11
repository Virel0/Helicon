use burn::tensor::Device;
use serde_json::json;

use super::*;

fn wish(genres: Vec<usize>, years: Option<(i32, i32)>, length: Length, history: History) -> Wish {
    Wish {
        genres,
        years,
        length,
        history,
    }
}

/// A unit vector `width` wide pointing mostly along `axis`, a little along the next.
fn unit(width: usize, axis: usize, lean: f32) -> Vec<f32> {
    let mut v = vec![0.0; width];
    v[axis % width] = 1.0;
    v[(axis + 1) % width] = lean;
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / norm).collect()
}

#[test]
fn a_length_wish_becomes_the_nearest_limit_the_head_gives() {
    assert_eq!(Length::nearest(Some(5.0), None), Length::Under(5));
    assert_eq!(Length::nearest(Some(2.5), None), Length::Under(3));
    assert_eq!(Length::nearest(Some(7.0), None), Length::Under(6));
    assert_eq!(Length::nearest(Some(20.0), None), Length::Under(8));
    assert_eq!(Length::nearest(None, Some(9.0)), Length::Over(10));
    assert_eq!(Length::nearest(None, Some(6.0)), Length::Over(5));
    assert_eq!(Length::nearest(Some(4.0), Some(3.0)), Length::Under(4));
    assert_eq!(Length::nearest(None, None), Length::Any);
    for (i, l) in Length::ALL.iter().enumerate() {
        assert_eq!(l.index(), i);
    }
    for (i, h) in History::ALL.iter().enumerate() {
        assert_eq!(h.index(), i);
    }
}

#[test]
fn years_are_read_as_the_decades_they_touch() {
    let d = decades_of(Some((1985, 1995)));
    assert_eq!(d.iter().filter(|x| **x).count(), 2);
    assert!(d[8] && d[9]);
    assert_eq!(years_of(&d), Some((1980, 1999)));
    assert_eq!(
        years_of(&decades_of(Some((1999, 1990)))),
        Some((1990, 1999))
    );
    assert_eq!(years_of(&decades_of(None)), None);
    // Out of range counts as the nearest decade read.
    assert_eq!(
        years_of(&decades_of(Some((1850, 1860)))),
        Some((1900, 1909))
    );
    assert_eq!(
        years_of(&decades_of(Some((2040, 2050)))),
        Some((2020, 2029))
    );
    // A gap between decades chosen is filled: a range has one start and one end.
    let mut gap = [false; DECADES];
    gap[6] = true;
    gap[8] = true;
    assert_eq!(years_of(&gap), Some((1960, 1989)));
}

#[test]
fn untrained_the_head_ranks_genres_by_likeness() {
    let device = Device::flex();
    let head = MixRules::init(8, &device);
    let phrase = unit(8, 0, 0.0);
    let near = unit(8, 0, 0.5);
    let far = unit(8, 3, 0.0);
    let reading = head.read(&phrase, &[&far, &near], &device).unwrap();
    let p = &reading.genre_probabilities;
    assert_eq!(p.len(), 2);
    assert!(p[1] > p[0], "{p:?}");
    // 10 × likeness − 5: the same vector passes one half, an unrelated one doesn't.
    let same = head.read(&phrase, &[&phrase], &device).unwrap();
    assert!(same.genre_probabilities[0] > 0.99);
    assert_eq!(same.genres.len(), 1);
    assert!(p[0] < 0.01);
}

#[test]
fn thresholds_move_into_the_biases() {
    let device = Device::flex();
    let head = MixRules::init(8, &device);
    let phrase = unit(8, 0, 0.0);
    let genre = unit(8, 0, 2.0);
    let before = head.read(&phrase, &[&genre], &device).unwrap();
    let p = before.genre_probabilities[0];
    assert!(p < 0.5, "{p}");
    // A threshold just under its probability makes it chosen; just over, not.
    let low = MixRules::init(8, &device).with_thresholds(p - 0.05, 0.5);
    assert_eq!(
        low.read(&phrase, &[&genre], &device).unwrap().genres.len(),
        1
    );
    let high = MixRules::init(8, &device).with_thresholds(p + 0.05, 0.5);
    assert!(
        high.read(&phrase, &[&genre], &device)
            .unwrap()
            .genres
            .is_empty()
    );
}

#[test]
fn saved_weights_load_and_give_the_same_reading() {
    let device = Device::flex();
    let head = MixRules::init(8, &device).with_thresholds(0.3, 0.4);
    let path = std::env::temp_dir().join(format!("helicon-mix-{}.bpk", std::process::id()));
    head.save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).ok();
    let loaded = MixRules::load(8, bytes.clone(), &device).unwrap();
    let phrase = unit(8, 2, 0.3);
    let genres = [unit(8, 2, 0.0), unit(8, 5, 0.1)];
    let genres: Vec<&[f32]> = genres.iter().map(Vec::as_slice).collect();
    assert_eq!(
        head.read(&phrase, &genres, &device).unwrap(),
        loaded.read(&phrase, &genres, &device).unwrap()
    );
    assert!(MixRules::load(16, bytes, &device).is_err());
    assert!(MixRules::load(8, b"not a burnpack".to_vec(), &device).is_err());
}

#[test]
fn vectors_of_another_width_are_refused() {
    let device = Device::flex();
    let head = MixRules::init(8, &device);
    let phrase = unit(8, 0, 0.0);
    let narrow = [1.0_f32, 0.0];
    assert!(head.read(&phrase, &[&narrow], &device).is_err());
    let empty: [&[f32]; 0] = [];
    assert!(
        head.read(&phrase, &empty, &device)
            .unwrap()
            .genres
            .is_empty()
    );
}

#[test]
fn readings_choose_what_passes_one_half_likeliest_first() {
    let mut decades = vec![0.1; DECADES];
    decades[8] = 0.9;
    decades[9] = 0.7;
    let length = [0.1, 0.0, 0.0, 0.6, 0.1, 0.0, 0.1, 0.1, 0.0];
    let history = [0.2, 0.1, 0.1, 0.5, 0.1];
    let r = Reading::from_probabilities(&[0.6, 0.2, 0.9, 0.51], &decades, &length, &history);
    assert_eq!(r.genres.iter().map(|g| g.0).collect::<Vec<_>>(), [2, 0, 3]);
    assert_eq!(
        r.wish,
        wish(
            vec![2, 0, 3],
            Some((1980, 1999)),
            Length::Under(5),
            History::NotLately
        )
    );
}

#[test]
fn several_genres_alone_are_any_of_them() {
    let names: Vec<String> = ["Jazz", "Soul", "Bossa Nova"].map(String::from).to_vec();
    let rules = rules(&wish(vec![2, 0], None, Length::Any, History::Any), &names);
    assert_eq!(
        rules,
        json!({ "match": "any", "rules": [
            { "field": "genre", "op": "is", "value": "Bossa Nova" },
            { "field": "genre", "op": "is", "value": "Jazz" },
        ]})
    );
}

#[test]
fn with_other_rules_only_the_likeliest_genre_is_kept() {
    let names: Vec<String> = ["Synthpop", "New Wave"].map(String::from).to_vec();
    let w = wish(
        vec![1, 0],
        Some((1980, 1989)),
        Length::Under(5),
        History::Any,
    );
    assert_eq!(
        rules(&w, &names),
        json!({ "match": "all", "rules": [
            { "field": "genre", "op": "is", "value": "New Wave" },
            { "field": "year", "op": "greaterThan", "value": 1979 },
            { "field": "year", "op": "lessThan", "value": 1990 },
            { "field": "duration_ms", "op": "lessThan", "value": 300_000 },
        ]})
    );
}

#[test]
fn each_history_wish_and_long_songs_have_their_rule() {
    let names: Vec<String> = Vec::new();
    let only =
        |history, length| rules(&wish(vec![], None, length, history), &names)["rules"].clone();
    assert_eq!(
        only(History::Favourites, Length::Any),
        json!([{ "field": "liked", "op": "is", "value": true }])
    );
    assert_eq!(
        only(History::RarelyPlayed, Length::Any),
        json!([{ "field": "play_count", "op": "lessThan", "value": 3 }])
    );
    assert_eq!(
        only(History::NotLately, Length::Any),
        json!([{ "field": "last_played", "op": "notInTheLast", "value": "-6m" }])
    );
    assert_eq!(
        only(History::NeverPlayed, Length::Over(10)),
        json!([
            { "field": "duration_ms", "op": "greaterThan", "value": 600_000 },
            { "field": "play_count", "op": "is", "value": 0 },
        ])
    );
    assert_eq!(
        rules(&wish(vec![], None, Length::Any, History::Any), &names),
        json!({ "match": "all", "rules": [] })
    );
    // A genre the library doesn't have is left out rather than guessed.
    assert_eq!(
        rules(&wish(vec![7], None, Length::Any, History::Any), &names),
        json!({ "match": "all", "rules": [] })
    );
}
