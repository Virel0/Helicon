use helicon_answers::mix::rules;
use helicon_answers::music_search::filters;

use super::*;
use crate::testing::{Folder, model, spec, tiny, tiny_answerer, tiny_models};

fn names(genres: &[&str]) -> Vec<String> {
    genres.iter().map(|g| (*g).to_owned()).collect()
}

/// What the models in `folder` read of `phrase` over `genres`, worked out here from the files
/// themselves.
fn expected(folder: &Folder, phrase: &str, genres: &[String]) -> Asked {
    let device = Device::flex();
    let read = |name: &str| std::fs::read(folder.path().join(name)).unwrap();
    let encoder = tiny().load(read("test-encoder-1.bpk"), &device).unwrap();
    let tokens = Tokens::from_bytes(&read("test-encoder-1-tokenizer.json"), tiny().longest());
    let tokens = tokens.unwrap();
    let mut texts = vec![phrase.to_owned()];
    texts.extend(genres.iter().cloned());
    let ids: Vec<Vec<u32>> = texts.iter().map(|t| tokens.ids(t).unwrap()).collect();
    let vectors = encoder.encode(&ids, &device).unwrap();
    let head = MixRules::load(tiny().hidden_size, read("test-head-1.bpk"), &device).unwrap();
    let library: Vec<&[f32]> = vectors[1..].iter().map(Vec::as_slice).collect();
    let reading = head.read(&vectors[0], &library, &device).unwrap();
    asked(&reading.wish, genres)
}

#[test]
fn answers_are_the_shared_answers_over_the_models_themselves() {
    let folder = Folder::new();
    let mut answerer = tiny_answerer(&folder);
    assert!(!answerer.is_loaded());
    let genres = names(&["Jazz", "Rock", "Soul"]);
    let description = "  a heist in space from the 90s, under 4 minutes ";
    let mix = answerer.mix(description, &genres).unwrap();
    assert!(answerer.is_loaded());
    let trimmed = description.trim();
    let asked = expected(&folder, trimmed, &genres);
    assert_eq!(mix, rules(&asked, trimmed, &genres, |_| Ok(())));
    // The years and the length come from the words.
    let set = mix.rules.unwrap().to_string();
    assert!(set.contains(r#""field":"year""#) && set.contains(r#""value":240000"#));

    let artists = names(&["The Heist Band", "Air"]);
    let found = answerer
        .music_search("jazz since 2010", &genres, &artists, 2026)
        .unwrap();
    let asked = expected(&folder, "jazz since 2010", &genres);
    assert_eq!(
        found,
        filters(&asked, "jazz since 2010", &genres, &artists, 2026)
    );
    assert_eq!(found.genres, ["Jazz"]);
    assert_eq!(found.from_year, Some(2010));
}

#[test]
fn a_genre_named_in_a_mood_is_the_mixs_whatever_the_head_reads() {
    let folder = Folder::new();
    let mut answerer = tiny_answerer(&folder);
    let genres = names(&["Rock", "Soul", "Jazz"]);
    let mix = answerer.mix("calm jazz for a heist", &genres).unwrap();
    // The head's weights are random, so it may ask for a length or history as well.
    let set = mix.rules.unwrap();
    let rules = set["rules"].as_array().unwrap();
    let genre: Vec<_> = rules.iter().filter(|r| r["field"] == "genre").collect();
    assert_eq!(genre.len(), 1);
    assert_eq!(genre[0]["value"], "Jazz");
}

#[test]
fn a_library_with_no_genres_is_still_answered() {
    let folder = Folder::new();
    let mut answerer = tiny_answerer(&folder);
    let mix = answerer.mix("songs since 2010", &[]).unwrap();
    let asked = expected(&folder, "songs since 2010", &[]);
    assert!(asked.genres.is_empty());
    assert_eq!(mix, rules(&asked, "songs since 2010", &[], |_| Ok(())));
}

#[test]
fn every_file_is_checked_before_every_load() {
    let folder = Folder::new();
    let mut answerer = tiny_answerer(&folder);
    answerer.load().unwrap();
    answerer.unload();
    assert!(!answerer.is_loaded());

    // Even the licence: a file swapped for one of the same size is never loaded.
    let licence = folder.path().join("test-head-1-licence.txt");
    std::fs::write(&licence, b"MIT-ish!!!").unwrap();
    let swapped = Error::File {
        name: "test-head-1-licence.txt".to_owned(),
        state: FileState::WrongChecksum,
    };
    assert_eq!(answerer.load(), Err(swapped.clone()));
    assert_eq!(answerer.mix("jazz", &names(&["Jazz"])), Err(swapped));
    assert!(!answerer.is_loaded());

    std::fs::write(&licence, b"Apache-2.0").unwrap();
    std::fs::remove_file(folder.path().join("test-encoder-1.bpk")).unwrap();
    assert_eq!(
        answerer.load(),
        Err(Error::File {
            name: "test-encoder-1.bpk".to_owned(),
            state: FileState::Missing,
        })
    );
}

#[test]
fn weights_that_are_no_model_are_an_error_not_a_panic() {
    let folder = Folder::new();
    let (encoder, mut head) = tiny_models(&folder);
    head.files[0] = folder.write("test-head-1.bpk", b"not a burnpack");
    let mut answerer =
        Answerer::for_tests(folder.path().to_path_buf(), encoder, tiny(), head).unwrap();
    assert!(matches!(answerer.load(), Err(Error::Model(_))));
    assert!(!answerer.is_loaded());
}

#[test]
fn the_genre_names_vectors_are_kept_while_the_models_come_and_go() {
    let folder = Folder::new();
    let mut answerer = tiny_answerer(&folder);
    let genres = names(&["Jazz", "Rock"]);
    let first = answerer.mix("a heist", &genres).unwrap();
    assert_eq!(answerer.genres.len(), 2);
    answerer.unload();
    assert_eq!(answerer.genres.len(), 2);
    // Read again with the vectors kept, the answer is the same.
    assert_eq!(answerer.mix("a heist", &genres).unwrap(), first);
    answerer.forget_genres();
    assert!(answerer.genres.is_empty());
}

#[test]
fn only_a_phrase_that_can_be_answered_is_read() {
    let folder = Folder::new();
    let mut answerer = tiny_answerer(&folder);
    for phrase in ["", "   ", &"a".repeat(MAX_PHRASE + 1)] {
        assert!(matches!(answerer.mix(phrase, &[]), Err(Error::Request(_))));
        assert!(matches!(
            answerer.music_search(phrase, &[], &[], 2026),
            Err(Error::Request(_))
        ));
    }
    // Nothing was loaded for them.
    assert!(!answerer.is_loaded());
    assert!(answerer.mix(&"a".repeat(MAX_PHRASE), &[]).is_ok());
}

#[test]
fn only_known_models_listed_plainly_are_taken() {
    let file = |name: &str| spec(name, name.as_bytes());
    let encoder = model(
        "text-encoder-1",
        vec![
            file("text-encoder-1.bpk"),
            file("text-encoder-1-tokenizer.json"),
        ],
    );
    let head = model("mix-rules-1", vec![file("mix-rules-1.bpk")]);
    assert!(Answerer::new("/path/to/models", encoder.clone(), head.clone()).is_ok());

    let other = model("text-encoder-2", encoder.files.clone());
    assert_eq!(
        Answerer::new("/path/to/models", other, head.clone()).err(),
        Some(Error::UnknownModel("text-encoder-2".to_owned()))
    );
    let other = model("mix-rules-2", head.files.clone());
    assert_eq!(
        Answerer::new("/path/to/models", encoder.clone(), other).err(),
        Some(Error::UnknownModel("mix-rules-2".to_owned()))
    );

    let listing = |encoder: ModelSpec, head: ModelSpec| {
        matches!(
            Answerer::new("/path/to/models", encoder, head),
            Err(Error::Listing(_))
        )
    };
    let no_tokenizer = model("text-encoder-1", vec![file("text-encoder-1.bpk")]);
    assert!(listing(no_tokenizer, head.clone()));
    assert!(listing(encoder.clone(), model("mix-rules-1", Vec::new())));
    let mut outside = head.clone();
    outside.files.push(file("../mix-rules-1-licence.txt"));
    assert!(listing(encoder.clone(), outside));
    let mut unchecked = head.clone();
    unchecked.files[0].sha256 = "not a checksum".to_owned();
    assert!(listing(encoder, unchecked));
}
