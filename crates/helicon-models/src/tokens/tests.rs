use super::*;

/// A Unigram tokenizer over a dozen pieces, with an empty character map:
/// `<s>`=0 `<pad>`=1 `</s>`=2 `<unk>`=3 `▁`=4 `▁a`=5 `▁heist`=6 `▁he`=7 `ist`=8 `▁in`=9
/// `▁space`=10 `a`=11.
const TINY: &str = include_str!("tiny.json");

fn tiny(longest: usize) -> Tokens {
    Tokens::from_bytes(TINY.as_bytes(), longest).unwrap()
}

#[test]
fn words_become_pieces_between_start_and_end() {
    assert_eq!(
        tiny(64).ids("a heist in space").unwrap(),
        [0, 5, 7, 8, 9, 10, 2]
    );
}

#[test]
fn the_pieces_chosen_score_highest_together() {
    // ▁he + ist scores -2, above ▁heist alone at -2.5.
    assert_eq!(tiny(64).ids("heist").unwrap(), [0, 7, 8, 2]);
}

#[test]
fn unknown_characters_in_a_row_are_one_unknown_token() {
    assert_eq!(tiny(64).ids("qq").unwrap(), [0, 4, 3, 2]);
    assert_eq!(tiny(64).ids("qq a").unwrap(), [0, 4, 3, 5, 2]);
}

#[test]
fn spaces_collapse_and_a_leading_space_adds_no_word() {
    let tokens = tiny(64);
    assert_eq!(tokens.ids("a   in").unwrap(), tokens.ids("a in").unwrap());
    assert_eq!(tokens.ids(" a").unwrap(), [0, 5, 2]);
    assert_eq!(tokens.ids("\u{2581}a").unwrap(), [0, 5, 2]);
}

#[test]
fn special_tokens_typed_are_cut_like_any_text() {
    assert_eq!(tiny(64).ids("<s>").unwrap(), [0, 4, 0, 2]);
}

#[test]
fn a_long_text_is_cut_keeping_its_end_token() {
    assert_eq!(tiny(4).ids("a in space").unwrap(), [0, 5, 9, 2]);
    assert_eq!(cut(&[0, 2], 4), [0, 2]);
    assert_eq!(cut(&[], 4), Vec::<u32>::new());
}

#[test]
fn another_pipeline_or_no_room_is_refused() {
    assert!(Tokens::from_bytes(b"{not json", 16).is_err());
    assert!(Tokens::from_bytes(TINY.as_bytes(), 2).is_err());
    for (from, to) in [
        ("\"Unigram\"", "\"WordLevel\""),
        ("\"Metaspace\"", "\"Whitespace\""),
        ("\"byte_fallback\": false", "\"byte_fallback\": true"),
        ("\" {2,}\"", "\" +\""),
        ("\"unk_id\": 3", "\"unk_id\": 99"),
        ("\"TemplateProcessing\"", "\"RobertaProcessing\""),
    ] {
        assert!(TINY.contains(from), "{from}");
        let changed = TINY.replace(from, to);
        assert!(
            Tokens::from_bytes(changed.as_bytes(), 16).is_err(),
            "{from} → {to}"
        );
    }
}

#[test]
fn a_text_that_normalises_to_nothing_is_only_start_and_end() {
    assert_eq!(tiny(64).ids("").unwrap(), [0, 2]);
    assert_eq!(tiny(64).ids(" ").unwrap(), [0, 4, 2]);
}
