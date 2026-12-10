use super::*;

/// A protocol buffer field holding `bytes`.
fn message(number: u64, bytes: &[u8]) -> Vec<u8> {
    let mut out = varint(number << 3 | 2);
    out.extend(varint(bytes.len() as u64));
    out.extend_from_slice(bytes);
    out
}

fn number(number: u64, value: u64) -> Vec<u8> {
    let mut out = varint(number << 3);
    out.extend(varint(value));
    out
}

fn varint(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return out;
        }
        out.push(byte | 0x80);
    }
}

fn piece(text: &str, score: f32, kind: u64) -> Vec<u8> {
    let mut body = message(1, text.as_bytes());
    body.extend(varint(2 << 3 | 5));
    body.extend(score.to_bits().to_le_bytes());
    body.extend(number(3, kind));
    message(1, &body)
}

/// A SentencePiece BPE model with an empty character map, its pieces scored by the order of
/// their merges: `ab` first, then `▁a`, `bc`, `▁ab`, `▁abc`, then single characters.
fn spm(kind: u64) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend(piece("<unk>", 0.0, 2));
    out.extend(piece("<s>", 0.0, 3));
    out.extend(piece("</s>", 0.0, 3));
    for (text, score) in [
        ("ab", 0.0),
        ("\u{2581}a", -1.0),
        ("bc", -2.0),
        ("\u{2581}ab", -3.0),
        ("\u{2581}abc", -4.0),
        ("\u{2581}", -5.0),
        ("a", -6.0),
        ("b", -7.0),
        ("c", -8.0),
    ] {
        out.extend(piece(text, score, 1));
    }
    out.extend(message(2, &number(3, kind)));
    let mut charsmap = vec![0_u8, 4, 0, 0];
    charsmap.extend([0_u8; 1024]);
    let mut normalizer = message(1, b"nmt_nfkc");
    normalizer.extend(message(2, &charsmap));
    for switch in 3..=5 {
        normalizer.extend(number(switch, 1));
    }
    out.extend(message(3, &normalizer));
    out
}

/// The vocabulary: every piece but `bc`, and a character the pieces don't hold.
const VOCAB: &str = r#"{"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "ab": 4, "▁a": 5,
    "▁ab": 6, "▁abc": 7, "▁": 8, "a": 9, "b": 10, "c": 11, "𠮷": 12}"#;

fn text() -> ManyText {
    ManyText::from_files(&spm(2), VOCAB.as_bytes(), 64).unwrap()
}

#[test]
fn pairs_merge_highest_score_first_between_language_and_end() {
    let text = text();
    let en = text.language("en").unwrap();
    // ▁ a b c: `ab` merges first (0), then `▁ab` (-3), then `▁abc` (-4).
    assert_eq!(text.source_ids("abc", "en").unwrap(), [en, 7, 2]);
    // ▁ a b: `ab` first leaves `▁ab`, not `▁a` + `b`.
    assert_eq!(text.source_ids("ab", "en").unwrap(), [en, 6, 2]);
    // `bc` is a piece but not in the vocabulary: unknown.
    assert_eq!(text.source_ids("bc", "en").unwrap(), [en, 8, 3, 2]);
    // Spaces at either end go and runs become one.
    assert_eq!(text.source_ids("  abc   ab ", "en").unwrap(), [en, 7, 6, 2]);
    assert_eq!(text.source_ids("", "en").unwrap(), [en, 2]);
}

#[test]
fn characters_no_piece_holds_join_into_one_run() {
    let text = text();
    let en = text.language("en").unwrap();
    // ▁, then the run 𠮷𠮷 (not in the vocabulary), then ab.
    assert_eq!(text.source_ids("𠮷𠮷ab", "en").unwrap(), [en, 8, 3, 4, 2]);
    // A run the vocabulary holds is looked up as it is.
    assert_eq!(text.source_ids("𠮷", "en").unwrap(), [en, 8, 12, 2]);
    // Special tokens' names are only text.
    let ids = text.source_ids("</s>", "en").unwrap();
    assert_eq!(ids.iter().filter(|&&id| id == 2).count(), 1);
}

#[test]
fn languages_follow_the_vocabulary_in_order() {
    let text = text();
    assert_eq!(text.language("af"), Some(13));
    assert_eq!(text.language("en"), Some(13 + 18));
    assert_eq!(text.language("zu"), Some(13 + 99));
    assert_eq!(text.language("xx"), None);
    assert!(text.source_ids("ab", "xx").is_err());
}

#[test]
fn a_long_text_is_cut_keeping_language_and_end() {
    let text = ManyText::from_files(&spm(2), VOCAB.as_bytes(), 4).unwrap();
    let en = text.language("en").unwrap();
    assert_eq!(text.source_ids("abc abc abc", "en").unwrap(), [en, 7, 7, 2]);
    assert!(ManyText::from_files(&spm(2), VOCAB.as_bytes(), 2).is_err());
}

#[test]
fn tokens_become_text_without_special_or_language_tokens() {
    let text = text();
    let fr = text.language("fr").unwrap();
    assert_eq!(text.text(&[2, fr, 7, 6, 3, 2, 1]), "abc ab");
    assert_eq!(text.text(&[999_999]), "");
}

#[test]
fn a_unigram_model_or_a_broken_vocabulary_is_refused() {
    assert!(ManyText::from_files(&spm(1), VOCAB.as_bytes(), 64).is_err());
    assert!(ManyText::from_files(&spm(2), br#"{"<s>": 0, "</s>": 2}"#, 64).is_err());
    assert!(ManyText::from_files(&spm(2), br#"{"<s>": 0}"#, 64).is_err());
    assert!(ManyText::from_files(b"\xff\xff", VOCAB.as_bytes(), 64).is_err());
}
