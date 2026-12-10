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

/// A SentencePiece model as OPUS-MT publishes them, with an empty character map: `<unk>`=0
/// `<s>`=1 `</s>`=2 `▁a`=3 `▁he`=4 `ist`=5 `▁heist`=6 `▁in`=7 `▁space`=8 `▁only`=9.
fn spm() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend(piece("<unk>", 0.0, 2));
    out.extend(piece("<s>", 0.0, 3));
    out.extend(piece("</s>", 0.0, 3));
    for (text, score) in [
        ("\u{2581}a", -1.0),
        ("\u{2581}he", -1.0),
        ("ist", -1.0),
        ("\u{2581}heist", -2.5),
        ("\u{2581}in", -1.0),
        ("\u{2581}space", -1.0),
        ("\u{2581}only", -1.0),
    ] {
        out.extend(piece(text, score, 1));
    }
    out.extend(message(2, &number(3, 1)));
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

/// The shared vocabulary: the source's pieces but `▁only`, a target piece, and an unknown
/// character it happens to hold.
const VOCAB: &str = r#"{"</s>": 0, "<unk>": 1, "▁a": 2, "▁he": 3, "ist": 4, "▁heist": 5,
    "▁in": 6, "▁space": 7, "▁le": 8, "𠮷": 9, "<pad>": 10}"#;

fn text(longest: usize) -> Text {
    Text::from_files(&spm(), VOCAB.as_bytes(), longest).unwrap()
}

#[test]
fn pieces_become_the_shared_vocabularys_ids_then_the_end() {
    let text = text(64);
    // ▁he + ist scores -2, above ▁heist alone at -2.5.
    assert_eq!(text.source_ids("a heist in space"), [2, 3, 4, 6, 7, 0]);
    assert_eq!((text.pad(), text.end(), text.vocab_size()), (10, 0, 11));
}

#[test]
fn a_piece_the_vocabulary_lacks_is_unknown_and_an_unknown_run_is_looked_up() {
    let text = text(64);
    assert_eq!(text.source_ids("only"), [1, 0]);
    // `▁qq` is no piece and holds none: one unknown run, not in the vocabulary either.
    assert_eq!(text.source_ids("a qq"), [2, 1, 0]);
    // `𠮷` is no source piece, but the vocabulary holds it.
    assert_eq!(text.source_ids("a𠮷"), [2, 9, 0]);
}

#[test]
fn spaces_at_either_end_and_in_runs_go() {
    let text = text(64);
    assert_eq!(text.source_ids("  a   in  "), text.source_ids("a in"));
    assert_eq!(text.source_ids(""), [0]);
    assert_eq!(text.source_ids("   "), [0]);
}

#[test]
fn a_long_text_is_cut_keeping_the_end() {
    assert_eq!(text(3).source_ids("a in space a"), [2, 6, 0]);
}

#[test]
fn tokens_become_text_without_the_special_ones() {
    let text = text(64);
    assert_eq!(text.text(&[3, 4, 6, 8, 0]), "heist in le");
    assert_eq!(text.text(&[10, 2, 1, 7, 99, 0, 6]), "a space in");
    assert_eq!(text.text(&[]), "");
}

#[test]
fn a_damaged_or_other_model_is_an_error_not_a_panic() {
    let whole = spm();
    for cut in [1, 2, 7, 40, whole.len() - 3] {
        assert!(
            Text::from_files(&whole[..cut], VOCAB.as_bytes(), 64).is_err(),
            "{cut}"
        );
    }
    let mut bpe = whole.clone();
    bpe.extend(message(2, &number(3, 2)));
    assert!(Text::from_files(&bpe, VOCAB.as_bytes(), 64).is_err());
    let gaps = r#"{"</s>": 0, "<unk>": 1, "<pad>": 5}"#;
    assert!(Text::from_files(&whole, gaps.as_bytes(), 64).is_err());
    let no_pad = r#"{"</s>": 0, "<unk>": 1}"#;
    assert!(Text::from_files(&whole, no_pad.as_bytes(), 64).is_err());
    assert!(Text::from_files(&whole, b"not json", 64).is_err());
}
