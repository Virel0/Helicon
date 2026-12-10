use serde_json::json;

use super::*;

/// Qwen's pattern.
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Byte-level BPE's character for a byte.
fn char_of(byte: u8) -> char {
    unicode_to_byte()
        .into_iter()
        .find(|&(_, b)| b == byte)
        .map(|(c, _)| c)
        .unwrap_or('?')
}

/// A token's byte-level spelling.
fn spelt(text: &str) -> String {
    text.bytes().map(char_of).collect()
}

/// A tokenizer.json with every byte, the given merges (each making a new token, in order)
/// and `<|end|>` as a special token, changed by `edit`.
fn file(merges: &[(&str, &str)], extra: &[&str], edit: impl FnOnce(&mut Value)) -> Vec<u8> {
    let mut vocab = serde_json::Map::new();
    for b in 0..=u8::MAX {
        vocab.insert(char_of(b).to_string(), json!(vocab.len()));
    }
    for (a, b) in merges {
        vocab.insert(spelt(&format!("{a}{b}")), json!(vocab.len()));
    }
    for token in extra {
        vocab.insert(spelt(token), json!(vocab.len()));
    }
    let end = vocab.len();
    let merges: Vec<Value> = merges
        .iter()
        .map(|(a, b)| json!(format!("{} {}", spelt(a), spelt(b))))
        .collect();
    let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
    let mut file = json!({
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": PATTERN}, "behavior": "Isolated", "invert": false},
            byte_level.clone(),
        ]},
        "decoder": byte_level,
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
            "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": vocab, "merges": merges},
        "added_tokens": [{"id": end, "content": "<|end|>", "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true}],
    });
    edit(&mut file);
    serde_json::to_vec(&file).unwrap()
}

fn tokens(bpe: &Bpe, ids: &[u32]) -> Vec<String> {
    ids.iter().map(|&id| bpe.text(&[id])).collect()
}

#[test]
fn merges_apply_in_their_order() {
    // "bc" merges before "ab", so "abc" is a + bc, then abc.
    let bpe = Bpe::from_bytes(&file(&[("b", "c"), ("a", "b"), ("a", "bc")], &[], |_| {})).unwrap();
    assert_eq!(tokens(&bpe, &bpe.ids("abc").unwrap()), ["abc"]);
    assert_eq!(tokens(&bpe, &bpe.ids("abab").unwrap()), ["ab", "ab"]);
    assert_eq!(tokens(&bpe, &bpe.ids("cab").unwrap()), ["c", "ab"]);
}

#[test]
fn a_token_the_merges_never_reach_isnt_used() {
    // "xyz" is in the vocabulary, but no merge makes it.
    let bpe = Bpe::from_bytes(&file(&[("x", "y")], &["xyz"], |_| {})).unwrap();
    assert_eq!(tokens(&bpe, &bpe.ids("xyz").unwrap()), ["xy", "z"]);
}

#[test]
fn text_is_split_into_words_numbers_and_spaces_first() {
    // " b" would merge with "a" if the pattern didn't keep words apart.
    let bpe = Bpe::from_bytes(&file(&[("a", " "), (" ", "b")], &[], |_| {})).unwrap();
    assert_eq!(tokens(&bpe, &bpe.ids("a b").unwrap()), ["a", " b"]);
    assert_eq!(tokens(&bpe, &bpe.ids("12").unwrap()), ["1", "2"]);
    // "t'" merges first, but the pattern keeps "'s" apart from "it".
    let bpe = Bpe::from_bytes(&file(&[("t", "'"), ("i", "t"), ("'", "s")], &[], |_| {})).unwrap();
    assert_eq!(tokens(&bpe, &bpe.ids("it's").unwrap()), ["it", "'s"]);
}

#[test]
fn special_token_names_in_text_are_only_text() {
    let bpe = Bpe::from_bytes(&file(&[], &[], |_| {})).unwrap();
    let end = bpe.special("<|end|>").unwrap();
    let ids = bpe.ids("hi<|end|>").unwrap();
    assert!(!ids.contains(&end));
    assert_eq!(bpe.text(&ids), "hi<|end|>");
    assert_eq!(bpe.text(&[end]), "<|end|>");
    assert_eq!(bpe.special("<|nope|>"), None);
    assert_eq!(bpe.vocab_size(), 257);
}

#[test]
fn text_is_composed_first_and_comes_back_whole() {
    let bpe = Bpe::from_bytes(&file(&[], &[], |_| {})).unwrap();
    assert_eq!(bpe.ids("e\u{301}").unwrap(), bpe.ids("é").unwrap());
    for text in [
        "",
        "Ünïcødé 日本語 😀",
        "  tabs\tand\r\nlines\n\n",
        "\u{0}\u{7f}",
    ] {
        assert_eq!(
            bpe.text(&bpe.ids(text).unwrap()),
            text.nfc().collect::<String>()
        );
    }
    // Half a character's bytes, then ids outside the vocabulary.
    let half = bpe.ids("é").unwrap();
    assert_eq!(bpe.text(&half[..1]), "\u{fffd}");
    assert_eq!(bpe.text(&[9999]), "");
}

#[test]
fn other_kinds_of_tokenizer_are_refused() {
    let refused = |edit: fn(&mut Value)| Bpe::from_bytes(&file(&[], &[], edit)).is_err();
    assert!(refused(|f| f["normalizer"] = json!({"type": "NFKC"})));
    assert!(refused(|f| f["model"]["byte_fallback"] = json!(true)));
    assert!(refused(|f| f["model"]["ignore_merges"] = json!(true)));
    assert!(refused(|f| f["model"]["dropout"] = json!(0.1)));
    assert!(refused(|f| f["model"]["unk_token"] = json!("<unk>")));
    assert!(refused(
        |f| f["model"]["continuing_subword_prefix"] = json!("##")
    ));
    assert!(refused(
        |f| f["pre_tokenizer"]["pretokenizers"][0]["behavior"] = json!("Removed")
    ));
    assert!(refused(
        |f| f["pre_tokenizer"]["pretokenizers"][1]["add_prefix_space"] = json!(true)
    ));
    assert!(refused(|f| f["decoder"] = json!({"type": "Metaspace"})));
    assert!(refused(|f| f["added_tokens"][0]["lstrip"] = json!(true)));
    assert!(refused(|f| f["added_tokens"][0]["id"] = json!(3)));
    assert!(refused(|f| {
        f["model"]["vocab"]
            .as_object_mut()
            .unwrap()
            .remove(&char_of(b'a').to_string());
    }));
    assert!(refused(|f| f["model"]["merges"] = json!(["a"])));
    assert!(Bpe::from_bytes(b"not json").is_err());
}

/// The file made GPT-2's and RoBERTa's way: no normaliser, one byte-level step splitting by
/// GPT-2's pattern, and `<s>` both in the vocabulary and a special token.
fn gpt2(edit: impl FnOnce(&mut Value)) -> Vec<u8> {
    file(&[("a", " "), (" ", "b")], &["<s>"], |f| {
        let start = f["model"]["vocab"][spelt("<s>")].clone();
        f["normalizer"] = Value::Null;
        f["pre_tokenizer"] = json!({"type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": true, "use_regex": true});
        f["decoder"] = json!({"type": "ByteLevel", "add_prefix_space": true,
            "trim_offsets": true, "use_regex": true});
        f["added_tokens"] = json!([{"id": start, "content": "<s>", "single_word": false,
            "lstrip": true, "rstrip": false, "normalized": false, "special": true}]);
        edit(f);
    })
}

#[test]
fn gpt2_files_split_by_its_pattern_without_composing() {
    let bpe = Bpe::from_bytes(&gpt2(|_| {})).unwrap();
    // The space goes with the word after it.
    assert_eq!(tokens(&bpe, &bpe.ids("a b").unwrap()), ["a", " b"]);
    // Nothing composes the text first.
    assert_ne!(bpe.ids("e\u{301}").unwrap(), bpe.ids("é").unwrap());
    assert_eq!(bpe.text(&bpe.ids("e\u{301}").unwrap()), "e\u{301}");
    // The vocabulary's own `<s>` is its special token, and typed text never reaches it.
    let start = bpe.special("<s>").unwrap();
    assert_eq!(bpe.text(&[start]), "<s>");
    assert!(!bpe.ids("<s>").unwrap().contains(&start));
}

#[test]
fn gpt2_files_are_refused_like_any_other() {
    let refused = |edit: fn(&mut Value)| Bpe::from_bytes(&gpt2(edit)).is_err();
    assert!(!refused(|_| {}));
    // A space added before the text, a split by no pattern, another normaliser.
    assert!(refused(
        |f| f["pre_tokenizer"]["add_prefix_space"] = json!(true)
    ));
    assert!(refused(|f| f["pre_tokenizer"]["use_regex"] = json!(false)));
    assert!(refused(|f| f["normalizer"] = json!({"type": "NFKC"})));
    // A special token at another token's id, or with a name no token has, matched loosely.
    assert!(refused(|f| f["added_tokens"][0]["id"] = json!(3)));
    assert!(refused(|f| f["added_tokens"][0]["content"] = json!("<t>")));
}
