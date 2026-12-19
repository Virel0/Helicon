use serde_json::{Value, json};

use super::*;
use crate::testing::{Folder, tiny_answerer};

fn parsed(answer: &str) -> Value {
    serde_json::from_str(answer).unwrap()
}

#[test]
fn answers_are_the_routes_answers_under_ok() {
    let folder = Folder::new();
    let mut answerer = tiny_answerer(&folder);
    let mix = parsed(&answer(
        &mut answerer,
        r#"{"mix": {"description": "songs since 2010", "genres": ["Jazz"]}}"#,
    ));
    let made = answerer.mix("songs since 2010", &["Jazz".to_owned()]);
    assert_eq!(
        mix,
        json!({ "ok": serde_json::to_value(made.unwrap()).unwrap() })
    );
    let mut keys: Vec<&String> = mix["ok"].as_object().unwrap().keys().collect();
    keys.sort();
    assert_eq!(keys, ["names", "rejected", "rules"]);

    let search = parsed(&answer(
        &mut answerer,
        r#"{"music_search": {"phrase": "my favourite jazz, at random", "genres": ["Jazz"],
            "this_year": 2026}}"#,
    ));
    assert_eq!(
        search,
        json!({ "ok": { "search_term": null, "genres": ["Jazz"], "from_year": null,
            "to_year": null, "liked_only": true, "ordering": "random" } })
    );
}

#[test]
fn what_went_wrong_is_said_by_kind() {
    let folder = Folder::new();
    let mut answerer = tiny_answerer(&folder);
    for request in [
        "not json",
        r#"{"play": {}}"#,
        r#"{"mix": {"description": "jazz"}}"#,
        r#"{"mix": {"description": "jazz", "genres": [], "extra": 1}}"#,
        r#"{"mix": {"description": " ", "genres": []}}"#,
    ] {
        let error = parsed(&answer(&mut answerer, request));
        assert_eq!(error["error"]["kind"], "request", "{request}");
    }
    std::fs::write(folder.path().join("test-encoder-1-tokenizer.json"), b"{}").unwrap();
    let error = parsed(&answer(
        &mut answerer,
        r#"{"mix": {"description": "jazz", "genres": []}}"#,
    ));
    assert_eq!(
        error["error"],
        json!({ "kind": "file", "file": "test-encoder-1-tokenizer.json", "state": "wrong_size",
            "message": "the model file test-encoder-1-tokenizer.json is WrongSize" })
    );
}

#[test]
fn an_answerer_is_made_from_the_servers_listing() {
    let listing = json!({
        "encoder": { "id": "text-encoder-1", "licence": "Apache-2.0", "files": [
            { "name": "text-encoder-1.bpk", "bytes": 1, "sha256": "0f".repeat(32),
              "url": "/api/v1/ai/device/files/text-encoder-1.bpk" },
            { "name": "text-encoder-1-tokenizer.json", "bytes": 1, "sha256": "0f".repeat(32) },
        ] },
        "head": { "id": "mix-rules-1", "files": [
            { "name": "mix-rules-1.bpk", "bytes": 1, "sha256": "0f".repeat(32) },
        ] },
    });
    assert!(answerer("/path/to/models", &listing.to_string()).is_ok());
    let error = answerer("/path/to/models", r#"{"encoder": {}}"#)
        .err()
        .unwrap();
    assert!(matches!(error, Error::Request(_)));
    assert_eq!(parsed(&failed(&error))["error"]["kind"], "request");
    let unknown = json!({ "encoder": { "id": "text-encoder-9", "files": [] },
                          "head": { "id": "mix-rules-1", "files": [] } });
    let error = answerer("/path/to/models", &unknown.to_string())
        .err()
        .unwrap();
    assert_eq!(parsed(&failed(&error))["error"]["kind"], "unknown_model");
}
