use serde_json::json;

use super::*;

fn reply(finish: &str, content: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "choices": [{ "finish_reason": finish, "message": { "content": content } }]
    }))
    .unwrap()
}

#[test]
fn a_request_asks_for_json_and_nothing_else() {
    let body = request("g03", "List topics.", json!({ "type": "object" }), 500);
    assert_eq!(body["messages"][0]["content"], "List topics.");
    assert_eq!(body["response_format"]["type"], "json_schema");
    assert_eq!(
        body["response_format"]["json_schema"]["schema"]["type"],
        "object"
    );
    assert_eq!(body["max_tokens"], 500);
    // Only these fields: no tools, no web search, nothing that reaches past the teacher.
    let mut fields: Vec<&str> = body
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    fields.sort_unstable();
    assert_eq!(
        fields,
        [
            "max_tokens",
            "messages",
            "model",
            "response_format",
            "seed",
            "temperature",
            "top_p"
        ]
    );
}

#[test]
fn the_same_request_gets_the_same_seed() {
    assert_eq!(seed("g03-t01-film"), seed("g03-t01-film"));
    assert_ne!(seed("g03-t01-film"), seed("g03-t01-series"));
    // FNV-1a's published value for "a", so the seeds don't change between versions.
    assert_eq!(seed("a"), 0xaf63_dc4c_8601_ec8c);
}

#[test]
fn only_a_finished_json_answer_is_usable() {
    assert_eq!(
        content(&reply("stop", r#"{"a": 1}"#)).unwrap(),
        json!({ "a": 1 })
    );
    assert!(content(&reply("length", r#"{"a": 1}"#)).is_err());
    assert!(content(&reply("stop", "not json")).is_err());
    assert!(content(b"{}").is_err());
    assert!(content(b"garbage").is_err());
}

#[test]
fn answers_are_counted_against_the_requests() {
    let folder = std::env::temp_dir().join(format!("helicon-teach-{}", std::process::id()));
    let stage = Stage::new(&folder, "titles");
    let requests = ["a", "b", "c"].map(|id| (id.to_owned(), json!({})));
    stage.write(&requests).unwrap();
    std::fs::write(folder.join("titles/answers/a.json"), reply("stop", "[1]")).unwrap();
    std::fs::write(folder.join("titles/answers/b.json"), reply("length", "[")).unwrap();
    // An answer to a request no longer written isn't counted.
    std::fs::write(folder.join("titles/answers/z.json"), reply("stop", "[2]")).unwrap();
    let answers = stage.answers().unwrap();
    std::fs::remove_dir_all(&folder).unwrap();
    assert_eq!(answers.requests, 3);
    assert_eq!(answers.usable.keys().collect::<Vec<_>>(), ["a"]);
    assert_eq!(answers.unusable.len(), 1);
    assert_eq!(answers.missing, 1);
}
