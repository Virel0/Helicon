//! Requests to the teacher written as files, and its answers read back from files.
//!
//! Helicon's code makes no network requests (`docs/decisions/no-network.md`). Each stage has a
//! folder with `requests/<id>.json`, the body of an OpenAI-style chat completion request, and
//! `answers/<id>.json`, which something outside Helicon fills by posting each request to the
//! teacher and saving its reply under the same name.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

/// How varied the teacher's answers are: enough that a thousand requests don't repeat each
/// other, not so much that the text wanders.
const TEMPERATURE: f64 = 0.8;

/// The share of likeliest next words the teacher picks from.
const TOP_P: f64 = 0.95;

/// One stage of the exchange: its requests and the answers to them.
pub struct Stage {
    requests: PathBuf,
    answers: PathBuf,
}

/// What a stage's answers hold.
pub struct Answers {
    /// Each usable answer by request id, parsed from the JSON the teacher wrote.
    pub usable: BTreeMap<String, Value>,
    /// How many requests there are.
    pub requests: usize,
    /// Requests not answered yet.
    pub missing: usize,
    /// Answers that can't be used, and why.
    pub unusable: Vec<(String, String)>,
}

impl Stage {
    /// The stage called `name` in `folder`.
    pub fn new(folder: &Path, name: &str) -> Self {
        let stage = folder.join(name);
        Self {
            requests: stage.join("requests"),
            answers: stage.join("answers"),
        }
    }

    /// Writes this stage's requests, `(id, body)` each, replacing any written before; answers
    /// already saved are kept.
    pub fn write(&self, requests: &[(String, Value)]) -> Result<(), String> {
        if self.requests.exists() {
            std::fs::remove_dir_all(&self.requests).map_err(|e| self.fail(&self.requests, &e))?;
        }
        std::fs::create_dir_all(&self.requests).map_err(|e| self.fail(&self.requests, &e))?;
        std::fs::create_dir_all(&self.answers).map_err(|e| self.fail(&self.answers, &e))?;
        for (id, body) in requests {
            let path = self.requests.join(format!("{id}.json"));
            let text = serde_json::to_string(body).map_err(|e| e.to_string())?;
            std::fs::write(&path, text).map_err(|e| self.fail(&path, &e))?;
        }
        Ok(())
    }

    /// The answers to this stage's requests.
    pub fn answers(&self) -> Result<Answers, String> {
        let mut found = Answers {
            usable: BTreeMap::new(),
            requests: 0,
            missing: 0,
            unusable: Vec::new(),
        };
        for id in ids_in(&self.requests)? {
            found.requests += 1;
            let path = self.answers.join(format!("{id}.json"));
            let Ok(reply) = std::fs::read(&path) else {
                found.missing += 1;
                continue;
            };
            match content(&reply) {
                Ok(value) => {
                    found.usable.insert(id, value);
                }
                Err(why) => found.unusable.push((id, why)),
            }
        }
        Ok(found)
    }

    fn fail(&self, path: &Path, error: &std::io::Error) -> String {
        format!("{}: {error}", path.display())
    }
}

/// The body of a chat completion request asking for `prompt`, answered as JSON that `schema`
/// describes, in at most `max_tokens` tokens. The seed comes from `id`, so the same request
/// is written the same way every time.
pub fn request(id: &str, prompt: &str, schema: Value, max_tokens: u32) -> Value {
    json!({
        "model": "default",
        "messages": [{ "role": "user", "content": prompt }],
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": max_tokens,
        "seed": seed(id),
        "response_format": {
            "type": "json_schema",
            "json_schema": { "name": "answer", "schema": schema },
        },
    })
}

/// A number from `text` that is the same on every machine and run (64-bit FNV-1a).
pub fn seed(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The JSON the teacher wrote in `reply`, a saved chat completion response, if it finished.
fn content(reply: &[u8]) -> Result<Value, String> {
    let reply: Value = serde_json::from_slice(reply).map_err(|e| format!("not JSON: {e}"))?;
    let choice = reply
        .pointer("/choices/0")
        .ok_or("the reply has no choice")?;
    let finish = choice.get("finish_reason").and_then(Value::as_str);
    if finish != Some("stop") {
        return Err(format!("the answer stopped early: {finish:?}"));
    }
    let text = choice
        .pointer("/message/content")
        .and_then(Value::as_str)
        .ok_or("the reply has no text")?;
    serde_json::from_str(text).map_err(|e| format!("the answer isn't JSON: {e}"))
}

/// The ids of the `.json` files in `folder`, sorted; none if it doesn't exist.
fn ids_in(folder: &Path) -> Result<Vec<String>, String> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Ok(Vec::new());
    };
    let mut ids = Vec::new();
    for entry in entries {
        let name = entry.map_err(|e| e.to_string())?.file_name();
        if let Some(id) = name.to_str().and_then(|n| n.strip_suffix(".json")) {
            ids.push(id.to_owned());
        }
    }
    ids.sort();
    Ok(ids)
}

#[cfg(test)]
mod tests;
