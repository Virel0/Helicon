//! Answers in JSON, for an app that speaks to the library through text (the C interface for
//! Swift uses these). A request is one object naming what's asked:
//!
//! ```json
//! {"mix": {"description": "rainy Sunday jazz", "genres": ["Jazz", "Soul"]}}
//! {"music_search": {"phrase": "upbeat rock from the nineties", "genres": ["Rock"],
//!                   "artists": ["The Beatles"], "this_year": 2026}}
//! ```
//!
//! The answer is `{"ok": …}` holding exactly what the server's route gives (`names`, `rules`
//! and `rejected` for a mix; the filters for a search), so the app decodes one type whichever
//! answered, or `{"error": {"kind", "message"}}`, with the `file` and its `state` for a file
//! that isn't the one the server gave.

use serde::Deserialize;
use serde_json::{Value, json};

use crate::answerer::{Answerer, Error};
use crate::files::ModelSpec;

/// What an app asks.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    /// A mix from a mood.
    Mix {
        description: String,
        genres: Vec<String>,
    },
    /// Music by a sentence.
    MusicSearch {
        phrase: String,
        genres: Vec<String>,
        #[serde(default)]
        artists: Vec<String>,
        this_year: i64,
    },
}

/// The models an answerer is made from, as the server lists them.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Models {
    /// The text encoder.
    encoder: ModelSpec,
    /// The mix-rules head.
    head: ModelSpec,
}

/// An answerer over the models in `folder` that `models` lists:
/// `{"encoder": {"id", "files"}, "head": {"id", "files"}}`, each model as the server's
/// `GET /api/v1/ai/device` lists it (other fields are ignored).
///
/// # Errors
///
/// [`Error::Request`] when `models` isn't that, else as [`Answerer::new`].
pub fn answerer(folder: &str, models: &str) -> Result<Answerer, Error> {
    let models: Models =
        serde_json::from_str(models).map_err(|e| Error::Request(format!("not a listing: {e}")))?;
    Answerer::new(folder, models.encoder, models.head)
}

/// The answer to `request`, in JSON.
pub fn answer(answerer: &mut Answerer, request: &str) -> String {
    let answered = serde_json::from_str::<Request>(request)
        .map_err(|e| Error::Request(format!("not a request: {e}")))
        .and_then(|request| match request {
            Request::Mix {
                description,
                genres,
            } => answerer
                .mix(&description, &genres)
                .and_then(|mix| to_value(&mix)),
            Request::MusicSearch {
                phrase,
                genres,
                artists,
                this_year,
            } => answerer
                .music_search(&phrase, &genres, &artists, this_year)
                .and_then(|filters| to_value(&filters)),
        });
    match answered {
        Ok(value) => json!({ "ok": value }).to_string(),
        Err(error) => failed(&error),
    }
}

/// `error` as the JSON interface gives it.
pub fn failed(error: &Error) -> String {
    let kind = match error {
        Error::UnknownModel(_) => "unknown_model",
        Error::Listing(_) => "listing",
        Error::File { .. } => "file",
        Error::Model(_) => "model",
        Error::Request(_) => "request",
    };
    let mut fields = json!({ "kind": kind, "message": error.to_string() });
    if let (Error::File { name, state }, Some(map)) = (error, fields.as_object_mut()) {
        map.insert("file".to_owned(), Value::from(name.as_str()));
        map.insert(
            "state".to_owned(),
            serde_json::to_value(state).unwrap_or(Value::Null),
        );
    }
    json!({ "error": fields }).to_string()
}

/// `answer` as a JSON value.
fn to_value(answer: &impl serde::Serialize) -> Result<Value, Error> {
    serde_json::to_value(answer).map_err(|e| Error::Model(e.to_string()))
}

#[cfg(test)]
mod tests;
