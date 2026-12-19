//! A small C interface to `helicon-device`, for an app written in Swift. Every call takes and
//! gives JSON text (`helicon_device::json`), so the app decodes the answers it already decodes
//! from its server. `include/helicon_device.h` declares it.
//!
//! - Every pointer given may be null; a null one is an error answer, or nothing done.
//! - Strings given are NUL-terminated and must be UTF-8; they're only read during the call.
//! - Strings returned are the library's and never null: the caller gives each back with
//!   `helicon_string_free`. An answerer is given back with `helicon_answerer_free`.
//! - An answerer may be used from any thread, one call at a time (calls wait for each other).
//! - Each function catches a panic inside it, so none crosses into the app.
//!
//! This is the only crate of Helicon with unsafe code, and it's all in [`raw`], where the
//! pointers are read (`docs/decisions/unsafe-only-in-ffi.md`). Nothing here fetches anything
//! or writes a file.

use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use helicon_device::files::{FileSpec, check};
use helicon_device::{Answerer, Error, json};
use serde_json::json;

pub mod raw;

/// An answerer, as the app holds it.
pub struct HeliconAnswerer(Mutex<Answerer>);

/// What a panic inside becomes.
fn stopped() -> Error {
    Error::Model("the library stopped unexpectedly".to_owned())
}

/// `f`'s value, or `fallback` if it panicked.
fn guard<T>(fallback: impl FnOnce() -> T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| fallback())
}

/// `text` as a string the app owns until it gives it back. JSON text never holds a NUL, so
/// the fallback is never used.
fn owned(text: String) -> *mut c_char {
    CString::new(text)
        .unwrap_or_else(|_| c"{\"error\":{\"kind\":\"model\",\"message\":\"no answer\"}}".into())
        .into_raw()
}

/// `f`'s JSON answer as a string the app owns, or an error answer if it panicked.
fn answered(f: impl FnOnce() -> String) -> *mut c_char {
    owned(guard(|| json::failed(&stopped()), f))
}

/// What the app gave, as a request error when it was null or not UTF-8.
fn given(text: Option<&str>, what: &str) -> Result<String, Error> {
    text.map(str::to_owned)
        .ok_or_else(|| Error::Request(format!("{what} is missing or isn't UTF-8 text")))
}

/// The answerer the app holds, locked for one call.
fn locked(handle: Option<&HeliconAnswerer>) -> Result<MutexGuard<'_, Answerer>, Error> {
    let handle = handle.ok_or_else(|| Error::Request("no answerer was given".to_owned()))?;
    handle.0.lock().map_err(|_| stopped())
}

/// A new answerer, or the error answer saying why not.
fn new_answerer(folder: Option<&str>, models: Option<&str>) -> Result<HeliconAnswerer, String> {
    let made = given(folder, "the folder").and_then(|folder| {
        let models = given(models, "the models")?;
        json::answerer(&folder, &models)
    });
    made.map(|a| HeliconAnswerer(Mutex::new(a)))
        .map_err(|error| json::failed(&error))
}

/// The answer to a request.
fn answer(handle: Option<&HeliconAnswerer>, request: Option<&str>) -> String {
    match given(request, "the request").and_then(|r| Ok((locked(handle)?, r))) {
        Ok((mut answerer, request)) => json::answer(&mut answerer, &request),
        Err(error) => json::failed(&error),
    }
}

/// Loads the models: `{"ok": null}` or an error answer.
fn load(handle: Option<&HeliconAnswerer>) -> String {
    match locked(handle).and_then(|mut a| a.load()) {
        Ok(()) => json!({ "ok": null }).to_string(),
        Err(error) => json::failed(&error),
    }
}

/// How a file stands: `{"ok": state}` or an error answer.
fn check_file(folder: Option<&str>, file: Option<&str>) -> String {
    let checked = given(folder, "the folder").and_then(|folder| {
        let file: FileSpec = serde_json::from_str(&given(file, "the file")?)
            .map_err(|e| Error::Request(format!("not a file listing: {e}")))?;
        Ok(check(Path::new(&folder), &file))
    });
    match checked {
        Ok(state) => json!({ "ok": state }).to_string(),
        Err(error) => json::failed(&error),
    }
}

#[cfg(test)]
mod tests;
