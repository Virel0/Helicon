#![allow(unsafe_code, reason = "the tests call the C interface as the app does")]

use std::ffi::{CString, c_char};
use std::path::PathBuf;
use std::ptr;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::raw::*;

fn c(text: &str) -> CString {
    CString::new(text).unwrap()
}

fn parsed(answer: *mut c_char) -> Value {
    serde_json::from_str(&taken(answer)).unwrap()
}

/// A folder for one test, removed when dropped.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("helicon-device-ffi-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    /// `bytes` written as `name`, and their listing.
    fn write(&self, name: &str, bytes: &[u8]) -> Value {
        std::fs::write(self.0.join(name), bytes).unwrap();
        let sha256: String = Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        json!({ "name": name, "bytes": bytes.len(), "sha256": sha256 })
    }

    fn c(&self) -> CString {
        c(&self.0.display().to_string())
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn nothing_given_is_an_error_answer_or_nothing_done() {
    // SAFETY: null is allowed for every pointer.
    unsafe {
        let answer = parsed(helicon_answer(ptr::null(), ptr::null()));
        assert_eq!(answer["error"]["kind"], "request");
        assert_eq!(
            parsed(helicon_load(ptr::null()))["error"]["kind"],
            "request"
        );
        let checked = parsed(helicon_check_file(ptr::null(), ptr::null()));
        assert_eq!(checked["error"]["kind"], "request");
        helicon_unload(ptr::null());
        helicon_forget_genres(ptr::null());
        helicon_string_free(ptr::null_mut());
        helicon_answerer_free(ptr::null_mut());
        assert!(helicon_answerer_new(ptr::null(), ptr::null(), ptr::null_mut()).is_null());
        let mut error: *mut c_char = ptr::null_mut();
        assert!(helicon_answerer_new(ptr::null(), ptr::null(), &raw mut error).is_null());
        assert_eq!(parsed(error)["error"]["kind"], "request");
    }
}

#[test]
fn text_that_isnt_utf8_is_refused() {
    let folder = c("/path/to/models");
    let broken = CString::new(vec![b'{', 0xff, 0xfe, b'}']).unwrap();
    let mut error: *mut c_char = ptr::null_mut();
    // SAFETY: NUL-terminated strings and a writable error pointer.
    unsafe {
        assert!(helicon_answerer_new(folder.as_ptr(), broken.as_ptr(), &raw mut error).is_null());
        let error = parsed(error);
        assert_eq!(error["error"]["kind"], "request");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("UTF-8")
        );
        let checked = parsed(helicon_check_file(folder.as_ptr(), broken.as_ptr()));
        assert_eq!(checked["error"]["kind"], "request");
    }
}

#[test]
fn a_listing_that_cant_be_used_says_why() {
    let mut error: *mut c_char = ptr::null_mut();
    let unknown = json!({ "encoder": { "id": "text-encoder-9", "files": [] },
                          "head": { "id": "mix-rules-1", "files": [] } });
    let (folder, models) = (c("/path/to/models"), c(&unknown.to_string()));
    // SAFETY: NUL-terminated strings and a writable error pointer.
    let made = unsafe { helicon_answerer_new(folder.as_ptr(), models.as_ptr(), &raw mut error) };
    assert!(made.is_null());
    assert_eq!(parsed(error)["error"]["kind"], "unknown_model");
}

#[test]
fn files_are_checked_and_answers_come_back_as_json() {
    let folder = Folder::new("answers");
    let encoder = json!({ "id": "text-encoder-1", "files": [
        folder.write("text-encoder-1.bpk", b"not weights"),
        folder.write("text-encoder-1-tokenizer.json", b"{}"),
    ] });
    let head = json!({ "id": "mix-rules-1", "files": [
        folder.write("mix-rules-1.bpk", b"not weights either"),
    ] });
    let models = c(&json!({ "encoder": encoder, "head": head }).to_string());
    let mut error: *mut c_char = ptr::null_mut();
    // SAFETY: NUL-terminated strings and a writable error pointer.
    let answerer =
        unsafe { helicon_answerer_new(folder.c().as_ptr(), models.as_ptr(), &raw mut error) };
    assert!(!answerer.is_null());
    assert!(error.is_null());

    let mix = c(r#"{"mix": {"description": "rainy Sunday jazz", "genres": ["Jazz"]}}"#);
    // SAFETY: a live answerer and NUL-terminated strings; each answer is given back by `parsed`
    // and the answerer once, at the end.
    unsafe {
        // The files are the ones listed, but no model can be made from them.
        assert_eq!(parsed(helicon_load(answerer))["error"]["kind"], "model");
        let answer = parsed(helicon_answer(answerer, mix.as_ptr()));
        assert_eq!(answer["error"]["kind"], "model");
        // A file changed since is never read as a model.
        std::fs::write(folder.0.join("mix-rules-1.bpk"), b"NOT WEIGHTS EITHER").unwrap();
        let answer = parsed(helicon_answer(answerer, mix.as_ptr()));
        assert_eq!(answer["error"]["kind"], "file");
        assert_eq!(answer["error"]["file"], "mix-rules-1.bpk");
        assert_eq!(answer["error"]["state"], "wrong_checksum");
        let empty = c(r#"{"mix": {"description": "", "genres": []}}"#);
        let answer = parsed(helicon_answer(answerer, empty.as_ptr()));
        assert_eq!(answer["error"]["kind"], "request");
        helicon_unload(answerer);
        helicon_forget_genres(answerer);
        helicon_answerer_free(answerer);
    }
}

#[test]
fn a_download_is_checked_a_piece_at_a_time() {
    let folder = Folder::new("check");
    let file = c(&folder.write("mix-rules-1.bpk", b"weights").to_string());
    // SAFETY: NUL-terminated strings; each answer is given back by `parsed`.
    unsafe {
        let checked = parsed(helicon_check_file(folder.c().as_ptr(), file.as_ptr()));
        assert_eq!(checked, json!({ "ok": "ready" }));
        std::fs::write(folder.0.join("mix-rules-1.bpk"), b"WEIGHTS").unwrap();
        let checked = parsed(helicon_check_file(folder.c().as_ptr(), file.as_ptr()));
        assert_eq!(checked, json!({ "ok": "wrong_checksum" }));
        let outside = c(r#"{"name": "../x", "bytes": 1, "sha256": "00"}"#);
        let checked = parsed(helicon_check_file(folder.c().as_ptr(), outside.as_ptr()));
        assert_eq!(checked, json!({ "ok": "missing" }));
        let not_a_file = c("[]");
        let checked = parsed(helicon_check_file(folder.c().as_ptr(), not_a_file.as_ptr()));
        assert_eq!(checked["error"]["kind"], "request");
    }
}

#[test]
fn a_panic_inside_becomes_an_error_answer() {
    let answer = parsed(crate::answered(|| -> String { panic!("inside") }));
    assert_eq!(answer["error"]["kind"], "model");
    assert_eq!(crate::guard(|| 1, || -> i32 { panic!("inside") }), 1);
}

#[test]
fn the_header_declares_every_function() {
    let header = include_str!("../include/helicon_device.h");
    for name in [
        "helicon_answerer_new",
        "helicon_answer",
        "helicon_load",
        "helicon_unload",
        "helicon_forget_genres",
        "helicon_check_file",
        "helicon_string_free",
        "helicon_answerer_free",
    ] {
        assert!(header.contains(&format!("{name}(")), "{name}");
    }
}
