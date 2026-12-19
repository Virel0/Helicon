//! The functions the app calls. Each checks its pointers, reads them into Rust values and hands
//! over to safe code at once, inside a guard that catches any panic, so none crosses into the
//! app. This is the only module of Helicon where unsafe code is allowed.
#![allow(
    unsafe_code,
    reason = "a C interface reads the raw pointers the app gives it"
)]

use std::ffi::{CStr, CString, c_char};

use super::{HeliconAnswerer, answered, guard, locked};

/// The text at `text`: none for a null pointer or text that isn't UTF-8.
///
/// # Safety
///
/// `text` is null or points to a NUL-terminated string left unchanged during the call.
unsafe fn text<'a>(text: *const c_char) -> Option<&'a str> {
    if text.is_null() {
        return None;
    }
    // SAFETY: `text` isn't null, and the caller promises it points to a NUL-terminated string
    // that stays valid and unchanged for the call, which outlasts every use of the reference.
    unsafe { CStr::from_ptr(text) }.to_str().ok()
}

/// The answerer at `answerer`: none for a null pointer.
///
/// # Safety
///
/// `answerer` is null or one [`helicon_answerer_new`] made and not yet freed.
unsafe fn handle<'a>(answerer: *const HeliconAnswerer) -> Option<&'a HeliconAnswerer> {
    // SAFETY: the caller promises null or a live answerer made by `helicon_answerer_new` (from
    // a `Box`, so aligned and initialised) and not freed during the call; `as_ref` maps null to
    // `None`. Only shared references are made: the answerer is behind a mutex.
    unsafe { answerer.as_ref() }
}

/// A new answerer over the model files in `folder`, from `models`, the JSON
/// `{"encoder": {...}, "head": {...}}` with each model as the server lists it. Nothing is read
/// until an answer or [`helicon_load`]. On failure it's null, and `error`, when not null, is
/// set to an error answer the caller gives back with [`helicon_string_free`].
///
/// # Safety
///
/// `folder` and `models` are null or NUL-terminated strings; `error` is null or points to a
/// writable `char *`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn helicon_answerer_new(
    folder: *const c_char,
    models: *const c_char,
    error: *mut *mut c_char,
) -> *mut HeliconAnswerer {
    // SAFETY: the caller promises null or NUL-terminated strings for `folder` and `models`.
    let (folder, models) = unsafe { (text(folder), text(models)) };
    let made = guard(
        || Err(helicon_device::json::failed(&super::stopped())),
        || super::new_answerer(folder, models),
    );
    match made {
        Ok(answerer) => Box::into_raw(Box::new(answerer)),
        Err(why) => {
            if !error.is_null() {
                // SAFETY: `error` isn't null, and the caller promises it points to a writable
                // `char *`; what was there is overwritten, not read or freed, as documented.
                unsafe { error.write(super::owned(why)) };
            }
            std::ptr::null_mut()
        }
    }
}

/// The answer to `request`, a JSON request as `helicon_device::json` reads it:
/// `{"ok": ...}` or `{"error": ...}`. Loads the models if they aren't.
///
/// # Safety
///
/// `answerer` is null or one [`helicon_answerer_new`] made and not yet freed; `request` is null
/// or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn helicon_answer(
    answerer: *const HeliconAnswerer,
    request: *const c_char,
) -> *mut c_char {
    // SAFETY: the caller promises null or a live answerer, and null or a NUL-terminated string.
    let (answerer, request) = unsafe { (handle(answerer), text(request)) };
    answered(|| super::answer(answerer, request))
}

/// Loads the models, every file checked first: `{"ok": null}` or an error answer.
///
/// # Safety
///
/// `answerer` is null or one [`helicon_answerer_new`] made and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn helicon_load(answerer: *const HeliconAnswerer) -> *mut c_char {
    // SAFETY: the caller promises null or a live answerer.
    let answerer = unsafe { handle(answerer) };
    answered(|| super::load(answerer))
}

/// Drops the models, freeing their memory. Nothing happens for a null answerer.
///
/// # Safety
///
/// `answerer` is null or one [`helicon_answerer_new`] made and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn helicon_unload(answerer: *const HeliconAnswerer) {
    // SAFETY: the caller promises null or a live answerer.
    let answerer = unsafe { handle(answerer) };
    guard(
        || (),
        || {
            if let Ok(mut answerer) = locked(answerer) {
                answerer.unload();
            }
        },
    );
}

/// Forgets the genre names' vectors kept. Nothing happens for a null answerer.
///
/// # Safety
///
/// `answerer` is null or one [`helicon_answerer_new`] made and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn helicon_forget_genres(answerer: *const HeliconAnswerer) {
    // SAFETY: the caller promises null or a live answerer.
    let answerer = unsafe { handle(answerer) };
    guard(
        || (),
        || {
            if let Ok(mut answerer) = locked(answerer) {
                answerer.forget_genres();
            }
        },
    );
}

/// How the file `file` (the JSON `{"name", "bytes", "sha256"}`) stands in `folder`, hashed a
/// piece at a time: `{"ok": "ready"}` (or `missing`, `unreadable`, `wrong_size`,
/// `wrong_checksum`), or an error answer. For the app, after a download.
///
/// # Safety
///
/// `folder` and `file` are null or NUL-terminated strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn helicon_check_file(
    folder: *const c_char,
    file: *const c_char,
) -> *mut c_char {
    // SAFETY: the caller promises null or NUL-terminated strings for both.
    let (folder, file) = unsafe { (text(folder), text(file)) };
    answered(|| super::check_file(folder, file))
}

/// Gives back a string this library returned. Nothing happens for null.
///
/// # Safety
///
/// `text` is null or a string this library returned, not yet given back.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn helicon_string_free(text: *mut c_char) {
    if text.is_null() {
        return;
    }
    guard(
        || (),
        || {
            // SAFETY: `text` isn't null, and the caller promises it came from
            // `CString::into_raw` in this library and is given back only once.
            drop(unsafe { CString::from_raw(text) });
        },
    );
}

/// Gives back an answerer, dropping its models. Nothing happens for null.
///
/// # Safety
///
/// `answerer` is null or one [`helicon_answerer_new`] made, not yet freed, and in no call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn helicon_answerer_free(answerer: *mut HeliconAnswerer) {
    if answerer.is_null() {
        return;
    }
    guard(
        || (),
        || {
            // SAFETY: `answerer` isn't null, and the caller promises it came from
            // `Box::into_raw` in `helicon_answerer_new`, is freed only once and is in no other
            // call, so nothing else refers to it.
            drop(unsafe { Box::from_raw(answerer) });
        },
    );
}

/// An answer as the app gets it, given back, for tests.
#[cfg(test)]
pub(crate) fn taken(answer: *mut c_char) -> String {
    assert!(!answer.is_null());
    // SAFETY: not null, and tests pass only strings this library returned, not given back.
    let text = unsafe { CStr::from_ptr(answer) }
        .to_string_lossy()
        .into_owned();
    // SAFETY: as above; given back once, here.
    unsafe { helicon_string_free(answer) };
    text
}
