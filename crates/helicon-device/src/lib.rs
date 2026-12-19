//! Mixes from a mood and music by a sentence, answered on a phone, a tablet or a Linux desktop
//! when the device's server can't be reached (Melete's `docs/ON-DEVICE-AI.md`). It runs the
//! files the server runs, by the same code, and gives the answers the server's routes give.
//!
//! - [`files`]: the model files as the server lists them, checked by size and SHA-256 before
//!   every load; a file that fails is never loaded.
//! - [`Answerer`]: loads the text encoder and the mix-rules head when asked, answers, and drops
//!   them when the app says.
//! - [`json`]: the same answers in JSON, for an app that reads text.
//!
//! The app fetches the files from its own server; this crate has no network code and makes no
//! requests, and it never deletes, moves or writes a file.

#![forbid(unsafe_code)]

mod answerer;
pub mod files;
pub mod json;

pub use answerer::{Answerer, Error, MAX_GENRES, MAX_PHRASE};
pub use helicon_answers::mix::Mix;
pub use helicon_answers::music_search::{MusicFilters, Ordering};

#[cfg(test)]
mod testing;
