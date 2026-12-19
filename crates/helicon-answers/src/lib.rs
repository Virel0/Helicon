//! What Melete and the apps answer from what was read of a phrase, by the same code on a server
//! and on a device, so the two answers are the same. Plain rules over the words, and the
//! mix-rules head's reading named from a library's genres; no model is run here, nothing is
//! fetched and nothing is printed.
//!
//! - [`phrase`]: the years, a length and genres a phrase names.
//! - [`mix`]: a mix from a mood, as smart-playlist rules.
//! - [`music_search`]: music by a sentence, as filters.

#![forbid(unsafe_code)]

pub mod mix;
pub mod music_search;
pub mod phrase;
mod words;

#[cfg(test)]
mod tests;
