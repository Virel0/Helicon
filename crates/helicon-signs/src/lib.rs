//! Made-up signs for training the text finder: pictures of invented text drawn on frames of
//! permissively licensed animation, with the exact box of every line. It reads fonts and
//! frames from local folders and writes pictures and labels; it makes no network requests.
//!
//! The parts: [`plane`] (one channel of numbers: blur, grow, sample), [`shape`] (the seeded
//! random numbers, projective transforms, hulls), [`picture`] (three planes from bytes and
//! back), [`glyphs`] (fonts drawn into planes, along a line or down a column), [`text`] (the
//! invented words), [`blocks`] (block compression as video has it), [`files`] (PNG in and
//! out), [`paint`] (styles, laying a sign into a picture, wear) and [`generator`] (whole
//! pictures and their labels from a seed).

pub mod blocks;
pub mod files;
pub mod generator;
pub mod glyphs;
pub mod paint;
pub mod picture;
pub mod plane;
pub mod shape;
pub mod text;
