//! The text a text encoder reads for a title in the library. Training, the test set and the
//! app all build it here, so the encoder is always shown a title the way it was trained on.

/// A title's text: its name, its genres, its keywords and its description, in that order,
/// each left out when empty. Genres and keywords are joined with commas, the parts with full
/// stops.
pub fn title_text(name: &str, genres: &[String], keywords: &[String], description: &str) -> String {
    let genres = genres.join(", ");
    let keywords = keywords.join(", ");
    [name, genres.as_str(), keywords.as_str(), description]
        .into_iter()
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(". ")
}

#[cfg(test)]
mod tests;
