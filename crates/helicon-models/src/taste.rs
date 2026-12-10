//! A person's taste, from the titles they finished or liked: which titles to suggest to them.
//!
//! Each title is scored by how much of what they finished or liked lies close to it, against
//! how crowded its part of the library is. Closeness is the likeness of the titles' vectors
//! from the text encoder, made sharp so that a title near one of several tastes scores well
//! however far it is from the others. Dividing by the crowding keeps a part of the library
//! where every title looks alike, as some kinds of title do to an encoder, from filling the
//! suggestions; what's left is what this person's history holds more of than the library does.
//!
//! Nothing is trained or kept for a person: their history is the taste. A title's crowding
//! depends on the library alone, so it's worked out once for each title and again when the
//! library changes. Titles someone abandoned or skipped aren't counted against: on the
//! synthetic people `helicon-eval taste` measures, counting them made every way of ranking
//! worse.

/// How sharply closeness falls away as titles grow less alike; chosen on the development
/// people of `helicon-eval taste`.
pub const SHARPNESS: f32 = 5.0;

/// How close two unit vectors are: 1 when they're the same, falling sharply as they part.
/// Vectors of different widths aren't close at all.
fn closeness(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let likeness: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    (SHARPNESS * (likeness - 1.0)).exp()
}

/// How crowded the library is around `title`: its mean closeness to the `library`'s titles
/// (all of them, or a few thousand picked at random from a larger library). Vectors are the
/// text encoder's, of unit length. An empty library counts as 1.
pub fn crowding(title: &[f32], library: &[&[f32]]) -> f32 {
    if library.is_empty() {
        return 1.0;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "a library holds far fewer than 2^24 titles"
    )]
    let count = library.len() as f32;
    library
        .iter()
        .map(|other| closeness(title, other))
        .sum::<f32>()
        / count
}

/// How much someone who finished or liked the titles of `history` would want `title`, whose
/// [`crowding`] is `crowded`: higher is better, and only the order matters. With nothing in
/// their history close to it, it scores lowest.
pub fn score(title: &[f32], crowded: f32, history: &[&[f32]]) -> f32 {
    let near: f32 = history.iter().map(|seen| closeness(title, seen)).sum();
    if near <= 0.0 || crowded <= 0.0 || !crowded.is_finite() {
        return f32::NEG_INFINITY;
    }
    near.ln() - crowded.ln()
}

#[cfg(test)]
mod tests;
