use crate::words::{comparable, holds};

#[test]
fn words_are_compared_without_case_accents_or_a_leading_article() {
    assert_eq!(comparable("Amélie"), "amelie");
    assert_eq!(comparable("Charlotte's Web"), "charlottes web");
    assert_eq!(comparable("Rock & Roll"), "rock and roll");
    assert_eq!(comparable("Hip-Hop"), "hip hop");
    assert_eq!(comparable("The Beatles"), "beatles");
    // An article alone is kept.
    assert_eq!(comparable("The"), "the");
    assert_eq!(comparable("  "), "");
}

#[test]
fn only_whole_words_are_held() {
    assert!(holds(" upbeat hip hop ", "hip hop"));
    assert!(!holds(" hiphopera ", "hip hop"));
    assert!(!holds(" anything ", ""));
}
