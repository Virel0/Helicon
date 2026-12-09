use super::*;

fn list(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

#[test]
fn a_title_with_only_a_name_and_description_reads_as_before() {
    assert_eq!(
        title_text("Ballast", &[], &[], "A pilot robs a freighter."),
        "Ballast. A pilot robs a freighter."
    );
}

#[test]
fn genres_and_keywords_come_between_the_name_and_the_description() {
    assert_eq!(
        title_text(
            "Ballast",
            &list(&["Science Fiction", "Thriller"]),
            &list(&["heist", "jupiter"]),
            "A pilot robs a freighter."
        ),
        "Ballast. Science Fiction, Thriller. heist, jupiter. A pilot robs a freighter."
    );
}

#[test]
fn empty_parts_are_left_out() {
    assert_eq!(
        title_text("Ballast", &[], &list(&["heist"]), " "),
        "Ballast. heist"
    );
}
