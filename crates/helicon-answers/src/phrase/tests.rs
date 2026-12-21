use super::*;

#[test]
fn years_are_read_only_with_a_word_saying_how() {
    assert_eq!(years("comedies from the 90s"), (Some(1990), Some(1999)));
    assert_eq!(years("a 1980s thriller"), (Some(1980), Some(1989)));
    assert_eq!(years("'80s and '90s action"), (Some(1980), Some(1999)));
    assert_eq!(years("2000s heists"), (Some(2000), Some(2009)));
    assert_eq!(years("something from the 20s"), (Some(2020), Some(2029)));
    assert_eq!(years("les films des années 70"), (Some(1970), Some(1979)));
    assert_eq!(years("années 1960"), (Some(1960), Some(1969)));
    assert_eq!(years("a film made in 1999"), (Some(1999), Some(1999)));
    assert_eq!(
        years("westerns between 1950 and 1965"),
        (Some(1950), Some(1965))
    );
    assert_eq!(years("entre 2005 et 2001"), (Some(2001), Some(2005)));
    assert_eq!(years("1990-1995 dramas"), (Some(1990), Some(1995)));
    assert_eq!(years("sci-fi after 2010"), (Some(2011), None));
    assert_eq!(years("since 2010"), (Some(2010), None));
    assert_eq!(years("avant 1980"), (None, Some(1979)));
    assert_eq!(
        years("after 1990 but before 2000"),
        (Some(1991), Some(1999))
    );
    // A decade in words.
    assert_eq!(
        years("upbeat rock from the nineties"),
        (Some(1990), Some(1999))
    );
    assert_eq!(years("Sixties soul"), (Some(1960), Some(1969)));
    assert_eq!(years("eighties and nineties pop"), (Some(1980), Some(1999)));
    assert_eq!(years("noughties indie"), (Some(2000), Some(2009)));
    assert_eq!(
        years("du jazz des années quatre-vingt-dix"),
        (Some(1990), Some(1999))
    );
    assert_eq!(years("les années soixante-dix"), (Some(1970), Some(1979)));
    assert_eq!(years("années soixante"), (Some(1960), Some(1969)));
    assert_eq!(years("les années quatre-vingts"), (Some(1980), Some(1989)));
    assert_eq!(years("années cinquante"), (Some(1950), Some(1959)));
    // Twenties is as often an age.
    assert_eq!(years("songs for my twenties"), (None, None));
    // A year alone is a title's as often as not.
    assert_eq!(years("like 2001 a space odyssey"), (None, None));
    assert_eq!(years("blade runner 2049"), (None, None));
    assert_eq!(years("100s of dogs"), (None, None));
    assert_eq!(years("a heist in space"), (None, None));
}

#[test]
fn running_times_say_how_long_at_most_or_at_least() {
    assert_eq!(minutes("comedies under two hours"), (None, Some(120)));
    assert_eq!(minutes("less than 90 minutes"), (None, Some(90)));
    assert_eq!(minutes("under an hour and a half"), (None, Some(90)));
    assert_eq!(minutes("max 1h30"), (None, Some(90)));
    assert_eq!(minutes("under 1.5 hours"), (None, Some(90)));
    assert_eq!(minutes("over 3 hours"), (Some(180), None));
    assert_eq!(minutes("at least 100 min"), (Some(100), None));
    assert_eq!(minutes("moins de deux heures"), (None, Some(120)));
    assert_eq!(minutes("moins d'une heure et demie"), (None, Some(90)));
    assert_eq!(minutes("plus de 2h"), (Some(120), None));
    assert_eq!(minutes("pas plus de 100 minutes"), (None, Some(100)));
    assert_eq!(
        minutes("at least 90 minutes and under 2 hours"),
        (Some(90), Some(120))
    );
    // Saying what's too long is saying how long at most.
    assert_eq!(minutes("nothing over 5 minutes"), (None, Some(5)));
    assert_eq!(minutes("not over two hours"), (None, Some(120)));
    assert_eq!(minutes("no longer than 90 minutes"), (None, Some(90)));
    assert_eq!(minutes("pas plus de 6 minutes"), (None, Some(6)));
    assert_eq!(minutes("longer than 2 hours"), (Some(120), None));
    assert_eq!(minutes("over a heist"), (None, None));
    assert_eq!(minutes("a two hour heist"), (None, None));
}

#[test]
fn genres_are_the_librarys_named_in_any_form() {
    let known: Vec<String> = [
        "Comedy",
        "Science Fiction",
        "Animation",
        "Documentary",
        "Family",
        "Drama",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(genres("90s comedies", &known), ["Comedy"]);
    assert_eq!(
        genres("a sci-fi comedy", &known),
        ["Comedy", "Science Fiction"]
    );
    assert_eq!(
        genres("animated documentaries", &known),
        ["Animation", "Documentary"]
    );
    assert_eq!(genres("a family drama", &known), ["Family", "Drama"]);
    assert!(genres("a heist in space", &known).is_empty());
    // Not inside other words.
    assert!(genres("dramatic heists", &known).is_empty());
}

#[test]
fn a_genre_named_is_the_whole_name_and_never_an_everyday_word() {
    let known: Vec<String> = [
        "Rock",
        "Pop",
        "Indie Rock",
        "J-Pop",
        "House",
        "Country",
        "Rap",
    ]
    .into_iter()
    .chain(["Hip-Hop", "Deep House"])
    .map(String::from)
    .collect();
    let named = |phrase: &str| named_genres(phrase, &known);
    assert_eq!(named("reggae for the beach"), Vec::<String>::new());
    assert_eq!(named("indie rock for a rainy walk"), ["Indie Rock"]);
    assert_eq!(named("rock and indie rock"), ["Rock", "Indie Rock"]);
    assert_eq!(named("J-Pop for the train"), ["J-Pop"]);
    // Two names written the same way are both meant.
    assert_eq!(named("old school rap"), ["Rap", "Hip-Hop"]);
    // An everyday word pointed at is the word; the same word alone is the genre.
    assert!(named("cleaning the house on a Saturday").is_empty());
    assert!(named("a drive through the country").is_empty());
    assert_eq!(named("house for a party"), ["House"]);
    assert_eq!(named("cleaning the house to deep house"), ["Deep House"]);
    assert_eq!(named("a country mix"), ["Country"]);
    assert!(named_genres("jazz", &[]).is_empty());
}

#[test]
fn every_pattern_is_valid() {
    for pattern in [
        &BETWEEN, &BEFORE, &UNTIL, &AFTER, &SINCE, &IN, &DECADE, &SPELLED, &LENGTH,
    ] {
        assert!(pattern.is_some());
    }
}
