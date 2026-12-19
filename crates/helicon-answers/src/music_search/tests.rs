use super::*;

const THIS_YEAR: i64 = 2026;

fn genres() -> Vec<String> {
    [
        "Rock",
        "Art Rock",
        "Jazz",
        "Hip-Hop",
        "Electronic",
        "Classical",
        "Chanson",
    ]
    .map(String::from)
    .to_vec()
}

fn artists() -> Vec<String> {
    ["Daft Punk", "The Beatles", "Rain", "Miles Davis", "Air"]
        .map(String::from)
        .to_vec()
}

/// What the head read: these genres and nothing else.
fn head(genres: &[&str]) -> Asked {
    Asked {
        genres: genres.iter().map(|g| (*g).to_owned()).collect(),
        ..Asked::default()
    }
}

/// The filters for `phrase` when the head read `asked`.
fn read(asked: &Asked, phrase: &str) -> MusicFilters {
    filters(asked, phrase, &genres(), &artists(), THIS_YEAR)
}

fn plain(genres: &[&str], from: Option<i64>, to: Option<i64>) -> MusicFilters {
    MusicFilters {
        genres: genres.iter().map(|g| (*g).to_owned()).collect(),
        from_year: from,
        to_year: to,
        ..MusicFilters::default()
    }
}

#[test]
fn english_phrases_become_filters() {
    let nothing = Asked::default();
    assert_eq!(
        read(&head(&["Electronic"]), "upbeat rock from the nineties"),
        plain(&["Rock"], Some(1990), Some(1999))
    );
    assert_eq!(
        read(&nothing, "jazz and classical from the 60s"),
        plain(&["Jazz", "Classical"], Some(1960), Some(1969))
    );
    assert_eq!(
        read(
            &head(&["Jazz", "Classical", "Art Rock", "Rock"]),
            "something mellow for a rainy evening"
        ),
        plain(&["Jazz", "Classical", "Art Rock"], None, None)
    );
    let liked = read(&nothing, "my favourite hip hop, most played first");
    assert_eq!(
        liked,
        MusicFilters {
            genres: vec!["Hip-Hop".to_owned()],
            liked_only: true,
            ordering: Ordering::MostPlayed,
            ..MusicFilters::default()
        }
    );
    assert_eq!(
        read(&nothing, "shuffle some electronic music since 2015"),
        MusicFilters {
            genres: vec!["Electronic".to_owned()],
            from_year: Some(2015),
            ordering: Ordering::Random,
            ..MusicFilters::default()
        }
    );
    assert_eq!(
        read(&nothing, "what I played recently").ordering,
        Ordering::RecentlyPlayed
    );
    assert_eq!(
        read(&nothing, "the newest jazz").ordering,
        Ordering::NewestFirst
    );
}

#[test]
fn french_phrases_become_filters() {
    let nothing = Asked::default();
    assert_eq!(
        read(&nothing, "du rock des années 80"),
        plain(&["Rock"], Some(1980), Some(1989))
    );
    assert_eq!(
        read(&nothing, "du jazz des années quatre-vingt-dix"),
        plain(&["Jazz"], Some(1990), Some(1999))
    );
    assert_eq!(
        read(&nothing, "mes coups de cœur, au hasard"),
        MusicFilters {
            liked_only: true,
            ordering: Ordering::Random,
            ..MusicFilters::default()
        }
    );
    assert_eq!(
        read(&nothing, "les morceaux de jazz les plus écoutés"),
        MusicFilters {
            genres: vec!["Jazz".to_owned()],
            ordering: Ordering::MostPlayed,
            ..MusicFilters::default()
        }
    );
    assert_eq!(
        read(&nothing, "ce que j'ai écouté récemment").ordering,
        Ordering::RecentlyPlayed
    );
    assert_eq!(
        read(&nothing, "les nouveautés en électronique"),
        MusicFilters {
            genres: vec!["Electronic".to_owned()],
            ordering: Ordering::NewestFirst,
            ..MusicFilters::default()
        }
    );
    assert_eq!(read(&nothing, "du rap français").genres, ["Hip-Hop"]);
    assert_eq!(
        read(&nothing, "de la musique classique").genres,
        ["Classical"]
    );
    assert_eq!(
        read(&nothing, "de la chanson entre 1995 et 2005"),
        plain(&["Chanson"], Some(1995), Some(2005))
    );
    assert_eq!(
        read(&head(&["Classical"]), "quelque chose de calme pour lire"),
        plain(&["Classical"], None, None)
    );
}

#[test]
fn an_artist_named_in_full_is_the_search_term() {
    let guess = head(&["Rock"]);
    let named = read(&guess, "songs by the beatles from the sixties");
    assert_eq!(named.search_term.as_deref(), Some("The Beatles"));
    assert_eq!((named.from_year, named.to_year), (Some(1960), Some(1969)));
    // The head's guess at the genre is left out; a genre said in words isn't.
    assert!(named.genres.is_empty());
    let both = read(&guess, "Miles Davis jazz");
    assert_eq!(both.search_term.as_deref(), Some("Miles Davis"));
    assert_eq!(both.genres, ["Jazz"]);
    assert_eq!(
        read(&guess, "Daft Punk").search_term.as_deref(),
        Some("Daft Punk")
    );
    // A one-word name only when it's all that's asked.
    assert_eq!(read(&guess, "air").search_term.as_deref(), Some("Air"));
    assert_eq!(read(&guess, "songs for the rain").search_term, None);
    assert_eq!(read(&guess, "music in the air").search_term, None);
}

#[test]
fn only_what_can_be_believed_is_kept() {
    let nothing = Asked::default();
    // Years past next year aren't.
    assert_eq!(read(&nothing, "music from 2090").from_year, None);
    // Words that only sound like an order or favourites aren't either.
    let mixed = read(&nothing, "je préfère un mélange de jazz");
    assert!(!mixed.liked_only);
    assert_eq!(mixed.ordering, Ordering::ByName);
    // A genre the library lacks is never named.
    assert!(read(&nothing, "some reggae").genres.is_empty());
    // The head's favourites are the listener's likes.
    let favourites = Asked {
        history: Some(History::Favourites),
        ..Asked::default()
    };
    assert!(read(&favourites, "the good stuff").liked_only);
    // Nothing read is no filter at all, in the order by name.
    assert_eq!(read(&nothing, "hmm"), MusicFilters::default());
}
