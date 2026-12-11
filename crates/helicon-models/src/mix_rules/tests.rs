use super::*;

#[test]
fn a_length_wish_becomes_the_nearest_limit_the_head_gives() {
    assert_eq!(Length::nearest(Some(5.0), None), Length::Under(5));
    assert_eq!(Length::nearest(Some(2.5), None), Length::Under(3));
    assert_eq!(Length::nearest(Some(7.0), None), Length::Under(6));
    assert_eq!(Length::nearest(Some(20.0), None), Length::Under(8));
    assert_eq!(Length::nearest(None, Some(9.0)), Length::Over(10));
    assert_eq!(Length::nearest(None, Some(6.0)), Length::Over(5));
    assert_eq!(Length::nearest(Some(4.0), Some(3.0)), Length::Under(4));
    assert_eq!(Length::nearest(None, None), Length::Any);
    for (i, l) in Length::ALL.iter().enumerate() {
        assert_eq!(l.index(), i);
    }
    for (i, h) in History::ALL.iter().enumerate() {
        assert_eq!(h.index(), i);
    }
}

#[test]
fn years_are_read_as_the_decades_they_touch() {
    let d = decades_of(Some((1985, 1995)));
    assert_eq!(d.iter().filter(|x| **x).count(), 2);
    assert!(d[8] && d[9]);
    assert_eq!(years_of(&d), Some((1980, 1999)));
    assert_eq!(
        years_of(&decades_of(Some((1999, 1990)))),
        Some((1990, 1999))
    );
    assert_eq!(years_of(&decades_of(None)), None);
    // Out of range counts as the nearest decade read.
    assert_eq!(
        years_of(&decades_of(Some((1850, 1860)))),
        Some((1900, 1909))
    );
    assert_eq!(
        years_of(&decades_of(Some((2040, 2050)))),
        Some((2020, 2029))
    );
    // A gap between decades chosen is filled: a range has one start and one end.
    let mut gap = [false; DECADES];
    gap[6] = true;
    gap[8] = true;
    assert_eq!(years_of(&gap), Some((1960, 1989)));
}
