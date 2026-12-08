use super::*;

#[test]
fn a_rank_counts_every_title_scoring_as_high_or_higher() {
    let titles = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.6, 0.8]];
    assert_eq!(rank_of(&[1.0, 0.0], &titles, 0), 1);
    assert_eq!(rank_of(&[0.0, 1.0], &titles, 2), 2);
    // A tie counts against the right title.
    assert_eq!(
        rank_of(&[1.0, 0.0], &[vec![1.0, 0.0], vec![1.0, 0.0]], 0),
        2
    );
    assert_eq!(rank_of(&[1.0, 0.0], &titles, 9), usize::MAX);
}
