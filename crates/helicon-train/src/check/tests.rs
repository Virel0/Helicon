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

#[test]
fn a_mood_counts_its_best_title_and_leaves_out_the_unsure_ones() {
    let titles = vec![
        vec![1.0, 0.0],
        vec![0.0, 1.0],
        vec![0.6, 0.8],
        vec![0.8, 0.6],
    ];
    // Title 2 scores 0.8 for this query; title 3 scores 0.6 and title 1 scores 1.
    let query = [0.0, 1.0];
    assert_eq!(rank_among(&query, &titles, &[3], &[]), 3);
    assert_eq!(rank_among(&query, &titles, &[3, 2], &[]), 2);
    assert_eq!(rank_among(&query, &titles, &[3, 2], &[1]), 1);
    assert_eq!(rank_among(&query, &titles, &[9], &[]), usize::MAX);
}
