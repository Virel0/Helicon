use super::*;

/// A unit vector at `degrees` in a plane.
fn at(degrees: f32) -> [f32; 2] {
    let radians = degrees.to_radians();
    [radians.cos(), radians.sin()]
}

#[test]
fn titles_near_their_history_score_higher() {
    let (seen, near, far) = (at(0.0), at(10.0), at(90.0));
    let history: [&[f32]; 1] = [&seen];
    assert!(score(&near, 1.0, &history) > score(&far, 1.0, &history));
}

#[test]
fn each_of_several_tastes_counts() {
    // Two tastes far apart: a title near either beats one halfway between them.
    let (east, north) = (at(0.0), at(120.0));
    let history: [&[f32]; 2] = [&east, &north];
    let near_east = score(&at(5.0), 1.0, &history);
    let near_north = score(&at(115.0), 1.0, &history);
    let between = score(&at(60.0), 1.0, &history);
    assert!(near_east > between && near_north > between);
}

#[test]
fn more_of_their_history_nearby_scores_higher() {
    let (a, b, c) = (at(0.0), at(2.0), at(90.0));
    let title = at(1.0);
    let two: [&[f32]; 2] = [&a, &b];
    let one: [&[f32]; 2] = [&a, &c];
    assert!(score(&title, 1.0, &two) > score(&title, 1.0, &one));
}

#[test]
fn a_crowded_part_of_the_library_counts_for_less() {
    let (seen, crowded_title, sparse_title) = (at(0.0), at(10.0), at(-10.0));
    // Many library titles around 10°, few around -10°.
    let library: Vec<[f32; 2]> = (0..20)
        .map(|i| at(8.0 + i as f32 * 0.2))
        .chain([at(-10.0), at(90.0)])
        .collect();
    let library: Vec<&[f32]> = library.iter().map(|v| v.as_slice()).collect();
    let history: [&[f32]; 1] = [&seen];
    let crowded = crowding(&crowded_title, &library);
    let sparse = crowding(&sparse_title, &library);
    assert!(crowded > sparse);
    assert!(score(&sparse_title, sparse, &history) > score(&crowded_title, crowded, &history));
}

#[test]
fn closeness_is_one_for_the_same_title_and_falls_away() {
    let a = at(30.0);
    assert!((closeness(&a, &a) - 1.0).abs() < 1e-6);
    assert!(closeness(&a, &at(60.0)) < closeness(&a, &at(40.0)));
    assert_eq!(closeness(&a, &[1.0, 0.0, 0.0]), 0.0);
}

#[test]
fn nothing_to_go_on_scores_lowest() {
    let title = at(0.0);
    assert_eq!(score(&title, 1.0, &[]), f32::NEG_INFINITY);
    let other_width: [&[f32]; 1] = [&[1.0, 0.0, 0.0]];
    assert_eq!(score(&title, 1.0, &other_width), f32::NEG_INFINITY);
    let history: [&[f32]; 1] = [&title];
    assert_eq!(score(&title, 0.0, &history), f32::NEG_INFINITY);
    assert_eq!(score(&title, f32::NAN, &history), f32::NEG_INFINITY);
    assert_eq!(crowding(&title, &[]), 1.0);
}
