use super::*;

#[test]
fn padding_keeps_the_mask_in_the_middle() {
    let mut mask = plane::Plane::new(3, 2);
    mask.data = vec![1.0, 0.0, 0.5, 0.0, 0.25, 0.0];
    let out = padded(&mask, 2.0);
    assert_eq!((out.width, out.height), (7, 6));
    assert_eq!(out.at(2, 2), 1.0);
    assert_eq!(out.at(4, 2), 0.5);
    assert_eq!(out.at(3, 3), 0.25);
    assert_eq!(out.data.iter().sum::<f32>(), 1.75);
}

#[test]
fn a_window_covers_the_size_asked_for() {
    let frame = Picture::from_rgb(&[10, 20, 30].repeat(64 * 27), 64, 27);
    let mut rng = Rng::new(1);
    let out = window(&frame, [32, 18], &mut rng);
    assert_eq!((out.width, out.height), (32, 18));
    assert!(out.to_rgb().chunks(3).all(|p| p == [10, 20, 30]));
}

#[test]
fn the_tally_sorts_lines_as_the_scoring_does() {
    let label = |bbox: [f64; 4], kind: &'static str, text: &str| Label {
        bbox,
        quad: [[0.0; 2]; 4],
        kind,
        text: text.to_owned(),
        vertical: false,
        font: String::new(),
    };
    let labels = Labels {
        width: 960,
        height: 540,
        background: String::new(),
        boxes: vec![
            label([0.0, 0.0, 300.0, 60.0], "text", "ABCDEF"),
            label([0.0, 0.0, 100.0, 90.0], "text", "ドン"),
            label([0.0, 0.0, 20.0, 5.0], "ignore", "x"),
        ],
    };
    let mut tally = Tally::default();
    tally.add(&labels);
    assert_eq!((tally.text, tally.ignored, tally.short), (2, 1, 1));
    assert_eq!(tally.shapes, [1, 0, 1]);
    assert_eq!(tally.sizes, [0, 0, 2]);
}

/// A plane `width` × `height` with ink from `(x, y)` on, `w` × `h`, of `value`.
fn inked_plane(size: [usize; 2], at: [usize; 2], ink: [usize; 2], value: f32) -> plane::Plane {
    let mut p = plane::Plane::new(size[0], size[1]);
    for y in at[1]..at[1] + ink[1] {
        for x in at[0]..at[0] + ink[0] {
            p.data[y * size[0] + x] = value;
        }
    }
    p
}

#[test]
fn a_sign_of_lines_is_one_mask_with_the_lines_under_each_other() {
    // Ink 6 × 2 and 2 × 2, each with empty room round it.
    let first = inked_plane([10, 6], [2, 2], [6, 2], 1.0);
    let second = inked_plane([8, 8], [3, 3], [2, 2], 0.5);
    let out = block(vec![first, second], 3, false, 1);
    assert_eq!((out.width, out.height), (6, 7));
    assert_eq!(out.ink(0.0), Some([0, 0, 6, 7]));
    // The first line on top, the second 3 rows below it, in the middle.
    assert!(out.data[..12].iter().all(|&v| v == 1.0));
    assert!(out.data[12..30].iter().all(|&v| v == 0.0));
    assert_eq!(out.at(2, 5), 0.5);
    assert_eq!(out.at(3, 6), 0.5);
    assert_eq!(out.at(1, 5), 0.0);
    assert_eq!(out.at(4, 5), 0.0);
}

#[test]
fn a_sign_of_columns_starts_on_the_right() {
    // Ink 2 × 6 then 2 × 3, lined up at the top.
    let first = inked_plane([4, 8], [1, 1], [2, 6], 1.0);
    let second = inked_plane([4, 5], [1, 1], [2, 3], 0.5);
    let out = block(vec![first, second], 1, true, 0);
    assert_eq!((out.width, out.height), (5, 6));
    for y in 0..6 {
        assert_eq!(out.at(3, y), 1.0);
        assert_eq!(out.at(4, y), 1.0);
        assert_eq!(out.at(2, y), 0.0);
        let second = if y < 3 { 0.5 } else { 0.0 };
        assert_eq!(out.at(0, y), second);
        assert_eq!(out.at(1, y), second);
    }
}

#[test]
fn a_single_line_is_kept_as_it_is() {
    let line = inked_plane([10, 6], [2, 2], [6, 2], 1.0);
    assert_eq!(block(vec![line.clone()], 3, false, 1), line);
}
