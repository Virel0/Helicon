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
