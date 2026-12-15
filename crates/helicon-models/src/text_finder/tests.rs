use super::*;

#[test]
fn pictures_are_read_at_most_960_wide_in_multiples_of_32() {
    assert_eq!(TextFinder::input_size(1920, 1080), (960, 544));
    assert_eq!(TextFinder::input_size(640, 360), (640, 352));
    // 22.5 and 12.66 multiples round to 22 and 13, as Python's round() does.
    assert_eq!(TextFinder::input_size(720, 405), (704, 416));
    assert_eq!(TextFinder::input_size(10, 10), (32, 32));
}

#[test]
fn small_pictures_are_padded_with_black() {
    let (pixels, width, height) = padded(&[9; 2 * 3 * 3], 2, 3).unwrap();
    assert_eq!((width, height), (32, 32));
    assert_eq!(pixels.len(), 32 * 32 * 3);
    assert_eq!(pixels.get(..6), Some(&[9; 6][..]));
    assert_eq!(pixels.get(6..9), Some(&[0; 3][..]));
    assert_eq!(pixels.get(96..102), Some(&[9; 6][..]));
    assert!(padded(&[0; 5], 2, 1).is_err());
}

#[test]
fn the_map_is_as_big_as_the_picture_as_read() {
    let device = Device::flex();
    let finder = TextFinder::init(&device);
    let picture = TextFinder::prepare(&[128; 70 * 40 * 3], 70, 40, &device).unwrap();
    assert_eq!(picture.dims(), [1, 3, 32, 64]);
    let map = finder.probabilities(picture);
    assert_eq!(map.dims(), [1, 1, 32, 64]);
}

#[test]
fn boxes_match_the_publishers_post_processing() {
    // A 40 × 30 map with a strong patch and a weaker one, read from an 80 × 60 picture. The
    // publisher's DBPostProcess gives these boxes and scores for it, without its dilation.
    let (width, height) = (40, 30);
    let mut map = vec![0.0_f32; width * height];
    for (y, row) in map.chunks_mut(width).enumerate() {
        for (x, v) in row.iter_mut().enumerate() {
            if (8..18).contains(&y) && (10..30).contains(&x) {
                *v = 0.9;
            } else if (22..27).contains(&y) && (3..9).contains(&x) {
                *v = 0.5;
            }
        }
    }
    let settings = Settings {
        dilation: false,
        ..Settings::default()
    };
    let found = boxes::boxes(&map, (width, height), (80, 60), &settings);
    let corners: Vec<[[i32; 2]; 4]> = found.iter().map(|f| f.corners).collect();
    assert_eq!(
        corners,
        [
            [[2, 40], [20, 40], [20, 56], [2, 56]],
            [[12, 8], [66, 8], [66, 42], [12, 42]],
        ]
    );
    let scores: Vec<f64> = found.iter().map(|f| f.score).collect();
    assert_eq!(scores, [0.5, f64::from(0.9_f32)]);
}

#[test]
fn an_empty_map_has_no_boxes() {
    let map = vec![0.0_f32; 64 * 32];
    assert!(boxes::boxes(&map, (64, 32), (64, 32), &Settings::default()).is_empty());
}

/// The 40 × 30 map of the test above: a strong patch and a weaker one.
fn two_patches() -> Vec<f32> {
    let width = 40;
    let mut map = vec![0.0_f32; width * 30];
    for (y, row) in map.chunks_mut(width).enumerate() {
        for (x, v) in row.iter_mut().enumerate() {
            if (8..18).contains(&y) && (10..30).contains(&x) {
                *v = 0.9;
            } else if (22..27).contains(&y) && (3..9).contains(&x) {
                *v = 0.5;
            }
        }
    }
    map
}

#[test]
fn boxes_match_the_publishers_post_processing_with_its_dilation() {
    // The publisher's DBPostProcess with `use_dilation` gives this box and score for the map
    // above: the strong patch grows by a point, and the weak one's mean falls under the box
    // threshold.
    let found = boxes::boxes(&two_patches(), (40, 30), (80, 60), &Settings::default());
    let corners: Vec<[[i32; 2]; 4]> = found.iter().map(|f| f.corners).collect();
    assert_eq!(corners, [[[10, 6], [70, 6], [70, 46], [10, 46]]]);
    let scores: Vec<f64> = found.iter().map(|f| f.score).collect();
    assert_eq!(scores, [0.779_220_758_578_478]);
}

#[test]
fn patches_one_point_apart_make_one_box_as_the_publishers_dilation_joins_them() {
    // Two strong patches with one column between them. The publisher's DBPostProcess gives
    // one box with `use_dilation` and two without.
    let (width, height) = (40, 20);
    let mut map = vec![0.0_f32; width * height];
    for (y, row) in map.chunks_mut(width).enumerate() {
        for (x, v) in row.iter_mut().enumerate() {
            if (5..12).contains(&y) && ((5..15).contains(&x) || (16..26).contains(&x)) {
                *v = 0.9;
            }
        }
    }
    let corners = |settings: &Settings| -> Vec<[[i32; 2]; 4]> {
        boxes::boxes(&map, (width, height), (width, height), settings)
            .iter()
            .map(|f| f.corners)
            .collect()
    };
    assert_eq!(
        corners(&Settings::default()),
        [[[1, 1], [30, 1], [30, 16], [1, 16]]]
    );
    let apart = Settings {
        dilation: false,
        ..Settings::default()
    };
    assert_eq!(
        corners(&apart),
        [
            [[13, 2], [28, 2], [28, 14], [13, 14]],
            [[2, 2], [17, 2], [17, 14], [2, 14]],
        ]
    );
}
