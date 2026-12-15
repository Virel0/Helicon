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
