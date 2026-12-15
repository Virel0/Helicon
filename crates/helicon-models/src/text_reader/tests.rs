use super::*;

#[test]
fn lines_are_read_48_high_and_at_least_320_wide_with_padding() {
    // 100 × 20 is five times as wide as high: 240 wide, padded to 320.
    assert_eq!(TextReader::input_size(100, 20), (240, 320));
    // 30 × 7 is 205.7 wide at 48 high, rounded up.
    assert_eq!(TextReader::input_size(30, 7), (206, 320));
    // Wider than 320: padded to its own width, truncated; rounded up it would pass that.
    assert_eq!(TextReader::input_size(1000, 47), (1021, 1021));
    // Too wide: squeezed to 3,200.
    assert_eq!(TextReader::input_size(4000, 40), (3200, 3200));
}

#[test]
fn tall_crops_are_turned_a_quarter_anticlockwise() {
    // 1 wide, 2 high: red above blue. Turned, it's 2 wide and 1 high: red, then blue.
    let (pixels, width, height) = upright(&[255, 0, 0, 0, 0, 255], 1, 2).unwrap();
    assert_eq!((width, height), (2, 1));
    assert_eq!(pixels, [255, 0, 0, 0, 0, 255]);
    // 2 wide, 3 high: a b / c d / e f becomes b d f / a c e.
    let rgb: Vec<u8> = (1..=6).flat_map(|v| [v, v, v]).collect();
    let (pixels, width, height) = upright(&rgb, 2, 3).unwrap();
    assert_eq!((width, height), (3, 2));
    let firsts: Vec<u8> = pixels.iter().step_by(3).copied().collect();
    assert_eq!(firsts, [2, 4, 6, 1, 3, 5]);
    // Less than one and a half times as tall: left as it is.
    let (_, width, height) = upright(&[0; 4 * 5 * 3], 4, 5).unwrap();
    assert_eq!((width, height), (4, 5));
}

#[test]
fn ctc_drops_repeats_then_blanks() {
    let characters: Vec<String> = ["a", "b"].iter().map(|c| (*c).to_owned()).collect();
    let step = |class: usize, p: f32| {
        let mut row = vec![0.0_f32; CLASSES];
        row[class] = p;
        row
    };
    // a a _ a b b _ space
    let steps = [
        step(1, 0.9),
        step(1, 0.5),
        step(0, 0.8),
        step(1, 0.7),
        step(2, 0.6),
        step(2, 0.4),
        step(0, 0.9),
        step(3, 0.5),
    ];
    let probabilities: Vec<f32> = steps.concat();
    let (text, score) = TextReader::decode(&probabilities, &characters);
    assert_eq!(text, "aab ");
    assert!((score - (0.9 + 0.7 + 0.6 + 0.5) / 4.0).abs() < 1e-6);
    let (text, score) = TextReader::decode(&step(0, 1.0), &characters);
    assert_eq!((text.as_str(), score), ("", 0.0));
}

#[test]
fn a_line_gives_a_step_for_every_eight_columns() {
    let device = Device::flex();
    let reader = TextReader::init(&device);
    let (line, width) = TextReader::prepare(&[200; 64 * 16 * 3], 64, 16, &device).unwrap();
    assert_eq!(width, 192);
    assert_eq!(line.dims(), [1, 3, 48, 320]);
    let probabilities = reader.probabilities(line);
    assert_eq!(probabilities.dims(), [1, 40, CLASSES]);
}
