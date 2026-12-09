use super::*;

fn values(t: Tensor<2>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}

/// `pictures` seeded pictures of `width` by `height`, so each one reads differently.
fn pictures(pictures: usize, width: usize, height: usize) -> Vec<u8> {
    let mut state = 0x2545_f491_u32;
    (0..pictures * width * height * 3)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state.to_le_bytes()[0]
        })
        .collect()
}

#[test]
fn pixels_are_split_into_colour_planes_and_scaled_as_imagenets() {
    let device = Device::flex();
    // Two pictures, 2 wide and 1 high: red, then white; then black, then blue.
    let rgb = [255, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 255];
    let t = ImageEncoder::pixels(&rgb, 2, 1, &device).unwrap();
    assert_eq!(t.dims(), [2, 3, 1, 2]);
    let v = t.into_data().try_to_vec::<f32>().unwrap();
    let scaled = |value: f32, colour: usize| (value - MEAN[colour]) / DEVIATION[colour];
    let expected = [
        scaled(1.0, 0),
        scaled(1.0, 0),
        scaled(0.0, 1),
        scaled(1.0, 1),
        scaled(0.0, 2),
        scaled(1.0, 2),
        scaled(0.0, 0),
        scaled(0.0, 0),
        scaled(0.0, 1),
        scaled(0.0, 1),
        scaled(0.0, 2),
        scaled(1.0, 2),
    ];
    for (got, want) in v.iter().zip(expected) {
        assert!((got - want).abs() < 1e-6, "{v:?}");
    }
}

#[test]
fn bytes_that_arent_whole_pictures_are_refused() {
    let device = Device::flex();
    for (bytes, width, height) in [(11, 2, 2), (0, 2, 2), (12, 0, 2), (13, 2, 2)] {
        let result = ImageEncoder::pixels(&vec![0; bytes], width, height, &device);
        assert!(
            matches!(result, Err(Error::Input(_))),
            "{bytes} {width}×{height}"
        );
    }
}

#[test]
fn it_has_the_published_models_parameters() {
    let model = ImageEncoder::init(&Device::flex());
    // Counted from the publisher's file: 3,774,024 weights and the batch norms' 25,088 running
    // statistics, which Burn counts too.
    assert_eq!(model.num_params(), 3_799_112);
}

#[test]
fn pictures_of_any_size_give_one_row_each_the_same_in_a_batch_as_alone() {
    let device = Device::flex();
    let model = ImageEncoder::init(&device);
    for (width, height) in [(SIZE, SIZE), (96, 54)] {
        let rgb = pictures(2, width, height);
        let both = ImageEncoder::pixels(&rgb, width, height, &device).unwrap();
        assert_eq!(model.pooled(both.clone()).dims(), [2, POOLED]);
        assert_eq!(model.logits(both.clone()).dims(), [2, CLASSES]);
        let together = values(model.features(both));
        assert_eq!(together.len(), 2 * FEATURES);
        let second = &rgb[rgb.len() / 2..];
        let alone =
            values(model.features(ImageEncoder::pixels(second, width, height, &device).unwrap()));
        let first = values(model.features(
            ImageEncoder::pixels(&rgb[..rgb.len() / 2], width, height, &device).unwrap(),
        ));
        let worst = together
            .iter()
            .zip(first.iter().chain(&alone))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(worst < 1e-4, "{width}×{height}: {worst}");
        assert!(first != alone, "two different pictures read the same");
    }
}

#[test]
fn saved_and_loaded_it_gives_nearly_the_same_features() {
    let device = Device::flex();
    let model = ImageEncoder::init(&device);
    let path = std::env::temp_dir().join(format!("helicon-image-{}.bpk", std::process::id()));
    model.save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let loaded = ImageEncoder::load(bytes, &device).unwrap();
    let rgb = pictures(1, 64, 64);
    let input = ImageEncoder::pixels(&rgb, 64, 64, &device).unwrap();
    let before = values(model.features(input.clone()));
    let after = values(loaded.features(input));
    let dot: f32 = before.iter().zip(&after).map(|(a, b)| a * b).sum();
    let length = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let cosine = dot / (length(&before) * length(&after));
    // 16-bit convolutions move the numbers a little, not their direction.
    assert!(cosine > 0.999, "{cosine}");
}

#[test]
fn a_file_with_a_missing_weight_is_refused() {
    let device = Device::flex();
    let mut store = BurnpackStore::from_bytes(None);
    ImageEncoder::init(&device)
        .classifier
        .save_into(&mut store)
        .unwrap();
    let bytes = store.get_bytes().unwrap().to_vec();
    assert!(matches!(
        ImageEncoder::load(bytes, &device),
        Err(Error::Weights(_))
    ));
}

#[test]
fn a_saved_file_has_no_parameter_ids_and_saves_again_the_same() {
    let device = Device::flex();
    let folder = std::env::temp_dir().join(format!("helicon-image-again-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let (first, second) = (folder.join("a.bpk"), folder.join("b.bpk"));
    ImageEncoder::init(&device).save(&first).unwrap();
    let bytes = std::fs::read(&first).unwrap();
    ImageEncoder::load(bytes.clone(), &device)
        .unwrap()
        .save(&second)
        .unwrap();
    let again = std::fs::read(&second).unwrap();
    std::fs::remove_dir_all(&folder).unwrap();
    // Burn draws parameter ids at random: a file with them differs from one conversion to the
    // next.
    assert!(!bytes.windows(8).any(|w| w == b"param_id"));
    assert!(bytes == again, "the same weights saved to other bytes");
}
