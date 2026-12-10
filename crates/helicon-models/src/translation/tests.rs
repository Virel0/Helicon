use burn::tensor::{Device, Int, Tensor, TensorData};

use super::*;

/// An OPUS-MT model small enough to build in a test.
fn tiny() -> TranslatorConfig {
    TranslatorConfig {
        family: Family::Marian,
        width: 16,
        heads: 2,
        encoder_layers: 2,
        decoder_layers: 2,
        feed_forward: 32,
        vocab_size: 40,
        positions: 12,
        pad: 39,
        end: 0,
    }
}

fn ids(values: &[i64], device: &Device) -> Tensor<2, Int> {
    Tensor::from_data(TensorData::new(values.to_vec(), [1, values.len()]), device)
}

fn values(tensor: Tensor<3>) -> Vec<f32> {
    tensor.into_data().try_to_vec::<f32>().unwrap()
}

#[test]
fn opus_mt_pads_with_its_last_token() {
    let config = TranslatorConfig::opus_mt(59_514);
    assert_eq!((config.pad, config.end, config.width), (59_513, 0, 512));
}

#[test]
fn positions_are_sines_then_cosines() {
    let device = Device::flex();
    let table = values(positions(1, 2, 8, &device));
    // Position 1: angles 1, 1/10, 1/100, 1/1000 across the half.
    let expected_first: Vec<f32> = [1.0_f64, 0.1, 0.01, 0.001]
        .iter()
        .map(|a| a.sin() as f32)
        .chain([1.0_f64, 0.1, 0.01, 0.001].iter().map(|a| a.cos() as f32))
        .collect();
    for (got, want) in table[..8].iter().zip(&expected_first) {
        assert!((got - want).abs() < 1e-6, "{got} {want}");
    }
    assert!((table[8] - 2.0_f32.sin()).abs() < 1e-6);
}

#[test]
fn decoding_step_by_step_gives_what_decoding_at_once_does() {
    let device = Device::flex();
    let model = tiny().init(&device);
    let encoded = model.encode(ids(&[5, 6, 7, 0], &device));
    let written = [39_i64, 3, 9, 4];
    let at_once = values(model.decode(ids(&written, &device), encoded.clone()));
    let mut cache = model.start_decoding(encoded);
    let mut stepped = values(model.decode_next(ids(&written[..2], &device), &mut cache));
    for &id in &written[2..] {
        stepped.extend(values(model.decode_next(ids(&[id], &device), &mut cache)));
    }
    assert_eq!(at_once.len(), stepped.len());
    for (a, b) in at_once.iter().zip(&stepped) {
        assert!((a - b).abs() < 1e-4, "{a} {b}");
    }
}

#[test]
fn a_translation_never_writes_padding_and_fits_the_decoder() {
    let device = Device::flex();
    let model = tiny().init(&device);
    let written = model.translate(&[5, 6, 7, 0], 100, &device).unwrap();
    assert!(written.len() < 12, "{written:?}");
    assert!(
        !written.contains(&39) && !written.contains(&0),
        "{written:?}"
    );
    assert!(model.translate(&[5, 6, 7, 0], 2, &device).unwrap().len() <= 2);
}

#[test]
fn greedy_translation_takes_the_highest_score_each_step() {
    let device = Device::flex();
    let model = tiny().init(&device);
    let source = [5, 6, 7, 0];
    let written = model.translate(&source, 6, &device).unwrap();
    let encoded = model.encode(ids(&[5, 6, 7, 0], &device));
    let mut read = vec![39_i64];
    for &token in &written {
        let scores = values(model.scores(model.decode(ids(&read, &device), encoded.clone())));
        let last = &scores[(read.len() - 1) * 40..read.len() * 40];
        let best = (0..40)
            .filter(|&id| id != 39)
            .max_by(|&a, &b| last[a].total_cmp(&last[b]))
            .unwrap();
        assert_eq!(best as u32, token);
        read.push(i64::from(token));
    }
}

#[test]
fn an_empty_or_too_long_source_is_refused() {
    let device = Device::flex();
    let model = tiny().init(&device);
    assert!(model.translate(&[], 4, &device).is_err());
    assert!(model.translate(&[1; 13], 4, &device).is_err());
}

#[test]
fn saved_and_loaded_it_translates_the_same() {
    let device = Device::flex();
    let model = tiny().init(&device);
    let dir = std::env::temp_dir().join(format!("helicon-translation-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.bpk");
    model.save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let loaded = tiny().load(bytes.clone(), &device).unwrap();
    let encoded = values(model.encode(ids(&[5, 6, 7, 0], &device)));
    let again = values(loaded.encode(ids(&[5, 6, 7, 0], &device)));
    for (a, b) in encoded.iter().zip(&again) {
        assert!((a - b).abs() < 2e-2, "{a} {b}");
    }
    let other = TranslatorConfig {
        vocab_size: 41,
        ..tiny()
    };
    assert!(other.load(bytes, &device).is_err());
}

#[test]
fn a_beam_search_of_one_beam_is_greedy() {
    let device = Device::flex();
    let model = tiny().init(&device);
    let source = [5, 6, 7, 0];
    let search = Search {
        beams: 1,
        longest: 8,
    };
    assert_eq!(
        model.translate_beams(&source, search, &device).unwrap(),
        model.translate(&source, 7, &device).unwrap()
    );
}

#[test]
fn a_beam_search_never_writes_padding_and_stops_in_time() {
    let device = Device::flex();
    let model = tiny().init(&device);
    for beams in [2, 3, 5] {
        let search = Search { beams, longest: 6 };
        let written = model
            .translate_beams(&[5, 6, 7, 0], search, &device)
            .unwrap();
        assert!(written.len() < 6, "{written:?}");
        assert!(
            !written.contains(&39) && !written.contains(&0),
            "{written:?}"
        );
    }
    let none = Search {
        beams: 0,
        longest: 6,
    };
    assert!(model.translate_beams(&[5, 0], none, &device).is_err());
    let one = Search {
        beams: 2,
        longest: 6,
    };
    assert!(model.translate_beams(&[], one, &device).is_err());
}

#[test]
fn a_reordered_cache_follows_the_beams_kept() {
    let device = Device::flex();
    let model = tiny().init(&device);
    let encoded = model.encode(ids(&[5, 6, 7, 0], &device)).repeat_dim(0, 2);
    let pair =
        |a: i64, b: i64| Tensor::<2, Int>::from_data(TensorData::new(vec![a, b], [2, 1]), &device);
    let mut cache = model.start_decoding(encoded.clone());
    model.decode_next(pair(39, 39), &mut cache);
    model.decode_next(pair(3, 9), &mut cache);
    // Both beams carry on from the second one's tokens.
    cache.reorder(Tensor::from_data(
        TensorData::new(vec![1_i64, 1], [2]),
        &device,
    ));
    let after = values(model.decode_next(pair(4, 4), &mut cache));
    let mut alone = model.start_decoding(encoded);
    model.decode_next(pair(39, 39), &mut alone);
    model.decode_next(pair(9, 9), &mut alone);
    let expected = values(model.decode_next(pair(4, 4), &mut alone));
    for (a, b) in after.iter().zip(&expected) {
        assert!((a - b).abs() < 1e-4, "{a} {b}");
    }
}

/// An m2m100 model small enough to build in a test: padding 1, end 2, its languages' tokens
/// the last few.
fn tiny_many() -> TranslatorConfig {
    TranslatorConfig {
        family: Family::M2m100,
        pad: 1,
        end: 2,
        ..tiny()
    }
}

#[test]
fn m2m100_418m_starts_from_its_end_token() {
    let config = TranslatorConfig::m2m100_418m();
    assert_eq!(config.family, Family::M2m100);
    assert_eq!((config.pad, config.end, config.width), (1, 2, 1024));
    assert_eq!(config.vocab_size, 128_112);
}

#[test]
fn m2m100_positions_start_at_two_and_reach_the_last_rate() {
    let device = Device::flex();
    let table = values(many_positions(0, 2, 8, &device));
    // Width 8: rates 10,000^(-i/3) for i in 0..4, so the last is 1/10,000. The first token is
    // position 2.
    let rates = [
        1.0_f64,
        10_000_f64.powf(-1.0 / 3.0),
        10_000_f64.powf(-2.0 / 3.0),
        1e-4,
    ];
    for (i, rate) in rates.iter().enumerate() {
        assert!((f64::from(table[i]) - (2.0 * rate).sin()).abs() < 1e-6);
        assert!((f64::from(table[4 + i]) - (2.0 * rate).cos()).abs() < 1e-6);
        assert!((f64::from(table[8 + i]) - (3.0 * rate).sin()).abs() < 1e-6);
    }
}

#[test]
fn m2m100_decoding_step_by_step_gives_what_decoding_at_once_does() {
    let device = Device::flex();
    let model = tiny_many().init(&device);
    let encoded = model.encode(ids(&[35, 6, 7, 2], &device));
    let written = [2_i64, 36, 9, 4];
    let at_once = values(model.decode(ids(&written, &device), encoded.clone()));
    let mut cache = model.start_decoding(encoded);
    let mut stepped = values(model.decode_next(ids(&written[..2], &device), &mut cache));
    for &id in &written[2..] {
        stepped.extend(values(model.decode_next(ids(&[id], &device), &mut cache)));
    }
    assert_eq!(at_once.len(), stepped.len());
    for (a, b) in at_once.iter().zip(&stepped) {
        assert!((a - b).abs() < 1e-4, "{a} {b}");
    }
}

#[test]
fn m2m100_writes_its_language_first_then_the_highest_score_each_step() {
    let device = Device::flex();
    let model = tiny_many().init(&device);
    let source = [35, 6, 7, 2];
    let written = model.translate_into(&source, 36, 6, &device).unwrap();
    let encoded = model.encode(ids(&source.map(i64::from), &device));
    let mut read = vec![2_i64, 36];
    for &token in &written {
        let scores = values(model.scores(model.decode(ids(&read, &device), encoded.clone())));
        let last = &scores[(read.len() - 1) * 40..read.len() * 40];
        let best = (0..40)
            .max_by(|&a, &b| last[a].total_cmp(&last[b]))
            .unwrap();
        assert_eq!(best as u32, token);
        read.push(i64::from(token));
    }
    assert!(written.len() < 6, "{written:?}");
}

#[test]
fn m2m100_beam_search_of_one_beam_is_greedy() {
    let device = Device::flex();
    let model = tiny_many().init(&device);
    let source = [35, 6, 7, 2];
    let search = Search {
        beams: 1,
        longest: 8,
    };
    assert_eq!(
        model
            .translate_beams_into(&source, 36, search, &device)
            .unwrap(),
        model.translate_into(&source, 36, 8, &device).unwrap()
    );
    for beams in [2, 4] {
        let search = Search { beams, longest: 6 };
        let written = model
            .translate_beams_into(&source, 36, search, &device)
            .unwrap();
        assert!(written.len() < 6 && !written.contains(&2), "{written:?}");
    }
}

#[test]
fn an_opus_mt_file_doesnt_load_as_m2m100() {
    let device = Device::flex();
    let dir = std::env::temp_dir().join(format!("helicon-many-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (marian, many) = (dir.join("marian.bpk"), dir.join("many.bpk"));
    tiny().init(&device).save(&marian).unwrap();
    tiny_many().init(&device).save(&many).unwrap();
    let marian = std::fs::read(&marian).unwrap();
    let many = std::fs::read(&many).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(tiny_many().load(marian.clone(), &device).is_err());
    assert!(tiny().load(many.clone(), &device).is_err());
    assert!(tiny_many().load(many, &device).is_ok());
    assert!(tiny().load(marian, &device).is_ok());
}

#[test]
fn m2m100_is_saved_at_16_bits_and_opus_mt_at_32() {
    let device = Device::flex();
    let dir = std::env::temp_dir().join(format!("helicon-precision-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (marian, many) = (dir.join("marian.bpk"), dir.join("many.bpk"));
    // Wide enough that the weights, not the file's index, make up most of it.
    let wider = |config: TranslatorConfig| TranslatorConfig {
        width: 64,
        feed_forward: 256,
        vocab_size: 400,
        ..config
    };
    wider(tiny()).init(&device).save(&marian).unwrap();
    let model = wider(tiny_many()).init(&device);
    model.save(&many).unwrap();
    let marian = std::fs::read(&marian).unwrap();
    let many = std::fs::read(&many).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    // The same layers, near enough: half the bytes for the weights.
    assert!(
        many.len() * 10 < marian.len() * 6,
        "{} {}",
        many.len(),
        marian.len()
    );
    let loaded = wider(tiny_many()).load(many, &device).unwrap();
    let source = ids(&[35, 6, 7, 2], &device);
    let before = values(model.encode(source.clone()));
    let after = values(loaded.encode(source));
    for (a, b) in before.iter().zip(&after) {
        assert!((a - b).abs() < 2e-2, "{a} {b}");
    }
}
