use super::*;

/// A Whisper small enough to build in a test, with the real vocabulary's language tokens.
fn tiny() -> WhisperConfig {
    WhisperConfig {
        mel_bands: 80,
        width: 16,
        heads: 2,
        encoder_layers: 1,
        decoder_layers: 1,
        feed_forward: 32,
        vocab_size: 51_865,
        audio_positions: 1500,
        text_positions: 8,
        approximate_gelu: false,
    }
}

#[test]
fn the_mel_filters_are_openais() {
    // Values from OpenAI's `mel_filters.npz` (`mel_80`), the filters Whisper was trained with.
    let filters = mel::filters(80);
    let at = |band: usize, bin: usize| filters[band * mel::BINS + bin];
    for (band, bin, openai) in [
        (0, 1, 0.024_862_595),
        (0, 2, 0.0),
        (10, 10, 0.019_908_218),
        (10, 11, 0.004_954_375),
        (40, 42, 0.005_411_105),
        (40, 43, 0.014_735_566),
        (79, 186, 0.000_366_741_67),
        (79, 187, 0.000_833_07),
        (79, 200, 0.0),
    ] {
        assert!(
            (at(band, bin) - openai).abs() < 1e-7,
            "band {band} bin {bin}: {}",
            at(band, bin)
        );
    }
    let total: f32 = filters.iter().sum();
    assert!((total - 1.999_024_2).abs() < 1e-4, "{total}");
}

#[test]
fn frames_are_centred_with_the_start_reflected() {
    let samples: Vec<f32> = (0..1000).map(|i| (i as f32) / 1000.0).collect();
    let frames = mel::frames(&samples);
    assert_eq!(frames.len(), mel::FRAMES * mel::WINDOW);
    // The window is zero at its start: the first frame's second value is sample 199 (the
    // reflection of the 200 before sample 0) times the window's second weight.
    let second_weight = 0.5 * (1.0 - (std::f32::consts::TAU / 400.0).cos());
    assert!(
        (frames[1] - 0.199 * second_weight).abs() < 1e-6,
        "{}",
        frames[1]
    );
    // The middle of frame 1 is sample 160, the window's peak.
    assert!((frames[mel::WINDOW + 200] - 0.160).abs() < 1e-6);
    // Past the recording is silence.
    assert!(frames[10 * mel::WINDOW..].iter().all(|&x| x == 0.0));
}

#[test]
fn the_language_probabilities_cover_every_language_and_sum_to_one() {
    let device = Device::flex();
    let model = tiny().init(&device);
    let tone: Vec<f32> = (0..16_000)
        .map(|i| 0.3 * (std::f32::consts::TAU * 220.0 * i as f32 / 16_000.0).sin())
        .collect();
    let found = model.languages(&tone, &device).unwrap();
    assert_eq!(found.len(), LANGUAGES.len());
    let total: f32 = found.iter().sum();
    assert!((total - 1.0).abs() < 1e-4, "{total}");
}

#[test]
fn a_token_reads_only_the_tokens_before_it() {
    let device = Device::flex();
    let model = tiny().init(&device);
    let audio = Tensor::<3>::ones([1, 20, 16], &device);
    let tokens = |ids: Vec<i64>| {
        let n = ids.len();
        Tensor::<2, Int>::from_data(TensorData::new(ids, [1, n]), &device)
    };
    let one = model.decode(tokens(vec![50_258]), audio.clone());
    let two = model.decode(tokens(vec![50_258, 50_259]), audio);
    let first = |t: Tensor<3>| t.narrow(1, 0, 1).into_data().try_to_vec::<f32>().unwrap();
    let (a, b) = (first(one), first(two));
    assert!(
        a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5),
        "{a:?} {b:?}"
    );
}

#[test]
fn saved_and_loaded_it_gives_the_same_probabilities_at_16_bits() {
    let device = Device::flex();
    let config = tiny();
    let model = config.init(&device);
    let path = std::env::temp_dir().join(format!("helicon-whisper-{}.bpk", std::process::id()));
    model.save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let loaded = config.load(bytes, &device).unwrap();
    let noise: Vec<f32> = (0..8000)
        .map(|i| ((i * 7919) % 200) as f32 / 1000.0 - 0.1)
        .collect();
    let a = model.languages(&noise, &device).unwrap();
    let b = loaded.languages(&noise, &device).unwrap();
    assert!(
        a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-3),
        "{a:?} {b:?}"
    );
}

#[test]
fn a_transcript_is_at_most_224_ordinary_tokens() {
    let device = Device::flex();
    let model = tiny().init(&device);
    let tone: Vec<f32> = (0..16_000)
        .map(|i| 0.3 * (std::f32::consts::TAU * 330.0 * i as f32 / 16_000.0).sin())
        .collect();
    let tokens = model.transcribe(&tone, Some(0), &device).unwrap();
    assert!(tokens.len() <= LONGEST, "{}", tokens.len());
    assert!(
        tokens.iter().all(|t| *t < END && !NON_SPEECH.contains(t)),
        "{tokens:?}"
    );
    assert_ne!(tokens.first(), Some(&BLANK));
}

#[test]
fn a_saved_file_has_no_parameter_ids_and_saves_again_the_same() {
    let device = Device::flex();
    let config = tiny();
    let folder = std::env::temp_dir().join(format!("helicon-whisper-again-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let (first, second) = (folder.join("a.bpk"), folder.join("b.bpk"));
    config.init(&device).save(&first).unwrap();
    let bytes = std::fs::read(&first).unwrap();
    config
        .load(bytes.clone(), &device)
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

#[test]
fn decoding_in_steps_with_the_cache_gives_what_decoding_at_once_does() {
    let device = Device::flex();
    let mut config = tiny();
    config.decoder_layers = 2;
    let model = config.init(&device);
    let audio = Tensor::<3>::random(
        [1, 20, 16],
        burn::tensor::Distribution::Normal(0.0, 1.0),
        &device,
    );
    let ids = vec![50_258_i64, 50_259, 50_359, 50_363, 440, 1_000, 7];
    let tokens = |ids: &[i64]| {
        Tensor::<2, Int>::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), &device)
    };
    let whole = model
        .decode(tokens(&ids), audio.clone())
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    // The prompt at once, then one token a step, as a transcript is written.
    let mut cache = model.start_decoding(audio);
    let mut stepped = Vec::new();
    for part in [&ids[..4], &ids[4..5], &ids[5..6], &ids[6..]] {
        stepped.extend(
            model
                .decode_next(tokens(part), &mut cache)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
        );
    }
    assert_eq!(whole.len(), stepped.len());
    let worst = whole
        .iter()
        .zip(&stepped)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(worst < 1e-4, "{worst}");
}

#[test]
fn large_v3_knows_cantonese_and_its_task_tokens_sit_one_later() {
    assert_eq!(WhisperConfig::tiny().languages(), 99);
    assert_eq!(WhisperConfig::large_v3_turbo().languages(), 100);
    assert_eq!(language_code(98), Some("su"));
    assert_eq!(language_code(99), Some(CANTONESE));
    assert_eq!(language_code(100), None);
    // As each model's generation_config.json gives them.
    assert_eq!(transcribe_token(99), 50_359);
    assert_eq!(no_timestamps_token(99), 50_363);
    assert_eq!(transcribe_token(100), 50_360);
    assert_eq!(no_timestamps_token(100), 50_364);
    let device = Device::flex();
    let mut config = tiny();
    config.vocab_size = 51_866;
    let model = config.init(&device);
    assert_eq!(model.language_codes().last(), Some(&CANTONESE));
    let found = model.languages(&[0.0; 1600], &device).unwrap();
    assert_eq!(found.len(), 100);
}
