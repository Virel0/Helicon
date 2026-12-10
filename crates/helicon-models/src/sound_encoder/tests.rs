use super::*;

fn device() -> Device {
    Device::flex()
}

#[test]
fn short_sound_is_repeated_whole_then_padded() {
    let filled = mel::filled(&[1.0; 300_000]).unwrap();
    assert_eq!(filled.len(), mel::LENGTH);
    assert!(filled[..300_000].iter().all(|&x| x == 1.0));
    assert!(filled[300_000..].iter().all(|&x| x == 0.0));
    let filled = mel::filled(&[0.5; 120_000]).unwrap();
    assert!(filled.iter().all(|&x| x == 0.5));
    assert!(mel::filled(&[]).is_err());
    assert!(mel::filled(&vec![0.0; mel::LENGTH + 1]).is_err());
}

#[test]
fn bands_have_unit_area_on_the_slaney_scale() {
    let filters = mel::filters();
    assert_eq!(filters.len(), mel::BINS * mel::BANDS);
    // Each triangle's height times half its width (in Hz) is one; the sum over bins, spaced
    // 46.875 Hz apart, comes close for the wide bands.
    let bin_hz = 24_000.0 / 512.0;
    let area = |band: usize| -> f64 {
        (0..mel::BINS)
            .map(|bin| filters[bin * mel::BANDS + band])
            .sum::<f64>()
            * bin_hz
    };
    assert!(
        (area(mel::BANDS - 1) - 1.0).abs() < 0.01,
        "{}",
        area(mel::BANDS - 1)
    );
    // Nothing below 50 Hz or above 14 kHz.
    assert!((0..mel::BANDS).all(|band| filters[band] == 0.0));
    let above = (14_000.0 / bin_hz) as usize + 1;
    assert!(
        (above..mel::BINS).all(|bin| (0..mel::BANDS).all(|b| filters[bin * mel::BANDS + b] == 0.0))
    );
}

#[test]
fn silence_is_the_floor() {
    let spectrogram = mel::spectrogram(&[0.0; 1000]).unwrap();
    assert_eq!(spectrogram.len(), mel::FRAMES * mel::BANDS);
    assert!(spectrogram.iter().all(|&x| x == -100.0));
}

#[test]
fn a_tone_is_loudest_in_its_band() {
    #[allow(clippy::cast_possible_truncation, reason = "a test tone")]
    let tone: Vec<f32> = (0..mel::LENGTH)
        .map(|i| (std::f64::consts::TAU * 1000.0 * i as f64 / 48_000.0).sin() as f32)
        .collect();
    let spectrogram = mel::spectrogram(&tone).unwrap();
    let frame = &spectrogram[500 * mel::BANDS..501 * mel::BANDS];
    let loudest = (0..mel::BANDS)
        .max_by(|&a, &b| frame[a].total_cmp(&frame[b]))
        .unwrap();
    // 1 kHz is 15 on the Slaney scale; the bands' centres run evenly from 0.75 to 41.
    assert!((14..=17).contains(&loudest), "{loudest}");
}

#[test]
fn stretching_matches_torchs_bicubic_interpolation() {
    let device = device();
    let ramp: Vec<f32> = (0..mel::FRAMES).map(|i| i as f32).collect();
    let x = Tensor::<3>::from_data(TensorData::new(ramp, [1, mel::FRAMES, 1]), &device);
    let out = stretch(x).into_data().try_to_vec::<f32>().unwrap();
    assert_eq!(out.len(), 1024);
    // `torch.nn.functional.interpolate(mode="bicubic", align_corners=True)` from 1,001 rows of
    // 0, 1, 2, … to 1,024 (cubic convolution with a = −0.75 bends a straight line a little).
    let expected = [
        (0, 0.0),
        (1, 0.966_652_2),
        (4, 3.876_507),
        (500, 488.711_24),
        (1022, 999.033_5),
        (1023, 1000.0),
    ];
    for (i, value) in expected {
        assert!((out[i] - value).abs() < 1e-3, "{i}: {} vs {value}", out[i]);
    }
}

#[test]
fn relative_positions_index_the_bias_table() {
    let rows = relative_positions(&device())
        .into_data()
        .try_to_vec::<i32>()
        .unwrap();
    assert_eq!(rows.len(), 4096);
    // A patch with itself is the table's middle row; the first patch with the last is its
    // last row, the last with the first its first.
    assert_eq!(rows[0], 112);
    assert_eq!(rows[63], 0);
    assert_eq!(rows[63 * 64], 224);
}

#[test]
fn shifted_windows_mask_patches_from_elsewhere() {
    let mask = shift_mask(16, 16, &device())
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert_eq!(mask.len(), 4 * 64 * 64);
    // The first window is all one part of the grid; the last mixes four.
    assert!(mask[..4096].iter().all(|&x| x == 0.0));
    let last = &mask[3 * 4096..];
    assert_eq!(last[0], 0.0);
    // Patch 0 (top left) and patch 7 (top right) of the last window came from different
    // columns of the grid.
    assert_eq!(last[7], MASKED);
}

#[test]
fn an_embedding_has_unit_length_and_the_model_round_trips() {
    let device = device();
    let encoder = SoundEncoder::init(&device);
    let mel = Tensor::<3>::random(
        [1, mel::FRAMES, mel::BANDS],
        burn::tensor::Distribution::Normal(0.0, 1.0),
        &device,
    );
    let embedding = encoder.forward(mel.clone());
    assert_eq!(embedding.dims(), [1, EMBEDDING]);
    let length: f32 = embedding.clone().powi_scalar(2).sum().into_scalar();
    assert!((length - 1.0).abs() < 1e-4);
    let path = std::env::temp_dir().join(format!("helicon-sound-{}.bpk", std::process::id()));
    let _ = std::fs::remove_file(&path);
    encoder.save(&path).unwrap();
    let loaded = SoundEncoder::load(std::fs::read(&path).unwrap(), &device).unwrap();
    std::fs::remove_file(&path).unwrap();
    let again = loaded.forward(mel);
    let gap: f32 = (embedding - again).abs().max().into_scalar();
    assert!(gap < 1e-6);
    assert!(encoder.embed(&[], &device).is_err());
}
