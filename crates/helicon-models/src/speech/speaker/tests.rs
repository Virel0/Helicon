use burn::tensor::Tolerance;

use super::*;

fn tiny() -> SpeakerConfig {
    SpeakerConfig {
        bands: mel::BANDS,
        channels: 16,
        first_kernel: 5,
        blocks: vec![(3, 2), (3, 3)],
        scale: 4,
        squeeze: 8,
        attention: 8,
        width: 12,
    }
}

fn tone(hz: f64, samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|n| (0.5 * (std::f64::consts::TAU * hz * n as f64 / 24_000.0).sin()) as f32)
        .collect()
}

#[test]
fn a_tone_is_loudest_in_the_band_around_it() {
    let samples = tone(1000.0, 12_000);
    let mels = mel::spectrogram(&samples).unwrap();
    assert_eq!(mels.len(), 46 * mel::BANDS);
    let frame = &mels[20 * mel::BANDS..21 * mel::BANDS];
    let loudest = (0..mel::BANDS)
        .max_by(|&a, &b| frame[a].total_cmp(&frame[b]))
        .unwrap();
    // 1 kHz is between bins 42 and 43 (23.4 Hz apart): the loudest band covers both.
    let filters = mel::filters();
    assert!(filters[42 * mel::BANDS + loudest] > 0.0);
    assert!(filters[43 * mel::BANDS + loudest] > 0.0);
    assert!(mel::spectrogram(&samples[..384]).is_err());
}

#[test]
fn each_channel_group_reads_only_the_groups_before_it() {
    let device = Device::flex();
    let encoder = tiny().init(&device);
    let res2net = &encoder.blocks[0].res2net_block;
    let x: Tensor<3> = Tensor::random(
        [1, 16, 30],
        burn::tensor::Distribution::Normal(0.0, 1.0),
        &device,
    );
    // Groups of 4 channels: change the third.
    let changed = x
        .clone()
        .slice_assign([0..1, 8..12, 0..30], Tensor::ones([1, 4, 30], &device));
    let (a, b) = (res2net.forward(x.clone()), res2net.forward(changed));
    a.clone()
        .slice([0..1, 0..8, 0..30])
        .into_data()
        .assert_approx_eq::<f32>(
            &b.clone().slice([0..1, 0..8, 0..30]).into_data(),
            Tolerance::absolute(1e-6),
        );
    // The first group passes through as it is.
    a.clone()
        .slice([0..1, 0..4, 0..30])
        .into_data()
        .assert_approx_eq::<f32>(
            &x.slice([0..1, 0..4, 0..30]).into_data(),
            Tolerance::absolute(1e-6),
        );
    let moved = (a.slice([0..1, 12..16, 0..30]) - b.slice([0..1, 12..16, 0..30]))
        .abs()
        .max()
        .into_scalar::<f32>();
    assert!(moved > 1e-4);
}

#[test]
fn a_saved_encoder_reads_a_recording_as_before() {
    let device = Device::flex();
    let config = tiny();
    let encoder = config.init(&device);
    let dir = std::env::temp_dir().join(format!("helicon-speaker-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.bpk");
    encoder.save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let loaded = config.load(bytes, &device).unwrap();
    let samples = tone(220.0, 9_000);
    let a = encoder.embed(&samples, &device).unwrap();
    let b = loaded.embed(&samples, &device).unwrap();
    assert_eq!(a.dims(), [12]);
    // Saved in bfloat16: about three significant digits.
    a.into_data()
        .assert_approx_eq::<f32>(&b.into_data(), Tolerance::rel_abs(2e-2, 2e-2));
}
