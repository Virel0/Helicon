use super::*;

fn device() -> Device {
    Device::flex()
}

#[test]
fn chunks_start_as_the_publishers_do() {
    // `split_piece` in the publisher's inference, for these lengths.
    assert_eq!(chunk_starts(101), [-6]);
    assert_eq!(chunk_starts(1488), [-6]);
    assert_eq!(chunk_starts(1489), [-6, -5]);
    assert_eq!(chunk_starts(1501), [-6, 7]);
    assert_eq!(chunk_starts(3751), [-6, 1482, 2257]);
}

#[test]
fn peaks_are_positive_and_highest_within_three_frames() {
    let scores = [
        -1.0, 2.0, 1.0, 0.5, 0.4, 0.3, 3.0, 0.0, -2.0, -0.5, -3.0, 1.0, 1.0,
    ];
    // 2.0 at 1 is the highest from 0 to 4 and 3.0 at 6 from 3 to 9; 0.5 at 3 is beaten by
    // 3.0 three frames on; the tie at 11 and 12 makes both peaks.
    assert_eq!(peaks(&scores), [1, 6, 11, 12]);
    assert!(peaks(&[]).is_empty());
}

#[test]
fn neighbours_merge_into_their_running_mean() {
    assert_eq!(merge_neighbours(&[3, 4, 10, 20, 21]), [3.5, 10.0, 20.5]);
    // 6 is a frame and a half after 4.5, the mean of 4 and 5, so it starts a run of its own.
    assert_eq!(merge_neighbours(&[4, 5, 6, 8]), [4.5, 6.0, 8.0]);
    assert!(merge_neighbours(&[]).is_empty());
}

#[test]
fn downbeats_move_to_the_nearest_beat() {
    let mut beat = vec![-5.0; 200];
    let mut downbeat = vec![-5.0; 200];
    for frame in [10, 35, 60, 85, 110] {
        beat[frame] = 4.0;
    }
    // Downbeats near 10, between 60 and 85 (nearer 60), and twice near 110.
    for frame in [11, 70, 108, 115] {
        downbeat[frame] = 2.0;
    }
    let found = beats_from_scores(&beat, &downbeat);
    assert_eq!(found.beats, [0.2, 0.7, 1.2, 1.7, 2.2]);
    assert_eq!(found.downbeats, [0.2, 1.2, 2.2]);
    // With no beats, downbeats stay where they are.
    let alone = beats_from_scores(&[-1.0; 200], &downbeat);
    assert!(alone.beats.is_empty());
    assert_eq!(alone.downbeats, [0.22, 1.4, 2.16, 2.3]);
}

#[test]
fn the_mel_bands_rise_with_frequency() {
    let filters = mel::filters();
    // Each band's strongest bin, in order: no band is empty and none goes backwards.
    let strongest: Vec<usize> = (0..mel::BANDS)
        .map(|band| {
            (0..mel::BINS)
                .max_by(|&a, &b| {
                    filters[a * mel::BANDS + band].total_cmp(&filters[b * mel::BANDS + band])
                })
                .unwrap_or(0)
        })
        .collect();
    assert!(strongest.windows(2).all(|w| w[0] <= w[1]));
    assert!(
        (0..mel::BANDS)
            .all(|band| (0..mel::BINS).any(|bin| filters[bin * mel::BANDS + band] > 0.0))
    );
    // Nothing below 30 Hz (bin 1 is 21.5 Hz) or above 11 kHz (bin 511 is 11,003 Hz).
    assert!((0..mel::BANDS).all(|band| filters[band] == 0.0 && filters[mel::BANDS + band] == 0.0));
    assert!((0..mel::BANDS).all(|band| filters[511 * mel::BANDS + band] == 0.0));
}

#[test]
fn a_tone_lights_its_band() {
    let device = device();
    let front = mel::Front::new(&device);
    #[allow(clippy::cast_precision_loss, reason = "a second of samples")]
    let tone: Vec<f32> = (0..22_050)
        .map(|i| (std::f64::consts::TAU * 1000.0 * f64::from(i) / 22_050.0).sin() as f32)
        .collect();
    let spectrogram = front.spectrogram(&tone, &device).unwrap();
    assert_eq!(spectrogram.dims(), [mel::frame_count(22_050), mel::BANDS]);
    assert_eq!(mel::frame_count(22_050), 51);
    let middle: Vec<f32> = spectrogram
        .slice([25..26, 0..mel::BANDS])
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let loudest = (0..mel::BANDS)
        .max_by(|&a, &b| middle[a].total_cmp(&middle[b]))
        .unwrap();
    // 1 kHz is mel 15; the bands' centres step from mel 0.45 to 49.9 in 129 steps of 0.383,
    // so band 37 is centred nearest it.
    assert!((36..=38).contains(&loudest), "{loudest}");
    let silent = front.spectrogram(&[0.0; 1000], &device).unwrap();
    assert_eq!(silent.dims(), [3, mel::BANDS]);
    assert_eq!(silent.abs().max().into_scalar::<f32>(), 0.0);
    assert!(front.spectrogram(&[0.0; 512], &device).is_err());
}

#[test]
fn rotation_turns_neighbouring_pairs() {
    let device = device();
    let x = Tensor::<4>::from_data(
        TensorData::new(vec![1.0_f32, 2.0, 3.0, 4.0], [1, 1, 1, 4]),
        &device,
    );
    let cos = Tensor::<4>::from_data(TensorData::new(vec![0.0_f32; 4], [1, 1, 1, 4]), &device);
    let sin = Tensor::<4>::from_data(TensorData::new(vec![1.0_f32; 4], [1, 1, 1, 4]), &device);
    // A quarter turn: (a, b) becomes (-b, a) for each pair side by side.
    let turned: Vec<f32> = rotate(x, &cos, &sin)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert_eq!(turned, [-2.0, 1.0, -4.0, 3.0]);
}

#[test]
fn the_unit_norm_scales_to_the_square_root_of_the_width() {
    let device = device();
    let norm = UnitNorm {
        gamma: Param::from_tensor(Tensor::from_data(
            TensorData::new(vec![1.0_f32, 2.0, 1.0, 1.0], [4]),
            &device,
        )),
    };
    let x = Tensor::<2>::from_data(
        TensorData::new(vec![3.0_f32, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0], [2, 4]),
        &device,
    );
    let out: Vec<f32> = norm.forward(x).into_data().try_to_vec::<f32>().unwrap();
    // (3, 0, 4, 0) / 5 × 2, the second number doubled; a zero row stays zero.
    let expected = [1.2, 0.0, 1.6, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert!(
        out.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6),
        "{out:?}"
    );
}

#[test]
fn a_model_scores_every_frame_and_survives_a_round_trip() {
    let device = device();
    let config = BeatTrackerConfig::beat_this_small();
    let model = config.init(&device);
    let spectrogram = Tensor::<2>::random(
        [40, mel::BANDS],
        burn::tensor::Distribution::Uniform(0.0, 3.0),
        &device,
    );
    let out = model.forward(spectrogram.clone().unsqueeze_dim::<3>(0));
    assert_eq!(out.dims(), [1, 40, 2]);
    let (beat, downbeat) = model.scores(&spectrogram).unwrap();
    assert_eq!((beat.len(), downbeat.len()), (40, 40));
    let direct: Vec<f32> = out.into_data().try_to_vec::<f32>().unwrap();
    // A single chunk is padded with silence at both ends, so its scores differ from the
    // unpadded run's, but every frame is scored.
    assert!(
        beat.iter()
            .chain(&downbeat)
            .all(|v| v.is_finite() && *v != UNSCORED)
    );
    assert_eq!(direct.len(), 80);

    let path = std::env::temp_dir().join(format!("helicon-beats-{}.bpk", std::process::id()));
    model.save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let loaded = config.load(bytes.clone(), &device).unwrap();
    assert_eq!(loaded.scores(&spectrogram).unwrap(), (beat, downbeat));
    assert!(BeatTrackerConfig::beat_this().load(bytes, &device).is_err());
}
