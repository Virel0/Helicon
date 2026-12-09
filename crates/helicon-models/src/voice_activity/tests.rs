use super::*;

/// A recording that isn't silent, so the state and context matter.
fn recording(samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| {
            #[allow(clippy::cast_precision_loss, reason = "a test's sample number")]
            let t = i as f32 / 16_000.0;
            0.3 * (std::f32::consts::TAU * 220.0 * t).sin()
                * (std::f32::consts::TAU * 3.0 * t).cos()
        })
        .collect()
}

#[test]
fn a_recording_gives_one_probability_per_chunk_the_last_filled_out() {
    let device = Device::flex();
    let model = VoiceActivity::init(&device);
    let found = model
        .probabilities(&recording(2 * CHUNK + 100), &device)
        .unwrap();
    assert_eq!(found.len(), 3);
    assert!(found.iter().all(|p| (0.0..=1.0).contains(p)), "{found:?}");
    assert!(model.probabilities(&[], &device).unwrap().is_empty());
}

#[test]
fn each_chunk_is_read_with_the_context_and_state_before_it() {
    let device = Device::flex();
    let model = VoiceActivity::init(&device);
    let samples = recording(3 * CHUNK);
    let whole = model.probabilities(&samples, &device).unwrap();
    // The third chunk on its own, with no context or state, reads differently.
    let alone = model.probabilities(&samples[2 * CHUNK..], &device).unwrap();
    assert_eq!(whole.len(), 3);
    assert!((whole[2] - alone[0]).abs() > 1e-6, "{whole:?} {alone:?}");
    // Two recordings in one batch step as each does alone.
    let window = |at: usize| -> Vec<f32> {
        let mut w = vec![0.0; CONTEXT];
        w.extend_from_slice(&samples[at..at + CHUNK]);
        w
    };
    let mut both = window(0);
    both.extend(window(CHUNK));
    let windows = Tensor::<2>::from_data(TensorData::new(both, [2, CONTEXT + CHUNK]), &device);
    let (p, state) = model.step(windows, Tensor::zeros([2, 2, STATE], &device));
    let p = p.into_data().try_to_vec::<f32>().unwrap();
    assert_eq!(state.dims(), [2, 2, STATE]);
    assert!((p[0] - whole[0]).abs() < 1e-5, "{p:?} {whole:?}");
    let second = model
        .probabilities(&samples[CHUNK..2 * CHUNK], &device)
        .unwrap();
    assert!((p[1] - second[0]).abs() < 1e-5, "{p:?} {second:?}");
}

#[test]
fn saved_and_loaded_it_gives_the_same_probabilities() {
    let device = Device::flex();
    let model = VoiceActivity::init(&device);
    let path = std::env::temp_dir().join(format!("helicon-vad-{}.bpk", std::process::id()));
    model.save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let loaded = VoiceActivity::load(bytes, &device).unwrap();
    let samples = recording(4 * CHUNK);
    let a = model.probabilities(&samples, &device).unwrap();
    let b = loaded.probabilities(&samples, &device).unwrap();
    assert_eq!(a, b);
    assert!(VoiceActivity::load(b"not a burnpack".to_vec(), &device).is_err());
}

#[test]
fn a_saved_file_has_no_parameter_ids_and_saves_again_the_same() {
    let device = Device::flex();
    let folder = std::env::temp_dir().join(format!("helicon-vad-again-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let (first, second) = (folder.join("a.bpk"), folder.join("b.bpk"));
    VoiceActivity::init(&device).save(&first).unwrap();
    let bytes = std::fs::read(&first).unwrap();
    VoiceActivity::load(bytes.clone(), &device)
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
