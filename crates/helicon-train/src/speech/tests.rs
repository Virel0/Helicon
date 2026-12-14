use helicon_models::speech::{Specials, Stack};

use super::*;

fn tiny() -> SpeechConfig {
    let stack = |width| Stack {
        width,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        head_width: 4,
        feed_forward: 24,
    };
    SpeechConfig {
        talker: stack(16),
        predictor: stack(8),
        text_vocab: 40,
        text_width: 12,
        codec_vocab: 30,
        code_vocab: 20,
        rope_theta: 10_000.0,
        norm_epsilon: 1.0e-6,
        specials: Specials {
            text_pad: 31,
            text_start: 32,
            text_end: 33,
            codec_pad: 21,
            codec_start: 22,
            codec_end: 23,
            no_thinking: 24,
            thinking_start: 25,
            thinking_end: 26,
        },
    }
}

fn line(ids: &[u32], frames: u32, seed: u32) -> Line {
    Line {
        ids: ids.to_vec(),
        codes: (0..frames)
            .map(|f| std::array::from_fn(|g| (f * 7 + g as u32 * 3 + seed) % 20))
            .collect(),
    }
}

/// A tiny model as the trainer loads one: saved, then read back at its stored precision.
fn stored(config: &SpeechConfig, device: &Device) -> Speech {
    let dir = std::env::temp_dir().join(format!("helicon-train-speech-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.bpk");
    config.init(device).save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    config.load(bytes, device, Precision::Stored).unwrap()
}

#[test]
fn each_pass_reads_every_line_once_in_its_own_order() {
    let first = order(50, 0);
    let mut sorted = first.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..50).collect::<Vec<_>>());
    assert_eq!(first, order(50, 0));
    assert_ne!(first, order(50, 1));
    assert!(order(0, 3).is_empty());
}

#[test]
fn steps_lower_the_loss_and_train_all_but_the_text_table() {
    let device = Device::flex();
    let config = tiny();
    let (mut model, mut trainable) = prepare(stored(&config, &device)).unwrap();
    // Every weight but the text table's 40 x 12 trains.
    let all: usize = model.num_params();
    let training: usize = trainable.slots.values().map(|(_, s)| s.bits.len()).sum();
    assert_eq!(all - training, 40 * 12);
    let lines = [line(&[1, 2, 3, 4], 3, 1), line(&[1, 2, 3], 4, 5)];
    let batch = Batch::new(&config, &lines).unwrap();
    let speaker = Tensor::<1>::from_data(
        TensorData::new((0..16).map(|i| (i as f32).sin()).collect::<Vec<_>>(), [16]),
        &device,
    );
    let settings = Settings {
        rate: 1.0e-2,
        ..SETTINGS
    };
    let mut losses = Vec::new();
    for step in 1..=20 {
        let (next, tally, norm) = train_step(
            model,
            &mut trainable,
            std::slice::from_ref(&batch),
            &speaker,
            (step, &settings),
            &device,
        )
        .unwrap();
        assert!(norm.is_finite());
        losses.push(tally.loss);
        model = next;
    }
    assert!(losses[19] < losses[0] * 0.8, "{losses:?}");
    // Every weight that trains is still in bfloat16, the frozen text table's left out.
    let (_, again) = prepare(model.valid()).unwrap();
    assert_eq!(again.slots.len(), trainable.slots.len());
}

#[test]
fn the_gpu_path_lowers_the_loss_as_the_host_path_does() {
    let device = Device::flex();
    let config = tiny();
    let dir = std::env::temp_dir().join(format!("helicon-train-mixed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.bpk");
    config.init(&device).save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let lines = [line(&[1, 2, 3, 4], 3, 1), line(&[1, 2, 3], 4, 5)];
    let batch = Batch::new(&config, &lines).unwrap();
    let speaker = Tensor::<1>::from_data(
        TensorData::new((0..16).map(|i| (i as f32).sin()).collect::<Vec<_>>(), [16]),
        &device,
    );
    let settings = Settings {
        rate: 1.0e-2,
        ..SETTINGS
    };
    let host = config
        .load(bytes.clone(), &device, Precision::Stored)
        .unwrap();
    let (host, mut trainable) = prepare(host).unwrap();
    let (_, host_tally, host_norm) = train_step(
        host,
        &mut trainable,
        std::slice::from_ref(&batch),
        &speaker,
        (1, &settings),
        &device,
    )
    .unwrap();
    let mut model = config
        .load(bytes, &device, Precision::Mixed)
        .unwrap()
        .freeze_text_table()
        .train();
    let mut flat = Flat::default();
    model.visit(&mut flat);
    assert_eq!(flat.sizes.len(), trainable.slots.len());
    let mut optimiser = OnDevice(Moments::new(&flat.sizes, &device));
    assert_eq!(optimiser.count(), trainable.count());
    let mut losses = Vec::new();
    for step in 1..=20 {
        let (next, tally, norm) = train_step(
            model,
            &mut optimiser,
            std::slice::from_ref(&batch),
            &speaker,
            (step, &settings),
            &device,
        )
        .unwrap();
        assert!(norm.is_finite(), "step {step}: {norm}");
        if step == 1 {
            // Products and sums in bfloat16 keep about three significant digits.
            assert!((tally.loss - host_tally.loss).abs() < 2e-2 * host_tally.loss);
            assert!(
                (norm - host_norm).abs() < 5e-2 * host_norm,
                "{norm} {host_norm}"
            );
        }
        losses.push(tally.loss);
        model = next;
    }
    assert!(losses[19] < losses[0] * 0.8, "{losses:?}");
}
