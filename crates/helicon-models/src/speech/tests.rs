use burn::tensor::Tolerance;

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

fn line(ids: &[u32], frames: usize, seed: u32) -> Line {
    let codes = (0..frames)
        .map(|f| std::array::from_fn(|g| (f as u32 * 7 + g as u32 * 3 + seed) % 20))
        .collect();
    Line {
        ids: ids.to_vec(),
        codes,
    }
}

fn speaker(device: &Device) -> Tensor<1> {
    let v: Vec<f32> = (0..16).map(|i| (i as f32 * 0.7).sin()).collect();
    Tensor::from_data(TensorData::new(v, [16]), device)
}

#[test]
fn a_line_is_laid_out_as_the_publisher_lays_it_out() {
    let config = tiny();
    let batch = Batch::new(&config, &[line(&[1, 2, 3, 4, 5], 2, 0)]).unwrap();
    // 8 + 5 ids + 2 frames.
    assert_eq!((batch.rows, batch.length), (1, 15));
    assert_eq!(
        batch.text,
        [1, 2, 3, 31, 31, 31, 31, 32, 4, 5, 33, 31, 31, 31, 31]
    );
    assert!(batch.text_on.iter().all(|&o| o == 1.0));
    // Frame codes: frame 0 starts with 0, frame 1 with 7.
    assert_eq!(
        batch.codec,
        [0, 0, 0, 24, 25, 26, 0, 21, 21, 21, 21, 22, 0, 7, 23]
    );
    let on = |v: &[f32]| v.iter().map(|&o| o as u8).collect::<Vec<_>>();
    assert_eq!(
        on(&batch.codec_on),
        [0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1]
    );
    assert_eq!(
        on(&batch.speaker_on),
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        on(&batch.frame_on),
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0]
    );
    // Each position's next first code: the frames' and the end.
    assert_eq!(
        on(&batch.next_on),
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0]
    );
    assert_eq!(&batch.next[11..14], [0, 7, 23]);
    assert_eq!(batch.before, [11, 12]);
    assert_eq!(batch.frames[0], [0, 7]);
    assert_eq!(batch.frames[15], [45 % 20, 52 % 20]);
    assert_eq!(batch.residual[0][12..14], [3, 10]);
}

#[test]
fn lines_that_dont_fit_are_refused() {
    let config = tiny();
    assert!(Batch::new(&config, &[]).is_err());
    assert!(Batch::new(&config, &[line(&[1, 2], 2, 0)]).is_err());
    assert!(Batch::new(&config, &[line(&[1, 2, 3], 0, 0)]).is_err());
    assert!(Batch::new(&config, &[line(&[1, 2, 40], 1, 0)]).is_err());
    let mut wide = line(&[1, 2, 3], 1, 0);
    wide.codes[0][4] = 20;
    assert!(Batch::new(&config, &[wide]).is_err());
}

#[test]
fn a_padded_line_reads_as_it_does_alone() {
    let device = Device::flex();
    let config = tiny();
    let model = config.init(&device);
    let short = line(&[1, 2, 3, 4], 3, 1);
    let long = line(&[1, 2, 3, 9, 8, 7, 6], 6, 2);
    let alone = model.read(
        &Batch::new(&config, std::slice::from_ref(&short)).unwrap(),
        speaker(&device),
        &device,
    );
    let both = model.read(
        &Batch::new(&config, &[short, long]).unwrap(),
        speaker(&device),
        &device,
    );
    let length = alone.scores.dims()[1];
    both.scores
        .slice([0..1, 0..length, 0..30])
        .into_data()
        .assert_approx_eq::<f32>(&alone.scores.into_data(), Tolerance::absolute(1e-5));
    both.residual
        .slice([0..3, 0..15, 0..20])
        .into_data()
        .assert_approx_eq::<f32>(&alone.residual.into_data(), Tolerance::absolute(1e-5));
}

#[test]
fn a_position_reads_only_what_came_before_it() {
    let device = Device::flex();
    let config = tiny();
    let model = config.init(&device);
    let first = line(&[1, 2, 3, 4], 4, 1);
    let mut changed = first.clone();
    changed.codes[3] = [5; GROUPS];
    let read = |l: Line| {
        model.read(
            &Batch::new(&config, &[l]).unwrap(),
            speaker(&device),
            &device,
        )
    };
    let (a, b) = (read(first), read(changed));
    // The last frame sits at 8 + 4 - 1 + 3 = 14; positions before it read the same, and so
    // do the earlier frames' codebooks.
    a.scores
        .slice([0..1, 0..14, 0..30])
        .into_data()
        .assert_approx_eq::<f32>(
            &b.scores.slice([0..1, 0..14, 0..30]).into_data(),
            Tolerance::absolute(1e-6),
        );
    a.residual
        .clone()
        .slice([0..3, 0..15, 0..20])
        .into_data()
        .assert_approx_eq::<f32>(
            &b.residual.clone().slice([0..3, 0..15, 0..20]).into_data(),
            Tolerance::absolute(1e-6),
        );
    // A codebook's scores read only the codes before it: with frame 1's code 9 changed, its
    // codebooks 1 to 9 score the same (and the talker reads every code, so later frames
    // differ).
    let mut later = line(&[1, 2, 3, 4], 4, 1);
    later.codes[1][9] = 0;
    let c = read(later);
    a.residual
        .clone()
        .slice([0..2, 0..9, 0..20])
        .into_data()
        .assert_approx_eq::<f32>(
            &c.residual.clone().slice([0..2, 0..9, 0..20]).into_data(),
            Tolerance::absolute(1e-6),
        );
    let moved = (a.residual.slice([1..2, 9..10, 0..20]) - c.residual.slice([1..2, 9..10, 0..20]))
        .abs()
        .max()
        .into_scalar::<f32>();
    assert!(moved > 1e-4);
}

#[test]
fn losses_are_the_mean_surprise_at_each_target() {
    let device = Device::flex();
    let config = tiny();
    let model = config.init(&device);
    let batch = Batch::new(
        &config,
        &[line(&[1, 2, 3, 4], 3, 1), line(&[1, 2, 3], 2, 5)],
    )
    .unwrap();
    let read = model.read(&batch, speaker(&device), &device);
    let losses = Speech::losses(&read, &batch, &device);
    let scores = read.scores.clone().into_data().try_to_vec::<f32>().unwrap();
    let surprise = |row: &[f32], target: usize| {
        let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = row.iter().map(|&s| (s - top).exp()).sum();
        top + sum.ln() - row[target]
    };
    let mut total = 0.0;
    let mut count = 0.0;
    for (cell, row) in scores.chunks(30).enumerate() {
        if batch.next_on[cell] == 1.0 {
            total += surprise(row, batch.next[cell] as usize);
            count += 1.0;
        }
    }
    assert_eq!(count, 7.0);
    let talker = losses.talker.into_scalar::<f32>();
    assert!(
        (talker - total / count).abs() < 1e-4,
        "{talker} against {}",
        total / count
    );
    let residual = read.residual.into_data().try_to_vec::<f32>().unwrap();
    let mut total = 0.0;
    for (i, row) in residual.chunks(20).enumerate() {
        let (frame, group) = (i / 15, i % 15 + 1);
        total += surprise(row, batch.frames[group][frame] as usize);
    }
    let expected = total / residual.len() as f32 * 20.0;
    let got = losses.residual.into_scalar::<f32>();
    assert!((got - expected).abs() < 1e-4, "{got} against {expected}");
}

#[test]
fn stored_weights_read_as_widened_ones() {
    let device = Device::flex();
    let config = tiny();
    let dir = std::env::temp_dir().join(format!("helicon-speech-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.bpk");
    config.init(&device).save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let full = config
        .load(bytes.clone(), &device, Precision::Full)
        .unwrap();
    let stored = config.load(bytes, &device, Precision::Stored).unwrap();
    assert_eq!(stored.talker.codec_head.weight.val().dtype(), DType::BF16);
    assert_eq!(full.talker.codec_head.weight.val().dtype(), DType::F32);
    let batch = Batch::new(&config, &[line(&[1, 2, 3, 4], 3, 1)]).unwrap();
    let a = full.read(&batch, speaker(&device), &device);
    let b = stored.read(&batch, speaker(&device), &device);
    a.scores
        .into_data()
        .assert_approx_eq::<f32>(&b.scores.into_data(), Tolerance::absolute(1e-5));
}

#[test]
fn mixed_precision_reads_close_to_widened_weights() {
    let device = Device::flex();
    let config = tiny();
    let dir = std::env::temp_dir().join(format!("helicon-speech-mixed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.bpk");
    config.init(&device).save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let stored = config
        .load(bytes.clone(), &device, Precision::Stored)
        .unwrap();
    let mixed = config.load(bytes, &device, Precision::Mixed).unwrap();
    assert_eq!(mixed.talker.codec_head.weight.val().dtype(), DType::BF16);
    let batch = Batch::new(&config, &[line(&[1, 2, 3, 4], 3, 1)]).unwrap();
    let a = stored.read(&batch, speaker(&device), &device);
    let b = mixed.read(&batch, speaker(&device), &device);
    assert_eq!(b.scores.dtype(), DType::F32);
    // Products in bfloat16 keep about three significant digits, so the gap grows with the size
    // of what's read: each read is held to 4% of its largest value. The weights are random, and
    // a fixed gap failed about one init in thirty while staying under 2% of the largest score.
    let close = |stored: TensorData, mixed: TensorData| {
        let largest = stored
            .try_to_vec::<f32>()
            .unwrap()
            .into_iter()
            .fold(0f32, |m, x| m.max(x.abs()));
        stored.assert_approx_eq::<f32>(&mixed, Tolerance::absolute(0.04 * largest));
    };
    close(a.scores.into_data(), b.scores.into_data());
    close(a.residual.into_data(), b.residual.into_data());
}
