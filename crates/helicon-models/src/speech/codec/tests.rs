use burn::tensor::{Distribution, Tolerance};

use super::*;

fn tiny() -> CodecConfig {
    CodecConfig {
        filters: 4,
        kernel: 3,
        strides: vec![2, 3],
        residual_kernel: 3,
        compress: 2,
        last_kernel: 3,
        width: 8,
        layers: 2,
        heads: 2,
        feed_forward: 16,
        rope_theta: 10_000.0,
        norm_epsilon: 1.0e-5,
        halving: 2,
        codebooks: 3,
        entries: 5,
        entry_width: 4,
    }
}

fn sound(samples: usize, device: &Device) -> Tensor<2> {
    let values = (0..samples)
        .map(|n| 0.5 * (n as f32 * 0.37).sin())
        .collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(values, [1, samples]), device)
}

#[test]
fn a_recording_has_a_frame_for_each_hop_or_part() {
    let config = tiny();
    assert_eq!(config.hop(), 12);
    assert_eq!(CodecConfig::qwen3_tts_12hz().hop(), 1920);
    let device = Device::flex();
    let encoder = config.init(&device);
    for (samples, frames) in [(12, 1), (13, 2), (60, 5), (61, 6)] {
        assert_eq!(config.frames(samples), frames);
        let codes = encoder.encode(sound(samples, &device));
        assert_eq!(codes.dims(), [1, frames, 3], "{samples} samples");
    }
}

#[test]
fn a_frame_reads_only_the_sound_up_to_its_end() {
    let config = tiny();
    let device = Device::flex();
    let encoder = config.init(&device);
    let x = sound(72, &device);
    // Change everything from the fourth frame on (samples 36 onwards).
    let changed = x
        .clone()
        .slice_assign([0..1, 36..72], Tensor::ones([1, 36], &device));
    let (a, b) = (encoder.latent(x), encoder.latent(changed));
    assert_eq!(a.dims(), [1, 8, 6]);
    a.clone()
        .slice([0..1, 0..8, 0..3])
        .into_data()
        .assert_approx_eq::<f32>(
            &b.clone().slice([0..1, 0..8, 0..3]).into_data(),
            Tolerance::absolute(1e-6),
        );
    let moved = (a.slice([0..1, 0..8, 3..6]) - b.slice([0..1, 0..8, 3..6]))
        .abs()
        .max()
        .into_scalar::<f32>();
    assert!(moved > 1e-4);
}

#[test]
fn a_padded_recording_reads_as_it_does_alone() {
    let config = tiny();
    let device = Device::flex();
    let encoder = config.init(&device);
    let x = sound(48, &device);
    let other = Tensor::random([1, 48], Distribution::Uniform(-0.5, 0.5), &device);
    let short = sound(36, &device)
        .pad([(0, 12)], PadMode::Constant(0.0))
        .slice([0..1, 0..48]);
    let alone = encoder.encode(x.clone());
    let together = encoder.encode(Tensor::cat(vec![other, x, short.clone()], 0));
    alone.into_data().assert_eq(
        &together.clone().slice([1..2, 0..4, 0..3]).into_data(),
        true,
    );
    // A shorter recording's frames, padded with silence, are its own up to its end.
    let short_alone = encoder.latent(sound(36, &device));
    let short_padded = encoder.latent(short);
    short_alone
        .slice([0..1, 0..8, 0..3])
        .into_data()
        .assert_approx_eq::<f32>(
            &short_padded.slice([0..1, 0..8, 0..3]).into_data(),
            Tolerance::absolute(1e-6),
        );
}

#[test]
fn each_code_is_the_nearest_entry_to_what_the_codes_before_it_left() {
    let device = Device::flex();
    // Entries are sums over counts: [2, 0] over 2 is [1, 0].
    let book = |sums: [[f32; 2]; 3], counts: [f32; 3]| Codebook {
        embed_sum: Param::from_tensor(Tensor::from_data(
            TensorData::new(sums.concat(), [3, 2]),
            &device,
        )),
        cluster_usage: Param::from_tensor(Tensor::from_data(
            TensorData::new(counts.to_vec(), [3]),
            &device,
        )),
    };
    let mut projection = Conv1dConfig::new(2, 2, 1).with_bias(false).init(&device);
    projection.weight = Param::from_tensor(Tensor::from_data(
        TensorData::new(vec![1.0_f32, 0.0, 0.0, 1.0], [2, 2, 1]),
        &device,
    ));
    let quantizer = Quantizer {
        input_proj: projection,
        codebooks: vec![
            book([[2.0, 0.0], [0.0, 3.0], [-1.0, -1.0]], [2.0, 1.0, 1.0]),
            book([[0.0, 0.0], [0.5, 0.5], [-0.5, 0.0]], [1.0, 1.0, 0.0]),
        ],
    };
    // Two frames: (1.4, 0.6) is nearest [1, 0], leaving (0.4, 0.6), nearest [0.5, 0.5];
    // (-0.9, 2.5) is nearest [0, 3], leaving (-0.9, -0.5), nearest the entry whose count
    // is 0, taken as 1e-5: [-50000, 0] is farther than [0, 0].
    let frames = Tensor::<3>::from_data(
        TensorData::new(vec![1.4_f32, -0.9, 0.6, 2.5], [1, 2, 2]),
        &device,
    );
    let codes = quantizer.codes(frames);
    let values: Vec<Vec<i64>> = codes
        .into_iter()
        .map(|c| c.into_data().convert::<i64>().try_to_vec::<i64>().unwrap())
        .collect();
    assert_eq!(values, vec![vec![0, 1], vec![1, 0]]);
}

#[test]
fn a_saved_encoder_reads_a_recording_as_before() {
    let device = Device::flex();
    let config = tiny();
    let encoder = config.init(&device);
    let dir = std::env::temp_dir().join(format!("helicon-codec-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.bpk");
    encoder.save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let again = config.load(bytes.clone(), &device).unwrap();
    let x = sound(60, &device);
    encoder
        .latent(x.clone())
        .into_data()
        .assert_approx_eq::<f32>(&again.latent(x).into_data(), Tolerance::absolute(1e-6));
    let wider = CodecConfig {
        codebooks: 4,
        ..config
    };
    assert!(wider.load(bytes, &device).is_err());
}
