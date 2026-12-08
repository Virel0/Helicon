use super::*;

#[test]
fn the_rate_climbs_over_the_warm_up_then_falls_to_zero() {
    let steps = 1_000;
    assert!(rate(1, steps) > 0.0);
    assert!(rate(50, steps) < rate(100, steps));
    assert!((rate(100, steps) - PEAK_RATE).abs() < 1e-12);
    assert!(rate(500, steps) < PEAK_RATE);
    assert!(rate(steps, steps).abs() < 1e-12);
}

#[test]
fn a_batch_loss_falls_as_each_search_moves_towards_its_title() {
    use burn::tensor::Device;
    use helicon_models::{Pooling, Positions, TextEncoderConfig};
    let device = Device::flex();
    let config = TextEncoderConfig {
        vocab_size: 40,
        hidden_size: 16,
        layers: 2,
        heads: 4,
        intermediate_size: 32,
        max_positions: 24,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        padding_id: 1,
        positions: Positions::Roberta,
        pooling: Pooling::Cls,
        query_prefix: "",
        passage_prefix: "",
    };
    let titles = vec![vec![0, 5, 6, 2], vec![0, 7, 8, 2], vec![0, 9, 10, 11, 2]];
    let searches: Vec<(Vec<u32>, usize, String)> = vec![
        (vec![0, 5, 2], 0, "short".to_owned()),
        (vec![0, 8, 2], 1, "short".to_owned()),
        (vec![0, 10, 2], 2, "short".to_owned()),
    ];
    let split = Split {
        train: data::Part { titles, searches },
        held_back: data::Part {
            titles: Vec::new(),
            searches: Vec::new(),
        },
    };
    let mut model = config.init(&device).freeze_token_table().train();
    let mut optimizer = AdamWConfig::new().init();
    let batch = [0, 1, 2];
    let first = loss(&model, &split, &batch, &device)
        .unwrap()
        .into_scalar::<f32>();
    for _ in 0..30 {
        let l = loss(&model, &split, &batch, &device).unwrap();
        let grads = GradientsParams::from_grads(l.backward(), &model);
        model = optimizer.step(1.0e-2, model, grads);
    }
    let last = loss(&model, &split, &batch, &device)
        .unwrap()
        .into_scalar::<f32>();
    assert!(last < first * 0.5, "{first} -> {last}");
    assert!(loss(&model, &split, &[0], &device).is_none());
}
