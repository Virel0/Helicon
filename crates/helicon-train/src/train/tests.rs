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

fn tiny() -> (TextEncoder, Split, Device) {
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
    let titles = vec![
        vec![0, 5, 6, 2],
        vec![0, 7, 8, 2],
        vec![0, 9, 10, 11, 2],
        vec![0, 12, 13, 2],
    ];
    let searches: Vec<(Vec<u32>, usize, String)> = vec![
        (vec![0, 5, 2], 0, "mood".to_owned()),
        (vec![0, 8, 2], 1, "mood".to_owned()),
        (vec![0, 10, 2], 2, "short".to_owned()),
    ];
    let split = Split {
        train: data::Part { titles, searches },
        held_back: data::Part {
            titles: Vec::new(),
            searches: Vec::new(),
        },
    };
    let model = config.init(&device).freeze_token_table();
    (model, split, device)
}

fn value(loss: Option<Tensor<1>>) -> f32 {
    loss.unwrap().into_scalar::<f32>()
}

#[test]
fn titles_a_search_also_suits_count_as_right_and_unsure_ones_as_neither() {
    let (model, split, device) = tiny();
    let batch = [0, 1, 2];
    let alone = value(loss(&model, &split, &batch, &device));
    // Searches 0 and 1 each suit the other's title too: more of what's ranked counts as right.
    let shared = [
        Links {
            also: vec![1],
            ..Links::default()
        },
        Links {
            also: vec![0],
            ..Links::default()
        },
    ];
    let together = value(loss_with(&model, &split, &shared, &batch, &device));
    assert!(together < alone, "{together} !< {alone}");
    // With every other title left out, nothing is ranked against the right one.
    let unsure = [
        Links {
            unsure: vec![1],
            ..Links::default()
        },
        Links {
            unsure: vec![0],
            ..Links::default()
        },
    ];
    let none = value(loss_with(&model, &split, &unsure, &[0, 1], &device));
    assert!(none.abs() < 1e-5, "{none}");
}

#[test]
fn titles_judged_not_to_suit_join_the_batch_as_wrong_ones() {
    let (model, split, device) = tiny();
    let batch = [0, 1];
    let alone = value(loss(&model, &split, &batch, &device));
    let not = [Links {
        not: vec![3, 2],
        ..Links::default()
    }];
    let harder = value(loss_with(&model, &split, &not, &batch, &device));
    assert!(harder > alone, "{harder} !> {alone}");
    // A wrong title already in the batch isn't added twice: the same loss as without it.
    let again = [Links {
        not: vec![1],
        ..Links::default()
    }];
    let same = value(loss_with(&model, &split, &again, &batch, &device));
    assert!((same - alone).abs() < 1e-6, "{same} vs {alone}");
}

#[test]
fn wrong_titles_join_a_search_at_a_time_up_to_a_limit() {
    let first: &[usize] = &[10, 11, 12];
    let second: &[usize] = &[20, 1];
    let none: &[usize] = &[];
    // Every search's first, then every second; a title already there isn't added again.
    assert_eq!(
        columns(&[0, 1, 2], &[first, second, none], 9),
        [0, 1, 2, 10, 20, 11, 12]
    );
    assert_eq!(
        columns(&[0, 1, 2], &[first, second, none], 2),
        [0, 1, 2, 10, 20]
    );
    assert_eq!(columns(&[0, 1], &[none, none], 5), [0, 1]);
}
