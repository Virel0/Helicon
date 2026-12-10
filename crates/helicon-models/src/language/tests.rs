use burn::tensor::Tolerance;

use super::*;

fn tiny(kv_heads: usize) -> LanguageModelConfig {
    LanguageModelConfig {
        vocab_size: 50,
        width: 16,
        layers: 2,
        heads: 4,
        kv_heads,
        head_width: 4,
        feed_forward: 32,
        rope_theta: 10_000.0,
        norm_epsilon: 1.0e-6,
        positions: 64,
    }
}

const PROMPT: [u32; 7] = [3, 14, 15, 9, 26, 5, 35];

#[test]
fn reading_token_by_token_gives_what_reading_at_once_does() {
    let device = Device::flex();
    for kv_heads in [1, 2, 4] {
        let model = tiny(kv_heads).init(&device);
        let whole = model.forward(ids_tensor(&PROMPT, &device), &mut Cache::default());
        let mut cache = Cache::default();
        let mut steps = vec![model.forward(ids_tensor(&PROMPT[..3], &device), &mut cache)];
        for &token in &PROMPT[3..] {
            steps.push(model.forward(ids_tensor(&[token], &device), &mut cache));
        }
        assert_eq!(cache.read(), PROMPT.len());
        Tensor::cat(steps, 1)
            .into_data()
            .assert_approx_eq::<f32>(&whole.into_data(), Tolerance::absolute(1e-5));
    }
}

#[test]
fn a_token_reads_only_what_came_before_it() {
    let device = Device::flex();
    let model = tiny(2).init(&device);
    let mut changed = PROMPT;
    changed[6] = 1;
    let read = |ids: &[u32]| {
        model
            .forward(ids_tensor(ids, &device), &mut Cache::default())
            .slice([0..1, 0..6, 0..16])
    };
    read(&PROMPT)
        .into_data()
        .assert_approx_eq::<f32>(&read(&changed).into_data(), Tolerance::absolute(1e-6));
}

#[test]
fn writing_stops_at_a_stop_token_or_the_longest() {
    let device = Device::flex();
    let model = tiny(2).init(&device);
    let free = model.generate(&PROMPT, 10, &[], &device).unwrap();
    assert_eq!(free.len(), 10);
    assert_eq!(model.generate(&PROMPT, 10, &[], &device).unwrap(), free);
    let stop = free[3];
    let stopped = model.generate(&PROMPT, 10, &[stop], &device).unwrap();
    let at = free.iter().position(|&t| t == stop).unwrap();
    assert_eq!(stopped, free[..=at]);
    assert!(model.generate(&PROMPT, 0, &[], &device).unwrap().is_empty());
    assert!(model.generate(&[], 5, &[], &device).is_err());
    assert!(model.generate(&PROMPT, 60, &[], &device).is_err());
}

#[test]
fn the_first_position_is_not_turned_and_turning_keeps_lengths() {
    let device = Device::flex();
    let x = Tensor::<4>::from_data(
        TensorData::new(
            (0..48).map(|i| i as f32 * 0.1 - 2.0).collect::<Vec<f32>>(),
            [1, 2, 3, 8],
        ),
        &device,
    );
    let (cos, sin) = rotations(0, 3, 8, 10_000.0, &device);
    let turned = rotate(x.clone(), &cos, &sin);
    turned
        .clone()
        .slice([0..1, 0..2, 0..1, 0..8])
        .into_data()
        .assert_approx_eq::<f32>(
            &x.clone().slice([0..1, 0..2, 0..1, 0..8]).into_data(),
            Tolerance::absolute(1e-6),
        );
    let length = |t: Tensor<4>| t.square().sum_dim(3).into_data();
    length(turned).assert_approx_eq::<f32>(&length(x), Tolerance::absolute(1e-4));
    // Later positions pick up where a cache left off.
    let (later_cos, _) = rotations(2, 1, 8, 10_000.0, &device);
    later_cos.into_data().assert_approx_eq::<f32>(
        &cos.slice([0..1, 0..1, 2..3, 0..8]).into_data(),
        Tolerance::absolute(1e-7),
    );
}

#[test]
fn a_saved_model_loads_back_the_same() {
    let device = Device::flex();
    let config = tiny(2);
    let dir = std::env::temp_dir().join(format!("helicon-language-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (first, second) = (dir.join("first.bpk"), dir.join("second.bpk"));
    config.init(&device).save(&first).unwrap();
    let loaded = config
        .load(std::fs::read(&first).unwrap(), &device)
        .unwrap();
    loaded.save(&second).unwrap();
    let again = config
        .load(std::fs::read(&second).unwrap(), &device)
        .unwrap();
    // Saving rounds to bfloat16 once; after that, nothing changes.
    assert_eq!(
        std::fs::read(&first).unwrap(),
        std::fs::read(&second).unwrap()
    );
    let read = |m: &LanguageModel| {
        m.forward(ids_tensor(&PROMPT, &device), &mut Cache::default())
            .into_data()
    };
    read(&loaded).assert_approx_eq::<f32>(&read(&again), Tolerance::absolute(0.0));
    let wrong = LanguageModelConfig {
        layers: 3,
        ..tiny(2)
    };
    assert!(wrong.load(std::fs::read(&first).unwrap(), &device).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
