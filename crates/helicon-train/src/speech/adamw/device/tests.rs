use burn::tensor::TensorData;

use super::*;
use crate::speech::adamw::{Slot, update, widen};

fn bf16_bits(value: f32) -> u16 {
    #[allow(clippy::cast_possible_truncation, reason = "the top 16 bits")]
    let bits = (value.to_bits() >> 16) as u16;
    bits
}

fn tensor(values: Vec<f32>, device: &Device) -> Tensor<1> {
    let n = values.len();
    Tensor::from_data(TensorData::new(values, [n]), device)
}

fn values(t: Tensor<1>) -> Vec<f32> {
    t.cast(FloatDType::F32)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()
}

#[test]
fn rounding_lands_on_a_neighbour_with_the_odds_of_its_distance() {
    let device = Device::flex();
    // Values between two bfloat16s, beside powers of two (where steps halve below), and
    // bfloat16s themselves, of either sign.
    let mut cases = Vec::new();
    for base in [1.0_f32, 2.0, 0.375, 3.051_757_8e-5, 1.0 + 127.0 / 128.0] {
        for sign in [1.0_f32, -1.0] {
            let low = widen(bf16_bits(base));
            for part in [0.0_f32, 0.1, 0.25, 0.5, 0.9] {
                let up = widen(bf16_bits(base) + 1) - low;
                let down = low - widen(bf16_bits(base) - 1);
                cases.push(sign * (low + part * up));
                cases.push(sign * (low - part * down));
            }
        }
    }
    let draws = 20_000;
    for value in cases {
        let at = tensor(vec![value; draws], &device);
        let noise = Tensor::<1>::random([draws], Distribution::Default, &device);
        let got = values(round_stochastically(at, noise));
        let below = widen(bf16_bits(value.abs()));
        let above = if widen(bf16_bits(value.abs())) == value.abs() {
            below
        } else {
            widen(bf16_bits(value.abs()) + 1)
        };
        assert!(
            got.iter()
                .all(|&g| g.abs() == below || g.abs() == above && g.signum() == value.signum()),
            "{value}: {:?}",
            &got[..4]
        );
        let ups = got.iter().filter(|&&g| g.abs() == above).count() as f64 / draws as f64;
        let odds = if above == below {
            1.0
        } else {
            f64::from((value.abs() - below) / (above - below))
        };
        assert!(
            (ups - odds).abs() < 0.015,
            "{value}: {ups} up, {odds} expected"
        );
    }
}

#[test]
fn a_step_is_near_the_host_step_and_right_on_average() {
    let device = Device::flex();
    device.seed(11);
    let n = 200_000;
    let weights: Vec<f32> = (0..n)
        .map(|i| widen(bf16_bits((i as f32 * 0.37).sin())))
        .collect();
    // Gradients of one sign, so the mean weight moves by about the learning rate each step.
    let grads: Vec<f32> = (0..n)
        .map(|i| ((i as f32 * 0.11).cos().abs() + 0.1) * 1.0e-3)
        .collect();
    let settings = Settings {
        rate: 1.0e-4,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1.0e-8,
        weight_decay: 0.01,
    };
    let id = ParamId::new();
    let mut moments = Moments::new(&[(id, n)], &device);
    assert_eq!(moments.count(), n);
    let mut host = Slot::new(weights.iter().map(|&w| bf16_bits(w)).collect());
    let mut current = tensor(weights.clone(), &device).cast(FloatDType::BF16);
    // The same steps at 64 bits, never rounded.
    let mut exact: Vec<f64> = weights.iter().map(|&w| f64::from(w)).collect();
    let mut first = vec![0.0_f64; n];
    let mut second = vec![0.0_f64; n];
    for step in 1..=3 {
        let mut sums = HashMap::from([(id, tensor(grads.clone(), &device))]);
        let grads_on = moments.gather(&mut sums).unwrap();
        let mut now = HashMap::from([(id, current)]);
        let mut new = moments
            .step(grads_on, &mut now, (0.5, step), &settings)
            .unwrap();
        current = new.remove(&id).unwrap();
        let scaled: Vec<f32> = grads.iter().map(|g| g * 0.5).collect();
        update(&mut host, &scaled, step, &settings, 5);
        let first_fix = 1.0 - f64::from(settings.beta1).powi(step.cast_signed());
        let second_fix = 1.0 - f64::from(settings.beta2).powi(step.cast_signed());
        for (((w, m), v), &g) in exact
            .iter_mut()
            .zip(&mut first)
            .zip(&mut second)
            .zip(&scaled)
        {
            let g = f64::from(g);
            *m = f64::from(settings.beta1) * *m + (1.0 - f64::from(settings.beta1)) * g;
            *v = f64::from(settings.beta2) * *v + (1.0 - f64::from(settings.beta2)) * g * g;
            *w = *w * (1.0 - f64::from(settings.rate * settings.weight_decay))
                - f64::from(settings.rate) / first_fix * *m
                    / ((*v / second_fix).sqrt() + f64::from(settings.epsilon));
        }
    }
    let got = values(current);
    let want: Vec<f32> = host.bits.iter().map(|&b| widen(b)).collect();
    // Each weight is a bfloat16 step or two from the host's at most.
    let start_mean: f64 = weights.iter().map(|&w| f64::from(w)).sum::<f64>() / n as f64;
    let got_mean: f64 = got.iter().map(|&w| f64::from(w)).sum::<f64>() / n as f64;
    let exact_mean: f64 = exact.iter().sum::<f64>() / n as f64;
    assert!(
        (start_mean - got_mean - 3.0e-4).abs() < 2.0e-5,
        "{start_mean} to {got_mean}"
    );
    // Stochastic rounding is right on average: the mean lands on the unrounded steps' mean,
    // within its own noise (each weight's rounding spreads about a bfloat16 step; over
    // 200,000 weights the mean spreads about 2e-6).
    assert!(
        (got_mean - exact_mean).abs() < 1.0e-5,
        "{got_mean} against {exact_mean}"
    );
    // Three steps, each rounded either way on both sides: at most six bfloat16 steps apart,
    // a step being at most 2^-7 of the largest value the weight passed through (the gradients
    // keep one sign, so that's its start or its end). Weights that shrink toward zero keep
    // the rounding of their larger values, so the end alone doesn't bound it.
    for ((g, w), start) in got.iter().zip(&want).zip(&weights) {
        assert!(
            (g - w).abs() <= start.abs().max(w.abs()) / 16.0,
            "{g} against {w}, from {start}"
        );
    }
}

#[test]
fn weights_are_grouped_whole_and_every_one_needs_a_gradient() {
    let device = Device::flex();
    let a = ParamId::new();
    let b = ParamId::new();
    let c = ParamId::new();
    let moments = Moments::new(&[(a, GROUP - 10), (b, 20), (c, 5)], &device);
    assert_eq!(moments.groups.len(), 2);
    assert_eq!(moments.count(), GROUP + 15);
    let mut sums = HashMap::from([(a, Tensor::zeros([GROUP - 10], &device))]);
    assert!(moments.gather(&mut sums).is_err());
}
