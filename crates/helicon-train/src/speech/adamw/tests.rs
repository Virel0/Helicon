use super::*;

const SETTINGS: Settings = Settings {
    rate: 2.0e-6,
    beta1: 0.9,
    beta2: 0.999,
    epsilon: 1.0e-8,
    weight_decay: 0.01,
};

fn bf16_bits(value: f32) -> u16 {
    #[allow(clippy::cast_possible_truncation, reason = "the top 16 bits")]
    let bits = (value.to_bits() >> 16) as u16;
    bits
}

#[test]
fn rounding_keeps_a_bfloat16_and_is_unbiased_between_two() {
    for value in [1.0_f32, -0.375, 3.051_757_8e-5] {
        let bits = bf16_bits(value);
        assert!((0..=u16::MAX).all(|n| round_stochastically(value, n) == bits));
    }
    // A quarter of the way from 1.0 to the next bfloat16 (1 + 2^-7), either sign.
    for sign in [1.0_f32, -1.0] {
        let value = sign * (1.0 + 0.25 / 128.0);
        let mean: f64 = (0..=u16::MAX)
            .map(|n| f64::from(widen(round_stochastically(value, n))))
            .sum::<f64>()
            / 65_536.0;
        assert!((mean - f64::from(value)).abs() < 1e-9, "{mean} for {value}");
        let up = (0..=u16::MAX)
            .filter(|&n| widen(round_stochastically(value, n)).abs() > 1.0)
            .count();
        assert_eq!(up, 16_384);
    }
}

#[test]
fn a_step_lands_beside_plain_adamw() {
    let weights = [0.5_f32, -0.25, 1.0e-3, 2.0];
    let grads = [0.1_f32, -3.0, 1.0e-4, 0.0];
    let settings = Settings {
        rate: 1.0e-2,
        ..SETTINGS
    };
    let mut slot = Slot::new(weights.iter().map(|&w| bf16_bits(w)).collect());
    update(&mut slot, &grads, 1, &settings, 7);
    for ((&w, &g), &bits) in weights.iter().zip(&grads).zip(&slot.bits) {
        // After one step the corrected moments are the gradient and its square.
        let plain = w * (1.0 - 1.0e-4) - 1.0e-2 * g / ((g * g).sqrt() + 1.0e-8);
        let got = widen(bits);
        let below = widen(bf16_bits(plain));
        let above = widen(bf16_bits(plain) + 1);
        assert!(got == below || got == above, "{got} beside {plain}");
    }
}

#[test]
fn steps_smaller_than_a_bfloat16_step_still_move_the_weights() {
    let n = 1_000_000;
    let mut slot = Slot::new(vec![bf16_bits(1.0); n]);
    let grads = vec![1.0_f32; n];
    update(&mut slot, &grads, 1, &SETTINGS, 3);
    let mean: f64 = slot.bits.iter().map(|&b| f64::from(widen(b))).sum::<f64>() / n as f64;
    // Nearest rounding would leave every weight at 1.0; the mean moves by the step.
    let expected = 1.0 - 2.0e-6 * (1.0 + 0.01);
    assert!(
        (mean - expected).abs() < 4.0e-7,
        "{mean} against {expected}"
    );
    assert!(slot.bits.iter().any(|&b| b != bf16_bits(1.0)));
}

#[test]
fn the_same_seed_rounds_the_same_way() {
    let grads: Vec<f32> = (0..50_000).map(|i| (i as f32 * 0.1).sin()).collect();
    let start: Vec<u16> = (0..50_000)
        .map(|i| bf16_bits((i as f32 * 0.3).cos()))
        .collect();
    let run = |seed| {
        let mut slot = Slot::new(start.clone());
        update(&mut slot, &grads, 1, &SETTINGS, seed);
        slot.bits
    };
    assert_eq!(run(5), run(5));
    assert_ne!(run(5), run(6));
}
