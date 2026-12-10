use super::*;

fn tone(hz: f64, length: usize) -> Vec<f32> {
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "a test tone"
    )]
    (0..length)
        .map(|i| {
            (std::f64::consts::TAU * hz * i as f64 / f64::from(SAMPLE_RATE)).sin() as f32 * 0.5
        })
        .collect()
}

#[test]
fn a_segment_has_336_frames() {
    assert_eq!(spectrum::frame_count(343_980), 336);
    assert_eq!(spectrum::frame_count(1024), 1);
    assert_eq!(spectrum::frame_count(1025), 2);
}

#[test]
fn a_tone_lands_in_its_bin() {
    let transforms = spectrum::Transforms::new();
    // Bin 100 is 100 × 44,100 / 4,096 Hz.
    let samples = tone(100.0 * 44_100.0 / 4096.0, 20_000);
    let frames = spectrum::frame_count(samples.len());
    let (real, imaginary) = transforms.spectrogram(&samples).unwrap();
    assert_eq!(real.len(), spectrum::BINS * frames);
    let frame = frames / 2;
    let power = |bin: usize| {
        let at = bin * frames + frame;
        real[at].powi(2) + imaginary[at].powi(2)
    };
    let loudest = (0..spectrum::BINS)
        .max_by(|&a, &b| power(a).total_cmp(&power(b)))
        .unwrap();
    assert_eq!(loudest, 100);
}

#[test]
fn the_inverse_gives_the_sound_back() {
    let transforms = spectrum::Transforms::new();
    let length = 30_000;
    let a = tone(440.0, length);
    let b = tone(1234.5, length);
    let samples: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + 0.5 * y).collect();
    let (real, imaginary) = transforms.spectrogram(&samples).unwrap();
    let back = transforms.sound(&real, &imaginary, length).unwrap();
    assert_eq!(back.len(), length);
    let gap = |range: std::ops::Range<usize>| {
        samples[range.clone()]
            .iter()
            .zip(&back[range])
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    };
    // Away from the ends every frame is there, so the sound comes back (the highest bin, left
    // out, holds next to nothing).
    let frames = spectrum::frame_count(length);
    assert!(gap(1536..frames * 1024 - 1536) < 1e-5);
    // Near the ends the frames left out count as silence, so the sound comes back quieter there:
    // by 0.284649 at most for this sound, as the publisher's `_spec` and `_ispec` give it.
    assert!(
        (gap(0..length) - 0.284_649).abs() < 1e-5,
        "{}",
        gap(0..length)
    );
    assert!(transforms.sound(&real[1..], &imaginary, length).is_err());
}

#[test]
fn sound_too_short_to_reflect_is_refused() {
    let transforms = spectrum::Transforms::new();
    assert!(transforms.spectrogram(&[0.0; 1000]).is_err());
    assert!(transforms.spectrogram(&[0.0; 3000]).is_ok());
}
