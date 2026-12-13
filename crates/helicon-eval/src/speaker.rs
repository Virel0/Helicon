//! `helicon-eval check qwen3-tts-12hz-1.7b-speaker-encoder`: Helicon's speaker encoder against
//! the publisher's `qwen_tts` code.
//!
//! The reference is fixtures made once with the publisher's code at full precision
//! (`fixtures/qwen3-tts/make_speaker.py`) over a recording made of tones from a formula both
//! sides follow: the spectrogram's mean of every frame, every band of three frames (the first
//! two, which read the padding, and one in the middle), and the speaker's vector.

use std::path::Path;

use burn::tensor::Device;
use helicon_models::speech::SpeakerConfig;
use helicon_models::speech::speaker::mel;
use serde::Deserialize;

use crate::beats::widest;

/// The most a spectrogram value may differ from the reference's, for values of about -11 to 4.
/// The reference works at 32 bits and Helicon at 64; in the quietest bands (about -10) the
/// reference's own rounding moves it by up to 1e-3 from the same steps at 64 bits, which is
/// where the largest gap seen, 9.6e-4, is.
const MEL_TOLERANCE: f32 = 2.0e-3;

/// The most a value of the speaker's vector may differ from the reference's, for values of
/// about 0.5 at most. Both sides work at 32 bits, summing in different orders; the largest gap
/// seen was 9e-6.
const TOLERANCE: f32 = 1.0e-4;

/// The fixtures.
#[derive(Deserialize)]
struct Fixtures {
    samples: usize,
    frames: usize,
    frame_means: Vec<f32>,
    mel: std::collections::BTreeMap<String, Vec<f32>>,
    vector: Vec<f32>,
}

/// The recording at sample `n`, as `make_speaker.py` makes it.
fn sample(n: usize) -> f32 {
    use std::f64::consts::TAU;
    #[allow(clippy::cast_precision_loss, reason = "a few seconds of samples")]
    let t = n as f64 / f64::from(mel::SAMPLE_RATE);
    let value = 0.3 * (TAU * 155.0 * t + 3.0 * (TAU * 0.9 * t).sin()).sin()
        + 0.12 * (TAU * 1230.0 * t).sin() * (0.6 + 0.4 * (TAU * 2.3 * t).sin())
        + 0.05 * (TAU * 4100.0 * t + 0.5).sin();
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the reference reads 32 bits"
    )]
    let value = value as f32;
    value
}

/// Checks the converted `file` against the fixtures, on `device`.
pub fn run(file: &Path, fixtures: &Path, device: &Device) -> Result<(), String> {
    let read = |path: &Path| {
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let fixtures: Fixtures =
        serde_json::from_slice(&read(fixtures)?).map_err(|e| format!("the fixtures: {e}"))?;
    let encoder = SpeakerConfig::qwen3_tts_1_7b()
        .load(read(file)?, device)
        .map_err(|e| e.to_string())?;
    let samples: Vec<f32> = (0..fixtures.samples).map(sample).collect();
    let started = std::time::Instant::now();
    let mels = mel::spectrogram(&samples).map_err(|e| e.to_string())?;
    let frames = mels.len() / mel::BANDS;
    let mut failures = Vec::new();
    if frames != fixtures.frames {
        return Err(format!(
            "{frames} frames, the reference has {}",
            fixtures.frames
        ));
    }
    #[allow(clippy::cast_precision_loss, reason = "128 bands")]
    let means: Vec<f32> = mels
        .chunks(mel::BANDS)
        .map(|f| f.iter().sum::<f32>() / mel::BANDS as f32)
        .collect();
    let mut mel_gap = widest(&means, &fixtures.frame_means)?;
    for (frame, theirs) in &fixtures.mel {
        let f: usize = frame
            .parse()
            .map_err(|_| format!("frame {frame} isn't a number"))?;
        let ours = mels
            .get(f * mel::BANDS..(f + 1) * mel::BANDS)
            .ok_or_else(|| format!("no frame {f}"))?;
        mel_gap = mel_gap.max(widest(ours, theirs)?);
    }
    let mel_ok = mel_gap <= MEL_TOLERANCE;
    println!(
        "spectrogram: {frames} frames, largest gap {mel_gap:.2e}  {}",
        if mel_ok { "agrees" } else { "DIFFERS" }
    );
    if !mel_ok {
        failures.push("the spectrogram");
    }
    let vector = encoder
        .embed(&samples, device)
        .map_err(|e| e.to_string())?
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("{e:?}"))?;
    let seconds = started.elapsed().as_secs_f64();
    let gap = widest(&vector, &fixtures.vector)?;
    let dot: f64 = vector
        .iter()
        .zip(&fixtures.vector)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum();
    let norm = |v: &[f32]| v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    let cosine = dot / (norm(&vector) * norm(&fixtures.vector));
    let ok = gap <= TOLERANCE;
    println!(
        "speaker's vector: {} wide, largest gap {gap:.2e}, cosine similarity {cosine:.7}  {}  {seconds:.1} s",
        vector.len(),
        if ok { "agrees" } else { "DIFFERS" }
    );
    if !ok {
        failures.push("the speaker's vector");
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "differs from the reference on {}",
            failures.join(", ")
        ))
    }
}
