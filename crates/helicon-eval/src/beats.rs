//! `helicon-eval check beat-this` (or `beat-this-small`): Helicon's beat tracker against the
//! publisher's own.
//!
//! There's no Rust implementation of Beat This! to compare with, so the reference is fixtures
//! made once with the publisher's Python code (`fixtures/beat-this/make.py`). Each clip is a drum
//! pattern made from a formula both sides follow, so no audio is committed. For every clip
//! Helicon's spectrogram is checked against the publisher's (each frame's sum and every band of
//! three frames), then its scores for every frame against the publisher's, then the beats and
//! downbeats found from Helicon's scores, and from the publisher's, against the publisher's.

use std::path::Path;

use burn::tensor::{Device, Tensor};
use helicon_models::BeatTrackerConfig;
use helicon_models::beats::{self, mel};
use serde::Deserialize;

/// The most a spectrogram value may differ from the publisher's.
const MEL_TOLERANCE: f32 = 1.0e-3;

/// The most a frame's score may differ from the publisher's.
const SCORE_TOLERANCE: f32 = 1.0e-2;

/// The most a beat time may differ from the publisher's (the fixtures keep six places).
const TIME_TOLERANCE: f64 = 1.0e-5;

/// The fixtures.
#[derive(Deserialize)]
struct Fixtures {
    sample_rate: u32,
    clips: Vec<Clip>,
}

/// One clip, and what the publisher's code made of it.
#[derive(Deserialize)]
struct Clip {
    name: String,
    seconds: f64,
    bpm: f64,
    metre: u64,
    seed: u64,
    samples: usize,
    frames: usize,
    frame_sums: Vec<f32>,
    full_frames: std::collections::BTreeMap<String, Vec<f32>>,
    checkpoints: std::collections::BTreeMap<String, Found>,
}

/// One checkpoint's scores and beats for a clip.
#[derive(Deserialize)]
struct Found {
    beat: Vec<f32>,
    downbeat: Vec<f32>,
    beats: Vec<f64>,
    downbeats: Vec<f64>,
}

/// The next state and output of SplitMix64.
pub(crate) fn splitmix(state: u64) -> (u64, u64) {
    let state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (state, z ^ (z >> 31))
}

/// A drum clip's samples, by the same formula as the fixtures' scripts: a kick on each bar's
/// first beat, a noise snare on the other beats, a noise hi-hat every half beat and a quiet low
/// tone, all in 64 bits. No beats a minute is silence.
pub(crate) fn drums(seconds: f64, bpm: f64, metre: u64, seed: u64, sample_rate: u32) -> Vec<f32> {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a clip's length in samples"
    )]
    let count = (seconds * f64::from(sample_rate)).round() as usize;
    if bpm == 0.0 {
        return vec![0.0; count];
    }
    let period = 60.0 / bpm;
    let half = period / 2.0;
    let mut state = seed;
    let tau = std::f64::consts::TAU;
    (0..count)
        .map(|i| {
            let bits;
            (state, bits) = splitmix(state);
            #[allow(clippy::cast_precision_loss, reason = "53 bits")]
            let noise = (bits >> 11) as f64 * 2.0_f64.powi(-53) * 2.0 - 1.0;
            #[allow(clippy::cast_precision_loss, reason = "a clip's samples")]
            let t = i as f64 / f64::from(sample_rate);
            let beat = (t / period).floor();
            let since = t - beat * period;
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a beat's number"
            )]
            let hit = if (beat as u64).is_multiple_of(metre) {
                let pitch = 50.0 + 100.0 * (-since * 30.0).exp();
                0.9 * (tau * pitch * since).sin() * (-since * 12.0).exp()
            } else {
                0.4 * noise * (-since * 25.0).exp()
            };
            let since_half = t - (t / half).floor() * half;
            let hat = 0.15 * noise * (-since_half * 80.0).exp();
            let tone = 0.1 * (tau * 55.0 * t).sin();
            #[allow(clippy::cast_possible_truncation, reason = "a sample")]
            let sample = (hit + hat + tone) as f32;
            sample
        })
        .collect()
}

/// The clip's samples.
fn samples(clip: &Clip, sample_rate: u32) -> Vec<f32> {
    drums(clip.seconds, clip.bpm, clip.metre, clip.seed, sample_rate)
}

/// The largest difference between two lists of the same length, or why they can't be compared.
pub(crate) fn widest(ours: &[f32], theirs: &[f32]) -> Result<f32, String> {
    if ours.len() != theirs.len() {
        return Err(format!("{} values against {}", ours.len(), theirs.len()));
    }
    Ok(ours
        .iter()
        .zip(theirs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max))
}

/// Whether two lists of times agree.
fn same_times(ours: &[f64], theirs: &[f64]) -> bool {
    ours.len() == theirs.len()
        && ours
            .iter()
            .zip(theirs)
            .all(|(a, b)| (a - b).abs() <= TIME_TOLERANCE)
}

/// The spectrogram's frames, the largest difference from the publisher's in the frames the
/// fixtures keep whole, and the largest in a frame's sum.
fn mel_gaps(spectrogram: &Tensor<2>, clip: &Clip) -> Result<(usize, f32, f32), String> {
    let [frames, bands] = spectrogram.dims();
    let values = spectrogram
        .clone()
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("{e:?}"))?;
    let rows: Vec<&[f32]> = values.chunks(bands.max(1)).collect();
    let sums: Vec<f32> = rows
        .iter()
        .map(|row| row.iter().map(|&v| f64::from(v)).sum::<f64>())
        .map(|s| {
            #[allow(clippy::cast_possible_truncation, reason = "compared at 32 bits")]
            let s = s as f32;
            s
        })
        .collect();
    let sum_gap = widest(&sums, &clip.frame_sums).map_err(|e| format!("{}: {e}", clip.name))?;
    let mut mel_gap: f32 = 0.0;
    for (frame, theirs) in &clip.full_frames {
        let ours = frame
            .parse::<usize>()
            .ok()
            .and_then(|f| rows.get(f))
            .ok_or_else(|| format!("{}: no frame {frame}", clip.name))?;
        mel_gap = mel_gap.max(widest(ours, theirs).map_err(|e| format!("{}: {e}", clip.name))?);
    }
    Ok((frames, mel_gap, sum_gap))
}

/// Checks the converted `file` of `preset` against the fixtures.
pub fn run(preset: &str, file: &Path, fixtures: &Path) -> Result<(), String> {
    let (config, label) = match preset {
        "beat-this" => (BeatTrackerConfig::beat_this(), "final0"),
        "beat-this-small" => (BeatTrackerConfig::beat_this_small(), "small0"),
        other => return Err(format!("{other} isn't a beat tracker")),
    };
    let read = |path: &Path| {
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let fixtures: Fixtures =
        serde_json::from_slice(&read(fixtures)?).map_err(|e| format!("the fixtures: {e}"))?;
    if fixtures.sample_rate != mel::SAMPLE_RATE {
        return Err(format!(
            "the fixtures are at {} Hz, the model reads {}",
            fixtures.sample_rate,
            mel::SAMPLE_RATE
        ));
    }
    let device = Device::flex();
    let model = config
        .load(read(file)?, &device)
        .map_err(|e| e.to_string())?;
    let front = mel::Front::new(&device);
    let mut failures = Vec::new();
    for clip in &fixtures.clips {
        let Some(found) = clip.checkpoints.get(label) else {
            return Err(format!(
                "the fixtures have no {label} scores for {}",
                clip.name
            ));
        };
        let samples = samples(clip, fixtures.sample_rate);
        if samples.len() != clip.samples {
            return Err(format!(
                "{}: {} samples made, the fixtures have {}",
                clip.name,
                samples.len(),
                clip.samples
            ));
        }
        let spectrogram = front
            .spectrogram(&samples, &device)
            .map_err(|e| e.to_string())?;
        let (frames, mel_gap, sum_gap) = mel_gaps(&spectrogram, clip)?;
        let (beat, downbeat) = model.scores(&spectrogram).map_err(|e| e.to_string())?;
        let beat_gap = widest(&beat, &found.beat).map_err(|e| format!("{}: {e}", clip.name))?;
        let downbeat_gap =
            widest(&downbeat, &found.downbeat).map_err(|e| format!("{}: {e}", clip.name))?;
        let ours = beats::beats_from_scores(&beat, &downbeat);
        let from_theirs = beats::beats_from_scores(&found.beat, &found.downbeat);
        let beats_agree =
            same_times(&ours.beats, &found.beats) && same_times(&ours.downbeats, &found.downbeats);
        let post_agrees = same_times(&from_theirs.beats, &found.beats)
            && same_times(&from_theirs.downbeats, &found.downbeats);
        // A frame's sum adds 128 values, so it's allowed 128 times the difference of one.
        #[allow(clippy::cast_precision_loss, reason = "128")]
        let mel_ok = frames == clip.frames
            && mel_gap <= MEL_TOLERANCE
            && sum_gap <= MEL_TOLERANCE * mel::BANDS as f32;
        let scores_ok = beat_gap <= SCORE_TOLERANCE && downbeat_gap <= SCORE_TOLERANCE;
        println!(
            "{:<14} {frames:>5} frames  mel {mel_gap:.2e} (sums {sum_gap:.2e})  scores {beat_gap:.2e} / {downbeat_gap:.2e}  {} beats, {} downbeats  {}",
            clip.name,
            ours.beats.len(),
            ours.downbeats.len(),
            if mel_ok && scores_ok && beats_agree && post_agrees {
                "agree"
            } else {
                "DIFFER"
            }
        );
        if !mel_ok {
            failures.push(format!("{}: the spectrogram differs", clip.name));
        }
        if !scores_ok {
            failures.push(format!("{}: the scores differ", clip.name));
        }
        if !beats_agree {
            failures.push(format!(
                "{}: the beats differ: {:?} / {:?} against {:?} / {:?}",
                clip.name, ours.beats, ours.downbeats, found.beats, found.downbeats
            ));
        }
        if !post_agrees {
            failures.push(format!(
                "{}: the publisher's scores give other beats here",
                clip.name
            ));
        }
    }
    if failures.is_empty() {
        println!("{preset}: every clip agrees with the publisher's code");
        Ok(())
    } else {
        Err(failures.join("\n"))
    }
}
