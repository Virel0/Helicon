//! `helicon-eval check htdemucs`: Helicon's stem separator against the publisher's own.
//!
//! There's no Rust implementation of HT-Demucs to compare with, so the reference is fixtures
//! made once with the publisher's Python code (`fixtures/htdemucs/make.py`). Each clip is a
//! stereo song made from a formula both sides follow, so no audio is committed. Segments are
//! single runs of the model; songs go through the whole separation, in overlapping segments.
//! For each, every stem's and channel's loudness in blocks of 1,024 samples and every sample of
//! four short windows are compared with the publisher's.

use std::path::Path;

use burn::tensor::Device;
use helicon_models::stems::{self, spectrum::Transforms};
use serde::Deserialize;

/// The most a sample, or a block's loudness, may differ from the publisher's.
const TOLERANCE: f32 = 1.0e-3;

/// The fixtures.
#[derive(Deserialize)]
struct Fixtures {
    sample_rate: u32,
    sources: Vec<String>,
    block: usize,
    segments: Vec<Clip>,
    songs: Vec<Clip>,
}

/// One clip, and what the publisher's code made of it.
#[derive(Deserialize)]
struct Clip {
    name: String,
    seconds: f64,
    seed: u64,
    samples: usize,
    /// Stem by stem, channel by channel.
    sources: Vec<Summary>,
}

/// One stem's channel, summarised.
#[derive(Deserialize)]
struct Summary {
    rms: Vec<f32>,
    windows: std::collections::BTreeMap<String, Vec<f32>>,
}

const BPM: f64 = 110.0;
const BASS: [f64; 4] = [55.0, 55.0, 73.42, 82.41];
const VOICE: [f64; 4] = [220.0, 246.94, 261.63, 293.66];

/// The next state and output of SplitMix64.
fn splitmix(state: u64) -> (u64, u64) {
    let state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (state, z ^ (z >> 31))
}

/// A whole number of beats, notes or the like, from a count kept as a float.
fn whole(value: f64) -> usize {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a count of beats"
    )]
    let n = value as usize;
    n
}

/// The clip's two channels, by the same formula as the fixtures' script: drums (a kick on each
/// bar's first beat, a noise snare on the others, a noise hi-hat every half beat), a bass note
/// on each beat and a sung-like note with four harmonics every two beats, panned differently
/// left and right, all in 64 bits.
fn clip(clip: &Clip, sample_rate: u32) -> Vec<Vec<f32>> {
    let count = whole((clip.seconds * f64::from(sample_rate)).round());
    let period = 60.0 / BPM;
    let half = period / 2.0;
    let tau = std::f64::consts::TAU;
    let mut state = clip.seed;
    let mut left = Vec::with_capacity(count);
    let mut right = Vec::with_capacity(count);
    for i in 0..count {
        let bits;
        (state, bits) = splitmix(state);
        #[allow(clippy::cast_precision_loss, reason = "53 bits")]
        let noise = (bits >> 11) as f64 * 2.0_f64.powi(-53) * 2.0 - 1.0;
        #[allow(clippy::cast_precision_loss, reason = "a clip's samples")]
        let t = i as f64 / f64::from(sample_rate);
        let beat = (t / period).floor();
        let since = t - beat * period;
        let hit = if whole(beat).is_multiple_of(4) {
            let pitch = 50.0 + 100.0 * (-since * 30.0).exp();
            0.8 * (tau * pitch * since).sin() * (-since * 12.0).exp()
        } else {
            0.3 * noise * (-since * 25.0).exp()
        };
        let since_half = t - (t / half).floor() * half;
        let drums = hit + 0.1 * noise * (-since_half * 80.0).exp();
        let bass_hz = BASS.get(whole(beat) % 4).copied().unwrap_or(0.0);
        let bass = 0.3 * (tau * bass_hz * since).sin() * (since * 50.0).min(1.0);
        let bass = bass * (-since * 2.0).exp();
        let note = (t / (2.0 * period)).floor();
        let since_note = t - note * 2.0 * period;
        let voice_hz = VOICE.get(whole(note) % 4).copied().unwrap_or(0.0);
        let mut voice = 0.0;
        for h in 1..5 {
            voice += (tau * f64::from(h) * voice_hz * since_note).sin() / f64::from(h);
        }
        let voice = voice * (0.15 * (since_note * 20.0).min(1.0));
        #[allow(clippy::cast_possible_truncation, reason = "samples at 32 bits")]
        {
            left.push((drums + 0.8 * bass + 0.6 * voice) as f32);
            right.push((0.9 * drums + 0.8 * bass + voice) as f32);
        }
    }
    vec![left, right]
}

/// The largest difference between Helicon's stems and the fixtures' summary of the
/// publisher's, in blocks' loudness and in the windows' samples.
fn gaps(ours: &[Vec<Vec<f32>>], clip: &Clip, block: usize) -> Result<(f32, f32), String> {
    let channels: Vec<&Vec<f32>> = ours.iter().flatten().collect();
    if channels.len() != clip.sources.len() {
        return Err(format!(
            "{}: {} channels against {}",
            clip.name,
            channels.len(),
            clip.sources.len()
        ));
    }
    let mut rms_gap: f32 = 0.0;
    let mut window_gap: f32 = 0.0;
    for (values, theirs) in channels.iter().zip(&clip.sources) {
        let blocks: Vec<f32> = values
            .chunks(block.max(1))
            .map(|part| {
                let squares: f64 = part.iter().map(|&v| f64::from(v).powi(2)).sum();
                #[allow(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    reason = "a block's loudness"
                )]
                let rms = (squares / part.len() as f64).sqrt() as f32;
                rms
            })
            .collect();
        if blocks.len() != theirs.rms.len() {
            return Err(format!(
                "{}: {} blocks against {}",
                clip.name,
                blocks.len(),
                theirs.rms.len()
            ));
        }
        for (a, b) in blocks.iter().zip(&theirs.rms) {
            rms_gap = rms_gap.max((a - b).abs());
        }
        for (start, window) in &theirs.windows {
            let start: usize = start.parse().map_err(|e| format!("{}: {e}", clip.name))?;
            let ours = values
                .get(start..start + window.len())
                .ok_or_else(|| format!("{}: no window at {start}", clip.name))?;
            for (a, b) in ours.iter().zip(window) {
                window_gap = window_gap.max((a - b).abs());
            }
        }
    }
    Ok((rms_gap, window_gap))
}

/// Checks the converted `file` against the fixtures.
pub fn run(file: &Path, fixtures: &Path) -> Result<(), String> {
    let read = |path: &Path| {
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let fixtures: Fixtures =
        serde_json::from_slice(&read(fixtures)?).map_err(|e| format!("the fixtures: {e}"))?;
    if fixtures.sample_rate != stems::SAMPLE_RATE || fixtures.sources != stems::STEMS {
        return Err("the fixtures are for another sample rate or other stems".to_owned());
    }
    let device = Device::flex();
    let model = stems::load(read(file)?, &device).map_err(|e| e.to_string())?;
    let transforms = Transforms::new();
    let mut failures = Vec::new();
    let runs = fixtures
        .segments
        .iter()
        .map(|c| (c, false))
        .chain(fixtures.songs.iter().map(|c| (c, true)));
    for (clip, song) in runs {
        let channels = self::clip(clip, fixtures.sample_rate);
        if channels.first().map(Vec::len) != Some(clip.samples) {
            return Err(format!(
                "{}: the clip isn't {} samples",
                clip.name, clip.samples
            ));
        }
        let started = std::time::Instant::now();
        let ours = if song {
            model.separate(&channels, &transforms, &device)
        } else {
            model.segment(&channels, &transforms, &device)
        }
        .map_err(|e| e.to_string())?;
        let seconds = started.elapsed().as_secs_f64();
        let (rms_gap, window_gap) = gaps(&ours, clip, fixtures.block)?;
        let agrees = rms_gap <= TOLERANCE && window_gap <= TOLERANCE;
        println!(
            "{:<14} {:>5.1} s  loudness {rms_gap:.2e}  samples {window_gap:.2e}  {seconds:.1} s to separate  {}",
            clip.name,
            clip.seconds,
            if agrees { "agree" } else { "DIFFER" }
        );
        if !agrees {
            failures.push(format!("{}: the stems differ", clip.name));
        }
    }
    if failures.is_empty() {
        println!("htdemucs: every clip agrees with the publisher's code");
        Ok(())
    } else {
        Err(failures.join("\n"))
    }
}
