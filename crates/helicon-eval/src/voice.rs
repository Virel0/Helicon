//! Helicon's voice activity model against the publisher's own file: the same recordings,
//! chunk by chunk, through Helicon's model from the converted file and through `tract` running
//! Silero's `silero_vad_16k_op15.onnx` as it is, each carrying its own state.

use std::path::{Path, PathBuf};

use burn::tensor::Device;
use helicon_models::VoiceActivity;
use helicon_models::voice_activity::{CHUNK, CONTEXT, SAMPLE_RATE};
use tract_onnx::prelude::*;

/// The most a chunk's probability may differ from the reference's. Both compute in 32-bit
/// floats, in different orders, which moves a probability by far less; a wrong weight,
/// padding or gate order moves it by far more.
const TOLERANCE: f32 = 1.0e-4;

/// Seconds of each generated recording.
const SECONDS: usize = 4;

/// Checks the converted `file` against the ONNX file in `source`, on generated recordings and
/// on each 16 kHz mono WAV in `recordings`, printing each one's worst difference.
pub fn run(source: &Path, file: &Path, recordings: &[PathBuf]) -> Result<(), String> {
    let bytes =
        std::fs::read(file).map_err(|e| format!("{} can't be read: {e}", file.display()))?;
    let device = Device::flex();
    let ours = VoiceActivity::load(bytes, &device).map_err(|e| e.to_string())?;
    let theirs = Reference::load(&source.join("silero_vad_16k_op15.onnx"))?;

    let mut checked: Vec<(String, Vec<f32>)> = generated();
    for path in recordings {
        checked.push((path.display().to_string(), wav(path)?));
    }
    let mut worst = 0.0_f32;
    let mut timed = std::time::Duration::ZERO;
    for (name, samples) in &checked {
        let started = std::time::Instant::now();
        let a = ours
            .probabilities(samples, &device)
            .map_err(|e| e.to_string())?;
        timed += started.elapsed();
        let b = theirs.probabilities(samples)?;
        if a.len() != b.len() {
            return Err(format!("{name}: {} chunks against {}", a.len(), b.len()));
        }
        let differs = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        let speech = b.iter().filter(|&&p| p >= 0.5).count();
        worst = worst.max(differs);
        println!(
            "{differs:.2e}  {:>4} chunks, {speech:>4} speech  {name}",
            b.len()
        );
    }
    let heard: usize = checked.iter().map(|(_, samples)| samples.len()).sum();
    #[allow(clippy::cast_precision_loss, reason = "seconds of audio")]
    let seconds = heard as f64 / f64::from(SAMPLE_RATE);
    println!(
        "{seconds:.0} s of audio in {:.2} s on the CPU",
        timed.as_secs_f64()
    );
    if worst > TOLERANCE {
        return Err(format!(
            "silero-vad-16k: the worst difference is {worst:.2e}, over {TOLERANCE:.0e}"
        ));
    }
    println!("silero-vad-16k: every probability agrees with the reference to within {worst:.2e}");
    Ok(())
}

/// Recordings made here: silence, noise, a steady tone, and a voiced sound whose pitch and
/// loudness move like a voice's, with pauses.
pub fn generated() -> Vec<(String, Vec<f32>)> {
    let rate = SAMPLE_RATE as usize;
    let length = SECONDS * rate;
    #[allow(
        clippy::cast_precision_loss,
        reason = "sample counts are far below 2^24"
    )]
    let time = |i: usize| i as f32 / SAMPLE_RATE as f32;
    let mut seed: u64 = 0x5EED;
    let mut noise = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss, reason = "a random fraction")]
        let unit = (seed >> 40) as f32 / (1u64 << 24) as f32;
        unit * 2.0 - 1.0
    };
    let tau = std::f32::consts::TAU;
    let silence = vec![0.0; length];
    let hiss: Vec<f32> = (0..length).map(|_| 0.1 * noise()).collect();
    let tone: Vec<f32> = (0..length)
        .map(|i| 0.3 * (tau * 440.0 * time(i)).sin())
        .collect();
    let voiced: Vec<f32> = (0..length)
        .map(|i| {
            let t = time(i);
            // Syllables about four a second, and a pause every second.
            let loud = (tau * 2.0 * t).sin().max(0.0) * if t.fract() < 0.75 { 1.0 } else { 0.0 };
            let pitch = 120.0 + 20.0 * (tau * 0.5 * t).sin();
            // Harmonics falling off, louder near a vowel's first two formants.
            let sound: f32 = (1..=30)
                .map(|h| {
                    #[allow(clippy::cast_precision_loss, reason = "a harmonic's number")]
                    let h = h as f32;
                    let f = pitch * h;
                    let formants = (-((f - 700.0) / 150.0).powi(2)).exp()
                        + 0.6 * (-((f - 1200.0) / 200.0).powi(2)).exp();
                    (0.05 + formants) / h * (tau * f * t).sin()
                })
                .sum();
            0.3 * loud * sound + 0.005 * noise()
        })
        .collect();
    vec![
        ("silence".to_owned(), silence),
        ("noise".to_owned(), hiss),
        ("tone".to_owned(), tone),
        ("voiced".to_owned(), voiced),
    ]
}

/// A 16 kHz mono WAV's samples, from -1 to 1.
pub fn wav(path: &Path) -> Result<Vec<f32>, String> {
    let fail = |e: hound::Error| format!("{} can't be read: {e}", path.display());
    let mut reader = hound::WavReader::open(path).map_err(fail)?;
    let spec = reader.spec();
    if spec.sample_rate != SAMPLE_RATE || spec.channels != 1 {
        return Err(format!(
            "{}: {} Hz, {} channels; 16000 Hz mono is needed",
            path.display(),
            spec.sample_rate,
            spec.channels
        ));
    }
    match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.map_err(fail)).collect(),
        hound::SampleFormat::Int => {
            #[allow(clippy::cast_precision_loss, reason = "samples are at most 32 bits")]
            let scale = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| {
                    s.map(|v| {
                        #[allow(clippy::cast_precision_loss, reason = "a sample")]
                        let v = v as f32;
                        v / scale
                    })
                    .map_err(fail)
                })
                .collect()
        }
    }
}

/// The publisher's ONNX file, run by `tract`.
struct Reference {
    plan: std::sync::Arc<TypedSimplePlan>,
}

impl Reference {
    fn load(path: &Path) -> Result<Self, String> {
        let fail = |e: TractError| format!("{} can't be run: {e:#}", path.display());
        let plan = tract_onnx::onnx()
            .model_for_path(path)
            .and_then(|m| m.with_input_fact(0, f32::fact([1, CONTEXT + CHUNK]).into()))
            .and_then(|m| m.with_input_fact(1, f32::fact([2, 1, 128]).into()))
            .and_then(|m| m.with_input_fact(2, i64::fact([0_usize; 0]).into()))
            .and_then(|m| m.into_optimized())
            .and_then(|m| m.into_runnable())
            .map_err(fail)?;
        Ok(Self { plan })
    }

    /// One probability per chunk, the way the publisher's wrapper feeds the file: each chunk
    /// with the 64 samples before it (zeros at first), the state carried over.
    fn probabilities(&self, samples: &[f32]) -> Result<Vec<f32>, String> {
        let fail = |e: TractError| format!("the reference failed: {e:#}");
        let mut state = Tensor::zero::<f32>(&[2, 1, 128]).map_err(fail)?;
        let mut context = vec![0.0_f32; CONTEXT];
        let mut found = Vec::new();
        for chunk in samples.chunks(CHUNK) {
            let mut window = context.clone();
            window.extend_from_slice(chunk);
            window.resize(CONTEXT + CHUNK, 0.0);
            context = window.iter().skip(CHUNK).copied().collect();
            let input = tract_ndarray::Array2::from_shape_vec((1, CONTEXT + CHUNK), window)
                .map_err(|e| e.to_string())?
                .into_tensor();
            let rate = tensor0(i64::from(SAMPLE_RATE));
            let outputs = self
                .plan
                .run(tvec!(input.into(), state.clone().into(), rate.into()))
                .map_err(fail)?;
            let [probability, next] = outputs.as_slice() else {
                return Err("the reference gave other than two outputs".to_owned());
            };
            found.extend(
                probability
                    .to_plain_array_view::<f32>()
                    .map_err(fail)?
                    .iter(),
            );
            state = next.clone().into_tensor();
        }
        Ok(found)
    }
}
