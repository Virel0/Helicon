//! `helicon-train codes`: each line's recording turned into the speech codec's codes, the
//! frames `speech` trains on, as the publisher's fine-tuning prepares its data.
//!
//! The lines are JSON Lines, each with the path of its recording (`audio`, 24 kHz mono WAV);
//! each is written out as it came with its codes added (`audio_codes`, sixteen for each frame).
//! Each recording is encoded alone, so its codes don't depend on the lines around it.

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use burn::tensor::{Device, Tensor, TensorData};
use helicon_models::speech::CodecConfig;
use serde_json::Value;

use crate::speech::read_recording;

/// Writes the lines in `lines` to `out` with the codes of their recordings, made with the codec
/// encoder in `encoder`.
///
/// # Errors
///
/// A file can't be read or written, a line isn't JSON or has no recording, or a recording isn't
/// 24 kHz mono.
pub fn run([lines, encoder, out]: [&Path; 3], device: &Device) -> Result<(), String> {
    let config = CodecConfig::qwen3_tts_12hz();
    let bytes =
        std::fs::read(encoder).map_err(|e| format!("{} can't be read: {e}", encoder.display()))?;
    let encoder = config.load(bytes, device).map_err(|e| e.to_string())?;
    let text = std::fs::read_to_string(lines)
        .map_err(|e| format!("{} can't be read: {e}", lines.display()))?;
    let mut file = std::fs::File::create(out)
        .map_err(|e| format!("{} can't be written: {e}", out.display()))?;
    let started = Instant::now();
    let (mut count, mut seconds) = (0_usize, 0.0_f64);
    for (number, line) in text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
    {
        let at = || format!("{} line {}", lines.display(), number + 1);
        let mut value: Value = serde_json::from_str(line).map_err(|e| format!("{}: {e}", at()))?;
        let audio = value
            .get("audio")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{}: no recording (`audio`)", at()))?;
        let samples = read_recording(Path::new(audio))?;
        if samples.is_empty() {
            return Err(format!("{}: {audio} is empty", at()));
        }
        let length = samples.len();
        let sound = Tensor::<2>::from_data(TensorData::new(samples, [1, length]), device);
        let codes = encoder
            .encode(sound)
            .into_data()
            .convert::<i64>()
            .try_to_vec::<i64>()
            .map_err(|e| format!("{e:?}"))?;
        let frames: Vec<Vec<i64>> = codes
            .chunks(config.codebooks)
            .map(<[i64]>::to_vec)
            .collect();
        if let Some(fields) = value.as_object_mut() {
            fields.insert("audio_codes".to_owned(), frames.into());
        }
        let written = serde_json::to_string(&value).map_err(|e| e.to_string())?;
        writeln!(file, "{written}")
            .map_err(|e| format!("{} can't be written: {e}", out.display()))?;
        count += 1;
        #[allow(clippy::cast_precision_loss, reason = "samples of a recording")]
        {
            seconds += length as f64 / f64::from(helicon_models::speech::codec::SAMPLE_RATE);
        }
        if count % 50 == 0 {
            println!(
                "{count} lines, {seconds:.0} s of sound in {:.0} s",
                started.elapsed().as_secs_f64()
            );
        }
    }
    println!(
        "{count} lines, {seconds:.0} s of sound in {:.1} s; written to {}",
        started.elapsed().as_secs_f64(),
        out.display()
    );
    Ok(())
}
