//! `helicon-eval check pp-ocrv6-small-rec`: Helicon's text reader against the publisher's own.
//!
//! The reference is fixtures made once with the publisher's Python code
//! (`fixtures/pp-ocrv6/make_reader.py`): crops of one line each, text rendered with the Noto
//! CJK fonts on backgrounds from formulas, rebuilt here from the same numbers (`pictures.rs`).
//! Two of them are vertical text, turned before reading. For every line the turn and the
//! resized pixels are checked against the publisher's (their SHA-256, so to the last bit), then
//! the probabilities of the three most likely classes at every step, then the text and score
//! read from them.

use std::path::Path;
use std::time::{Duration, Instant};

use burn::tensor::Device;
use helicon_models::TextReader;
use helicon_models::text_reader::{CLASSES, HEIGHT, upright};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::pictures::Spec;

/// The most a probability may differ from the publisher's. The publisher's own two runtimes,
/// PaddlePaddle and ONNX Runtime, differ by up to 2e-5 on these lines; a wrong weight, padding
/// or stride changes them by far more.
const PROBABILITY_TOLERANCE: f32 = 1.0e-3;

/// The most a line's score may differ.
const SCORE_TOLERANCE: f32 = 1.0e-3;

/// The fixtures.
#[derive(Deserialize)]
struct Fixtures {
    top: usize,
    lines: Vec<Line>,
}

/// One line and what the publisher's code made of it.
#[derive(Deserialize)]
struct Line {
    #[serde(flatten)]
    spec: Spec,
    reader: Reference,
}

/// The publisher's pre-processing, probabilities and text for a line.
#[derive(Deserialize)]
struct Reference {
    rotated: bool,
    input: [usize; 2],
    padded: usize,
    input_sha256: String,
    classes: Vec<usize>,
    probabilities: Vec<f32>,
    text: String,
    score: f32,
    onnx_max_difference: f64,
}

/// Checks the converted `file`, with the dictionary `characters` the converter wrote beside
/// it, against the fixtures, printing each line's agreement and how long the reader took.
pub fn run(file: &Path, characters: &Path, fixtures: &Path, device: &Device) -> Result<(), String> {
    let bytes =
        std::fs::read(file).map_err(|e| format!("{} can't be read: {e}", file.display()))?;
    let reader = TextReader::load(bytes, device).map_err(|e| e.to_string())?;
    let characters = std::fs::read_to_string(characters)
        .map_err(|e| format!("{} can't be read: {e}", characters.display()))?;
    let characters = TextReader::characters(&characters);
    if characters.len() + 2 != CLASSES {
        return Err(format!(
            "{} characters, not the {} the model reads",
            characters.len(),
            CLASSES - 2
        ));
    }
    let text = std::fs::read_to_string(fixtures)
        .map_err(|e| format!("{} can't be read: {e}", fixtures.display()))?;
    let fixtures: Fixtures =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", fixtures.display()))?;
    let mut failures = Vec::new();
    let mut texts = 0;
    for line in &fixtures.lines {
        let problems = check(&reader, &characters, line, fixtures.top, device)?;
        texts += usize::from(problems.is_empty());
        let name = &line.spec.name;
        failures.extend(problems.into_iter().map(|p| format!("{name}: {p}")));
    }
    if failures.is_empty() {
        println!(
            "pp-ocrv6-small-rec: every line agrees with the publisher's ({texts}/{} read the same)",
            fixtures.lines.len()
        );
        Ok(())
    } else {
        Err(failures.join("\n"))
    }
}

/// One line's checks: what disagrees, printing how far each measure is.
fn check(
    reader: &TextReader,
    characters: &[String],
    line: &Line,
    top: usize,
    device: &Device,
) -> Result<Vec<String>, String> {
    let (spec, reference) = (&line.spec, &line.reader);
    let rgb = spec.rgb()?;
    let (pixels, width, height) =
        upright(&rgb, spec.width, spec.height).map_err(|e| e.to_string())?;
    let rotated = (width, height) != (spec.width, spec.height);
    let (resized_width, padded) = TextReader::input_size(width, height);
    let mut problems = Vec::new();
    if rotated != reference.rotated {
        problems.push(format!("turned: {rotated}, not {}", reference.rotated));
    }
    if [HEIGHT, resized_width] != reference.input || padded != reference.padded {
        problems.push(format!(
            "read at {resized_width} of {padded}, not {:?} of {}",
            reference.input, reference.padded
        ));
        return Ok(problems);
    }
    let resized = helicon_models::picture::resize(&pixels, width, height, 3, resized_width, HEIGHT)
        .map_err(|e| e.to_string())?;
    let bgr: Vec<u8> = resized
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|&[r, g, b]| [b, g, r])
        .collect();
    let digest: String = Sha256::digest(&bgr)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if digest != reference.input_sha256 {
        problems.push("the resized pixels differ from the publisher's".to_owned());
    }
    let (probabilities, took) = timed(reader, &rgb, spec, device)?;
    let steps = probabilities.len() / CLASSES;
    if reference.classes.len() != steps * top {
        problems.push(format!(
            "{steps} steps, the publisher's {}",
            reference.classes.len() / top.max(1)
        ));
        return Ok(problems);
    }
    let mut gap = 0.0_f32;
    let mut leaders = 0;
    for (step, (classes, theirs)) in reference
        .classes
        .chunks(top)
        .zip(reference.probabilities.chunks(top))
        .enumerate()
    {
        let row = probabilities
            .get(step * CLASSES..(step + 1) * CLASSES)
            .unwrap_or(&[]);
        for (&class, &p) in classes.iter().zip(theirs) {
            let d = (row.get(class).copied().unwrap_or(f32::NAN) - p).abs();
            gap = if d.is_nan() {
                f32::INFINITY
            } else {
                gap.max(d)
            };
        }
        let best =
            row.iter().enumerate().fold(
                (0, f32::NEG_INFINITY),
                |b, (i, &p)| if p > b.1 { (i, p) } else { b },
            );
        leaders += usize::from(classes.first() == Some(&best.0));
    }
    let (text, score) = TextReader::decode(&probabilities, characters);
    println!(
        "{:<8} {}×{}{}  {resized_width} of {padded}  steps {leaders}/{steps}  probabilities {gap:.1e} (onnx {:.1e})  score {:.1e}  {}  {:.1} ms",
        spec.name,
        spec.width,
        spec.height,
        if rotated { " turned" } else { "" },
        reference.onnx_max_difference,
        (score - reference.score).abs(),
        if text == reference.text {
            "same text"
        } else {
            "other text"
        },
        took.as_secs_f64() * 1000.0
    );
    if gap > PROBABILITY_TOLERANCE {
        problems.push(format!("a probability differs by {gap}"));
    }
    if text != reference.text {
        problems.push(format!("read {text:?}, not {:?}", reference.text));
    }
    if (score - reference.score).abs() > SCORE_TOLERANCE {
        problems.push(format!("scored {score}, not {}", reference.score));
    }
    Ok(problems)
}

/// The probabilities for a line, and how long reading the crop and the model took, the fastest
/// of three runs after one to warm up.
fn timed(
    reader: &TextReader,
    rgb: &[u8],
    spec: &Spec,
    device: &Device,
) -> Result<(Vec<f32>, Duration), String> {
    let mut best = Duration::MAX;
    let mut probabilities = Vec::new();
    for run in 0..4 {
        let started = Instant::now();
        let (input, _) =
            TextReader::prepare(rgb, spec.width, spec.height, device).map_err(|e| e.to_string())?;
        probabilities = reader
            .probabilities(input)
            .into_data()
            .try_into_vec::<f32>()
            .map_err(|e| format!("the probabilities can't be read: {e:?}"))?;
        if run > 0 {
            best = best.min(started.elapsed());
        }
    }
    Ok((probabilities, best))
}
