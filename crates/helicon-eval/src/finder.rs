//! `helicon-eval check pp-ocrv6-small-det`: Helicon's text finder against the publisher's own.
//!
//! The reference is fixtures made once with the publisher's Python code
//! (`fixtures/pp-ocrv6/make_finder.py`): pictures of text rendered with the Noto CJK fonts on
//! backgrounds from formulas, rebuilt here from the same numbers (`pictures.rs`). For every
//! picture the resized pixels are checked against the publisher's (their SHA-256, so to the
//! last bit), then the probability map (every row's and every column's sum, the points above
//! the threshold, and two windows of 16 × 16 points), then the boxes Helicon's post-processing
//! finds in Helicon's map against the ones the publisher's finds in the publisher's.

use std::path::Path;
use std::time::{Duration, Instant};

use burn::tensor::Device;
use helicon_models::TextFinder;
use helicon_models::text_finder::boxes::boxes;
use helicon_models::text_finder::{Found, Settings};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::pictures::Spec;

/// The most a probability may differ from the publisher's. The publisher's own two runtimes,
/// PaddlePaddle and ONNX Runtime, differ by up to 8e-4 on these pictures; a wrong weight,
/// padding or stride changes them by far more.
const MAP_TOLERANCE: f32 = 2.0e-3;

/// The most a row's or a column's sum may differ, for each point summed (the fixtures keep
/// four places).
const SUM_TOLERANCE: f64 = 2.0e-4;

/// The largest share of the points above the threshold that may be on the other side of it.
const ABOVE_TOLERANCE: f64 = 5.0e-3;

/// The most a box's corner may be from the publisher's, in pixels.
const CORNER_TOLERANCE: i32 = 2;

/// The most a box's score may differ.
const BOX_SCORE_TOLERANCE: f64 = 2.0e-3;

/// The fixtures.
#[derive(Deserialize)]
struct Fixtures {
    settings: Recorded,
    pictures: Vec<Picture>,
}

/// The publisher's post-processing settings, as recorded.
#[derive(Deserialize)]
struct Recorded {
    limit_side_len: usize,
    thresh: f32,
    box_thresh: f64,
    unclip_ratio: f64,
    max_candidates: usize,
}

/// One picture and what the publisher's code made of it.
#[derive(Deserialize)]
struct Picture {
    #[serde(flatten)]
    spec: Spec,
    finder: Reference,
}

/// The publisher's pre-processing, map and boxes for a picture.
#[derive(Deserialize)]
struct Reference {
    input: [usize; 2],
    input_sha256: String,
    row_sums: Vec<f64>,
    column_sums: Vec<f64>,
    above: usize,
    windows: Vec<Window>,
    boxes: Vec<[[i32; 2]; 4]>,
    scores: Vec<f64>,
    onnx_max_difference: f64,
}

/// A square of the map in full.
#[derive(Deserialize)]
struct Window {
    top: usize,
    left: usize,
    values: Vec<f32>,
}

/// Checks the converted `file` against the fixtures, printing each picture's agreement and
/// how long the finder took.
pub fn run(file: &Path, fixtures: &Path, device: &Device) -> Result<(), String> {
    let bytes =
        std::fs::read(file).map_err(|e| format!("{} can't be read: {e}", file.display()))?;
    let finder = TextFinder::load(bytes, device).map_err(|e| e.to_string())?;
    let text = std::fs::read_to_string(fixtures)
        .map_err(|e| format!("{} can't be read: {e}", fixtures.display()))?;
    let fixtures: Fixtures =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", fixtures.display()))?;
    let recorded = &fixtures.settings;
    // The publisher's settings for this model don't dilate, so neither do its fixtures.
    let settings = Settings {
        dilation: false,
        ..Settings::default()
    };
    if recorded.limit_side_len != helicon_models::text_finder::LIMIT
        || recorded.thresh != settings.threshold
        || recorded.box_thresh != settings.box_threshold
        || recorded.unclip_ratio != settings.unclip_ratio
        || recorded.max_candidates != settings.max_candidates
    {
        return Err("the fixtures were made with other settings than Helicon's".to_owned());
    }
    let mut failures = Vec::new();
    for picture in &fixtures.pictures {
        let problems = check(&finder, picture, &settings, device)?;
        let name = &picture.spec.name;
        failures.extend(problems.into_iter().map(|p| format!("{name}: {p}")));
    }
    if failures.is_empty() {
        println!("pp-ocrv6-small-det: every picture agrees with the publisher's");
        Ok(())
    } else {
        Err(failures.join("\n"))
    }
}

/// One picture's checks: what disagrees, printing how far each measure is.
fn check(
    finder: &TextFinder,
    picture: &Picture,
    settings: &Settings,
    device: &Device,
) -> Result<Vec<String>, String> {
    let (spec, reference) = (&picture.spec, &picture.finder);
    let rgb = spec.rgb()?;
    let (width, height) = TextFinder::input_size(spec.width, spec.height);
    let mut problems = Vec::new();
    if [height, width] != reference.input {
        problems.push(format!(
            "read at {width}×{height}, not {:?}",
            reference.input
        ));
        return Ok(problems);
    }
    let resized = helicon_models::picture::resize(&rgb, spec.width, spec.height, 3, width, height)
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
    let (map, took) = timed(finder, &rgb, spec, device)?;
    let found = boxes(&map, (width, height), (spec.width, spec.height), settings);
    let sums = widest_sum(&map, width, height, reference);
    let window = widest_window(&map, width, reference);
    let above = map.iter().filter(|&&p| p > settings.threshold).count();
    let agree = agreement(&found, reference);
    println!(
        "{:<9} {width}×{height}  map {window:.1e} (onnx {:.1e})  sums {sums:.1e}  above {above}/{}  boxes {}/{} ({} exact, scores {:.1e})  {:.0} ms",
        spec.name,
        reference.onnx_max_difference,
        reference.above,
        agree.matched,
        reference.boxes.len(),
        agree.exact,
        agree.score_gap,
        took.as_secs_f64() * 1000.0
    );
    if window > MAP_TOLERANCE {
        problems.push(format!("a probability differs by {window}"));
    }
    #[allow(clippy::cast_precision_loss, reason = "picture sides")]
    let sum_limit = SUM_TOLERANCE * width.max(height) as f64;
    if sums > sum_limit {
        problems.push(format!("a row's or a column's sum differs by {sums}"));
    }
    #[allow(clippy::cast_precision_loss, reason = "point counts")]
    let flipped = above.abs_diff(reference.above) as f64 / reference.above.max(1) as f64;
    if flipped > ABOVE_TOLERANCE {
        problems.push(format!(
            "{above} points pass the threshold, not {}",
            reference.above
        ));
    }
    if agree.matched != reference.boxes.len() || found.len() != reference.boxes.len() {
        problems.push(format!(
            "{} boxes, {} of the publisher's {} within {CORNER_TOLERANCE} px",
            found.len(),
            agree.matched,
            reference.boxes.len()
        ));
    }
    Ok(problems)
}

/// The map for a picture, and how long reading the picture, the map and the boxes took, the
/// fastest of three runs after one to warm up.
fn timed(
    finder: &TextFinder,
    rgb: &[u8],
    spec: &Spec,
    device: &Device,
) -> Result<(Vec<f32>, Duration), String> {
    let mut best = Duration::MAX;
    let mut map = Vec::new();
    for run in 0..4 {
        let started = Instant::now();
        let input =
            TextFinder::prepare(rgb, spec.width, spec.height, device).map_err(|e| e.to_string())?;
        let [_, _, height, width] = input.dims();
        map = finder
            .probabilities(input)
            .into_data()
            .try_into_vec::<f32>()
            .map_err(|e| format!("the map can't be read: {e:?}"))?;
        let _ = boxes(
            &map,
            (width, height),
            (spec.width, spec.height),
            &Settings::default(),
        );
        if run > 0 {
            best = best.min(started.elapsed());
        }
    }
    Ok((map, best))
}

/// The largest difference in a row's or a column's sum.
fn widest_sum(map: &[f32], width: usize, height: usize, reference: &Reference) -> f64 {
    let rows = map
        .chunks_exact(width)
        .map(|row| row.iter().map(|&p| f64::from(p)).sum::<f64>());
    let columns = (0..width).map(|x| {
        (0..height)
            .filter_map(|y| map.get(y * width + x))
            .map(|&p| f64::from(p))
            .sum::<f64>()
    });
    let row_gap = rows
        .zip(&reference.row_sums)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let column_gap = columns
        .zip(&reference.column_sums)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    if reference.row_sums.len() != height || reference.column_sums.len() != width {
        return f64::INFINITY;
    }
    row_gap.max(column_gap)
}

/// The largest difference in the fixtures' windows.
fn widest_window(map: &[f32], width: usize, reference: &Reference) -> f32 {
    let mut gap = 0.0_f32;
    for window in &reference.windows {
        for (i, &theirs) in window.values.iter().enumerate() {
            let (y, x) = (window.top + i / 16, window.left + i % 16);
            let ours = map.get(y * width + x).copied().unwrap_or(f32::NAN);
            let d = (ours - theirs).abs();
            gap = if d.is_nan() {
                f32::INFINITY
            } else {
                gap.max(d)
            };
        }
    }
    gap
}

/// How the boxes agree with the publisher's: how many of theirs Helicon found within the
/// tolerances, how many of those with every corner the same, and the widest gap between
/// scores.
fn agreement(found: &[Found], reference: &Reference) -> Agreement {
    let mut agreement = Agreement::default();
    let mut used = vec![false; found.len()];
    for (corners, &score) in reference.boxes.iter().zip(&reference.scores) {
        let gap = |f: &Found| {
            f.corners
                .iter()
                .zip(corners)
                .flat_map(|(a, b)| [(a[0] - b[0]).abs(), (a[1] - b[1]).abs()])
                .max()
                .unwrap_or(0)
        };
        let best = found
            .iter()
            .enumerate()
            .filter(|(i, _)| !used.get(*i).copied().unwrap_or(true))
            .min_by_key(|(_, f)| gap(f));
        if let Some((i, f)) = best
            && gap(f) <= CORNER_TOLERANCE
            && (f.score - score).abs() <= BOX_SCORE_TOLERANCE
        {
            if let Some(u) = used.get_mut(i) {
                *u = true;
            }
            agreement.matched += 1;
            agreement.exact += usize::from(gap(f) == 0);
            agreement.score_gap = agreement.score_gap.max((f.score - score).abs());
        }
    }
    agreement
}

/// How the boxes agree with the publisher's.
#[derive(Default)]
struct Agreement {
    /// The publisher's boxes found within the tolerances.
    matched: usize,
    /// Those of them with every corner the same.
    exact: usize,
    /// The widest gap between a matched box's score and the publisher's.
    score_gap: f64,
}
