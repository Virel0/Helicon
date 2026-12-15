//! `helicon-eval finder-score`: how well a text finder finds the text people marked in video
//! frames, on a set kept outside Helicon.
//!
//! The folder holds `frames/<name>.png` and `labels/<name>.json`, each label file
//! `{"boxes": [{"bbox": [x0, y0, x1, y1], "kind": "text" | "ignore"}]}`; only frames with a
//! label file count. A split file (`{"dev": [...], "test": [...]}`, names with or without
//! `.png`) limits the frames to one part.
//!
//! The rules: a found box is the bounding rectangle of its corners. One mostly inside (more
//! than half its area) an `ignore` box is neither right nor wrong and is dropped; an `ignore`
//! box is never needed for recall. Found boxes are matched one to one with marked ones, the
//! most confident first, each to the unmatched marked box it overlaps most, at an
//! intersection over union of at least 0.5. Recall is also split by the marked box's shape
//! (horizontal when at least one and a half times as wide as high, vertical when as high
//! as wide, squarish otherwise) and size (its shorter side under 2% of the frame's height,
//! under 5%, or more). Coverage is the share of each marked box (on a 20 × 20 grid) inside
//! any found box, averaged; AP50 is the area under precision against recall, all points
//! interpolated. Found boxes on frames with no text to read are counted on their own.
//!
//! Every frame is read at the publisher's size and each setting's boxes are taken from the
//! same probability map. Nothing about a frame is printed, only the totals.

use std::collections::BTreeMap;
use std::path::Path;

use burn::tensor::Device;
use helicon_models::TextFinder;
use helicon_models::text_finder::boxes::boxes;
use helicon_models::text_finder::{Found, Settings};
use serde::Deserialize;

/// The thresholds each frame's boxes are found at: the publisher's, and the lower one that
/// found the most on real frames.
const THRESHOLDS: [f32; 2] = [0.2, 0.1];

/// The least intersection over union for a found box to match a marked one.
const MATCH: f64 = 0.5;

/// Cells along each side of the grid coverage is measured on.
const GRID: usize = 20;

/// A box: left, top, right, bottom.
type Rect = [f64; 4];

/// A frame's label file.
#[derive(Deserialize)]
struct Label {
    boxes: Vec<Marked>,
}

/// One marked box.
#[derive(Deserialize)]
struct Marked {
    bbox: Rect,
    kind: String,
}

/// Which frames a split file names.
#[derive(Deserialize)]
struct Split {
    #[serde(default)]
    dev: Vec<String>,
    #[serde(default)]
    test: Vec<String>,
}

/// One frame's marked boxes and its height.
struct Frame {
    text: Vec<Rect>,
    ignore: Vec<Rect>,
    height: f64,
}

/// A found box and its score.
#[derive(Clone, Copy)]
struct Detection {
    rect: Rect,
    score: f64,
}

/// The totals for one setting.
#[derive(Default)]
struct Tally {
    right: usize,
    found: usize,
    marked: usize,
    flags: Vec<(f64, bool)>,
    coverage: Vec<f64>,
    false_on_empty: usize,
    split_marked: BTreeMap<String, usize>,
    split_hit: BTreeMap<String, usize>,
}

/// Scores the text finder in `file` on the frames in `folder`, or on the part `part` of them
/// that `split` names, printing the totals for each threshold.
pub fn run(
    file: &Path,
    folder: &Path,
    split: Option<(&Path, &str)>,
    device: &Device,
) -> Result<(), String> {
    let bytes =
        std::fs::read(file).map_err(|e| format!("{} can't be read: {e}", file.display()))?;
    let finder = TextFinder::load(bytes, device).map_err(|e| e.to_string())?;
    let names = frame_names(folder, split)?;
    if names.is_empty() {
        return Err(format!("no labelled frames in {}", folder.display()));
    }
    let mut tallies: Vec<Tally> = THRESHOLDS.iter().map(|_| Tally::default()).collect();
    let mut frames = 0;
    for name in &names {
        let (rgb, width, height) = read_png(&folder.join("frames").join(format!("{name}.png")))?;
        let label = read_label(&folder.join("labels").join(format!("{name}.json")))?;
        let frame = Frame::from_label(label, height);
        let map = probabilities(&finder, &rgb, width, height, device)?;
        for (tally, &threshold) in tallies.iter_mut().zip(&THRESHOLDS) {
            let settings = Settings {
                threshold,
                ..Settings::default()
            };
            let found = boxes(&map.0, (map.1, map.2), (width, height), &settings);
            tally.add(&frame, &found);
        }
        frames += 1;
    }
    let first = tallies.first().ok_or("no settings")?;
    let empty = first
        .split_marked
        .get("frames without text")
        .copied()
        .unwrap_or(0);
    println!(
        "{frames} frames, {} text boxes, {empty} frames with no text to read",
        first.marked
    );
    for (tally, threshold) in tallies.iter().zip(THRESHOLDS) {
        println!("threshold {threshold}: {}", tally.report(empty));
    }
    Ok(())
}

/// The names of the labelled frames to score, sorted.
fn frame_names(folder: &Path, split: Option<(&Path, &str)>) -> Result<Vec<String>, String> {
    let labels = folder.join("labels");
    let entries = std::fs::read_dir(&labels)
        .map_err(|e| format!("{} can't be read: {e}", labels.display()))?;
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", labels.display()))?;
        let file = entry.file_name();
        let Some(file) = file.to_str() else {
            continue;
        };
        if let Some(name) = file.strip_suffix(".json")
            && !name.starts_with('.')
        {
            names.push(name.to_owned());
        }
    }
    names.sort();
    let Some((split, part)) = split else {
        return Ok(names);
    };
    let text = std::fs::read_to_string(split)
        .map_err(|e| format!("{} can't be read: {e}", split.display()))?;
    let parts: Split =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", split.display()))?;
    let wanted = match part {
        "dev" => parts.dev,
        "test" => parts.test,
        other => return Err(format!("{other:?} isn't dev or test")),
    };
    let wanted: Vec<&str> = wanted
        .iter()
        .map(|n| n.strip_suffix(".png").unwrap_or(n))
        .collect();
    let kept: Vec<String> = names
        .into_iter()
        .filter(|n| wanted.contains(&n.as_str()))
        .collect();
    if kept.len() != wanted.len() {
        return Err(format!(
            "the split names {} frames, {} of them labelled",
            wanted.len(),
            kept.len()
        ));
    }
    Ok(kept)
}

/// A label file.
fn read_label(path: &Path) -> Result<Label, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("{} can't be read: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// A PNG file's pixels, red, green and blue, row by row, and its size. Alpha is dropped,
/// grey is copied to all three, and 16-bit samples keep their high byte, as OpenCV's
/// `imread` reads them in colour.
pub fn read_png(path: &Path) -> Result<(Vec<u8>, usize, usize), String> {
    let file =
        std::fs::File::open(path).map_err(|e| format!("{} can't be read: {e}", path.display()))?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| format!("{}: too large", path.display()))?;
    let mut buffer = vec![0; size];
    let info = reader
        .next_frame(&mut buffer)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let (width, height) = (info.width as usize, info.height as usize);
    let channels = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => {
            return Err(format!("{}: palette left unexpanded", path.display()));
        }
    };
    let pixels = buffer
        .get(..width * height * channels)
        .ok_or_else(|| format!("{}: short picture", path.display()))?;
    let rgb = pixels
        .chunks_exact(channels)
        .flat_map(|p| match *p {
            [grey] | [grey, _] => [grey, grey, grey],
            [r, g, b, ..] => [r, g, b],
            _ => [0, 0, 0],
        })
        .collect();
    Ok((rgb, width, height))
}

/// The probability map of a frame and its size, `(map, width, height)`.
fn probabilities(
    finder: &TextFinder,
    rgb: &[u8],
    width: usize,
    height: usize,
    device: &Device,
) -> Result<(Vec<f32>, usize, usize), String> {
    let input = TextFinder::prepare(rgb, width, height, device).map_err(|e| e.to_string())?;
    let [_, _, map_height, map_width] = input.dims();
    let map = finder
        .probabilities(input)
        .into_data()
        .try_into_vec::<f32>()
        .map_err(|e| format!("the map can't be read: {e:?}"))?;
    Ok((map, map_width, map_height))
}

impl Frame {
    fn from_label(label: Label, height: usize) -> Self {
        let mut frame = Frame {
            text: Vec::new(),
            ignore: Vec::new(),
            #[allow(clippy::cast_precision_loss, reason = "a frame's height")]
            height: height as f64,
        };
        for marked in label.boxes {
            match marked.kind.as_str() {
                "text" => frame.text.push(marked.bbox),
                "ignore" => frame.ignore.push(marked.bbox),
                _ => {}
            }
        }
        frame
    }
}

impl Tally {
    /// Adds a frame's found boxes, matched against its marked ones.
    fn add(&mut self, frame: &Frame, found: &[Found]) {
        let detections: Vec<Detection> = found
            .iter()
            .map(|f| Detection {
                rect: bounding(&f.corners),
                score: f.score,
            })
            .filter(|d| !frame.ignore.iter().any(|g| inside(&d.rect, g) > 0.5))
            .collect();
        let (flags, used) = matched(&detections, &frame.text);
        self.right += flags.iter().filter(|(_, right)| *right).count();
        self.flags.extend(flags);
        self.found += detections.len();
        self.marked += frame.text.len();
        if frame.text.is_empty() {
            self.false_on_empty += detections.len();
            *self
                .split_marked
                .entry("frames without text".to_owned())
                .or_default() += 1;
        }
        let rects: Vec<Rect> = detections.iter().map(|d| d.rect).collect();
        for (j, g) in frame.text.iter().enumerate() {
            self.coverage.push(covered(g, &rects));
            let hit = used.contains(&j);
            for key in [
                format!("orient:{}", orientation(g)),
                format!("size:{}", size(g, frame.height)),
            ] {
                *self.split_marked.entry(key.clone()).or_default() += 1;
                *self.split_hit.entry(key).or_default() += usize::from(hit);
            }
        }
    }

    /// One line of totals, and one of recall by shape and size.
    fn report(&self, empty_frames: usize) -> String {
        let (p, r, f1) = prf(self.right, self.found, self.marked);
        #[allow(clippy::cast_precision_loss, reason = "counts")]
        let coverage = self.coverage.iter().sum::<f64>() / self.coverage.len().max(1) as f64;
        #[allow(clippy::cast_precision_loss, reason = "counts")]
        let per_frame = self.false_on_empty as f64 / empty_frames.max(1) as f64;
        let splits: Vec<String> = self
            .split_marked
            .iter()
            .filter(|(key, _)| key.contains(':'))
            .map(|(key, &n)| {
                let hit = self.split_hit.get(key).copied().unwrap_or(0);
                #[allow(clippy::cast_precision_loss, reason = "counts")]
                let share = hit as f64 / n.max(1) as f64;
                format!("{key} {share:.2} (n={n})")
            })
            .collect();
        format!(
            "P {p:.3}  R {r:.3}  F1 {f1:.3}  AP50 {:.3}  coverage {coverage:.2}  \
             false boxes on frames without text {} ({per_frame:.2} a frame)\n    recall: {}",
            average_precision(&self.flags, self.marked),
            self.false_on_empty,
            splits.join("  ")
        )
    }
}

/// The bounding rectangle of a found box's corners.
fn bounding(corners: &[[i32; 2]; 4]) -> Rect {
    let xs = corners.map(|c| f64::from(c[0]));
    let ys = corners.map(|c| f64::from(c[1]));
    let low = |v: [f64; 4]| v.into_iter().fold(f64::INFINITY, f64::min);
    let high = |v: [f64; 4]| v.into_iter().fold(f64::NEG_INFINITY, f64::max);
    [low(xs), low(ys), high(xs), high(ys)]
}

/// The area two boxes share.
fn shared(a: &Rect, b: &Rect) -> f64 {
    let x = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let y = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    x * y
}

/// A box's area.
fn area(a: &Rect) -> f64 {
    (a[2] - a[0]) * (a[3] - a[1])
}

/// The share of box `a` inside box `b`.
fn inside(a: &Rect, b: &Rect) -> f64 {
    let whole = area(a);
    if whole > 0.0 {
        shared(a, b) / whole
    } else {
        0.0
    }
}

/// The intersection over union of two boxes.
fn iou(a: &Rect, b: &Rect) -> f64 {
    let both = shared(a, b);
    let union = area(a) + area(b) - both;
    if union > 0.0 { both / union } else { 0.0 }
}

/// The found boxes matched one to one with the marked ones, the most confident first: each
/// found box's score and whether it matched, in that order, and which marked boxes were
/// matched. Of marked boxes overlapping a found one equally, the last is taken.
fn matched(found: &[Detection], marked: &[Rect]) -> (Vec<(f64, bool)>, Vec<usize>) {
    let mut order: Vec<usize> = (0..found.len()).collect();
    order.sort_by(|&a, &b| {
        let score = |i: usize| found.get(i).map_or(0.0, |d| d.score);
        score(b).total_cmp(&score(a))
    });
    let mut used = Vec::new();
    let mut flags = Vec::with_capacity(found.len());
    for d in order.iter().filter_map(|&i| found.get(i)) {
        let mut best = (MATCH, None);
        for (j, g) in marked.iter().enumerate() {
            if used.contains(&j) {
                continue;
            }
            let overlap = iou(&d.rect, g);
            if overlap >= best.0 {
                best = (overlap, Some(j));
            }
        }
        if let Some(j) = best.1 {
            used.push(j);
        }
        flags.push((d.score, best.1.is_some()));
    }
    (flags, used)
}

/// The share of `g` inside any of `found`, on a grid of points.
fn covered(g: &Rect, found: &[Rect]) -> f64 {
    let mut hit = 0;
    for i in 0..GRID {
        for j in 0..GRID {
            #[allow(clippy::cast_precision_loss, reason = "grid cells")]
            let (fi, fj, n) = (i as f64, j as f64, GRID as f64);
            let x = g[0] + (fi + 0.5) * (g[2] - g[0]) / n;
            let y = g[1] + (fj + 0.5) * (g[3] - g[1]) / n;
            hit += usize::from(
                found
                    .iter()
                    .any(|d| d[0] <= x && x <= d[2] && d[1] <= y && y <= d[3]),
            );
        }
    }
    #[allow(clippy::cast_precision_loss, reason = "grid cells")]
    let share = f64::from(u32::try_from(hit).unwrap_or(0)) / (GRID * GRID) as f64;
    share
}

/// A marked box's shape.
fn orientation(b: &Rect) -> &'static str {
    let (w, h) = (b[2] - b[0], b[3] - b[1]);
    if h >= 1.5 * w {
        "vertical"
    } else if w >= 1.5 * h {
        "horizontal"
    } else {
        "squarish"
    }
}

/// A marked box's size: its shorter side against the frame's height.
fn size(b: &Rect, height: f64) -> &'static str {
    let side = (b[2] - b[0]).min(b[3] - b[1]) / height;
    if side < 0.02 {
        "small"
    } else if side < 0.05 {
        "medium"
    } else {
        "large"
    }
}

/// Precision, recall and F1 from the matches, the found boxes and the marked boxes.
fn prf(right: usize, found: usize, marked: usize) -> (f64, f64, f64) {
    #[allow(clippy::cast_precision_loss, reason = "counts")]
    let share = |a: usize, b: usize| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    let (p, r) = (share(right, found), share(right, marked));
    let f1 = if p + r > 0.0 {
        2.0 * p * r / (p + r)
    } else {
        0.0
    };
    (p, r, f1)
}

/// The area under precision against recall, every point interpolated, from each found box's
/// score and whether it matched.
fn average_precision(flags: &[(f64, bool)], marked: usize) -> f64 {
    let mut sorted = flags.to_vec();
    sorted.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (mut right, mut wrong) = (0_u32, 0_u32);
    let mut precision = vec![0.0];
    let mut recall = vec![0.0];
    #[allow(clippy::cast_precision_loss, reason = "counts")]
    let marked = marked.max(1) as f64;
    for (_, hit) in sorted {
        if hit {
            right += 1;
        } else {
            wrong += 1;
        }
        precision.push(f64::from(right) / f64::from(right + wrong));
        recall.push(f64::from(right) / marked);
    }
    precision.push(0.0);
    recall.push(1.0);
    for i in (0..precision.len().saturating_sub(1)).rev() {
        let next = precision.get(i + 1).copied().unwrap_or(0.0);
        if let Some(p) = precision.get_mut(i) {
            *p = p.max(next);
        }
    }
    recall
        .windows(2)
        .zip(precision.iter().skip(1))
        .map(|(r, &p)| match r {
            [a, b] => (b - a) * p,
            _ => 0.0,
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detection(rect: Rect, score: f64) -> Detection {
        Detection { rect, score }
    }

    #[test]
    fn the_most_confident_box_takes_the_match() {
        let marked = [[0.0, 0.0, 10.0, 10.0]];
        let found = [
            detection([0.0, 0.0, 10.0, 9.0], 0.6),
            detection([0.0, 0.0, 10.0, 10.0], 0.9),
        ];
        let (flags, used) = matched(&found, &marked);
        assert_eq!(flags, [(0.9, true), (0.6, false)]);
        assert_eq!(used, [0]);
    }

    #[test]
    fn half_an_overlap_matches_and_less_does_not() {
        let marked = [[0.0, 0.0, 10.0, 10.0]];
        let half = [detection([0.0, 0.0, 10.0, 5.0], 0.5)];
        assert_eq!(matched(&half, &marked).0, [(0.5, true)]);
        let less = [detection([0.0, 0.0, 10.0, 4.9], 0.5)];
        assert_eq!(matched(&less, &marked).0, [(0.5, false)]);
    }

    #[test]
    fn a_box_mostly_inside_an_ignored_one_is_dropped() {
        let frame = Frame {
            text: vec![],
            ignore: vec![[0.0, 0.0, 10.0, 10.0]],
            height: 100.0,
        };
        let found = [
            Found {
                corners: [[2, 2], [12, 2], [12, 8], [2, 8]],
                score: 0.9,
            },
            Found {
                corners: [[6, 2], [20, 2], [20, 8], [6, 8]],
                score: 0.9,
            },
        ];
        let mut tally = Tally::default();
        tally.add(&frame, &found);
        assert_eq!(tally.found, 1);
        assert_eq!(tally.false_on_empty, 1);
    }

    #[test]
    fn shapes_and_sizes_follow_the_rules() {
        assert_eq!(orientation(&[0.0, 0.0, 15.0, 10.0]), "horizontal");
        assert_eq!(orientation(&[0.0, 0.0, 10.0, 15.0]), "vertical");
        assert_eq!(orientation(&[0.0, 0.0, 14.0, 10.0]), "squarish");
        assert_eq!(size(&[0.0, 0.0, 100.0, 1.0], 100.0), "small");
        assert_eq!(size(&[0.0, 0.0, 100.0, 4.0], 100.0), "medium");
        assert_eq!(size(&[0.0, 0.0, 100.0, 5.0], 100.0), "large");
    }

    #[test]
    fn coverage_counts_grid_points_inside_found_boxes() {
        let g = [0.0, 0.0, 20.0, 20.0];
        assert!((covered(&g, &[[0.0, 0.0, 10.0, 20.0]]) - 0.5).abs() < 1e-12);
        assert!((covered(&g, &[]) - 0.0).abs() < 1e-12);
    }

    #[test]
    fn average_precision_interpolates_every_point() {
        // Right, wrong, right of two marked: precision 1, 1/2, 2/3 at recall 1/2, 1/2, 1.
        let flags = [(0.9, true), (0.8, false), (0.7, true)];
        let ap = average_precision(&flags, 2);
        assert!((ap - (0.5 * 1.0 + 0.5 * (2.0 / 3.0))).abs() < 1e-12);
    }
}
