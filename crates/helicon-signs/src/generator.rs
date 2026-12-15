//! Made-up signs: pictures of invented text on frames of permissively licensed animation,
//! with the exact box of every line, for training the text finder. Everything follows from a
//! seed: the same fonts, backgrounds, count and seed give the same pictures.
//!
//! Each picture is a window of a background frame (scaled, sometimes mirrored). Three in ten
//! get no text at all, since a finder must learn to find nothing on most frames. The rest get
//! one to four pieces of text, more than half of them one to three large characters (sound effects,
//! single words, marks: what the published finder misses most), a third short decorative
//! lines and the rest smaller captions; Japanese, Latin and both mixed, along a line or down
//! a column. A third of the pieces are signs of two or three lines (or columns, the first on
//! the right, as Japanese is read down the page). Each is drawn in a font from the folder with a random style (outlines in up to
//! three layers, shadows, glows, gradients), turned, put in perspective, sometimes bent, and
//! laid into the frame; then the whole picture is scaled down and up, blurred, compressed in
//! blocks and made noisy as video makes it.
//!
//! A label is a whole piece of text, a line or a sign of several lines, as signs in frames
//! are marked: its four corners round the letters and their outlines (shadows and glows
//! aside), its bounding box, its text (lines joined by line breaks) and whether it runs down
//! a column. Text whose shorter side is under 8 pixels is marked
//! `ignore`, as the publisher's training ignores it.

use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::glyphs::{self, Face};
use crate::picture::Picture;
use crate::shape::{self, Point, Rng, mix};
use crate::text::{Kind, Script, Writer};
use crate::{files, paint, plane};

/// The share of pictures with no text.
const EMPTY: f64 = 0.3;

/// The shortest side, in pixels, below which text is ignored rather than found.
const SMALLEST: f64 = 8.0;

/// How wide the outline added to a sign that doesn't stand out is, in ems.
const CLEAR_OUTLINE: f32 = 0.06;

/// Tries at placing a piece of text before giving up on it.
const TRIES: usize = 24;

/// The share of pieces that are signs of several lines.
const BLOCKS: f64 = 0.33;

/// What the generator needs: the fonts, the text they can write and the background frames.
pub struct Kit {
    faces: Vec<Face>,
    writer: Writer,
    backgrounds: Vec<PathBuf>,
}

/// One labelled line in a picture.
#[derive(Serialize, Clone, Debug)]
pub struct Label {
    /// The bounding box: left, top, right, bottom.
    pub bbox: [f64; 4],
    /// The four corners, clockwise from the top left.
    pub quad: [Point; 4],
    /// `text`, or `ignore` for text too small to find.
    pub kind: &'static str,
    /// What it says.
    pub text: String,
    /// Whether it runs down a column.
    pub vertical: bool,
    /// The font it's drawn in.
    pub font: String,
}

/// A picture's label file.
#[derive(Serialize)]
pub struct Labels {
    /// The picture's width.
    pub width: usize,
    /// The picture's height.
    pub height: usize,
    /// The background frame it was made on.
    pub background: String,
    /// Its lines.
    pub boxes: Vec<Label>,
}

impl Kit {
    /// The fonts in `fonts` and the backgrounds listed in `list` (one path a line, relative to
    /// the list's folder unless absolute).
    pub fn load(fonts: &Path, list: &Path) -> Result<Kit, String> {
        let faces = glyphs::load(fonts)?;
        let kanji = glyphs::shared_kanji(&faces);
        let text = std::fs::read_to_string(list)
            .map_err(|e| format!("{} can't be read: {e}", list.display()))?;
        let folder = list.parent().unwrap_or(Path::new("."));
        let backgrounds: Vec<PathBuf> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(|l| folder.join(l))
            .collect();
        if backgrounds.is_empty() {
            return Err(format!("{} lists no backgrounds", list.display()));
        }
        if !faces.iter().any(|f| f.japanese) || !faces.iter().any(|f| f.latin) {
            return Err("the fonts need at least one Japanese and one Latin face".to_owned());
        }
        Ok(Kit {
            faces,
            writer: Writer::new(kanji),
            backgrounds,
        })
    }

    /// How many fonts and backgrounds, and how many kanji every Japanese font has.
    pub fn sizes(&self) -> (usize, usize, usize) {
        (
            self.faces.len(),
            self.backgrounds.len(),
            self.writer.kanji.len(),
        )
    }

    /// Picture `index` of the set made from `seed`: its pixels and labels.
    pub fn picture(&self, seed: u64, index: u64) -> Result<(Picture, Labels), String> {
        let mut rng = Rng::new(mix(seed ^ mix(index.wrapping_add(1))));
        let path = rng.pick(&self.backgrounds).ok_or("no backgrounds")?.clone();
        let (rgb, width, height) = files::read_png(&path)?;
        let frame = Picture::from_rgb(&rgb, width, height);
        let size = if rng.chance(0.85) {
            [960, 540]
        } else {
            [960, 720]
        };
        let mut picture = window(&frame, size, &mut rng);
        let mut boxes = Vec::new();
        if !rng.chance(EMPTY) {
            let count = 1 + rng.weighted(&[0.45, 0.3, 0.15, 0.1]);
            for _ in 0..count {
                if let Some(label) = self.place(&mut picture, &boxes, &mut rng) {
                    boxes.push(label);
                }
            }
        }
        paint::wear(&mut picture, &mut rng);
        let background = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_owned();
        let labels = Labels {
            width: picture.width,
            height: picture.height,
            background,
            boxes,
        };
        Ok((picture, labels))
    }

    /// Draws one piece of text into the picture where it overlaps nothing already there, and
    /// gives its label; none when no place was found.
    fn place(&self, picture: &mut Picture, placed: &[Label], rng: &mut Rng) -> Option<Label> {
        let kinds = [Kind::Big, Kind::Line, Kind::Caption];
        let kind = kinds.get(rng.weighted(&[0.6, 0.27, 0.13])).copied()?;
        let scripts = [Script::Japanese, Script::Latin, Script::Mixed];
        let script = scripts.get(rng.weighted(&[0.65, 0.2, 0.15])).copied()?;
        let count = if rng.chance(BLOCKS) {
            2 + rng.weighted(&[0.7, 0.3])
        } else {
            1
        };
        let lines: Vec<String> = (0..count)
            .map(|_| self.writer.text(rng, kind, script))
            .collect();
        let text = lines.join("\n");
        let vertical = match script {
            Script::Latin => kind == Kind::Big && rng.chance(0.1),
            _ => rng.chance(0.35),
        };
        let faces: Vec<&Face> = self
            .faces
            .iter()
            .filter(|f| lines.iter().all(|l| f.has(l)))
            .collect();
        let face = *rng.pick(&faces)?;
        #[allow(clippy::cast_precision_loss, reason = "a picture's height")]
        let tall = picture.height as f64;
        let (low, high) = match kind {
            Kind::Big => (0.08, 0.3),
            Kind::Line => (0.04, 0.11),
            Kind::Caption => (0.02, 0.05),
        };
        let mut size = tall * rng.range(low, high);
        let style = paint::style(rng);
        let leading = rng.range(0.1, 0.45);
        let align = rng.below(3);
        for _ in 0..TRIES {
            #[allow(clippy::cast_possible_truncation, reason = "a font size")]
            let em = size as f32;
            let masks: Vec<plane::Plane> = lines
                .iter()
                .map(|line| {
                    if vertical {
                        #[allow(clippy::cast_possible_truncation, reason = "a spacing")]
                        face.column(line, em, rng.range(0.92, 1.1) as f32)
                    } else {
                        #[allow(clippy::cast_possible_truncation, reason = "a spacing")]
                        face.line(line, em, rng.range(-0.04, 0.12) as f32)
                    }
                })
                .collect();
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a gap of a few pixels"
            )]
            let gap = (leading * size).round() as usize;
            let mask = block(masks, gap, vertical, align);
            let margin = (paint::reach(&style) + CLEAR_OUTLINE) * em + 2.0;
            let mask = padded(&mask, margin);
            if let Some(label) = self.lay(picture, placed, &mask, &style, em, rng) {
                return Some(Label {
                    text,
                    vertical,
                    font: face.name.clone(),
                    ..label
                });
            }
            size *= 0.85;
        }
        None
    }

    /// Tries once to lay a painted mask into the picture at a random place and slant.
    fn lay(
        &self,
        picture: &mut Picture,
        placed: &[Label],
        mask: &plane::Plane,
        style: &paint::Style,
        em: f32,
        rng: &mut Rng,
    ) -> Option<Label> {
        let (layer, outer) = paint::paint(mask, style, em);
        let [l, t, r, b] = outer.ink(0.5)?;
        #[allow(clippy::cast_precision_loss, reason = "picture sides")]
        let (lf, tf, rf, bf) = (l as f64, t as f64, r as f64, b as f64);
        #[allow(clippy::cast_precision_loss, reason = "picture sides")]
        let (w, h) = (mask.width as f64, mask.height as f64);
        #[allow(clippy::cast_precision_loss, reason = "picture sides")]
        let (pw, ph) = (picture.width as f64, picture.height as f64);
        let angle = match rng.weighted(&[0.55, 0.3, 0.15]) {
            0 => rng.range(-4.0, 4.0),
            1 => rng.range(-15.0, 15.0),
            _ => rng.range(-40.0, 40.0),
        }
        .to_radians();
        let (cx, cy) = (rng.range(0.0, pw), rng.range(0.0, ph));
        let (c, s) = (angle.cos(), angle.sin());
        let jitter = if rng.chance(0.3) {
            0.12 * w.min(h)
        } else {
            0.0
        };
        let corners = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]];
        let to: [Point; 4] = corners.map(|[x, y]| {
            let (dx, dy) = (x - w / 2.0, y - h / 2.0);
            [
                cx + dx * c - dy * s + rng.range(-jitter, jitter),
                cy + dx * s + dy * c + rng.range(-jitter, jitter),
            ]
        });
        let hom = shape::homography(&corners, &to)?;
        #[allow(clippy::cast_possible_truncation, reason = "a bend")]
        let amount = if rng.chance(0.2) {
            (rng.range(-0.12, 0.12) * (rf - lf).min(400.0)) as f32
        } else {
            0.0
        };
        let fits = |quad: &[Point; 4]| {
            let bbox = shape::bounds(quad);
            let inside =
                bbox[0] >= 1.0 && bbox[1] >= 1.0 && bbox[2] <= pw - 1.0 && bbox[3] <= ph - 1.0;
            let gap = 4.0;
            inside
                && placed.iter().all(|p| {
                    bbox[2] + gap < p.bbox[0]
                        || p.bbox[2] + gap < bbox[0]
                        || bbox[3] + gap < p.bbox[1]
                        || p.bbox[3] + gap < bbox[1]
                })
        };
        let mut quad = landed(&hom, amount, w, [lf, tf, rf, bf])?;
        if !fits(&quad) {
            return None;
        }
        // Signs are made to be read: one whose edge is the shade of what's behind it gets an
        // outline that stands out.
        let behind = shade(picture, &shape::bounds(&quad));
        let mut layer = layer;
        if (paint::edge_shade(style) - behind).abs() < 0.25 {
            let mut clearer = style.clone();
            let colour = if behind > 0.5 {
                [0.02, 0.02, 0.03]
            } else {
                [1.0, 1.0, 1.0]
            };
            clearer.outlines.push((CLEAR_OUTLINE, colour));
            let (repainted, outer) = paint::paint(mask, &clearer, em);
            let [l, t, r, b] = outer.ink(0.5)?;
            #[allow(clippy::cast_precision_loss, reason = "picture sides")]
            let ink = [l as f64, t as f64, r as f64, b as f64];
            quad = landed(&hom, amount, w, ink)?;
            if !fits(&quad) {
                return None;
            }
            layer = repainted;
        }
        let bbox = shape::bounds(&quad);
        paint::lay(picture, &layer, &hom, amount);
        let side = |a: Point, b: Point| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
        let shorter = side(quad[0], quad[1]).min(side(quad[1], quad[2]));
        Some(Label {
            bbox,
            quad,
            kind: if shorter < SMALLEST { "ignore" } else { "text" },
            text: String::new(),
            vertical: false,
            font: String::new(),
        })
    }
}

/// Where the box `[left, top, right, bottom]` of a layer `width` wide lands through `hom`
/// after a bend of `amount`: its corners, or the least rectangle round points along its edges
/// when bent; clockwise from the top left.
fn landed(
    hom: &shape::Homography,
    amount: f32,
    width: f64,
    [l, t, r, b]: [f64; 4],
) -> Option<[Point; 4]> {
    let quad = if amount == 0.0 {
        [[l, t], [r, t], [r, b], [l, b]].map(|p| paint::forward(hom, 0.0, width, p))
    } else {
        let steps = 8;
        let mut points = Vec::with_capacity(2 * (steps + 1));
        for i in 0..=steps {
            #[allow(clippy::cast_precision_loss, reason = "a few steps")]
            let x = l + (r - l) * i as f64 / steps as f64;
            points.push(paint::forward(hom, amount, width, [x, t]));
            points.push(paint::forward(hom, amount, width, [x, b]));
        }
        shape::least_rectangle(&points)?
    };
    Some(shape::clockwise(quad))
}

/// The mean brightness of the picture inside a box, from 0 to 1.
fn shade(picture: &Picture, [l, t, r, b]: &[f64; 4]) -> f32 {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "inside the picture"
    )]
    let (x0, y0, x1, y1) = (
        l.max(0.0) as usize,
        t.max(0.0) as usize,
        r.max(0.0) as usize,
        b.max(0.0) as usize,
    );
    let [red, green, blue] = &picture.planes;
    let (mut sum, mut count) = (0.0_f32, 0_u32);
    for y in y0..y1.min(picture.height) {
        for x in x0..x1.min(picture.width) {
            let i = y * picture.width + x;
            let get = |p: &plane::Plane| p.data.get(i).copied().unwrap_or(0.0);
            sum += 0.3 * get(red) + 0.59 * get(green) + 0.11 * get(blue);
            count += 1;
        }
    }
    #[allow(clippy::cast_precision_loss, reason = "a pixel count")]
    let mean = sum / count.max(1) as f32 / 255.0;
    mean
}

/// A `size` window of `frame`, scaled to cover it and a little more, at a random place,
/// sometimes mirrored.
fn window(frame: &Picture, [w, h]: [usize; 2], rng: &mut Rng) -> Picture {
    #[allow(clippy::cast_precision_loss, reason = "picture sides")]
    let cover = (w as f64 / frame.width.max(1) as f64).max(h as f64 / frame.height.max(1) as f64);
    let scale = cover * rng.range(1.0, 1.5);
    #[allow(clippy::cast_precision_loss, reason = "picture sides")]
    let (spare_w, spare_h) = (
        (frame.width as f64 * scale - w as f64).max(0.0),
        (frame.height as f64 * scale - h as f64).max(0.0),
    );
    #[allow(clippy::cast_possible_truncation, reason = "picture sides")]
    let start = [
        rng.range(0.0, spare_w) as f32,
        rng.range(0.0, spare_h) as f32,
    ];
    #[allow(clippy::cast_possible_truncation, reason = "a scale")]
    frame.window(scale as f32, start, [w, h], rng.chance(0.5))
}

/// The lines of a sign as one mask: each cut to its ink, laid one under the last (columns:
/// one left of the last, the first on the right), `gap` pixels apart and lined up at the
/// start, the middle or the end (`align` 0, 1 or 2). A single line is kept as it is.
fn block(masks: Vec<plane::Plane>, gap: usize, columns: bool, align: usize) -> plane::Plane {
    if masks.len() < 2 {
        return masks
            .into_iter()
            .next()
            .unwrap_or_else(|| plane::Plane::new(1, 1));
    }
    let mut cut: Vec<plane::Plane> = masks.iter().filter_map(inked).collect();
    if columns {
        cut = cut.iter().rev().map(plane::Plane::transposed).collect();
    }
    let width = cut.iter().map(|m| m.width).max().unwrap_or(1);
    let height = cut.iter().map(|m| m.height).sum::<usize>() + gap * cut.len().saturating_sub(1);
    let mut out = plane::Plane::new(width, height);
    let mut top = 0;
    for m in &cut {
        let left = (width - m.width) * align.min(2) / 2;
        for (y, row) in m.data.chunks(m.width.max(1)).enumerate() {
            let start = (top + y) * width + left;
            if let Some(target) = out.data.get_mut(start..start + m.width) {
                target.copy_from_slice(row);
            }
        }
        top += m.height + gap;
    }
    if columns { out.transposed() } else { out }
}

/// The mask cut to its ink; none when it has none.
fn inked(mask: &plane::Plane) -> Option<plane::Plane> {
    let [l, t, r, b] = mask.ink(0.0)?;
    let mut out = plane::Plane::new(r - l, b - t);
    for y in t..b {
        let from = y * mask.width;
        if let (Some(target), Some(row)) = (
            out.data.get_mut((y - t) * (r - l)..(y - t + 1) * (r - l)),
            mask.data.get(from + l..from + r),
        ) {
            target.copy_from_slice(row);
        }
    }
    Some(out)
}

/// The mask with `margin` empty pixels round it.
fn padded(mask: &plane::Plane, margin: f32) -> plane::Plane {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a margin"
    )]
    let m = margin.ceil().max(0.0) as usize;
    let (w, h) = (mask.width + 2 * m, mask.height + 2 * m);
    let mut out = plane::Plane::new(w, h);
    for (y, row) in mask.data.chunks(mask.width.max(1)).enumerate() {
        if let Some(target) = out
            .data
            .get_mut((y + m) * w + m..(y + m) * w + m + mask.width)
        {
            target.copy_from_slice(row);
        }
    }
    out
}

/// Counts of what a set holds, for its report.
#[derive(Default, Serialize)]
pub struct Tally {
    /// Pictures made.
    pub pictures: usize,
    /// Pictures with no text.
    pub empty: usize,
    /// Lines to find.
    pub text: usize,
    /// Lines too small to find.
    pub ignored: usize,
    /// Lines down a column.
    pub vertical: usize,
    /// Lines to find by the scoring's shapes: horizontal, vertical, squarish.
    pub shapes: [usize; 3],
    /// Lines to find by the scoring's sizes: small, medium, large.
    pub sizes: [usize; 3],
    /// Lines to find of one to three characters.
    pub short: usize,
}

impl Tally {
    /// Adds a picture's labels.
    pub fn add(&mut self, labels: &Labels) {
        self.pictures += 1;
        self.empty += usize::from(labels.boxes.is_empty());
        #[allow(clippy::cast_precision_loss, reason = "a picture's height")]
        let height = labels.height as f64;
        for b in &labels.boxes {
            if b.kind == "ignore" {
                self.ignored += 1;
                continue;
            }
            self.text += 1;
            self.vertical += usize::from(b.vertical);
            let (w, h) = (b.bbox[2] - b.bbox[0], b.bbox[3] - b.bbox[1]);
            let shape = if h >= 1.5 * w {
                1
            } else if w >= 1.5 * h {
                0
            } else {
                2
            };
            let side = w.min(h) / height;
            let size = if side < 0.02 {
                0
            } else if side < 0.05 {
                1
            } else {
                2
            };
            if let Some(n) = self.shapes.get_mut(shape) {
                *n += 1;
            }
            if let Some(n) = self.sizes.get_mut(size) {
                *n += 1;
            }
            self.short += usize::from(b.text.chars().filter(|c| !c.is_whitespace()).count() <= 3);
        }
    }

    /// Adds another tally.
    pub fn merge(&mut self, other: &Tally) {
        self.pictures += other.pictures;
        self.empty += other.empty;
        self.text += other.text;
        self.ignored += other.ignored;
        self.vertical += other.vertical;
        self.short += other.short;
        for (a, b) in self.shapes.iter_mut().zip(other.shapes) {
            *a += b;
        }
        for (a, b) in self.sizes.iter_mut().zip(other.sizes) {
            *a += b;
        }
    }
}

/// Writes pictures `from` to `to` (exclusive) of the set made from `seed` into `out`, as
/// `sNNNNNN.png` and `sNNNNNN.json`, `threads` at a time; gives their tally.
pub fn write(
    kit: &Kit,
    seed: u64,
    from: u64,
    to: u64,
    out: &Path,
    threads: usize,
) -> Result<Tally, String> {
    let threads = threads.max(1) as u64;
    let results: Vec<Result<Tally, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    let mut tally = Tally::default();
                    let mut index = from + t;
                    while index < to {
                        let (picture, labels) = kit.picture(seed, index)?;
                        let name = format!("s{index:06}");
                        files::write_png(
                            &out.join(format!("{name}.png")),
                            &picture.to_rgb(),
                            picture.width,
                            picture.height,
                        )?;
                        let json = serde_json::to_vec(&labels).map_err(|e| e.to_string())?;
                        std::fs::write(out.join(format!("{name}.json")), json)
                            .map_err(|e| format!("{name}.json can't be written: {e}"))?;
                        tally.add(&labels);
                        index += threads;
                    }
                    Ok(tally)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("a thread failed".to_owned()))
            })
            .collect()
    });
    let mut total = Tally::default();
    for r in results {
        total.merge(&r?);
    }
    Ok(total)
}

#[cfg(test)]
#[path = "generator_tests.rs"]
mod tests;
