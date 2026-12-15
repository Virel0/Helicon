//! Text drawn from font files into coverage masks, along a line or down a column.

use std::path::Path;

use ab_glyph_rasterizer::{Point as Pen, Rasterizer, point};
use skrifa::instance::{LocationRef, Size};
use skrifa::outline::{DrawSettings, OutlinePen};
use skrifa::{FontRef, GlyphId, MetadataProvider};

use crate::plane::Plane;

/// One font face.
pub struct Face {
    /// The file it came from.
    pub name: String,
    data: Vec<u8>,
    /// Whether it has kana and common kanji.
    pub japanese: bool,
    /// Whether it has the Latin alphabet.
    pub latin: bool,
}

/// Characters turned a quarter clockwise when written down a column, as Japanese typesetting
/// turns them.
const TURNED: &str = "ー―－〜～…‥（）「」『』【】〔〕［］｛｝()[]-~";

/// Small kana and marks that sit in the upper right of their cell down a column.
const UPPER_RIGHT: &str = "ゃゅょっャュョッァィゥェォ、。";

/// A glyph's outline in a picture's pixels, handed to the rasterizer: turned upside down and
/// moved to the glyph's place.
struct Pencil<'a> {
    rasterizer: &'a mut Rasterizer,
    origin: [f32; 2],
    start: Pen,
    at: Pen,
}

impl Pencil<'_> {
    fn to(&self, x: f32, y: f32) -> Pen {
        point(self.origin[0] + x, self.origin[1] - y)
    }
}

impl OutlinePen for Pencil<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.start = self.to(x, y);
        self.at = self.start;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let to = self.to(x, y);
        self.rasterizer.draw_line(self.at, to);
        self.at = to;
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (control, to) = (self.to(x1, y1), self.to(x, y));
        self.rasterizer.draw_quad(self.at, control, to);
        self.at = to;
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (c1, c2, to) = (self.to(x1, y1), self.to(x2, y2), self.to(x, y));
        self.rasterizer.draw_cubic(self.at, c1, c2, to);
        self.at = to;
    }

    fn close(&mut self) {
        if self.at != self.start {
            self.rasterizer.draw_line(self.at, self.start);
        }
        self.at = self.start;
    }
}

/// The extent of an outline's points, control points included.
struct Extent([f32; 4]);

impl OutlinePen for Extent {
    fn move_to(&mut self, x: f32, y: f32) {
        self.add(x, y);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.add(x, y);
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.add(x1, y1);
        self.add(x, y);
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.add(x1, y1);
        self.add(x2, y2);
        self.add(x, y);
    }

    fn close(&mut self) {}
}

impl Extent {
    fn add(&mut self, x: f32, y: f32) {
        let [l, b, r, t] = &mut self.0;
        *l = l.min(x);
        *b = b.min(y);
        *r = r.max(x);
        *t = t.max(y);
    }
}

impl Face {
    /// The parsed font (the first face of a collection); none if it no longer parses.
    fn font(&self) -> Option<FontRef<'_>> {
        FontRef::from_index(&self.data, 0).ok()
    }

    /// Whether the face has every character of `text` (spaces aside).
    pub fn has(&self, text: &str) -> bool {
        self.font().is_some_and(|f| {
            let map = f.charmap();
            text.chars()
                .all(|c| c.is_whitespace() || map.map(c).is_some())
        })
    }

    /// Whether the face has the character.
    pub fn has_char(&self, c: char) -> bool {
        self.font().is_some_and(|f| f.charmap().map(c).is_some())
    }

    /// `text` along a line at `size` pixels to the em, `tracking` ems apart besides each
    /// character's own advance, with a margin round it.
    pub fn line(&self, text: &str, size: f32, tracking: f32) -> Plane {
        let Some(font) = self.font() else {
            return Plane::new(1, 1);
        };
        let px = Size::new(size);
        let metrics = font.metrics(px, LocationRef::default());
        let advances = font.glyph_metrics(px, LocationRef::default());
        let map = font.charmap();
        let pad = (size * 0.25).ceil();
        let baseline = pad + metrics.ascent;
        let mut x = pad;
        let mut placed: Vec<(GlyphId, f32)> = Vec::new();
        for c in text.chars() {
            let id = map.map(c).unwrap_or(GlyphId::NOTDEF);
            placed.push((id, x));
            x += advances.advance_width(id).unwrap_or(0.0) + tracking * size;
        }
        let width = to_size(x + pad);
        let height = to_size(baseline - metrics.descent + pad);
        let mut plane = Plane::new(width, height);
        let outlines = font.outline_glyphs();
        for (id, at) in placed {
            if let Some(glyph) = outlines.get(id) {
                draw(&glyph, px, [at, baseline], &mut plane);
            }
        }
        plane
    }

    /// `text` down a column at `size` pixels to the em, each character centred in a square
    /// cell `spacing` ems high; brackets and long marks are turned a quarter clockwise.
    pub fn column(&self, text: &str, size: f32, spacing: f32) -> Plane {
        let pad = (size * 0.25).ceil();
        let cell = size * spacing;
        let count = text.chars().count();
        #[allow(clippy::cast_precision_loss, reason = "a few characters")]
        let height = to_size(2.0 * pad + cell * count as f32);
        let width = to_size(2.0 * pad + size);
        let mut plane = Plane::new(width, height);
        for (i, c) in text.chars().enumerate() {
            let glyph = self.line(&c.to_string(), size, 0.0);
            let glyph = if TURNED.contains(c) {
                glyph.transposed().flipped()
            } else {
                glyph
            };
            let Some([l, t, r, b]) = glyph.ink(0.0) else {
                continue;
            };
            #[allow(clippy::cast_precision_loss, reason = "glyph sides")]
            let (ink_w, ink_h) = ((r - l) as f32, (b - t) as f32);
            #[allow(clippy::cast_precision_loss, reason = "a few characters")]
            let cell_top = pad + cell * i as f32;
            let (mut x0, mut y0) = (pad + (size - ink_w) / 2.0, cell_top + (cell - ink_h) / 2.0);
            if UPPER_RIGHT.contains(c) {
                x0 += size * 0.2;
                y0 -= cell * 0.2;
            }
            #[allow(clippy::cast_possible_truncation, reason = "inside the plane")]
            let (dx, dy) = (x0.round() as isize, y0.round() as isize);
            for y in t..b {
                for x in l..r {
                    #[allow(clippy::cast_possible_wrap, reason = "glyph sides")]
                    let (gx, gy) = (x as isize, y as isize);
                    let v = glyph.at(gx, gy);
                    if v > 0.0 {
                        #[allow(clippy::cast_possible_wrap, reason = "glyph sides")]
                        plane.raise(dx + gx - l as isize, dy + gy - t as isize, v);
                    }
                }
            }
        }
        plane
    }
}

impl Plane {
    /// The plane mirrored left to right; after [`Plane::transposed`], a quarter turn clockwise.
    pub fn flipped(&self) -> Plane {
        let mut data = Vec::with_capacity(self.data.len());
        for row in self.data.chunks(self.width.max(1)) {
            data.extend(row.iter().rev());
        }
        Plane {
            width: self.width,
            height: self.height,
            data,
        }
    }
}

/// Draws `glyph` at `size` with its origin at `origin` (on the baseline), raising the plane's
/// coverage where it falls.
fn draw(glyph: &skrifa::OutlineGlyph<'_>, size: Size, origin: [f32; 2], plane: &mut Plane) {
    let settings = || DrawSettings::unhinted(size, LocationRef::default());
    let mut extent = Extent([f32::MAX, f32::MAX, f32::MIN, f32::MIN]);
    if glyph.draw(settings(), &mut extent).is_err() || extent.0[0] > extent.0[2] {
        return;
    }
    let [x_min, y_min, x_max, y_max] = extent.0;
    let left = (origin[0] + x_min).floor();
    let top = (origin[1] - y_max).floor();
    let (w, h) = (
        to_size(origin[0] + x_max - left + 1.0),
        to_size(origin[1] - y_min - top + 1.0),
    );
    let mut rasterizer = Rasterizer::new(w, h);
    let mut pencil = Pencil {
        rasterizer: &mut rasterizer,
        origin: [origin[0] - left, origin[1] - top],
        start: point(0.0, 0.0),
        at: point(0.0, 0.0),
    };
    if glyph.draw(settings(), &mut pencil).is_err() {
        return;
    }
    #[allow(clippy::cast_possible_truncation, reason = "inside the plane")]
    let (left, top) = (left as isize, top as isize);
    rasterizer.for_each_pixel_2d(|x, y, coverage| {
        #[allow(clippy::cast_possible_wrap, reason = "glyph sides")]
        plane.raise(left + x as isize, top + y as isize, coverage.min(1.0));
    });
}

/// A side in whole pixels, at least one.
fn to_size(v: f32) -> usize {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a picture's side"
    )]
    let n = v.ceil().max(1.0) as usize;
    n
}

/// Every font in `folder` (`.ttf`, `.otf`, and the first face of `.ttc`), in name order.
pub fn load(folder: &Path) -> Result<Vec<Face>, String> {
    let entries = std::fs::read_dir(folder)
        .map_err(|e| format!("{} can't be read: {e}", folder.display()))?;
    let mut paths: Vec<_> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| ["ttf", "otf", "ttc"].contains(&e.to_ascii_lowercase().as_str()))
        })
        .collect();
    paths.sort();
    let mut faces = Vec::new();
    for path in paths {
        let bytes =
            std::fs::read(&path).map_err(|e| format!("{} can't be read: {e}", path.display()))?;
        let (japanese, latin) = {
            let font =
                FontRef::from_index(&bytes, 0).map_err(|e| format!("{}: {e}", path.display()))?;
            let map = font.charmap();
            let has = |c: char| map.map(c).is_some();
            ("あア日本語".chars().all(has), "AZaz09".chars().all(has))
        };
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_owned();
        faces.push(Face {
            name,
            data: bytes,
            japanese,
            latin,
        });
    }
    if faces.is_empty() {
        return Err(format!("no fonts in {}", folder.display()));
    }
    Ok(faces)
}

/// The kanji in the common block that every Japanese face has.
pub fn shared_kanji(faces: &[Face]) -> Vec<char> {
    let japanese: Vec<&Face> = faces.iter().filter(|f| f.japanese).collect();
    if japanese.is_empty() {
        return Vec::new();
    }
    ('\u{4E00}'..='\u{9FFF}')
        .filter(|&c| japanese.iter().all(|f| f.has_char(c)))
        .collect()
}
