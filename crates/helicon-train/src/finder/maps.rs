//! The maps the text finder trains on, from a crop's lines, as the publisher's
//! `MakeShrinkMap` and `MakeBorderMap` make them for differentiable binarisation.
//!
//! The shrink map is each line shrunk inwards by `D = area × (1 − r²) / perimeter`; the
//! threshold map rises from 0.3 to 0.7 towards each line's edges, within `D` of them; lines
//! too small (under 8 pixels on a side), marked `ignore`, cut by the crop or vanishing when
//! shrunk are left out of the shrink map's mask instead.

/// A corner, in pixels of the crop.
pub type Point = [f64; 2];

/// The threshold map's value far from any edge and on one.
const THRESHOLD: [f32; 2] = [0.3, 0.7];

/// Lines with a side shorter than this are ignored.
const SMALLEST: f64 = 8.0;

/// The four maps for one crop, row by row.
pub struct Maps {
    /// 1 inside each line shrunk.
    pub shrink: Vec<f32>,
    /// 0 over ignored lines, else 1.
    pub shrink_mask: Vec<f32>,
    /// From 0.3 to 0.7 towards each line's edges.
    pub threshold: Vec<f32>,
    /// 1 within each line's dilation by `D`.
    pub threshold_mask: Vec<f32>,
}

/// The maps for a crop `width` by `height` holding `lines` (each with whether it's to be
/// found) at shrink ratio `ratio`.
pub fn maps(width: usize, height: usize, lines: &[([Point; 4], bool)], ratio: f64) -> Maps {
    let area = width * height;
    let mut out = Maps {
        shrink: vec![0.0; area],
        shrink_mask: vec![1.0; area],
        threshold: vec![0.0; area],
        threshold_mask: vec![0.0; area],
    };
    for (quad, wanted) in lines {
        let (lo, hi) = bounds(quad);
        let small = (hi[0] - lo[0]).min(hi[1] - lo[1]) < SMALLEST;
        let shrunk = if *wanted && !small {
            shrink(quad, ratio)
        } else {
            None
        };
        match shrunk {
            Some(inner) => fill(&mut out.shrink, width, height, &inner, 1.0),
            None => fill(&mut out.shrink_mask, width, height, quad, 0.0),
        }
        if *wanted {
            border(&mut out, width, height, quad, ratio);
        }
    }
    for v in &mut out.threshold {
        *v = *v * (THRESHOLD[1] - THRESHOLD[0]) + THRESHOLD[0];
    }
    out
}

/// The smallest and largest x and y of the corners.
fn bounds(quad: &[Point; 4]) -> (Point, Point) {
    quad.iter().fold(
        ([f64::MAX, f64::MAX], [f64::MIN, f64::MIN]),
        |(lo, hi), p| {
            (
                [lo[0].min(p[0]), lo[1].min(p[1])],
                [hi[0].max(p[0]), hi[1].max(p[1])],
            )
        },
    )
}

/// The quadrilateral's signed area (positive clockwise on screen) and its perimeter.
fn area_and_perimeter(quad: &[Point; 4]) -> (f64, f64) {
    let mut area = 0.0;
    let mut perimeter = 0.0;
    for (i, p) in quad.iter().enumerate() {
        let q = quad.get((i + 1) % 4).copied().unwrap_or(*p);
        area += p[0] * q[1] - q[0] * p[1];
        perimeter += (q[0] - p[0]).hypot(q[1] - p[1]);
    }
    (area / 2.0, perimeter)
}

/// The distance `D` a line is shrunk or grown by at `ratio`.
fn distance(quad: &[Point; 4], ratio: f64) -> f64 {
    let (area, perimeter) = area_and_perimeter(quad);
    if perimeter <= 0.0 {
        0.0
    } else {
        area.abs() * (1.0 - ratio * ratio) / perimeter
    }
}

/// The quadrilateral with every edge moved inwards by `D`, trying the ratios the publisher
/// tries (`ratio`, `2 × ratio`, … below 1) until it doesn't vanish; none if it always does.
fn shrink(quad: &[Point; 4], ratio: f64) -> Option<[Point; 4]> {
    let (area, _) = area_and_perimeter(quad);
    if area == 0.0 {
        return None;
    }
    let inward = area.signum();
    let mut r = ratio;
    while r < 1.0 {
        if let Some(inner) = offset(quad, distance(quad, r) * inward) {
            return Some(inner);
        }
        r += ratio;
    }
    None
}

/// The quadrilateral with each edge's line moved by `d` to its right (inwards for a positive
/// area when `d` is positive), corners where the moved lines meet; none when it turns inside
/// out.
fn offset(quad: &[Point; 4], d: f64) -> Option<[Point; 4]> {
    let mut lines = [[0.0; 4]; 4];
    for (i, line) in lines.iter_mut().enumerate() {
        let p = *quad.get(i)?;
        let q = *quad.get((i + 1) % 4)?;
        let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
        let length = dx.hypot(dy);
        if length == 0.0 {
            return None;
        }
        // The normal to the right of the edge, on screen (y down) the inside of a clockwise
        // quadrilateral.
        let (nx, ny) = (-dy / length, dx / length);
        *line = [p[0] + nx * d, p[1] + ny * d, dx, dy];
    }
    let mut out = [[0.0; 2]; 4];
    for (i, corner) in out.iter_mut().enumerate() {
        let a = lines.get((i + 3) % 4)?;
        let b = lines.get(i)?;
        let cross = a[2] * b[3] - a[3] * b[2];
        if cross.abs() < 1e-9 {
            return None;
        }
        let t = ((b[0] - a[0]) * b[3] - (b[1] - a[1]) * b[2]) / cross;
        *corner = [a[0] + a[2] * t, a[1] + a[3] * t];
    }
    // Inside out when any edge now runs the other way.
    for i in 0..4 {
        let (p, q) = (quad.get(i)?, quad.get((i + 1) % 4)?);
        let (r, s) = (out.get(i)?, out.get((i + 1) % 4)?);
        if (q[0] - p[0]) * (s[0] - r[0]) + (q[1] - p[1]) * (s[1] - r[1]) <= 0.0 {
            return None;
        }
    }
    let (area, _) = area_and_perimeter(&out);
    let (before, _) = area_and_perimeter(quad);
    (area * before > 0.0).then_some(out)
}

/// Whether the point is inside the quadrilateral (on an edge counts).
fn inside(quad: &[Point; 4], x: f64, y: f64) -> bool {
    let mut sign = 0.0_f64;
    for i in 0..4 {
        let (Some(p), Some(q)) = (quad.get(i), quad.get((i + 1) % 4)) else {
            return false;
        };
        let cross = (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]);
        if cross != 0.0 {
            if sign != 0.0 && cross.signum() != sign {
                return false;
            }
            sign = cross.signum();
        }
    }
    true
}

/// The pixels of a crop `width` by `height` a rectangle of pixel coordinates covers, clipped.
fn pixels(
    width: usize,
    height: usize,
    lo: Point,
    hi: Point,
) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "clamped to the crop"
    )]
    let clamp = |v: f64, n: usize| v.clamp(0.0, n as f64) as usize;
    (
        clamp(lo[0].floor(), width)..clamp(hi[0].ceil() + 1.0, width),
        clamp(lo[1].floor(), height)..clamp(hi[1].ceil() + 1.0, height),
    )
}

/// Sets every pixel whose corner `(x, y)` is inside `quad` to `value`, as `cv2.fillPoly` fills
/// whole pixels.
fn fill(map: &mut [f32], width: usize, height: usize, quad: &[Point; 4], value: f32) {
    let (lo, hi) = bounds(quad);
    let (xs, ys) = pixels(width, height, lo, hi);
    for y in ys {
        for x in xs.clone() {
            #[allow(clippy::cast_precision_loss, reason = "pixel coordinates")]
            if inside(quad, x as f64, y as f64)
                && let Some(v) = map.get_mut(y * width + x)
            {
                *v = value;
            }
        }
    }
}

/// The distance from `(x, y)` to the edge from `p` to `q`, as the publisher's `_distance`
/// works it out: from the line through them, unless the angle at the point is acute, then
/// from the nearer end.
fn edge_distance(x: f64, y: f64, p: Point, q: Point) -> f64 {
    let d1 = (x - p[0]).powi(2) + (y - p[1]).powi(2);
    let d2 = (x - q[0]).powi(2) + (y - q[1]).powi(2);
    let length = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2);
    let cosine = (length - d1 - d2) / (2.0 * (d1 * d2).sqrt());
    if cosine < 0.0 {
        return d1.min(d2).sqrt();
    }
    let sine = 1.0 - cosine * cosine;
    let sine = if sine.is_nan() { 0.0 } else { sine };
    let result = (d1 * d2 * sine / length).sqrt();
    if result.is_nan() { 0.0 } else { result }
}

/// The distance from `(x, y)` to the nearest point of the edge from `p` to `q`.
fn segment_distance(x: f64, y: f64, p: Point, q: Point) -> f64 {
    let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
    let length = dx * dx + dy * dy;
    let t = if length > 0.0 {
        (((x - p[0]) * dx + (y - p[1]) * dy) / length).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (x - p[0] - t * dx).hypot(y - p[1] - t * dy)
}

/// Draws one line's border into the threshold map and its mask: within `D` of the line (the
/// publisher's polygon grown with round joins), `1 − distance / D` to the nearest edge.
fn border(maps: &mut Maps, width: usize, height: usize, quad: &[Point; 4], ratio: f64) {
    let d = distance(quad, ratio);
    if d <= 0.0 {
        return;
    }
    let (lo, hi) = bounds(quad);
    let (xs, ys) = pixels(
        width,
        height,
        [lo[0] - d, lo[1] - d],
        [hi[0] + d, hi[1] + d],
    );
    for y in ys {
        for x in xs.clone() {
            #[allow(clippy::cast_precision_loss, reason = "pixel coordinates")]
            let (fx, fy) = (x as f64, y as f64);
            let mut nearest = 1.0_f64;
            let mut grown = inside(quad, fx, fy);
            for i in 0..4 {
                let (Some(&p), Some(&q)) = (quad.get(i), quad.get((i + 1) % 4)) else {
                    continue;
                };
                nearest = nearest.min((edge_distance(fx, fy, p, q) / d).clamp(0.0, 1.0));
                grown |= segment_distance(fx, fy, p, q) <= d;
            }
            let at = y * width + x;
            if let Some(v) = maps.threshold.get_mut(at) {
                #[allow(clippy::cast_possible_truncation, reason = "a map value")]
                let value = (1.0 - nearest) as f32;
                *v = v.max(value);
            }
            if grown && let Some(v) = maps.threshold_mask.get_mut(at) {
                *v = 1.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: [Point; 4] = [[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]];

    #[test]
    fn a_square_shrinks_by_the_publishers_distance() {
        // Area 400, perimeter 80: D = 400 × (1 − 0.16) / 80 = 4.2.
        let inner = shrink(&SQUARE, 0.4).unwrap();
        for (got, want) in
            inner
                .iter()
                .zip([[14.2, 14.2], [25.8, 14.2], [25.8, 25.8], [14.2, 25.8]])
        {
            assert!((got[0] - want[0]).abs() < 1e-9 && (got[1] - want[1]).abs() < 1e-9);
        }
    }

    #[test]
    fn a_thin_line_shrinks_at_a_gentler_ratio_or_not_at_all() {
        // 100 × 2: D at 0.4 is 0.84, at 0.8 0.36; both leave something.
        let thin = [[0.0, 0.0], [100.0, 0.0], [100.0, 2.0], [0.0, 2.0]];
        assert!(shrink(&thin, 0.4).is_some());
        // A degenerate one vanishes.
        let flat = [[0.0, 0.0], [100.0, 0.0], [100.0, 0.0], [0.0, 0.0]];
        assert!(shrink(&flat, 0.4).is_none());
    }

    #[test]
    fn maps_mark_the_line_and_its_border() {
        let m = maps(40, 40, &[(SQUARE, true)], 0.4);
        let at = |v: &[f32], x: usize, y: usize| v[y * 40 + x];
        assert_eq!(at(&m.shrink, 20, 20), 1.0);
        assert_eq!(at(&m.shrink, 12, 20), 0.0);
        assert_eq!(at(&m.shrink_mask, 20, 20), 1.0);
        // On an edge the threshold is highest, far inside lowest.
        assert!((at(&m.threshold, 10, 20) - 0.7).abs() < 1e-6);
        assert!((at(&m.threshold, 20, 20) - 0.3).abs() < 1e-6);
        assert_eq!(at(&m.threshold_mask, 7, 20), 1.0);
        assert_eq!(at(&m.threshold_mask, 2, 20), 0.0);
    }

    #[test]
    fn ignored_and_small_lines_are_masked_out() {
        let small = [[2.0, 2.0], [8.0, 2.0], [8.0, 6.0], [2.0, 6.0]];
        let m = maps(40, 40, &[(SQUARE, false), (small, true)], 0.4);
        assert_eq!(m.shrink_mask[20 * 40 + 20], 0.0);
        assert_eq!(m.shrink_mask[4 * 40 + 4], 0.0);
        assert!(m.shrink.iter().all(|&v| v == 0.0));
        assert_eq!(m.threshold_mask[20 * 40 + 20], 0.0);
    }
}
