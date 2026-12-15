//! Compression noise as video and JPEG leave it: the picture in brightness and two colour
//! differences, colour at half size, each 8 × 8 block turned into frequencies, rounded to the
//! steps of the standard JPEG tables at a quality, and turned back.

use crate::picture::Picture;
use crate::plane::Plane;

/// The JPEG standard's brightness table (Annex K), row by row.
const BRIGHTNESS: [f32; 64] = [
    16.0, 11.0, 10.0, 16.0, 24.0, 40.0, 51.0, 61.0, 12.0, 12.0, 14.0, 19.0, 26.0, 58.0, 60.0, 55.0,
    14.0, 13.0, 16.0, 24.0, 40.0, 57.0, 69.0, 56.0, 14.0, 17.0, 22.0, 29.0, 51.0, 87.0, 80.0, 62.0,
    18.0, 22.0, 37.0, 56.0, 68.0, 109.0, 103.0, 77.0, 24.0, 35.0, 55.0, 64.0, 81.0, 104.0, 113.0,
    92.0, 49.0, 64.0, 78.0, 87.0, 103.0, 121.0, 120.0, 101.0, 72.0, 92.0, 95.0, 98.0, 112.0, 100.0,
    103.0, 99.0,
];

/// The JPEG standard's colour table (Annex K), row by row.
const COLOUR: [f32; 64] = [
    17.0, 18.0, 24.0, 47.0, 99.0, 99.0, 99.0, 99.0, 18.0, 21.0, 26.0, 66.0, 99.0, 99.0, 99.0, 99.0,
    24.0, 26.0, 56.0, 99.0, 99.0, 99.0, 99.0, 99.0, 47.0, 66.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0,
    99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0,
    99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0,
];

/// Compresses `picture` in place at `quality` (1 to 100, as JPEG encoders take it).
pub fn compress(picture: &mut Picture, quality: f32) {
    let quality = quality.clamp(1.0, 100.0);
    let factor = if quality < 50.0 {
        5000.0 / quality
    } else {
        200.0 - 2.0 * quality
    };
    let table =
        |base: &[f32; 64]| base.map(|q| ((q * factor + 50.0) / 100.0).floor().clamp(1.0, 255.0));
    let (luma_steps, chroma_steps) = (table(&BRIGHTNESS), table(&COLOUR));
    let [r, g, b] = &picture.planes;
    let (w, h) = (picture.width, picture.height);
    let mut y = Plane::new(w, h);
    let mut cb = Plane::new(w, h);
    let mut cr = Plane::new(w, h);
    for i in 0..w * h {
        let get = |p: &Plane| p.data.get(i).copied().unwrap_or(0.0);
        let (rv, gv, bv) = (get(r), get(g), get(b));
        let set = |p: &mut Plane, v: f32| {
            if let Some(s) = p.data.get_mut(i) {
                *s = v;
            }
        };
        set(&mut y, 0.299 * rv + 0.587 * gv + 0.114 * bv);
        set(&mut cb, -0.168_736 * rv - 0.331_264 * gv + 0.5 * bv + 128.0);
        set(&mut cr, 0.5 * rv - 0.418_688 * gv - 0.081_312 * bv + 128.0);
    }
    quantise(&mut y, &luma_steps);
    let mut cb_half = halve(&cb);
    let mut cr_half = halve(&cr);
    quantise(&mut cb_half, &chroma_steps);
    quantise(&mut cr_half, &chroma_steps);
    let (cb, cr) = (double(&cb_half, w, h), double(&cr_half, w, h));
    let [r, g, b] = &mut picture.planes;
    for i in 0..w * h {
        let get = |p: &Plane| p.data.get(i).copied().unwrap_or(0.0);
        let (yv, cbv, crv) = (get(&y), get(&cb) - 128.0, get(&cr) - 128.0);
        for (plane, v) in [
            (&mut *r, yv + 1.402 * crv),
            (&mut *g, yv - 0.344_136 * cbv - 0.714_136 * crv),
            (&mut *b, yv + 1.772 * cbv),
        ] {
            if let Some(s) = plane.data.get_mut(i) {
                *s = v.clamp(0.0, 255.0);
            }
        }
    }
}

/// A plane at half size, each 2 × 2 block averaged.
fn halve(p: &Plane) -> Plane {
    let (w, h) = (p.width.div_ceil(2), p.height.div_ceil(2));
    let mut out = Plane::new(w, h);
    for y in 0..h {
        for x in 0..w {
            #[allow(clippy::cast_possible_wrap, reason = "picture sides")]
            let (sx, sy) = (2 * x as isize, 2 * y as isize);
            let sum = p.at(sx, sy) + p.at(sx + 1, sy) + p.at(sx, sy + 1) + p.at(sx + 1, sy + 1);
            if let Some(v) = out.data.get_mut(y * w + x) {
                *v = sum / 4.0;
            }
        }
    }
    out
}

/// A half-size plane back at `width` × `height`, each value copied to its 2 × 2 block.
fn double(p: &Plane, width: usize, height: usize) -> Plane {
    let mut out = Plane::new(width, height);
    for y in 0..height {
        for x in 0..width {
            #[allow(clippy::cast_possible_wrap, reason = "picture sides")]
            let v = p.at((x / 2) as isize, (y / 2) as isize);
            if let Some(s) = out.data.get_mut(y * width + x) {
                *s = v;
            }
        }
    }
    out
}

/// The cosine basis of an 8-point transform: `basis[u][x]`.
fn basis() -> [[f32; 8]; 8] {
    let mut b = [[0.0; 8]; 8];
    for (u, row) in b.iter_mut().enumerate() {
        #[allow(clippy::cast_precision_loss, reason = "small numbers")]
        let scale = if u == 0 {
            (1.0_f32 / 8.0).sqrt()
        } else {
            (2.0_f32 / 8.0).sqrt()
        };
        for (x, v) in row.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss, reason = "small numbers")]
            let angle = std::f32::consts::PI * (2.0 * x as f32 + 1.0) * u as f32 / 16.0;
            *v = scale * angle.cos();
        }
    }
    b
}

/// Every 8 × 8 block of `p` rounded to `steps` in frequency; the edges repeat the last row
/// and column to fill a block.
fn quantise(p: &mut Plane, steps: &[f32; 64]) {
    let b = basis();
    let (w, h) = (p.width, p.height);
    #[allow(clippy::cast_possible_wrap, reason = "picture sides")]
    let (wi, hi) = (w as isize, h as isize);
    for by in (0..h).step_by(8) {
        for bx in (0..w).step_by(8) {
            let mut block = [[0.0_f32; 8]; 8];
            for (y, row) in block.iter_mut().enumerate() {
                for (x, v) in row.iter_mut().enumerate() {
                    #[allow(clippy::cast_possible_wrap, reason = "picture sides")]
                    let (sx, sy) = (
                        ((bx + x) as isize).min(wi - 1),
                        ((by + y) as isize).min(hi - 1),
                    );
                    *v = p.at(sx, sy) - 128.0;
                }
            }
            let mut freq = [[0.0_f32; 8]; 8];
            for (u, (frow, bu)) in freq.iter_mut().zip(&b).enumerate() {
                for (v, (f, bv)) in frow.iter_mut().zip(&b).enumerate() {
                    let sum: f32 = block
                        .iter()
                        .zip(bu)
                        .map(|(row, &cu)| {
                            cu * row.iter().zip(bv).map(|(&val, &cv)| cv * val).sum::<f32>()
                        })
                        .sum();
                    let step = steps.get(u * 8 + v).copied().unwrap_or(1.0);
                    *f = (sum / step).round() * step;
                }
            }
            for (y, row) in block.iter_mut().enumerate() {
                for (x, out) in row.iter_mut().enumerate() {
                    let at = |basis: &[f32; 8], i: usize| basis.get(i).copied().unwrap_or(0.0);
                    let sum: f32 = freq
                        .iter()
                        .zip(&b)
                        .map(|(frow, bu)| {
                            at(bu, y)
                                * frow
                                    .iter()
                                    .zip(&b)
                                    .map(|(&f, bv)| at(bv, x) * f)
                                    .sum::<f32>()
                        })
                        .sum();
                    *out = sum + 128.0;
                }
            }
            for (y, row) in block.iter().enumerate() {
                for (x, &v) in row.iter().enumerate() {
                    if bx + x < w
                        && by + y < h
                        && let Some(s) = p.data.get_mut((by + y) * w + bx + x)
                    {
                        *s = v;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_picture_survives_compression() {
        let mut picture = Picture::from_rgb(&[120, 60, 200].repeat(20 * 12), 20, 12);
        compress(&mut picture, 30.0);
        for v in picture.to_rgb().chunks(3) {
            assert!((i32::from(v[0]) - 120).abs() <= 3, "{v:?}");
            assert!((i32::from(v[2]) - 200).abs() <= 3, "{v:?}");
        }
    }

    #[test]
    fn low_quality_changes_detail_more_than_high() {
        let rgb: Vec<u8> = (0..16 * 16 * 3).map(|i| ((i * 37) % 251) as u8).collect();
        let error = |quality: f32| {
            let mut p = Picture::from_rgb(&rgb, 16, 16);
            compress(&mut p, quality);
            p.to_rgb()
                .iter()
                .zip(&rgb)
                .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
                .sum::<i32>()
        };
        assert!(error(10.0) > error(95.0));
    }
}
