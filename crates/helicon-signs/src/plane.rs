//! Planes of numbers the size of a picture or a piece of one: coverage masks for text, and
//! the operations the made-up signs are styled with (growing a mask, blurring it, sampling it
//! between points).

/// A plane of `width` × `height` numbers, row by row.
#[derive(Clone, Debug, PartialEq)]
pub struct Plane {
    /// Its width.
    pub width: usize,
    /// Its height.
    pub height: usize,
    /// Its numbers, row by row.
    pub data: Vec<f32>,
}

/// Far beyond any distance in a plane.
const FAR: f32 = 1.0e12;

impl Plane {
    /// A plane of zeros.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0.0; width * height],
        }
    }

    /// The number at `(x, y)`, or 0 outside the plane.
    pub fn at(&self, x: isize, y: isize) -> f32 {
        if x < 0 || y < 0 {
            return 0.0;
        }
        let (x, y) = (x.unsigned_abs(), y.unsigned_abs());
        if x >= self.width || y >= self.height {
            return 0.0;
        }
        self.data.get(y * self.width + x).copied().unwrap_or(0.0)
    }

    /// Raises the number at `(x, y)` to `value` if it's lower; nothing outside the plane.
    pub fn raise(&mut self, x: isize, y: isize, value: f32) {
        if x < 0 || y < 0 {
            return;
        }
        let (x, y) = (x.unsigned_abs(), y.unsigned_abs());
        if x >= self.width || y >= self.height {
            return;
        }
        if let Some(v) = self.data.get_mut(y * self.width + x) {
            *v = v.max(value);
        }
    }

    /// The number between points, weighed from the four nearest (0 outside the plane).
    pub fn sample(&self, x: f32, y: f32) -> f32 {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        #[allow(clippy::cast_possible_truncation, reason = "inside a picture")]
        let (ix, iy) = (x0 as isize, y0 as isize);
        let top = self.at(ix, iy) * (1.0 - fx) + self.at(ix + 1, iy) * fx;
        let bottom = self.at(ix, iy + 1) * (1.0 - fx) + self.at(ix + 1, iy + 1) * fx;
        top * (1.0 - fy) + bottom * fy
    }

    /// The smallest rectangle holding every number above `cut`: left, top, right and bottom
    /// (exclusive), or none.
    pub fn ink(&self, cut: f32) -> Option<[usize; 4]> {
        let mut found: Option<[usize; 4]> = None;
        for (i, &v) in self.data.iter().enumerate() {
            if v > cut {
                let (x, y) = (i % self.width, i / self.width);
                found = Some(match found {
                    None => [x, y, x + 1, y + 1],
                    Some([l, t, r, b]) => [l.min(x), t.min(y), r.max(x + 1), b.max(y + 1)],
                });
            }
        }
        found
    }

    /// The mask grown by `radius` pixels in every direction, its edge anti-aliased: each
    /// point's distance to the nearest point at least half covered, turned into a coverage.
    pub fn grow(&self, radius: f32) -> Plane {
        let distances = self.distances();
        let data = distances
            .iter()
            .zip(&self.data)
            .map(|(&d, &v)| (radius + 0.5 - d.sqrt()).clamp(0.0, 1.0).max(v))
            .collect();
        Plane {
            width: self.width,
            height: self.height,
            data,
        }
    }

    /// Each point's squared distance to the nearest point at least half covered (Felzenszwalb
    /// and Huttenlocher's transform, a column pass then a row pass).
    fn distances(&self) -> Vec<f32> {
        let (w, h) = (self.width, self.height);
        let mut grid: Vec<f32> = self
            .data
            .iter()
            .map(|&v| if v >= 0.5 { 0.0 } else { FAR })
            .collect();
        let mut line = Vec::new();
        for x in 0..w {
            line.clear();
            line.extend((0..h).map(|y| grid.get(y * w + x).copied().unwrap_or(FAR)));
            let out = transform_1d(&line);
            for (y, v) in out.into_iter().enumerate() {
                if let Some(g) = grid.get_mut(y * w + x) {
                    *g = v;
                }
            }
        }
        for row in grid.chunks_mut(w.max(1)) {
            let out = transform_1d(row);
            row.copy_from_slice(&out);
        }
        grid
    }

    /// The plane blurred by about `sigma` pixels: three box blurs across, then three down.
    pub fn blur(&self, sigma: f32) -> Plane {
        if sigma < 0.3 {
            return self.clone();
        }
        // Three passes of a box `2r + 1` wide come near a Gaussian of this deviation.
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a small radius"
        )]
        let radius = ((sigma * sigma + 1.0).sqrt().round() as usize).max(1);
        let mut out = self.clone();
        for _ in 0..3 {
            out = out
                .box_rows(radius)
                .transposed()
                .box_rows(radius)
                .transposed();
        }
        out
    }

    /// Every row averaged over a window `2 radius + 1` wide, the ends counting as zero.
    fn box_rows(&self, radius: usize) -> Plane {
        let mut data = Vec::with_capacity(self.data.len());
        #[allow(clippy::cast_precision_loss, reason = "a small window")]
        let scale = 1.0 / (2 * radius + 1) as f32;
        for row in self.data.chunks(self.width.max(1)) {
            let mut sum: f32 = row.iter().take(radius).sum();
            for x in 0..self.width {
                if let Some(v) = row.get(x + radius) {
                    sum += v;
                }
                data.push(sum * scale);
                if x >= radius
                    && let Some(v) = row.get(x - radius)
                {
                    sum -= v;
                }
            }
        }
        Plane {
            width: self.width,
            height: self.height,
            data,
        }
    }

    /// Rows made columns.
    pub fn transposed(&self) -> Plane {
        let mut data = Vec::with_capacity(self.data.len());
        for x in 0..self.width {
            data.extend(
                (0..self.height).map(|y| self.data.get(y * self.width + x).copied().unwrap_or(0.0)),
            );
        }
        Plane {
            width: self.height,
            height: self.width,
            data,
        }
    }

    /// The plane moved by `(dx, dy)` whole pixels, zeros coming in.
    pub fn shifted(&self, dx: isize, dy: isize) -> Plane {
        let mut out = Plane::new(self.width, self.height);
        for y in 0..self.height {
            for x in 0..self.width {
                #[allow(clippy::cast_possible_wrap, reason = "picture sides")]
                let (sx, sy) = (x as isize - dx, y as isize - dy);
                if let Some(v) = out.data.get_mut(y * self.width + x) {
                    *v = self.at(sx, sy);
                }
            }
        }
        out
    }
}

/// The squared distance transform of one line of squared distances (0 on the set, `FAR`
/// elsewhere): the lower envelope of parabolas.
fn transform_1d(f: &[f32]) -> Vec<f32> {
    let n = f.len();
    let mut out = vec![FAR; n];
    let mut hull: Vec<usize> = Vec::with_capacity(n);
    let mut starts: Vec<f32> = Vec::with_capacity(n + 1);
    let value = |q: usize| f.get(q).copied().unwrap_or(FAR);
    #[allow(clippy::cast_precision_loss, reason = "picture sides")]
    let meet = |q: usize, p: usize| {
        let (qf, pf) = (q as f32, p as f32);
        ((value(q) + qf * qf) - (value(p) + pf * pf)) / (2.0 * qf - 2.0 * pf)
    };
    for q in 0..n {
        if value(q) >= FAR {
            continue;
        }
        while let Some(&p) = hull.last() {
            let s = meet(q, p);
            if starts.last().is_some_and(|&start| s <= start) {
                hull.pop();
                starts.pop();
            } else {
                break;
            }
        }
        let s = hull.last().map_or(f32::NEG_INFINITY, |&p| meet(q, p));
        hull.push(q);
        starts.push(s);
    }
    if hull.is_empty() {
        return out;
    }
    let mut k = 0;
    for (q, slot) in out.iter_mut().enumerate() {
        #[allow(clippy::cast_precision_loss, reason = "picture sides")]
        let qf = q as f32;
        while starts.get(k + 1).is_some_and(|&s| s < qf) {
            k += 1;
        }
        if let Some(&p) = hull.get(k) {
            #[allow(clippy::cast_precision_loss, reason = "picture sides")]
            let d = qf - p as f32;
            *slot = d * d + value(p);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(width: usize, height: usize, x: usize, y: usize) -> Plane {
        let mut p = Plane::new(width, height);
        p.data[y * width + x] = 1.0;
        p
    }

    #[test]
    fn growing_a_dot_makes_a_disc() {
        let grown = dot(21, 21, 10, 10).grow(4.0);
        assert_eq!(grown.at(10, 10), 1.0);
        assert_eq!(grown.at(13, 10), 1.0);
        assert_eq!(grown.at(10, 7), 1.0);
        // The edge, four away, is half covered.
        assert_eq!(grown.at(14, 10), 0.5);
        // Four across and four down is 5.7 away: outside.
        assert_eq!(grown.at(14, 14), 0.0);
        assert_eq!(grown.at(16, 10), 0.0);
        assert!(grown.at(13, 13) > 0.0);
    }

    #[test]
    fn distances_match_a_direct_search() {
        let mut p = Plane::new(9, 7);
        for &(x, y) in &[(1, 1), (7, 5), (4, 3)] {
            p.data[y * 9 + x] = 1.0;
        }
        let d = p.distances();
        for y in 0..7_i32 {
            for x in 0..9_i32 {
                let want = [(1, 1), (7, 5), (4, 3)]
                    .iter()
                    .map(|&(a, b)| ((x - a) * (x - a) + (y - b) * (y - b)) as f32)
                    .fold(f32::INFINITY, f32::min);
                assert_eq!(d[(y * 9 + x) as usize], want, "at {x}, {y}");
            }
        }
    }

    #[test]
    fn blurring_keeps_the_total_away_from_the_edges() {
        let p = dot(41, 41, 20, 20);
        let b = p.blur(2.0);
        let total: f32 = b.data.iter().sum();
        assert!((total - 1.0).abs() < 1e-4, "{total}");
        assert!(b.at(20, 20) < 0.2);
    }

    #[test]
    fn ink_bounds_what_is_covered() {
        let mut p = Plane::new(10, 8);
        p.data[2 * 10 + 3] = 0.9;
        p.data[5 * 10 + 7] = 0.6;
        p.data[6 * 10 + 1] = 0.2;
        assert_eq!(p.ink(0.5), Some([3, 2, 8, 6]));
        assert_eq!(Plane::new(3, 3).ink(0.5), None);
    }

    #[test]
    fn sampling_weighs_the_four_nearest() {
        let mut p = Plane::new(2, 2);
        p.data = vec![0.0, 1.0, 1.0, 1.0];
        assert!((p.sample(0.5, 0.5) - 0.75).abs() < 1e-6);
        assert_eq!(p.sample(1.0, 0.0), 1.0);
    }
}
