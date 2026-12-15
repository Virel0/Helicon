//! The random numbers and the geometry the made-up signs are placed with: a seeded generator,
//! projective transforms from four points to four, and the rectangle of least area round
//! points.

/// A point: across, then down.
pub type Point = [f64; 2];

/// A seeded random number generator (SplitMix64): the same seed gives the same signs.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// A generator started from `seed`.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next 64 random bits.
    pub fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number from 0 up to 1.
    pub fn unit(&mut self) -> f64 {
        #[allow(clippy::cast_precision_loss, reason = "53 random bits")]
        let v = (self.bits() >> 11) as f64 / (1_u64 << 53) as f64;
        v
    }

    /// A number from `low` up to `high`.
    pub fn range(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }

    /// A whole number from 0 up to `n` (0 when `n` is 0).
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        let n64 = n as u64;
        usize::try_from(self.bits() % n64).unwrap_or(0)
    }

    /// True with probability `p`.
    pub fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    /// One of `items`, at random.
    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> Option<&'a T> {
        items.get(self.below(items.len()))
    }

    /// An index into `weights`, each chosen in proportion to its weight.
    pub fn weighted(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        let mut left = self.unit() * total;
        for (i, &w) in weights.iter().enumerate() {
            if left < w {
                return i;
            }
            left -= w;
        }
        weights.len().saturating_sub(1)
    }

    /// A normally distributed number (Box and Muller's way).
    pub fn normal(&mut self) -> f64 {
        let u = self.unit().max(1e-12);
        let v = self.unit();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// SplitMix64's mixing of one number, for seeds made from other seeds.
pub fn mix(seed: u64) -> u64 {
    Rng::new(seed).bits()
}

/// A projective transform, row by row, its last number 1.
pub type Homography = [f64; 9];

/// The transform taking each of `from` to the point of `to` in the same place, or none when
/// the points don't fix one (three in a line).
pub fn homography(from: &[Point; 4], to: &[Point; 4]) -> Option<Homography> {
    // Eight equations in the eight unknowns, solved by elimination with partial pivoting.
    let mut rows = [[0.0_f64; 9]; 8];
    for (i, (f, t)) in from.iter().zip(to).enumerate() {
        let [x, y] = *f;
        let [u, v] = *t;
        if let Some(r) = rows.get_mut(2 * i) {
            *r = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        }
        if let Some(r) = rows.get_mut(2 * i + 1) {
            *r = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
        }
    }
    for col in 0..8 {
        let pivot = (col..8).max_by(|&a, &b| {
            let at = |r: usize| {
                rows.get(r)
                    .and_then(|row| row.get(col))
                    .map_or(0.0, |v| v.abs())
            };
            at(a).total_cmp(&at(b))
        })?;
        rows.swap(col, pivot);
        let lead = *rows.get(col)?.get(col)?;
        if lead.abs() < 1e-12 {
            return None;
        }
        let top = *rows.get(col)?;
        for (r, row) in rows.iter_mut().enumerate() {
            if r == col {
                continue;
            }
            let factor = row.get(col).copied().unwrap_or(0.0) / lead;
            for (v, &t) in row.iter_mut().zip(&top) {
                *v -= factor * t;
            }
        }
    }
    let mut h = [0.0; 9];
    for (i, row) in rows.iter().enumerate() {
        let lead = row.get(i).copied().unwrap_or(1.0);
        if let Some(slot) = h.get_mut(i) {
            *slot = row.get(8).copied().unwrap_or(0.0) / lead;
        }
    }
    h[8] = 1.0;
    Some(h)
}

/// Where `h` takes `p`.
pub fn apply(h: &Homography, [x, y]: Point) -> Point {
    let w = h[6] * x + h[7] * y + h[8];
    let w = if w.abs() < 1e-12 { 1e-12 } else { w };
    [
        (h[0] * x + h[1] * y + h[2]) / w,
        (h[3] * x + h[4] * y + h[5]) / w,
    ]
}

/// The transform undoing `h`, or none when it can't be undone.
pub fn invert(h: &Homography) -> Option<Homography> {
    let [a, b, c, d, e, f, g, i, j] = *h;
    let co = [
        e * j - f * i,
        c * i - b * j,
        b * f - c * e,
        f * g - d * j,
        a * j - c * g,
        c * d - a * f,
        d * i - e * g,
        b * g - a * i,
        a * e - b * d,
    ];
    let det = a * co[0] + b * co[3] + c * co[6];
    if det.abs() < 1e-12 {
        return None;
    }
    Some(co.map(|v| v / det))
}

/// The convex hull of `points`, anticlockwise in a picture's axes (Andrew's monotone chain).
pub fn hull(points: &[Point]) -> Vec<Point> {
    let mut sorted = points.to_vec();
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    sorted.dedup();
    if sorted.len() < 3 {
        return sorted;
    }
    let cross = |o: Point, a: Point, b: Point| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower: Vec<Point> = Vec::new();
    for &p in &sorted {
        while let [.., a, b] = lower.as_slice()
            && cross(*a, *b, p) <= 0.0
        {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<Point> = Vec::new();
    for &p in sorted.iter().rev() {
        while let [.., a, b] = upper.as_slice()
            && cross(*a, *b, p) <= 0.0
        {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// The rectangle of least area round `points`, its corners in order round it: one side of
/// the rectangle lies along a side of their hull.
pub fn least_rectangle(points: &[Point]) -> Option<[Point; 4]> {
    let hull = hull(points);
    let first = *hull.first()?;
    let mut best: Option<(f64, [Point; 4])> = None;
    for (i, &a) in hull.iter().enumerate() {
        let b = hull.get(i + 1).copied().unwrap_or(first);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let length = (dx * dx + dy * dy).sqrt();
        if length < 1e-12 {
            continue;
        }
        let (ux, uy) = (dx / length, dy / length);
        let along = |p: &Point| p[0] * ux + p[1] * uy;
        let across = |p: &Point| -p[0] * uy + p[1] * ux;
        let (mut lo_a, mut hi_a, mut lo_c, mut hi_c) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for p in &hull {
            lo_a = lo_a.min(along(p));
            hi_a = hi_a.max(along(p));
            lo_c = lo_c.min(across(p));
            hi_c = hi_c.max(across(p));
        }
        let area = (hi_a - lo_a) * (hi_c - lo_c);
        let corner = |s: f64, t: f64| [s * ux - t * uy, s * uy + t * ux];
        let rect = [
            corner(lo_a, lo_c),
            corner(hi_a, lo_c),
            corner(hi_a, hi_c),
            corner(lo_a, hi_c),
        ];
        if best.as_ref().is_none_or(|(a, _)| area < *a) {
            best = Some((area, rect));
        }
    }
    match best {
        Some((_, rect)) => Some(rect),
        None => Some([first; 4]),
    }
}

/// The corners of a quadrilateral in the order the publisher's labels use: starting from the
/// one nearest the top left and going clockwise on screen.
pub fn clockwise(mut quad: [Point; 4]) -> [Point; 4] {
    let (cx, cy) = (
        quad.iter().map(|p| p[0]).sum::<f64>() / 4.0,
        quad.iter().map(|p| p[1]).sum::<f64>() / 4.0,
    );
    quad.sort_by(|a, b| {
        let angle = |p: &Point| (p[1] - cy).atan2(p[0] - cx);
        angle(a).total_cmp(&angle(b))
    });
    let start = (0..4)
        .min_by(|&a, &b| {
            let key = |i: usize| quad.get(i).map_or(f64::MAX, |p| p[0] + p[1]);
            key(a).total_cmp(&key(b))
        })
        .unwrap_or(0);
    quad.rotate_left(start);
    quad
}

/// The bounding box of points: left, top, right, bottom.
pub fn bounds(points: &[Point]) -> [f64; 4] {
    points.iter().fold(
        [f64::MAX, f64::MAX, f64::MIN, f64::MIN],
        |[l, t, r, b], p| [l.min(p[0]), t.min(p[1]), r.max(p[0]), b.max(p[1])],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seed_gives_the_same_numbers() {
        let a: Vec<u64> = (0..5)
            .map({
                let mut r = Rng::new(7);
                move |_| r.bits()
            })
            .collect();
        let mut r = Rng::new(7);
        assert_eq!(a, (0..5).map(|_| r.bits()).collect::<Vec<_>>());
        let mut r = Rng::new(7);
        for _ in 0..1000 {
            let v = r.unit();
            assert!((0.0..1.0).contains(&v));
            assert!(r.below(3) < 3);
        }
    }

    #[test]
    fn a_homography_takes_each_corner_where_asked() {
        let from = [[0.0, 0.0], [100.0, 0.0], [100.0, 40.0], [0.0, 40.0]];
        let to = [[10.0, 5.0], [120.0, 15.0], [110.0, 70.0], [5.0, 50.0]];
        let h = homography(&from, &to).unwrap();
        for (f, t) in from.iter().zip(&to) {
            let p = apply(&h, *f);
            assert!((p[0] - t[0]).abs() < 1e-9 && (p[1] - t[1]).abs() < 1e-9);
        }
        let back = invert(&h).unwrap();
        let p = apply(&back, apply(&h, [37.0, 12.0]));
        assert!((p[0] - 37.0).abs() < 1e-9 && (p[1] - 12.0).abs() < 1e-9);
    }

    #[test]
    fn the_least_rectangle_of_a_turned_rectangle_is_itself() {
        let (c, s) = (0.3_f64.cos(), 0.3_f64.sin());
        let turn = |x: f64, y: f64| [x * c - y * s + 50.0, x * s + y * c + 20.0];
        let rect = [
            turn(0.0, 0.0),
            turn(80.0, 0.0),
            turn(80.0, 20.0),
            turn(0.0, 20.0),
        ];
        let mut points = rect.to_vec();
        points.push(turn(40.0, 10.0));
        let found = least_rectangle(&points).unwrap();
        let area = |q: &[Point; 4]| {
            let side = |a: Point, b: Point| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
            side(q[0], q[1]) * side(q[1], q[2])
        };
        assert!((area(&found) - 1600.0).abs() < 1e-6);
    }

    #[test]
    fn corners_start_top_left_and_go_clockwise() {
        let quad = [[10.0, 10.0], [0.0, 10.0], [10.0, 0.0], [0.0, 0.0]];
        assert_eq!(
            clockwise(quad),
            [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
        );
    }
}
