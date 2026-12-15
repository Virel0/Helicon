//! The geometry the publisher's post-processing calls on OpenCV and Clipper for, repeated with
//! their arithmetic so the boxes come out the same to the last bit: the convex hull (Sklansky's
//! scan as OpenCV 4.10's `convexHull` runs it, Apache-2.0), the rectangle of least area around
//! points (its rotating calipers in 32-bit floats, `minAreaRect`) and its corners
//! (`boxPoints`), a polygon's area and perimeter (`contourArea`, `arcLength`), and a polygon
//! grown by a distance with rounded corners (Clipper 6.4's `ClipperOffset` with round joins,
//! Boost Software License 1.0).

use super::outline::Point;

/// A point in 32-bit floats, as OpenCV's `Point2f`.
pub(crate) type PointF = [f32; 2];

/// OpenCV's `RotatedRect`: a centre, a size and an angle in degrees.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Rotated {
    pub(crate) centre: PointF,
    pub(crate) size: [f32; 2],
    pub(crate) angle: f32,
}

/// The sign of a number, as OpenCV's `CV_SIGN`.
fn sign(v: i64) -> i64 {
    i64::from(v > 0) - i64::from(v < 0)
}

/// One of Sklansky's four scans, from `start` towards `end` in the sorted points; gives the
/// indices it keeps.
fn sklansky(sorted: &[[i64; 2]], start: usize, end: usize, nsign: i64, sign2: i64) -> Vec<usize> {
    let at = |i: isize| -> [i64; 2] {
        usize::try_from(i)
            .ok()
            .and_then(|i| sorted.get(i))
            .copied()
            .unwrap_or_default()
    };
    if start == end || sorted.get(start) == sorted.get(end) {
        return vec![start];
    }
    #[allow(clippy::cast_possible_wrap, reason = "point counts")]
    let (start, end) = (start as isize, end as isize);
    let step: isize = if end > start { 1 } else { -1 };
    let (mut prev, mut cur, mut next) = (start, start + step, start + 2 * step);
    let mut stack = vec![prev, cur, next];
    let after = end + step;
    while next != after {
        let (p, c, n) = (at(prev), at(cur), at(next));
        let by = n[1] - c[1];
        if sign(by) == nsign {
            next += step;
            if let Some(top) = stack.last_mut() {
                *top = next;
            }
            continue;
        }
        let (ax, bx, ay) = (c[0] - p[0], n[0] - c[0], c[1] - p[1]);
        let convexity = ay * bx - ax * by;
        if sign(convexity) == sign2 && (ax != 0 || ay != 0) {
            prev = cur;
            cur = next;
            next += step;
            stack.push(next);
        } else if prev == start {
            cur = next;
            next += step;
            stack.truncate(1);
            stack.extend([cur, next]);
        } else {
            let len = stack.len();
            if let Some(slot) = stack.get_mut(len - 2) {
                *slot = next;
            }
            cur = prev;
            prev = stack.get(len.saturating_sub(4)).copied().unwrap_or(start);
            stack.pop();
        }
    }
    stack.pop();
    stack
        .into_iter()
        .map(|i| usize::try_from(i).unwrap_or(0))
        .collect()
}

/// The convex hull of `points`, anticlockwise with y up, as OpenCV's `convexHull` gives it
/// (`clockwise = false`), its start where OpenCV puts it.
pub(crate) fn hull(points: &[Point]) -> Vec<Point> {
    let total = points.len();
    if total == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by_key(|&i| (points.get(i).copied().unwrap_or_default(), i));
    let sorted: Vec<[i64; 2]> = order
        .iter()
        .map(|&i| {
            let p = points.get(i).copied().unwrap_or_default();
            [i64::from(p[0]), i64::from(p[1])]
        })
        .collect();
    let y = |i: usize| sorted.get(i).map_or(0, |p| p[1]);
    let (mut lowest, mut highest) = (0, 0);
    for i in 1..total {
        if y(lowest) > y(i) {
            lowest = i;
        }
        if y(highest) < y(i) {
            highest = i;
        }
    }
    let original = |i: usize| order.get(i).copied().unwrap_or(0);
    let indices: Vec<usize> = if sorted.first() == sorted.last() {
        vec![0]
    } else {
        let mut out = Vec::with_capacity(total);
        // The upper half, its two scans swapped for an anticlockwise hull.
        let tr = sklansky(&sorted, 0, highest, -1, 1);
        let tl = sklansky(&sorted, total - 1, highest, -1, -1);
        out.extend(
            tl.iter()
                .take(tl.len().saturating_sub(1))
                .map(|&i| original(i)),
        );
        out.extend(tr.iter().skip(1).rev().map(|&i| original(i)));
        let stop = if tr.len() > 2 {
            tr.get(1).copied()
        } else if tl.len() > 2 {
            tl.get(tl.len() - 2).copied()
        } else {
            None
        };
        // The lower half.
        let mut bl = sklansky(&sorted, 0, lowest, 1, -1);
        let mut br = sklansky(&sorted, total - 1, lowest, 1, 1);
        if let Some(stop) = stop {
            let check = if bl.len() > 2 {
                bl.get(1).copied()
            } else if bl.len() + br.len() > 2 {
                br.get(2 - bl.len()).copied()
            } else {
                None
            };
            if check.is_some_and(|c| c == stop || sorted.get(c) == sorted.get(stop)) {
                // All the points lie on one line: the lower half mirrors the upper.
                bl.truncate(2);
                br.truncate(2);
            }
        }
        out.extend(
            bl.iter()
                .take(bl.len().saturating_sub(1))
                .map(|&i| original(i)),
        );
        out.extend(br.iter().skip(1).rev().map(|&i| original(i)));
        cyclic(out)
    };
    indices
        .into_iter()
        .map(|i| points.get(i).copied().unwrap_or_default())
        .collect()
}

/// OpenCV's last step of `convexHull`: shifts the hull's indices round so they rise or fall
/// in order from the start, when a shift can make them.
fn cyclic(hull: Vec<usize>) -> Vec<usize> {
    let n = hull.len();
    if n < 3 {
        return hull;
    }
    let at = |i: usize| hull.get(i).copied().unwrap_or(0);
    let (mut min, mut max, mut rising) = (0, 0, 0);
    for i in 1..n {
        let idx = at(i);
        rising += usize::from(at(i - 1) < idx);
        if rising > 1 && rising + 2 <= i {
            break;
        }
        if idx < at(min) {
            min = i;
        }
        if idx > at(max) {
            max = i;
        }
    }
    let apart = min.abs_diff(max);
    if !((apart == 1 || apart == n - 1) && (rising <= 1 || rising + 2 >= n)) {
        return hull;
    }
    let ascending = (max + 1) % n == min;
    let first = if ascending { min } else { max };
    if first == 0 {
        return hull;
    }
    let shifted: Vec<usize> = (0..n).map(|i| at((first + i) % n)).collect();
    let ordered = shifted
        .windows(2)
        .all(|w| ascending == (w.first() < w.get(1)));
    if ordered { shifted } else { hull }
}

/// The edge vectors' "is the first to the right of the second" test of OpenCV's calipers.
fn right_of(a: PointF, b: PointF) -> bool {
    a[1] * b[0] + (-a[0]) * b[1] < 0.0
}

/// OpenCV's `rotatingCalipers` for the least-area rectangle: its corner and two side vectors.
#[allow(clippy::many_single_char_names, reason = "OpenCV's names")]
fn calipers(points: &[PointF]) -> [PointF; 3] {
    let n = points.len();
    let p = |i: usize| points.get(i).copied().unwrap_or_default();
    let mut vect = Vec::with_capacity(n);
    let mut inverse = Vec::with_capacity(n);
    let (mut left, mut bottom, mut right, mut top) = (0, 0, 0, 0);
    let mut pt0 = p(0);
    let (mut left_x, mut right_x, mut top_y, mut bottom_y) = (pt0[0], pt0[0], pt0[1], pt0[1]);
    for i in 0..n {
        if pt0[0] < left_x {
            (left_x, left) = (pt0[0], i);
        }
        if pt0[0] > right_x {
            (right_x, right) = (pt0[0], i);
        }
        if pt0[1] > top_y {
            (top_y, top) = (pt0[1], i);
        }
        if pt0[1] < bottom_y {
            (bottom_y, bottom) = (pt0[1], i);
        }
        let pt = p((i + 1) % n);
        let (dx, dy) = (f64::from(pt[0] - pt0[0]), f64::from(pt[1] - pt0[1]));
        #[allow(clippy::cast_possible_truncation, reason = "OpenCV keeps them in f32")]
        {
            vect.push([dx as f32, dy as f32]);
            inverse.push((1.0 / (dx * dx + dy * dy).sqrt()) as f32);
        }
        pt0 = pt;
    }
    let v = |i: usize| vect.get(i).copied().unwrap_or_default();
    // OpenCV also works out the hull's orientation to start its base vector with, but every
    // turn below sets the base before reading it, so it changes nothing here.
    let mut seq = [bottom, right, top, left];
    let mut best = (
        f32::MAX,
        0_usize,
        0.0_f32,
        0.0_f32,
        0.0_f32,
        0.0_f32,
        0_usize,
    );
    for _ in 0..n {
        let s = |k: usize| seq.get(k).copied().unwrap_or(0);
        let r0 = v(s(0));
        let r1 = [v(s(1))[1], -v(s(1))[0]];
        let r2 = [-v(s(2))[0], -v(s(2))[1]];
        let r3 = [-v(s(3))[1], v(s(3))[0]];
        let rotated = [r0, r1, r2, r3];
        let (mut main, mut main_vector) = (0, r0);
        for (i, &r) in rotated.iter().enumerate().skip(1) {
            if right_of(r, main_vector) {
                (main, main_vector) = (i, r);
            }
        }
        let index = s(main);
        let inv = inverse.get(index).copied().unwrap_or(0.0);
        let (lead_x, lead_y) = (v(index)[0] * inv, v(index)[1] * inv);
        let (base_a, base_b) = match main {
            0 => (lead_x, lead_y),
            1 => (lead_y, -lead_x),
            2 => (-lead_x, -lead_y),
            _ => (-lead_y, lead_x),
        };
        if let Some(s) = seq.get_mut(main) {
            *s = (*s + 1) % n;
        }
        let s = |k: usize| seq.get(k).copied().unwrap_or(0);
        let (dx, dy) = (p(s(1))[0] - p(s(3))[0], p(s(1))[1] - p(s(3))[1]);
        let width = dx * base_a + dy * base_b;
        let (dx, dy) = (p(s(2))[0] - p(s(0))[0], p(s(2))[1] - p(s(0))[1]);
        let height = -dx * base_b + dy * base_a;
        let area = width * height;
        if area <= best.0 {
            best = (area, s(3), base_a, width, base_b, height, s(0));
        }
    }
    let (_, leftmost, a1, width, b1, height, lowest) = best;
    let (a2, b2) = (-b1, a1);
    let c1 = a1 * p(leftmost)[0] + p(leftmost)[1] * b1;
    let c2 = a2 * p(lowest)[0] + p(lowest)[1] * b2;
    let idet = 1.0 / (a1 * b2 - a2 * b1);
    let px = (c1 * b2 - c2 * b1) * idet;
    let py = (a1 * c2 - a2 * c1) * idet;
    [
        [px, py],
        [a1 * width, b1 * width],
        [a2 * height, b2 * height],
    ]
}

/// The rectangle of least area around `points`, as OpenCV's `minAreaRect`.
#[allow(
    clippy::cast_precision_loss,
    reason = "pixel coordinates, as OpenCV converts them"
)]
pub(crate) fn least_rectangle(points: &[Point]) -> Rotated {
    let hull: Vec<PointF> = hull(points)
        .into_iter()
        .map(|p| [p[0] as f32, p[1] as f32])
        .collect();
    let mut rect = Rotated::default();
    let length = |v: PointF| {
        #[allow(clippy::cast_possible_truncation, reason = "OpenCV keeps it in f32")]
        let l =
            (f64::from(v[0]) * f64::from(v[0]) + f64::from(v[1]) * f64::from(v[1])).sqrt() as f32;
        l
    };
    let radians = match hull.as_slice() {
        [] => 0.0,
        [only] => {
            rect.centre = *only;
            0.0
        }
        [a, b] => {
            rect.centre = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
            let (dx, dy) = (f64::from(b[0] - a[0]), f64::from(b[1] - a[1]));
            #[allow(clippy::cast_possible_truncation, reason = "OpenCV keeps it in f32")]
            {
                rect.size = [(dx * dx + dy * dy).sqrt() as f32, 0.0];
                dy.atan2(dx) as f32
            }
        }
        _ => {
            let [corner, side, other] = calipers(&hull);
            rect.centre = [
                corner[0] + (side[0] + other[0]) * 0.5,
                corner[1] + (side[1] + other[1]) * 0.5,
            ];
            rect.size = [length(side), length(other)];
            #[allow(clippy::cast_possible_truncation, reason = "OpenCV keeps it in f32")]
            let angle = f64::from(side[1]).atan2(f64::from(side[0])) as f32;
            angle
        }
    };
    // OpenCV turns radians into degrees as `(float)(angle * 180 / CV_PI)`: the product in f32.
    #[allow(clippy::cast_possible_truncation, reason = "OpenCV keeps it in f32")]
    {
        rect.angle = (f64::from(radians * 180.0) / std::f64::consts::PI) as f32;
    }
    rect
}

/// The rectangle's corners, as OpenCV's `boxPoints`.
pub(crate) fn corners(rect: Rotated) -> [PointF; 4] {
    let radians = f64::from(rect.angle) * std::f64::consts::PI / 180.0;
    #[allow(clippy::cast_possible_truncation, reason = "OpenCV keeps them in f32")]
    let (b, a) = ((radians.cos() as f32) * 0.5, (radians.sin() as f32) * 0.5);
    let [cx, cy] = rect.centre;
    let [w, h] = rect.size;
    let p0 = [cx - a * h - b * w, cy + b * h - a * w];
    let p1 = [cx + a * h - b * w, cy - b * h - a * w];
    [
        p0,
        p1,
        [2.0 * cx - p0[0], 2.0 * cy - p0[1]],
        [2.0 * cx - p1[0], 2.0 * cy - p1[1]],
    ]
}

/// A polygon's area, as OpenCV's `contourArea` (unsigned).
pub(crate) fn area(points: &[PointF]) -> f64 {
    let Some(&last) = points.last() else {
        return 0.0;
    };
    let mut previous = last;
    let mut sum = 0.0;
    for &p in points {
        sum += f64::from(previous[0]) * f64::from(p[1]) - f64::from(previous[1]) * f64::from(p[0]);
        previous = p;
    }
    (sum * 0.5).abs()
}

/// A closed polygon's perimeter, as OpenCV's `arcLength`: each side's length in f32.
pub(crate) fn perimeter(points: &[PointF]) -> f64 {
    let Some(&last) = points.last() else {
        return 0.0;
    };
    if points.len() <= 1 {
        return 0.0;
    }
    let mut previous = last;
    let mut sum = 0.0;
    for &p in points {
        let (dx, dy) = (p[0] - previous[0], p[1] - previous[1]);
        sum += f64::from((dx * dx + dy * dy).sqrt());
        previous = p;
    }
    sum
}

/// Clipper's rounding of a coordinate: half away from zero.
fn clipper_round(v: f64) -> i64 {
    #[allow(clippy::cast_possible_truncation, reason = "a pixel coordinate")]
    let r = if v < 0.0 {
        (v - 0.5) as i64
    } else {
        (v + 0.5) as i64
    };
    r
}

/// The unit normal of the side from `a` to `b`, as Clipper's `GetUnitNormal`.
#[allow(clippy::cast_precision_loss, reason = "pixel coordinates")]
fn normal(a: [i64; 2], b: [i64; 2]) -> [f64; 2] {
    let (dx, dy) = ((b[0] - a[0]) as f64, (b[1] - a[1]) as f64);
    if dx == 0.0 && dy == 0.0 {
        return [0.0, 0.0];
    }
    let f = 1.0 / (dx * dx + dy * dy).sqrt();
    [dy * f, -dx * f]
}

/// Twice a polygon's signed area, as Clipper's `Area` (its sign is all that's read).
#[allow(clippy::cast_precision_loss, reason = "pixel coordinates")]
fn signed_area(points: &[[i64; 2]]) -> f64 {
    let Some(&last) = points.last() else {
        return 0.0;
    };
    let mut previous = last;
    let mut sum = 0.0;
    for &p in points {
        sum += (previous[0] + p[0]) as f64 * (previous[1] - p[1]) as f64;
        previous = p;
    }
    -sum * 0.5
}

/// One corner of the grown polygon: Clipper's `OffsetPoint` with round joins. `previous` is
/// the side before the corner and changes only when Clipper's does.
#[allow(clippy::cast_precision_loss, reason = "pixel coordinates")]
fn offset_corner(
    out: &mut Vec<[i64; 2]>,
    point: [i64; 2],
    normals: (&[f64; 2], &[f64; 2]),
    delta: f64,
    turn: (f64, f64),
) -> bool {
    let (before, after) = normals;
    let (sin_step, cos_step) = turn;
    let at = |n: [f64; 2]| {
        [
            clipper_round(point[0] as f64 + n[0] * delta),
            clipper_round(point[1] as f64 + n[1] * delta),
        ]
    };
    let mut sin_a = before[0] * after[1] - after[0] * before[1];
    if (sin_a * delta).abs() < 1.0 {
        let cos_a = before[0] * after[0] + after[1] * before[1];
        if cos_a > 0.0 {
            out.push(at(*before));
            return false;
        }
    } else {
        sin_a = sin_a.clamp(-1.0, 1.0);
    }
    if sin_a * delta < 0.0 {
        out.push(at(*before));
        out.push(point);
        out.push(at(*after));
    } else {
        let angle = sin_a.atan2(before[0] * after[0] + before[1] * after[1]);
        let steps_per_radian = turn_steps(delta) / (2.0 * std::f64::consts::PI);
        let steps = clipper_round(steps_per_radian * angle.abs()).max(1);
        let [mut x, mut y] = *before;
        for _ in 0..steps {
            out.push(at([x, y]));
            let x2 = x;
            x = x * cos_step - sin_step * y;
            y = x2 * sin_step + y * cos_step;
        }
        out.push(at(*after));
    }
    true
}

/// How many steps Clipper takes round a full circle for this distance, with its arc tolerance
/// of a quarter of a point.
fn turn_steps(delta: f64) -> f64 {
    let tolerance = 0.25;
    let y = if tolerance > delta.abs() * 0.25 {
        delta.abs() * 0.25
    } else {
        tolerance
    };
    let steps = std::f64::consts::PI / (1.0 - y / delta.abs()).acos();
    steps.min(delta.abs() * std::f64::consts::PI)
}

/// The polygon grown outwards by `delta` with rounded corners, as the publisher's
/// `pyclipper.PyclipperOffset` with `JT_ROUND` and `ET_CLOSEDPOLYGON` gives it: the points
/// cut to whole numbers towards zero, the offset, then the clean-up and start point of
/// Clipper's union. Empty when fewer than three distinct points are left.
pub(crate) fn grow(path: &[PointF], delta: f64) -> Vec<Point> {
    #[allow(clippy::cast_possible_truncation, reason = "pyclipper truncates")]
    let points: Vec<[i64; 2]> = path.iter().map(|p| [p[0] as i64, p[1] as i64]).collect();
    let mut high = points.len().saturating_sub(1);
    while high > 0 && points.first() == points.get(high) {
        high -= 1;
    }
    let mut contour: Vec<[i64; 2]> = Vec::with_capacity(high + 1);
    for p in points.iter().take(high + 1) {
        if contour.last() != Some(p) {
            contour.push(*p);
        }
    }
    if contour.len() < 3 || delta.abs() < 1e-20 {
        return Vec::new();
    }
    if signed_area(&contour) < 0.0 {
        contour.reverse();
    }
    let n = contour.len();
    let normals: Vec<[f64; 2]> = (0..n)
        .map(|j| {
            normal(
                contour.get(j).copied().unwrap_or_default(),
                contour.get((j + 1) % n).copied().unwrap_or_default(),
            )
        })
        .collect();
    let steps = turn_steps(delta);
    let turn = (
        (2.0 * std::f64::consts::PI / steps).sin(),
        (2.0 * std::f64::consts::PI / steps).cos(),
    );
    let mut out = Vec::new();
    let mut previous = n - 1;
    for (j, point) in contour.iter().enumerate() {
        let (Some(before), Some(after)) = (normals.get(previous), normals.get(j)) else {
            continue;
        };
        if offset_corner(&mut out, *point, (before, after), delta, turn) {
            previous = j;
        }
    }
    let out = start_after_top(tidy(out));
    out.into_iter()
        .map(|p| {
            #[allow(clippy::cast_possible_truncation, reason = "pixel coordinates")]
            let p = [p[0] as i32, p[1] as i32];
            p
        })
        .collect()
}

/// Clipper's union clean-up of a simple polygon: repeated and collinear points removed.
fn tidy(mut points: Vec<[i64; 2]>) -> Vec<[i64; 2]> {
    'again: while points.len() > 2 {
        let n = points.len();
        for i in 0..n {
            let a = points.get((i + n - 1) % n).copied().unwrap_or_default();
            let b = points.get(i).copied().unwrap_or_default();
            let c = points.get((i + 1) % n).copied().unwrap_or_default();
            let cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
            if b == a || cross == 0 {
                points.remove(i);
                continue 'again;
            }
        }
        break;
    }
    if points.len() < 3 {
        points.clear();
    }
    points
}

/// Where Clipper's union starts its output: just after the last point of the top run.
fn start_after_top(mut points: Vec<[i64; 2]>) -> Vec<[i64; 2]> {
    let n = points.len();
    let Some(top) = points.iter().map(|p| p[1]).min() else {
        return points;
    };
    let y = |i: usize| points.get(i % n).map_or(0, |p| p[1]);
    if let Some(end) = (0..n).find(|&i| y(i) == top && y(i + 1) != top) {
        points.rotate_left((end + 1) % n);
    }
    points
}

/// The rectangle of least area around the points with its corners in the publisher's order
/// (`get_mini_boxes`: by x, then the upper of the left pair, the upper of the right pair, the
/// lower right, the lower left), and its shorter side.
pub(crate) fn mini_box(points: &[Point]) -> ([PointF; 4], f32) {
    let rect = least_rectangle(points);
    let mut c = corners(rect);
    c.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
    let (first, fourth) = if c[1][1] > c[0][1] { (0, 1) } else { (1, 0) };
    let (second, third) = if c[3][1] > c[2][1] { (2, 3) } else { (3, 2) };
    let shorter = if rect.size[1] < rect.size[0] {
        rect.size[1]
    } else {
        rect.size[0]
    };
    let pick = |i: usize| c.get(i).copied().unwrap_or_default();
    (
        [pick(first), pick(second), pick(third), pick(fourth)],
        shorter,
    )
}

/// OpenCV's `clipLine`: the part of a line inside a `width` × `height` picture.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "OpenCV's arithmetic"
)]
fn clip_line(width: i64, height: i64, p1: &mut [i64; 2], p2: &mut [i64; 2]) -> bool {
    let (right, bottom) = (width - 1, height - 1);
    if width <= 0 || height <= 0 {
        return false;
    }
    let code = |p: [i64; 2]| {
        i32::from(p[0] < 0)
            + i32::from(p[0] > right) * 2
            + i32::from(p[1] < 0) * 4
            + i32::from(p[1] > bottom) * 8
    };
    let (mut c1, mut c2) = (code(*p1), code(*p2));
    if (c1 & c2) == 0 && (c1 | c2) != 0 {
        if c1 & 12 != 0 {
            let a = if c1 < 8 { 0 } else { bottom };
            p1[0] += ((a - p1[1]) as f64 * (p2[0] - p1[0]) as f64 / (p2[1] - p1[1]) as f64) as i64;
            p1[1] = a;
            c1 = i32::from(p1[0] < 0) + i32::from(p1[0] > right) * 2;
        }
        if c2 & 12 != 0 {
            let a = if c2 < 8 { 0 } else { bottom };
            p2[0] += ((a - p2[1]) as f64 * (p2[0] - p1[0]) as f64 / (p2[1] - p1[1]) as f64) as i64;
            p2[1] = a;
            c2 = i32::from(p2[0] < 0) + i32::from(p2[0] > right) * 2;
        }
        if (c1 & c2) == 0 && (c1 | c2) != 0 {
            if c1 != 0 {
                let a = if c1 == 1 { 0 } else { right };
                p1[1] +=
                    ((a - p1[0]) as f64 * (p2[1] - p1[1]) as f64 / (p2[0] - p1[0]) as f64) as i64;
                p1[0] = a;
                c1 = 0;
            }
            if c2 != 0 {
                let a = if c2 == 1 { 0 } else { right };
                p2[1] +=
                    ((a - p2[0]) as f64 * (p2[1] - p1[1]) as f64 / (p2[0] - p1[0]) as f64) as i64;
                p2[0] = a;
                c2 = 0;
            }
        }
    }
    (c1 | c2) == 0
}

/// A mask the size of a picture, painted as OpenCV paints with `fillPoly`.
pub(crate) struct Mask {
    pub(crate) cells: Vec<bool>,
    pub(crate) width: i64,
    pub(crate) height: i64,
}

impl Mask {
    /// An empty mask.
    pub(crate) fn new(width: usize, height: usize) -> Self {
        Self {
            cells: vec![false; width * height],
            width: i64::try_from(width).unwrap_or(0),
            height: i64::try_from(height).unwrap_or(0),
        }
    }

    /// Sets the point, when it's inside.
    fn set(&mut self, x: i64, y: i64) {
        if (0..self.width).contains(&x)
            && (0..self.height).contains(&y)
            && let Some(cell) = usize::try_from(y * self.width + x)
                .ok()
                .and_then(|i| self.cells.get_mut(i))
        {
            *cell = true;
        }
    }

    /// A line of 8-connected points, as OpenCV's `Line` with a `LineIterator` drawn left to
    /// right.
    fn line(&mut self, from: [i64; 2], to: [i64; 2]) {
        let (mut p1, mut p2) = (from, to);
        let inside =
            |p: [i64; 2]| (0..self.width).contains(&p[0]) && (0..self.height).contains(&p[1]);
        if !(inside(p1) && inside(p2)) && !clip_line(self.width, self.height, &mut p1, &mut p2) {
            return;
        }
        let (mut delta_x, mut delta_y) = (1, 1);
        let (mut dx, mut dy) = (p2[0] - p1[0], p2[1] - p1[1]);
        if dx < 0 {
            dx = -dx;
            dy = -dy;
            p1 = p2;
        }
        if dy < 0 {
            dy = -dy;
            delta_y = -1;
        }
        let vertical = dy > dx;
        if vertical {
            std::mem::swap(&mut dx, &mut dy);
            std::mem::swap(&mut delta_x, &mut delta_y);
        }
        let mut err = dx - (dy + dy);
        let (plus_delta, minus_delta) = (dx + dx, -(dy + dy));
        // Moves as (x, y): every step, and the extra one when the error goes below zero.
        let (every, extra) = if vertical {
            ([0, delta_x], [delta_y, 0])
        } else {
            ([delta_x, 0], [0, delta_y])
        };
        let [mut x, mut y] = p1;
        for _ in 0..=dx {
            self.set(x, y);
            let below = err < 0;
            err += minus_delta + if below { plus_delta } else { 0 };
            x += every[0] + if below { extra[0] } else { 0 };
            y += every[1] + if below { extra[1] } else { 0 };
        }
    }

    /// Fills a polygon and draws its outline, as OpenCV's `fillPoly` with 8-connected lines,
    /// no shift and no offset.
    pub(crate) fn fill(&mut self, polygon: &[Point]) {
        let mut edges = Vec::with_capacity(polygon.len());
        let Some(&last) = polygon.last() else {
            return;
        };
        let mut p0 = [i64::from(last[0]) << SHIFT, i64::from(last[1])];
        for point in polygon {
            let p1 = [i64::from(point[0]) << SHIFT, i64::from(point[1])];
            if let Some(edge) = self.edge(p0, p1) {
                edges.push(edge);
            }
            p0 = p1;
        }
        self.fill_edges(edges);
    }

    /// One side of the polygon: draws it, and gives the edge the filling walks down, unless
    /// it's level (OpenCV's `CollectPolyEdges`).
    fn edge(&mut self, p0: [i64; 2], p1: [i64; 2]) -> Option<Edge> {
        let half = 1 << (SHIFT - 1);
        let mut t0 = [(p0[0] + half) >> SHIFT, p0[1]];
        let mut t1 = [(p1[0] + half) >> SHIFT, p1[1]];
        self.line(t0, t1);
        let (mut c0, mut c1) = (p0, p1);
        let inside =
            |p: [i64; 2]| (0..self.width).contains(&p[0]) && (0..self.height).contains(&p[1]);
        if inside(t0) && inside(t1) {
            c0[0] += half;
            c1[0] += half;
        } else {
            clip_line(self.width, self.height, &mut t0, &mut t1);
            if t0[1] != t1[1] {
                c0 = [t0[0] << SHIFT, t0[1]];
                c1 = [t1[0] << SHIFT, t1[1]];
            }
        }
        if p0[1] == p1[1] {
            return None;
        }
        let dx = (c1[0] - c0[0]) / (c1[1] - c0[1]);
        let (top, bottom, x) = if p0[1] < p1[1] {
            (p0[1], p1[1], c0[0] + (p0[1] - c0[1]) * dx)
        } else {
            (p1[1], p0[1], c1[0] + (p1[1] - c1[1]) * dx)
        };
        Some(Edge { top, bottom, x, dx })
    }

    /// Fills between the edges row by row (OpenCV's `FillEdgeCollection`, its linked list of
    /// active edges kept here as a list in the same order).
    fn fill_edges(&mut self, mut edges: Vec<Edge>) {
        let total = edges.len();
        if total < 2 {
            return;
        }
        let (mut y_min, mut y_max) = (i64::MAX, i64::MIN);
        let (mut x_min, mut x_max) = (i64::MAX, -1_i64);
        for e in &edges {
            let x1 = e.x + (e.bottom - e.top) * e.dx;
            y_min = y_min.min(e.top);
            y_max = y_max.max(e.bottom);
            x_min = x_min.min(e.x).min(x1);
            x_max = x_max.max(e.x).max(x1);
        }
        if y_max < 0 || y_min >= self.height || x_max < 0 || x_min >= (self.width << SHIFT) {
            return;
        }
        edges.sort_by_key(|e| (e.top, e.x, e.dx));
        let y_max = y_max.min(self.height);
        let mut next = 0;
        let top = |edges: &[Edge], i: usize| edges.get(i).map_or(i64::MAX, |e| e.top);
        let mut active: Vec<usize> = Vec::new();
        let mut y = top(&edges, 0);
        while y < y_max {
            let mut draw = false;
            let mut at = 0;
            loop {
                let incoming = top(&edges, next);
                let last = active.get(at).copied();
                if last.is_none() && incoming != y {
                    break;
                }
                if let Some(l) = last
                    && edges.get(l).is_some_and(|e| e.bottom == y)
                {
                    active.remove(at);
                    continue;
                }
                let ahead = last.is_some_and(|l| {
                    incoming > y
                        || edges.get(l).map_or(0, |e| e.x) < edges.get(next).map_or(0, |e| e.x)
                });
                if ahead {
                    at += 1;
                } else if next < total {
                    active.insert(at, next);
                    next += 1;
                    at += 1;
                } else {
                    break;
                }
                if draw {
                    self.span(
                        &mut edges,
                        (active.get(at.wrapping_sub(2)), active.get(at - 1)),
                        y,
                    );
                }
                draw = !draw;
            }
            active.sort_by_key(|&i| edges.get(i).map_or(0, |e| e.x));
            y += 1;
        }
    }

    /// Paints the row between two active edges and moves both down a row.
    fn span(&mut self, edges: &mut [Edge], pair: (Option<&usize>, Option<&usize>), y: i64) {
        let (Some(&kept), Some(&previous)) = pair else {
            return;
        };
        let (Some(a), Some(b)) = (
            edges.get(kept).map(|e| e.x),
            edges.get(previous).map(|e| e.x),
        ) else {
            return;
        };
        if y >= 0 {
            let (x1, x2) = if a > b {
                (b >> SHIFT, a >> SHIFT)
            } else {
                (a >> SHIFT, b >> SHIFT)
            };
            if x1 < self.width && x2 >= 0 {
                for x in x1.max(0)..=x2.min(self.width - 1) {
                    self.set(x, y);
                }
            }
        }
        for i in [kept, previous] {
            if let Some(e) = edges.get_mut(i) {
                e.x += e.dx;
            }
        }
    }
}

/// OpenCV's fixed-point shift for polygon edges.
const SHIFT: i64 = 16;

/// One side of a polygon as the filling walks it: from row `top` to row `bottom`, its x in
/// fixed point and how far x moves each row.
#[derive(Clone, Copy, Debug)]
struct Edge {
    top: i64,
    bottom: i64,
    x: i64,
    dx: i64,
}
