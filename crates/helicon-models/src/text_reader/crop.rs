//! Cutting a line out of a picture as the publisher's pipeline cuts one from the text finder's
//! corners: PaddleX's `get_minarea_rect_crop` and `get_rotate_crop_image`, with OpenCV 4.10's
//! arithmetic to the last bit. The least-area rectangle round the corners (`cv2.minAreaRect`:
//! a convex hull by Sklansky's scan, then rotating calipers) gives four corners
//! (`cv2.boxPoints`), ordered from the top left; the line is then straightened onto a rectangle
//! as long as the rectangle's longer pair of sides (`cv2.getPerspectiveTransform`, solved by LU
//! decomposition, and `cv2.warpPerspective` with bicubic interpolation from tables in 1/32 of a
//! pixel and edges repeated). The quarter turn for a tall line is [`super::upright`]'s.
//!
//! The arithmetic follows OpenCV's in its types: corners in 32-bit floats, the transform in
//! 64-bit ones, the sampling in integers.

use crate::Error;

/// A corner in 32-bit floats, as OpenCV's `Point2f`.
type Point = [f32; 2];

/// Steps of a pixel the sampling tables are made for (OpenCV's `INTER_TAB_SIZE`).
const STEPS: i32 = 32;

/// The bits of those steps.
const STEP_BITS: i32 = 5;

/// The bits the sampling weights are scaled by (OpenCV's `INTER_REMAP_COEF_BITS`).
const WEIGHT_BITS: i32 = 15;

/// The line inside `corners` (as the text finder gives them, in pixels) cut out of `rgb`,
/// `width` by `height` pixels row by row, red, green and blue, and straightened: its pixels and
/// its width and height, before [`super::upright`] turns a tall one.
///
/// # Errors
///
/// The picture isn't `rgb`'s size, there are no corners, or the corners enclose nothing a pixel
/// wide and high.
pub fn crop(
    rgb: &[u8],
    width: usize,
    height: usize,
    corners: &[[i32; 2]],
) -> Result<(Vec<u8>, usize, usize), Error> {
    if width == 0 || height == 0 || rgb.len() != width * height * 3 {
        return Err(Error::Input(format!(
            "{} bytes aren't a {width}×{height} RGB picture",
            rgb.len()
        )));
    }
    let [a, b, c, d] =
        crop_rectangle(corners).ok_or_else(|| Error::Input("no corners to crop".to_owned()))?;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "as Python's int() of a length"
    )]
    let side = |p: Point, q: Point, r: Point, s: Point| length(p, q).max(length(r, s)) as usize;
    let (out_width, out_height) = (side(a, b, c, d), side(a, d, b, c));
    if out_width == 0 || out_height == 0 {
        return Err(Error::Input(format!(
            "the corners enclose a {out_width}×{out_height} crop"
        )));
    }
    #[allow(clippy::cast_precision_loss, reason = "crop sides")]
    let (w, h) = (out_width as f32, out_height as f32);
    let forward = perspective([a, b, c, d], [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]);
    let back = invert(&forward);
    Ok((
        warp(rgb, [width, height], &back, [out_width, out_height]),
        out_width,
        out_height,
    ))
}

/// The rectangle [`crop`] straightens, from `corners`: the least-area rectangle round them,
/// its corners from the top left round clockwise as the publisher orders them, or none when
/// there are no corners.
pub fn crop_rectangle(corners: &[[i32; 2]]) -> Option<[[f32; 2]; 4]> {
    let outline = hull(corners);
    if outline.is_empty() {
        return None;
    }
    Some(ordered(box_points(least_rectangle(&outline))))
}

/// The length from `p` to `q` in 32-bit floats, as `np.linalg.norm` of their difference.
fn length(p: Point, q: Point) -> f32 {
    let (dx, dy) = (p[0] - q[0], p[1] - q[1]);
    (dx * dx + dy * dy).sqrt()
}

/// The sign of a number, as OpenCV's `CV_SIGN`.
fn sign(v: i64) -> i64 {
    i64::from(v > 0) - i64::from(v < 0)
}

/// The convex hull of `points`, anticlockwise in OpenCV's terms, as `cv::convexHull` makes it
/// from integer points: Sklansky's scan over the points sorted by x then y, its upper and
/// lower halves joined, and the result turned to start where the input's order runs.
fn hull(points: &[[i32; 2]]) -> Vec<Point> {
    let mut order: Vec<usize> = (0..points.len()).collect();
    order.sort_by_key(|&i| (points.get(i).map(|p| (p[0], p[1])), i));
    let sorted: Vec<[i64; 2]> = order
        .iter()
        .filter_map(|&i| points.get(i))
        .map(|p| [i64::from(p[0]), i64::from(p[1])])
        .collect();
    let Some(last) = sorted.len().checked_sub(1) else {
        return Vec::new();
    };
    let at = |i: isize| {
        usize::try_from(i)
            .ok()
            .and_then(|i| sorted.get(i))
            .copied()
            .unwrap_or([0, 0])
    };
    let original = |i: isize| {
        usize::try_from(i)
            .ok()
            .and_then(|i| order.get(i))
            .copied()
            .unwrap_or(0)
    };
    let (mut lowest, mut highest) = (0, 0);
    for (i, p) in sorted.iter().enumerate().skip(1) {
        if sorted.get(lowest).is_some_and(|q| q[1] > p[1]) {
            lowest = i;
        }
        if sorted.get(highest).is_some_and(|q| q[1] < p[1]) {
            highest = i;
        }
    }
    let index = |i: usize| isize::try_from(i).unwrap_or(0);
    let (last, lowest, highest) = (index(last), index(lowest), index(highest));
    let mut indices: Vec<usize> = Vec::new();
    if at(0) == at(last) {
        indices.push(0);
        return to_points(points, &indices);
    }
    // OpenCV keeps each half's two scans in one stack, the second after the first.
    let mut stack = vec![0_isize; 2 * sorted.len() + 8];
    let scan = |stack: &mut Vec<isize>, from: usize, start: isize, end: isize, signs| {
        let (count, values) = sklansky(&at, start, end, signs);
        for (slot, v) in stack.iter_mut().skip(from).zip(&values) {
            *slot = *v;
        }
        count
    };
    let entry = |stack: &[isize], i: usize| stack.get(i).copied().unwrap_or(0);
    // The upper half: anticlockwise, its right side first.
    let left = scan(&mut stack, 0, 0, highest, [-1, 1]);
    let right = scan(&mut stack, left, last, highest, [-1, -1]);
    for i in 0..right.saturating_sub(1) {
        indices.push(original(entry(&stack, left + i)));
    }
    for i in (1..left).rev() {
        indices.push(original(entry(&stack, i)));
    }
    let stop = if left > 2 {
        entry(&stack, 1)
    } else if right > 2 {
        entry(&stack, left + right - 2)
    } else {
        -1
    };
    // The lower half.
    let mut low_left = scan(&mut stack, 0, 0, lowest, [1, -1]);
    let mut low_right = scan(&mut stack, low_left, last, lowest, [1, 1]);
    if stop >= 0 {
        // OpenCV's `br_stack[2 - bl_count]`, the stack's third entry.
        let check = if low_left > 2 {
            entry(&stack, 1)
        } else if low_left + low_right > 2 {
            entry(&stack, 2)
        } else {
            -1
        };
        if check == stop || (check >= 0 && at(check) == at(stop)) {
            // On one line: the lower half mirrors the upper one.
            low_left = low_left.min(2);
            low_right = low_right.min(2);
        }
    }
    for i in 0..low_left.saturating_sub(1) {
        indices.push(original(entry(&stack, i)));
    }
    for i in (1..low_right).rev() {
        indices.push(original(entry(&stack, low_left + i)));
    }
    to_points(points, &cycled(indices))
}

/// The points at `indices`, in 32-bit floats as OpenCV converts the hull.
fn to_points(points: &[[i32; 2]], indices: &[usize]) -> Vec<Point> {
    indices
        .iter()
        .filter_map(|&i| points.get(i))
        .map(|p| {
            #[allow(clippy::cast_precision_loss, reason = "as OpenCV converts them")]
            let q = [p[0] as f32, p[1] as f32];
            q
        })
        .collect()
}

/// One side of Sklansky's scan from `start` to `end` of the sorted points (`at`): how many
/// points it keeps and the stack holding them, as OpenCV's `Sklansky_`. `signs` are its
/// `nsign` and `sign2`.
fn sklansky(
    at: &dyn Fn(isize) -> [i64; 2],
    start: isize,
    end: isize,
    [nsign, sign2]: [i64; 2],
) -> (usize, Vec<isize>) {
    let incr = if end > start { 1 } else { -1 };
    let (mut prev, mut cur) = (start, start + incr);
    let mut next = cur + incr;
    if start == end || at(start) == at(end) {
        return (1, vec![start]);
    }
    let mut stack = vec![prev, cur, next];
    let mut size = 3_usize;
    let set = |stack: &mut Vec<isize>, i: usize, v: isize| {
        if stack.len() <= i {
            stack.resize(i + 1, 0);
        }
        if let Some(slot) = stack.get_mut(i) {
            *slot = v;
        }
    };
    let after = end + incr;
    while next != after {
        let (p, c, n) = (at(prev), at(cur), at(next));
        let by = n[1] - c[1];
        if sign(by) == nsign {
            next += incr;
            set(&mut stack, size - 1, next);
            continue;
        }
        let (ax, bx, ay) = (c[0] - p[0], n[0] - c[0], c[1] - p[1]);
        let convexity = ay * bx - ax * by;
        if sign(convexity) == sign2 && (ax != 0 || ay != 0) {
            prev = cur;
            cur = next;
            next += incr;
            set(&mut stack, size, next);
            size += 1;
        } else if prev == start {
            cur = next;
            set(&mut stack, 1, cur);
            next += incr;
            set(&mut stack, 2, next);
        } else {
            set(&mut stack, size - 2, next);
            cur = prev;
            prev = stack.get(size.wrapping_sub(4)).copied().unwrap_or(0);
            size -= 1;
        }
    }
    (size - 1, stack)
}

/// The hull's indices turned to run up or down from where they're least or most, when they
/// nearly do, as `cv::convexHull` leaves them.
fn cycled(indices: Vec<usize>) -> Vec<usize> {
    let count = indices.len();
    if count < 3 {
        return indices;
    }
    let value = |i: usize| indices.get(i).copied().unwrap_or(0);
    let (mut least, mut most, mut rises) = (0_usize, 0_usize, 0_usize);
    for i in 1..count {
        let v = value(i);
        rises += usize::from(value(i - 1) < v);
        if rises > 1 && rises + 2 <= i {
            break;
        }
        if v < value(least) {
            least = i;
        }
        if v > value(most) {
            most = i;
        }
    }
    let apart = least.abs_diff(most);
    if !((apart == 1 || apart == count - 1) && (rises <= 1 || rises + 2 >= count)) {
        return indices;
    }
    let ascending = (most + 1) % count == least;
    let first = if ascending { least } else { most };
    if first == 0 {
        return indices;
    }
    let mut out = Vec::with_capacity(count);
    let mut j = first;
    for i in 0..count {
        let current = value(j);
        out.push(current);
        let next_j = if j + 1 < count { j + 1 } else { 0 };
        if i < count - 1 && ascending != (current < value(next_j)) {
            return indices;
        }
        j = next_j;
    }
    out
}

/// A rectangle as OpenCV's `RotatedRect`: centre, width and height, and angle in degrees.
struct Rectangle {
    centre: Point,
    size: [f32; 2],
    angle: f32,
}

/// The least-area rectangle round a convex hull, as `cv::minAreaRect`.
fn least_rectangle(hull: &[Point]) -> Rectangle {
    let mut rectangle = match hull {
        [] => Rectangle {
            centre: [0.0, 0.0],
            size: [0.0, 0.0],
            angle: 0.0,
        },
        [only] => Rectangle {
            centre: *only,
            size: [0.0, 0.0],
            angle: 0.0,
        },
        [p, q] => {
            let (dx, dy) = (f64::from(q[0] - p[0]), f64::from(q[1] - p[1]));
            #[allow(clippy::cast_possible_truncation, reason = "as OpenCV stores them")]
            let r = Rectangle {
                centre: [(p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5],
                size: [(dx * dx + dy * dy).sqrt() as f32, 0.0],
                angle: dy.atan2(dx) as f32,
            };
            r
        }
        _ => {
            let [o, u, v] = calipers(hull);
            let long = |p: Point| {
                (f64::from(p[0]) * f64::from(p[0]) + f64::from(p[1]) * f64::from(p[1])).sqrt()
            };
            #[allow(clippy::cast_possible_truncation, reason = "as OpenCV stores them")]
            let r = Rectangle {
                centre: [o[0] + (u[0] + v[0]) * 0.5, o[1] + (u[1] + v[1]) * 0.5],
                size: [long(u) as f32, long(v) as f32],
                angle: f64::from(u[1]).atan2(f64::from(u[0])) as f32,
            };
            r
        }
    };
    // `box.angle*180/CV_PI`: the product in 32 bits, the division in 64.
    #[allow(clippy::cast_possible_truncation, reason = "as OpenCV stores it")]
    let degrees = (f64::from(rectangle.angle * 180.0) / std::f64::consts::PI) as f32;
    rectangle.angle = degrees;
    rectangle
}

/// The least-area rectangle round a convex hull of three or more points by rotating calipers,
/// as OpenCV's `rotatingCalipers` in `CALIPERS_MINAREARECT` mode: a corner and the two sides
/// from it.
fn calipers(points: &[Point]) -> [Point; 3] {
    let n = points.len();
    let point = |i: usize| points.get(i).copied().unwrap_or([0.0, 0.0]);
    let mut edges = Vec::with_capacity(n);
    let mut inverse_lengths = Vec::with_capacity(n);
    let (mut left, mut bottom, mut right, mut top) = (0, 0, 0, 0);
    let mut p0 = point(0);
    let (mut left_x, mut right_x, mut top_y, mut bottom_y) = (p0[0], p0[0], p0[1], p0[1]);
    for i in 0..n {
        if p0[0] < left_x {
            (left_x, left) = (p0[0], i);
        }
        if p0[0] > right_x {
            (right_x, right) = (p0[0], i);
        }
        if p0[1] > top_y {
            (top_y, top) = (p0[1], i);
        }
        if p0[1] < bottom_y {
            (bottom_y, bottom) = (p0[1], i);
        }
        let p = point(if i + 1 < n { i + 1 } else { 0 });
        let (dx, dy) = (f64::from(p[0] - p0[0]), f64::from(p[1] - p0[1]));
        #[allow(clippy::cast_possible_truncation, reason = "as OpenCV stores them")]
        {
            edges.push([dx as f32, dy as f32]);
            inverse_lengths.push((1.0 / (dx * dx + dy * dy).sqrt()) as f32);
        }
        p0 = p;
    }
    let edge = |i: usize| edges.get(i).copied().unwrap_or([0.0, 0.0]);
    let mut sides = [bottom, right, top, left];
    let side = |sides: &[usize; 4], k: usize| sides.get(k).copied().unwrap_or(0);
    let mut least = f32::MAX;
    let mut best = (0_usize, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0_usize);
    for _ in 0..n {
        let turned = [
            edge(side(&sides, 0)),
            {
                let e = edge(side(&sides, 1));
                [e[1], -e[0]]
            },
            {
                let e = edge(side(&sides, 2));
                [-e[0], -e[1]]
            },
            {
                let e = edge(side(&sides, 3));
                [-e[1], e[0]]
            },
        ];
        let mut main = 0;
        for i in 1..4 {
            let (u, v) = (
                turned.get(i).copied().unwrap_or_default(),
                turned.get(main).copied().unwrap_or_default(),
            );
            // `u` turned clockwise, dotted with `v`: is `u` to the right of `v`?
            if u[1] * v[0] + -u[0] * v[1] < 0.0 {
                main = i;
            }
        }
        let index = side(&sides, main);
        let inverse = inverse_lengths.get(index).copied().unwrap_or(0.0);
        let (lead_x, lead_y) = (edge(index)[0] * inverse, edge(index)[1] * inverse);
        // The calipers' first side's direction; OpenCV starts it from the hull's orientation,
        // which this mode never reads.
        let (base_a, base_b) = match main {
            0 => (lead_x, lead_y),
            1 => (lead_y, -lead_x),
            2 => (-lead_x, -lead_y),
            _ => (-lead_y, lead_x),
        };
        if let Some(s) = sides.get_mut(main) {
            *s = if *s + 1 == n { 0 } else { *s + 1 };
        }
        let (p1, p3) = (point(side(&sides, 1)), point(side(&sides, 3)));
        let (dx, dy) = (p1[0] - p3[0], p1[1] - p3[1]);
        let width = dx * base_a + dy * base_b;
        let (p2, p0) = (point(side(&sides, 2)), point(side(&sides, 0)));
        let (dx, dy) = (p2[0] - p0[0], p2[1] - p0[1]);
        let height = -dx * base_b + dy * base_a;
        let area = width * height;
        if area <= least {
            least = area;
            best = (
                side(&sides, 3),
                base_a,
                width,
                base_b,
                height,
                side(&sides, 0),
            );
        }
    }
    let (leftmost, a1, width, b1, height, lowest) = best;
    corner_and_sides(point(leftmost), point(lowest), [a1, b1], [width, height])
}

/// The rectangle's corner where its sides through `p` (along `a1, b1`) and `q` (across)
/// meet, and its two sides from there, as the end of OpenCV's `rotatingCalipers`.
fn corner_and_sides(
    p: Point,
    q: Point,
    [a1, b1]: [f32; 2],
    [width, height]: [f32; 2],
) -> [Point; 3] {
    let (a2, b2) = (-b1, a1);
    let c1 = a1 * p[0] + p[1] * b1;
    let c2 = a2 * q[0] + q[1] * b2;
    let inverse = 1.0 / (a1 * b2 - a2 * b1);
    let corner = [(c1 * b2 - c2 * b1) * inverse, (a1 * c2 - a2 * c1) * inverse];
    [corner, [a1 * width, b1 * width], [a2 * height, b2 * height]]
}

/// A rectangle's corners, as `cv::RotatedRect::points`.
fn box_points(r: Rectangle) -> [Point; 4] {
    let angle = f64::from(r.angle) * std::f64::consts::PI / 180.0;
    #[allow(clippy::cast_possible_truncation, reason = "as OpenCV stores them")]
    let (b, a) = ((angle.cos() as f32) * 0.5, (angle.sin() as f32) * 0.5);
    let [cx, cy] = r.centre;
    let [w, h] = r.size;
    let p0 = [cx - a * h - b * w, cy + b * h - a * w];
    let p1 = [cx + a * h - b * w, cy - b * h - a * w];
    [
        p0,
        p1,
        [2.0 * cx - p0[0], 2.0 * cy - p0[1]],
        [2.0 * cx - p1[0], 2.0 * cy - p1[1]],
    ]
}

/// The corners from the top left round clockwise, as `get_minarea_rect_crop` orders them: by
/// x (keeping their order where equal), the higher of the left two first and of the right two
/// second.
fn ordered(mut points: [Point; 4]) -> [Point; 4] {
    points.sort_by(|p, q| p[0].partial_cmp(&q[0]).unwrap_or(std::cmp::Ordering::Equal));
    let [p0, p1, p2, p3] = points;
    let (a, d) = if p1[1] > p0[1] { (p0, p1) } else { (p1, p0) };
    let (b, c) = if p3[1] > p2[1] { (p2, p3) } else { (p3, p2) };
    [a, b, c, d]
}

/// The perspective transform from `from` to `to`, as `cv::getPerspectiveTransform` solves it.
fn perspective(from: [Point; 4], to: [Point; 4]) -> [f64; 9] {
    let mut a = [[0.0_f64; 8]; 8];
    let mut b = [0.0_f64; 8];
    for (i, (s, d)) in from.iter().zip(&to).enumerate() {
        let (sx, sy, dx, dy) = (s[0], s[1], d[0], d[1]);
        // The products are 32-bit, as OpenCV's `Point2f` multiplies them.
        if let Some(row) = a.get_mut(i) {
            *row = [
                f64::from(sx),
                f64::from(sy),
                1.0,
                0.0,
                0.0,
                0.0,
                f64::from(-sx * dx),
                f64::from(-sy * dx),
            ];
        }
        if let Some(row) = a.get_mut(i + 4) {
            *row = [
                0.0,
                0.0,
                0.0,
                f64::from(sx),
                f64::from(sy),
                1.0,
                f64::from(-sx * dy),
                f64::from(-sy * dy),
            ];
        }
        if let Some(v) = b.get_mut(i) {
            *v = f64::from(dx);
        }
        if let Some(v) = b.get_mut(i + 4) {
            *v = f64::from(dy);
        }
    }
    solve(&mut a, &mut b);
    let [m0, m1, m2, m3, m4, m5, m6, m7] = b;
    [m0, m1, m2, m3, m4, m5, m6, m7, 1.0]
}

/// Solves `a x = b` into `b` by LU decomposition with partial pivoting, as OpenCV's `LUImpl`.
/// A singular `a` leaves zeros, as `cv::solve` does.
fn solve(a: &mut [[f64; 8]; 8], b: &mut [f64; 8]) {
    let get = |a: &[[f64; 8]; 8], r: usize, c: usize| {
        a.get(r).and_then(|row| row.get(c)).copied().unwrap_or(0.0)
    };
    for i in 0..8 {
        let mut k = i;
        for j in i + 1..8 {
            if get(a, j, i).abs() > get(a, k, i).abs() {
                k = j;
            }
        }
        if get(a, k, i).abs() < f64::from(f32::EPSILON * 10.0) {
            *b = [0.0; 8];
            return;
        }
        if k != i {
            a.swap(i, k);
            b.swap(i, k);
        }
        let d = -1.0 / get(a, i, i);
        let pivot_row = a.get(i).copied().unwrap_or([0.0; 8]);
        let pivot_b = b.get(i).copied().unwrap_or(0.0);
        for j in i + 1..8 {
            let alpha = get(a, j, i) * d;
            if let Some(row) = a.get_mut(j) {
                for (v, p) in row.iter_mut().zip(&pivot_row).skip(i + 1) {
                    *v += alpha * p;
                }
            }
            if let Some(v) = b.get_mut(j) {
                *v += alpha * pivot_b;
            }
        }
    }
    for i in (0..8).rev() {
        let mut s = b.get(i).copied().unwrap_or(0.0);
        for k in i + 1..8 {
            s -= get(a, i, k) * b.get(k).copied().unwrap_or(0.0);
        }
        if let Some(v) = b.get_mut(i) {
            *v = s / get(a, i, i);
        }
    }
}

/// The inverse of a 3 × 3 matrix, as `cv::invert` works it out for one that small (zeros when
/// it has none).
fn invert(m: &[f64; 9]) -> [f64; 9] {
    let [m00, m01, m02, m10, m11, m12, m20, m21, m22] = *m;
    let det = m00 * (m11 * m22 - m12 * m21) - m01 * (m10 * m22 - m12 * m20)
        + m02 * (m10 * m21 - m11 * m20);
    if det == 0.0 {
        return [0.0; 9];
    }
    let d = 1.0 / det;
    [
        (m11 * m22 - m12 * m21) * d,
        (m02 * m21 - m01 * m22) * d,
        (m01 * m12 - m02 * m11) * d,
        (m12 * m20 - m10 * m22) * d,
        (m00 * m22 - m02 * m20) * d,
        (m02 * m10 - m00 * m12) * d,
        (m10 * m21 - m11 * m20) * d,
        (m01 * m20 - m00 * m21) * d,
        (m00 * m11 - m01 * m10) * d,
    ]
}

/// OpenCV's bicubic weights for every 1/32 of a pixel across and down, 16 each, scaled to 2^15
/// and nudged to add up to it exactly (`initInterTab2D` for `INTER_CUBIC`).
fn cubic_table() -> Vec<[i32; 16]> {
    let one_d: Vec<[f32; 4]> = (0..STEPS)
        .map(|i| {
            #[allow(clippy::cast_precision_loss, reason = "a table step")]
            let x = i as f32 * (1.0 / STEPS as f32);
            let a = -0.75_f32;
            let c0 = ((a * (x + 1.0) - 5.0 * a) * (x + 1.0) + 8.0 * a) * (x + 1.0) - 4.0 * a;
            let c1 = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
            let c2 = ((a + 2.0) * (1.0 - x) - (a + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
            [c0, c1, c2, 1.0 - c0 - c1 - c2]
        })
        .collect();
    let mut table = Vec::with_capacity(one_d.len() * one_d.len());
    for down in &one_d {
        for across in &one_d {
            let mut weights = [0_i32; 16];
            let mut sum = 0;
            for (k, w) in weights.iter_mut().enumerate() {
                let v = down.get(k / 4).copied().unwrap_or(0.0)
                    * across.get(k % 4).copied().unwrap_or(0.0);
                #[allow(clippy::cast_possible_truncation, reason = "within a short")]
                let s = (v * (1 << WEIGHT_BITS) as f32)
                    .round_ties_even()
                    .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i32;
                *w = s;
                sum += s;
            }
            let diff = sum - (1 << WEIGHT_BITS);
            if diff != 0 {
                // The least and greatest of rows and columns 2 and 3, as OpenCV looks for
                // them (`ksize/2` to `ksize/2 + 1`), the first found where equal.
                let (mut least, mut most) = (10_usize, 10_usize);
                for k in [10, 11, 14, 15] {
                    let v = weights.get(k).copied().unwrap_or(0);
                    if v < weights.get(least).copied().unwrap_or(0) {
                        least = k;
                    } else if v > weights.get(most).copied().unwrap_or(0) {
                        most = k;
                    }
                }
                let k = if diff < 0 { most } else { least };
                if let Some(w) = weights.get_mut(k) {
                    *w -= diff;
                }
            }
            table.push(weights);
        }
    }
    table
}

/// Rounds a 64-bit float to an integer as OpenCV's `saturate_cast<int>` does (to even, and
/// the lowest integer when out of range, as the processor's conversion gives).
fn round_to_int(v: f64) -> i32 {
    let r = v.round_ties_even();
    if r >= f64::from(i32::MIN) && r <= f64::from(i32::MAX) {
        #[allow(clippy::cast_possible_truncation, reason = "in range")]
        let i = r as i32;
        i
    } else {
        i32::MIN
    }
}

/// The picture sampled through the transform `back` (from the crop's pixels to the picture's)
/// into a crop `size` big, as `cv::warpPerspective` with `INTER_CUBIC` and `BORDER_REPLICATE`:
/// the source position worked out in 1/32 of a pixel, block by block as OpenCV goes, then 4 × 4
/// pixels weighted from the table, edges repeated.
fn warp(rgb: &[u8], [width, height]: [usize; 2], back: &[f64; 9], [w, h]: [usize; 2]) -> Vec<u8> {
    let table = cubic_table();
    let [m0, m1, m2, m3, m4, m5, m6, m7, m8] = *back;
    let mut out = vec![0_u8; w * h * 3];
    // OpenCV's blocks: at most 32 × 32 pixels, 16 rows high where it can be.
    let block_height = 16.min(h);
    let block_width = (1024 / block_height).min(w);
    let block_height = (1024 / block_width).min(h);
    #[allow(clippy::cast_possible_wrap, reason = "picture sides")]
    let (iw, ih) = (width as i32, height as i32);
    let pixel = |x: i32, y: i32, c: usize| -> i32 {
        let (x, y) = (x.clamp(0, iw - 1), y.clamp(0, ih - 1));
        #[allow(clippy::cast_sign_loss, reason = "clamped")]
        let at = (y as usize * width + x as usize) * 3 + c;
        rgb.get(at).copied().map_or(0, i32::from)
    };
    for top in (0..h).step_by(block_height) {
        for left in (0..w).step_by(block_width) {
            let rows = block_height.min(h - top);
            let columns = block_width.min(w - left);
            for row in 0..rows {
                #[allow(clippy::cast_precision_loss, reason = "picture sides")]
                let (xf, yf) = (left as f64, (top + row) as f64);
                let x0 = m0 * xf + m1 * yf + m2;
                let y0 = m3 * xf + m4 * yf + m5;
                let w0 = m6 * xf + m7 * yf + m8;
                for column in 0..columns {
                    #[allow(clippy::cast_precision_loss, reason = "picture sides")]
                    let x1 = column as f64;
                    let mut weight = w0 + m6 * x1;
                    weight = if weight == 0.0 {
                        0.0
                    } else {
                        f64::from(STEPS) / weight
                    };
                    let limit = |v: f64| v.min(f64::from(i32::MAX)).max(f64::from(i32::MIN));
                    let fx = round_to_int(limit((x0 + m0 * x1) * weight));
                    let fy = round_to_int(limit((y0 + m3 * x1) * weight));
                    let short = |v: i32| v.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
                    let (sx, sy) = (short(fx >> STEP_BITS) - 1, short(fy >> STEP_BITS) - 1);
                    #[allow(clippy::cast_sign_loss, reason = "masked to 0 to 1023")]
                    let fraction = (((fy & (STEPS - 1)) * STEPS) + (fx & (STEPS - 1))) as usize;
                    let weights = table.get(fraction).copied().unwrap_or([0; 16]);
                    let at = ((top + row) * w + left + column) * 3;
                    for c in 0..3 {
                        let mut sum = 0_i32;
                        for (k, wk) in weights.iter().enumerate() {
                            #[allow(clippy::cast_possible_wrap, reason = "0 to 3")]
                            let (dx, dy) = ((k % 4) as i32, (k / 4) as i32);
                            sum += pixel(sx + dx, sy + dy, c) * wk;
                        }
                        #[allow(
                            clippy::cast_possible_truncation,
                            clippy::cast_sign_loss,
                            reason = "a byte"
                        )]
                        let byte =
                            ((sum + (1 << (WEIGHT_BITS - 1))) >> WEIGHT_BITS).clamp(0, 255) as u8;
                        if let Some(slot) = out.get_mut(at + c) {
                            *slot = byte;
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hull_drops_the_points_inside() {
        let points = [[0, 0], [10, 0], [5, 2], [10, 8], [0, 8]];
        let outline = hull(&points);
        assert_eq!(outline.len(), 4);
        assert!(!outline.contains(&[5.0, 2.0]));
    }

    #[test]
    fn an_upright_rectangle_is_its_own_least_rectangle() {
        let outline = hull(&[[2, 3], [12, 3], [12, 7], [2, 7]]);
        let corners = ordered(box_points(least_rectangle(&outline)));
        assert_eq!(corners, [[2.0, 3.0], [12.0, 3.0], [12.0, 7.0], [2.0, 7.0]]);
    }

    #[test]
    fn the_cubic_weights_add_up() {
        let table = cubic_table();
        assert_eq!(table.len(), 1024);
        assert!(table.iter().all(|w| w.iter().sum::<i32>() == 1 << 15));
        // No fraction: the pixel itself, but 2^15 saturates in a short, and OpenCV adds the
        // one missing to the pixel down and to the right.
        let first = table.first().copied().unwrap_or_default();
        assert_eq!((first[5], first[10]), (32767, 1));
        assert_eq!(first.iter().filter(|&&w| w != 0).count(), 2);
    }

    #[test]
    fn an_upright_crop_copies_the_pixels() {
        let (width, height) = (8, 6);
        let rgb: Vec<u8> = (0..width * height * 3)
            .map(|v| (v * 5 % 251) as u8)
            .collect();
        let (pixels, w, h) = crop(&rgb, width, height, &[[2, 1], [6, 1], [6, 4], [2, 4]]).unwrap();
        assert_eq!((w, h), (4, 3));
        for y in 0..3 {
            for x in 0..4 {
                let from = ((y + 1) * width + x + 2) * 3;
                let to = (y * 4 + x) * 3;
                assert_eq!(pixels[to..to + 3], rgb[from..from + 3], "at {x}, {y}");
            }
        }
    }

    #[test]
    fn a_line_turned_a_quarter_comes_out_lying_down() {
        // Corners of a tall rectangle: the crop is as tall as the rectangle; turning it is
        // `upright`'s job.
        let rgb = vec![128_u8; 20 * 20 * 3];
        let (_, w, h) = crop(&rgb, 20, 20, &[[5, 2], [9, 2], [9, 17], [5, 17]]).unwrap();
        assert_eq!((w, h), (4, 15));
    }

    #[test]
    fn nothing_to_crop_is_an_error() {
        let rgb = vec![0_u8; 4 * 4 * 3];
        assert!(crop(&rgb, 4, 4, &[]).is_err());
        assert!(crop(&rgb, 4, 4, &[[1, 1], [1, 1], [1, 1], [1, 1]]).is_err());
        assert!(crop(&rgb, 5, 4, &[[0, 0], [2, 0], [2, 2], [0, 2]]).is_err());
    }
}
