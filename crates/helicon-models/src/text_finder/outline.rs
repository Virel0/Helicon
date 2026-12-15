//! The borders of the regions of a bitmap, as OpenCV's `findContours` finds them with
//! `RETR_LIST` and `CHAIN_APPROX_SIMPLE`: Suzuki and Abe's border following as OpenCV 4.10
//! (Apache-2.0) implements it, every outer border and every hole's border, each as the points
//! where it turns, listed in the order OpenCV lists them (the last found first). The
//! publisher's post-processing reads the boxes from these points, so the same points, in the
//! same order, give the same boxes.

/// A pixel, `[x, y]`.
pub(crate) type Point = [i32; 2];

/// Where each direction of the chain code steps, `(x, y)`, counted anticlockwise from the
/// right with y down.
const STEPS: [(isize, isize); 8] = [
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];

/// OpenCV's mark of a border pixel already followed.
const NEW: i8 = 2;

/// OpenCV's mark of a border pixel whose right neighbour is outside the region.
#[allow(clippy::cast_possible_wrap, reason = "OpenCV's 0x82 as a signed byte")]
const RIGHT: i8 = 0x82_u8 as i8;

/// The bitmap with a border of zeros, as OpenCV pads it, one signed byte a pixel.
struct Image {
    cells: Vec<i8>,
    stride: usize,
}

impl Image {
    fn at(&self, i: usize) -> i8 {
        self.cells.get(i).copied().unwrap_or(0)
    }

    fn set(&mut self, i: usize, value: i8) {
        if let Some(cell) = self.cells.get_mut(i) {
            *cell = value;
        }
    }

    /// The pixel one step in direction `s` (taken modulo 8) from `i`.
    fn step(&self, i: usize, s: u8) -> usize {
        let (dx, dy) = STEPS.get(usize::from(s % 8)).copied().unwrap_or((0, 0));
        #[allow(clippy::cast_possible_wrap, reason = "a row's length")]
        let delta = dx + dy * self.stride as isize;
        i.wrapping_add_signed(delta)
    }
}

/// Follows one border from `start`, marking it as OpenCV does, and gives its turning points
/// from `origin` (the start in the unpadded picture's coordinates).
fn follow(image: &mut Image, start: usize, origin: Point, hole: bool) -> Vec<Point> {
    let mut points = Vec::new();
    let mut pt = origin;
    let finish: u8 = if hole { 0 } else { 4 };
    let mut s = finish;
    let mut i1;
    loop {
        s = (s + 7) & 7;
        i1 = image.step(start, s);
        if image.at(i1) != 0 || s == finish {
            break;
        }
    }
    if s == finish {
        image.set(start, RIGHT);
        points.push(pt);
        return points;
    }
    let mut i3 = start;
    let mut previous = s ^ 4;
    loop {
        let end = s;
        let mut i4 = i3;
        while s < 15 {
            s += 1;
            i4 = image.step(i3, s);
            if image.at(i4) != 0 {
                break;
            }
        }
        s &= 7;
        if s >= 1 && s - 1 < end {
            image.set(i3, RIGHT);
        } else if image.at(i3) == 1 {
            image.set(i3, NEW);
        }
        if s != previous {
            points.push(pt);
        }
        previous = s;
        let (dx, dy) = STEPS.get(usize::from(s)).copied().unwrap_or((0, 0));
        #[allow(clippy::cast_possible_truncation, reason = "a step of one pixel")]
        {
            pt = [pt[0] + dx as i32, pt[1] + dy as i32];
        }
        if i4 == start && i3 == i1 {
            break;
        }
        i3 = i4;
        s = (s + 4) & 7;
    }
    points
}

/// Every border of the regions set in `bitmap` (`width` by `height`, row by row), outer
/// borders and holes' borders alike, in OpenCV's order.
pub(crate) fn outlines(bitmap: &[bool], width: usize, height: usize) -> Vec<Vec<Point>> {
    let stride = width + 2;
    let mut cells = vec![0_i8; stride * (height + 2)];
    for (row, line) in bitmap.chunks(width.max(1)).take(height).enumerate() {
        for (x, &set) in line.iter().enumerate() {
            if let Some(cell) = cells.get_mut((row + 1) * stride + x + 1) {
                *cell = i8::from(set);
            }
        }
    }
    let mut image = Image { cells, stride };
    let mut found = Vec::new();
    let (last_x, last_y) = (width + 1, height + 1);
    for y in 1..last_y {
        let mut previous = 0_i8;
        let mut x = 1;
        while x < last_x {
            let mut p = image.at(y * stride + x);
            while x < last_x && p == previous {
                x += 1;
                p = image.at(y * stride + x);
            }
            if x >= last_x {
                break;
            }
            let hole = if previous == 0 && p == 1 {
                Some(false)
            } else if p == 0 && previous >= 1 {
                Some(true)
            } else {
                None
            };
            match hole {
                Some(hole) => {
                    let start_x = if hole { x - 1 } else { x };
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_possible_wrap,
                        reason = "a picture's side"
                    )]
                    let origin = [start_x as i32 - 1, y as i32 - 1];
                    found.push(follow(&mut image, y * stride + start_x, origin, hole));
                    x += 1;
                    previous = image.at(y * stride + x - 1);
                }
                None => {
                    previous = p;
                    x += 1;
                }
            }
        }
    }
    found.reverse();
    found
}
