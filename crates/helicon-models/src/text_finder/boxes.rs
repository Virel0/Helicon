//! The publisher's post-processing (`DBPostProcess` with quadrilateral boxes and the fast
//! score): the probability map cut at a threshold, the cut map dilated by a 2 × 2 square as
//! the publisher's `use_dilation` does, an outline round each patch, the rectangle
//! of least area round each outline, its mean probability, the rectangle grown outwards by a
//! distance that follows its area and perimeter, and the rectangle of least area round that,
//! scaled to the picture.

use super::geometry::{self, Mask, PointF};
use super::outline::{self, Point};

/// The post-processing's settings: by default the publisher's for this model, with the
/// publisher's dilation turned on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Points above this probability are text.
    pub threshold: f32,
    /// A box is kept when the mean probability inside it reaches this.
    pub box_threshold: f64,
    /// How far each box grows, as a share of its area over its perimeter.
    pub unclip_ratio: f64,
    /// The most outlines looked at, in the order they're found.
    pub max_candidates: usize,
    /// Whether the cut map is dilated by a 2 × 2 square before the outlines are traced, as
    /// the publisher's `use_dilation` does (`cv2.dilate` with its anchor at the square's lower
    /// right): each point above the threshold also marks the points to its right and below
    /// it, so patches one point apart join. The mean probability is still taken on the map.
    pub dilation: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            threshold: 0.2,
            box_threshold: 0.45,
            unclip_ratio: 1.4,
            max_candidates: 3000,
            dilation: true,
        }
    }
}

/// A line of text found in the picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Found {
    /// The box's corners in the picture's pixels: top left, top right, bottom right, bottom
    /// left, as the publisher orders them.
    pub corners: [[i32; 2]; 4],
    /// The mean probability inside the box before it grew.
    pub score: f64,
}

/// The shortest side a box may have before growing, in map points.
const MIN_SIZE: f32 = 3.0;

/// The boxes in a probability map `width` × `height` (row by row), scaled to a picture
/// `picture_width` × `picture_height`.
#[must_use]
pub fn boxes(
    map: &[f32],
    (width, height): (usize, usize),
    (picture_width, picture_height): (usize, usize),
    settings: &Settings,
) -> Vec<Found> {
    let mut bitmap: Vec<bool> = map.iter().map(|&p| p > settings.threshold).collect();
    if settings.dilation {
        bitmap = dilate(&bitmap, width);
    }
    let outlines = outline::outlines(&bitmap, width, height);
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "sizes"
    )]
    let scale = [
        (picture_width as f64 / width as f64) as f32,
        (picture_height as f64 / height as f64) as f32,
    ];
    #[allow(clippy::cast_precision_loss, reason = "sizes")]
    let limits = [picture_width as f32, picture_height as f32];
    let mut found = Vec::new();
    for outline in outlines.iter().take(settings.max_candidates) {
        let (corners, shorter) = geometry::mini_box(outline);
        if shorter < MIN_SIZE {
            continue;
        }
        let score = mean_inside(map, (width, height), &corners);
        if settings.box_threshold > score {
            continue;
        }
        let distance =
            geometry::area(&corners) * settings.unclip_ratio / geometry::perimeter(&corners);
        let grown = geometry::grow(&corners, distance);
        if grown.is_empty() {
            continue;
        }
        let (corners, shorter) = geometry::mini_box(&grown);
        if shorter < MIN_SIZE + 2.0 {
            continue;
        }
        let place = |v: f32, scale: f32, limit: f32| {
            #[allow(clippy::cast_possible_truncation, reason = "inside the picture")]
            let v = (v * scale).round_ties_even().min(limit).max(0.0) as i32;
            v
        };
        let corners = corners.map(|p| {
            [
                place(p[0], scale[0], limits[0]),
                place(p[1], scale[1], limits[1]),
            ]
        });
        found.push(Found { corners, score });
    }
    found
}

/// A cut map dilated by a 2 × 2 square as `cv2.dilate` dilates it with the square's default
/// anchor, its lower right: a point is set when it or the point to its left, above it, or
/// above and to the left is set. Points beyond the map's edges count as unset.
fn dilate(bitmap: &[bool], width: usize) -> Vec<bool> {
    let at = |i: Option<usize>| i.and_then(|i| bitmap.get(i)).copied().unwrap_or(false);
    (0..bitmap.len())
        .map(|i| {
            let left = (i % width.max(1) > 0).then(|| i - 1);
            let above = i.checked_sub(width);
            let above_left = above.and(left).and_then(|_| i.checked_sub(width + 1));
            at(Some(i)) || at(left) || at(above) || at(above_left)
        })
        .collect()
}

/// The mean probability inside a box, as the publisher's `box_score_fast`: the box's corners
/// moved into its bounding rectangle and cut to whole points, the polygon filled as OpenCV
/// fills it, and the mean taken as `cv2.mean` takes it.
fn mean_inside(map: &[f32], (width, height): (usize, usize), corners: &[PointF; 4]) -> f64 {
    let (w, h) = (
        i64::try_from(width).unwrap_or(0),
        i64::try_from(height).unwrap_or(0),
    );
    let xs = corners.map(|p| p[0]);
    let ys = corners.map(|p| p[1]);
    let low = |vs: [f32; 4]| vs.into_iter().fold(f32::INFINITY, f32::min);
    let high = |vs: [f32; 4]| vs.into_iter().fold(f32::NEG_INFINITY, f32::max);
    #[allow(clippy::cast_possible_truncation, reason = "map coordinates")]
    let bound = |v: f32, limit: i64| (v as i64).min(limit - 1).max(0);
    let (x_min, x_max) = (bound(low(xs).floor(), w), bound(high(xs).ceil(), w));
    let (y_min, y_max) = (bound(low(ys).floor(), h), bound(high(ys).ceil(), h));
    let (mask_width, mask_height) = (x_max - x_min + 1, y_max - y_min + 1);
    let mut mask = Mask::new(
        usize::try_from(mask_width).unwrap_or(0),
        usize::try_from(mask_height).unwrap_or(0),
    );
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "as numpy"
    )]
    let polygon: Vec<Point> = corners
        .iter()
        .map(|p| [(p[0] - x_min as f32) as i32, (p[1] - y_min as f32) as i32])
        .collect();
    mask.fill(&polygon);
    let mut sum = 0.0_f64;
    let mut count = 0_u32;
    for y in 0..mask_height {
        for x in 0..mask_width {
            let inside = usize::try_from(y * mask_width + x)
                .ok()
                .and_then(|i| mask.cells.get(i))
                .copied()
                .unwrap_or(false);
            if !inside {
                continue;
            }
            let at = usize::try_from((y + y_min) * w + x + x_min).ok();
            sum += f64::from(at.and_then(|i| map.get(i)).copied().unwrap_or(0.0));
            count += 1;
        }
    }
    sum * if count == 0 {
        0.0
    } else {
        1.0 / f64::from(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dilation_marks_the_points_right_of_and_below_each_point() {
        // As `cv2.dilate` gives with a 2 × 2 kernel of ones on this 5 × 4 map.
        let mut bitmap = vec![false; 5 * 4];
        for (x, y) in [(0, 0), (2, 1), (4, 3)] {
            bitmap[y * 5 + x] = true;
        }
        let expected = [
            [1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 0, 1],
        ];
        let expected: Vec<bool> = expected.iter().flatten().map(|&v| v == 1).collect();
        assert_eq!(dilate(&bitmap, 5), expected);
    }
}
