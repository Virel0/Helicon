//! A picture as three planes of numbers, made from bytes and back, and windows of it scaled
//! and mirrored.

use crate::plane::Plane;

/// A picture: red, green and blue planes from 0 to 255.
pub struct Picture {
    /// Its width.
    pub width: usize,
    /// Its height.
    pub height: usize,
    /// Red, green and blue.
    pub planes: [Plane; 3],
}

impl Picture {
    /// The picture from bytes, red, green and blue row by row.
    pub fn from_rgb(rgb: &[u8], width: usize, height: usize) -> Picture {
        let planes = [0, 1, 2].map(|c| Plane {
            width,
            height,
            data: rgb
                .iter()
                .skip(c)
                .step_by(3)
                .map(|&v| f32::from(v))
                .collect(),
        });
        Picture {
            width,
            height,
            planes,
        }
    }

    /// The picture as bytes, red, green and blue row by row.
    pub fn to_rgb(&self) -> Vec<u8> {
        let [r, g, b] = &self.planes;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a byte"
        )]
        let byte = |v: f32| v.round().clamp(0.0, 255.0) as u8;
        r.data
            .iter()
            .zip(&g.data)
            .zip(&b.data)
            .flat_map(|((&r, &g), &b)| [byte(r), byte(g), byte(b)])
            .collect()
    }

    /// A `width` × `height` window of the picture scaled by `scale` from `(left, top)` in the
    /// scaled picture, mirrored when asked, sampled between pixels.
    pub fn window(
        &self,
        scale: f32,
        [left, top]: [f32; 2],
        [width, height]: [usize; 2],
        mirror: bool,
    ) -> Picture {
        let planes = [0, 1, 2].map(|c| {
            let source = self.planes.get(c);
            let mut out = Plane::new(width, height);
            for y in 0..height {
                for x in 0..width {
                    #[allow(clippy::cast_precision_loss, reason = "picture sides")]
                    let xs = if mirror {
                        (width - 1 - x) as f32
                    } else {
                        x as f32
                    };
                    #[allow(clippy::cast_precision_loss, reason = "picture sides")]
                    let (u, v) = (
                        (xs + left + 0.5) / scale - 0.5,
                        (y as f32 + top + 0.5) / scale - 0.5,
                    );
                    #[allow(clippy::cast_precision_loss, reason = "picture sides")]
                    let (last_x, last_y) = (
                        self.width.saturating_sub(1) as f32,
                        self.height.saturating_sub(1) as f32,
                    );
                    let value = source.map_or(0.0, |p| {
                        p.sample(u.clamp(0.0, last_x), v.clamp(0.0, last_y))
                    });
                    if let Some(slot) = out.data.get_mut(y * width + x) {
                        *slot = value;
                    }
                }
            }
            out
        });
        Picture {
            width,
            height,
            planes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_go_in_and_come_back() {
        let rgb: Vec<u8> = (0..4 * 3 * 3).map(|v| (v * 7) as u8).collect();
        assert_eq!(Picture::from_rgb(&rgb, 4, 3).to_rgb(), rgb);
    }

    #[test]
    fn a_window_at_twice_the_size_blends_between_pixels_and_holds_the_edges() {
        let picture = Picture::from_rgb(&[0, 0, 0, 200, 200, 200], 2, 1);
        let big = picture.window(2.0, [0.0, 0.0], [4, 1], false).to_rgb();
        assert_eq!(big, [0, 0, 0, 50, 50, 50, 150, 150, 150, 200, 200, 200]);
        let mirrored = picture.window(1.0, [0.0, 0.0], [2, 1], true).to_rgb();
        assert_eq!(mirrored, [200, 200, 200, 0, 0, 0]);
    }
}
