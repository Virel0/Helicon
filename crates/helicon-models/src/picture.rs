//! Pictures resized as the text models' publisher resizes them: with OpenCV's bilinear
//! `resize` on 8-bit pixels, whose fixed-point arithmetic this repeats exactly, so the model
//! reads the same numbers the publisher's own pre-processing gives it.
//!
//! OpenCV (Apache-2.0) weighs each output pixel's two source columns and two source rows by
//! coefficients rounded to elevenths of a bit, adds the columns in integers, then the rows with
//! a shift by four, a high multiply and a rounding shift by two. A picture made exactly half as
//! wide and half as high is averaged over 2 × 2 blocks instead, as OpenCV does.

use crate::Error;

/// The fixed-point scale of OpenCV's interpolation coefficients: 2^11.
const SCALE: f32 = 2048.0;

/// One output column's or row's source position and its two weights.
#[derive(Clone, Copy, Debug)]
struct Tap {
    from: usize,
    near: i32,
    far: i32,
}

/// Rounds half to even and saturates to `i16`, as OpenCV's `saturate_cast<short>(float)`.
fn to_short(value: f32) -> i32 {
    #[allow(clippy::cast_possible_truncation, reason = "saturated to i16 first")]
    let rounded = value.round_ties_even().clamp(-32768.0, 32767.0) as i32;
    rounded
}

/// The taps of each output position along a side of `from` pixels made `to` long. Positions
/// past either end take the end pixel alone (`clamp`) or keep their weights and read the
/// clamped rows (`!clamp`), as OpenCV does for columns and rows respectively.
fn taps(from: usize, to: usize, clamp: bool) -> Vec<(i64, Tap)> {
    #[allow(clippy::cast_precision_loss, reason = "picture sides")]
    let scale = 1.0 / (to as f64 / from as f64);
    (0..to)
        .map(|i| {
            #[allow(clippy::cast_precision_loss, reason = "picture sides")]
            #[allow(clippy::cast_possible_truncation, reason = "as OpenCV, in f32")]
            let position = ((i as f64 + 0.5) * scale - 0.5) as f32;
            let floor = position.floor();
            let mut fraction = position - floor;
            #[allow(clippy::cast_possible_truncation, reason = "a pixel's index")]
            let mut start = floor as i64;
            #[allow(clippy::cast_possible_wrap, reason = "picture sides")]
            let last = from as i64 - 1;
            if clamp && start < 0 {
                fraction = 0.0;
                start = 0;
            }
            if clamp && start >= last {
                fraction = 0.0;
                start = last;
            }
            let tap = Tap {
                from: 0,
                near: to_short((1.0 - fraction) * SCALE),
                far: to_short(fraction * SCALE),
            };
            (start, tap)
        })
        .collect()
}

/// Checks a picture's size against its pixels.
fn check(pixels: &[u8], width: usize, height: usize, channels: usize) -> Result<(), Error> {
    if width == 0 || height == 0 || channels == 0 || pixels.len() != width * height * channels {
        return Err(Error::Input(format!(
            "{} bytes aren't a {width}×{height} picture of {channels} channels",
            pixels.len()
        )));
    }
    Ok(())
}

/// Resizes `pixels`, `width` by `height` with `channels` interleaved bytes each, row by row,
/// to `to_width` by `to_height`, as OpenCV's `cv::resize` with bilinear interpolation does.
///
/// # Errors
///
/// A size is zero, or `pixels` isn't a picture of that size.
pub fn resize(
    pixels: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    to_width: usize,
    to_height: usize,
) -> Result<Vec<u8>, Error> {
    check(pixels, width, height, channels)?;
    if to_width == 0 || to_height == 0 {
        return Err(Error::Input(
            "a picture can't be resized to nothing".to_owned(),
        ));
    }
    if to_width == width && to_height == height {
        return Ok(pixels.to_vec());
    }
    if width == 2 * to_width && height == 2 * to_height {
        return Ok(halve(pixels, width, channels, to_width, to_height));
    }
    let columns: Vec<Tap> = taps(width, to_width, true)
        .into_iter()
        .map(|(start, tap)| Tap {
            from: usize::try_from(start).unwrap_or(0),
            ..tap
        })
        .collect();
    // Each source row's horizontal pass, kept as it's needed: OpenCV's integers, 2^11 times
    // the pixel values.
    let horizontal = |row: usize| -> Vec<i32> {
        let line = pixels.get(row * width * channels..(row + 1) * width * channels);
        let line = line.unwrap_or(&[]);
        let mut out = Vec::with_capacity(to_width * channels);
        for tap in &columns {
            for c in 0..channels {
                let near = line.get(tap.from * channels + c).copied().unwrap_or(0);
                let far = line
                    .get((tap.from + 1) * channels + c)
                    .copied()
                    .unwrap_or(0);
                let far = if tap.from + 1 < width { far } else { 0 };
                out.push(i32::from(near) * tap.near + i32::from(far) * tap.far);
            }
        }
        out
    };
    #[allow(clippy::cast_possible_wrap, reason = "picture sides")]
    let last = height as i64 - 1;
    let mut out = Vec::with_capacity(to_width * to_height * channels);
    let mut cache: Option<(usize, Vec<i32>, usize, Vec<i32>)> = None;
    for (start, tap) in taps(height, to_height, false) {
        let top = usize::try_from(start.clamp(0, last)).unwrap_or(0);
        let bottom = usize::try_from((start + 1).clamp(0, last)).unwrap_or(0);
        let (upper, lower) = match cache.take() {
            Some((a, upper, b, lower)) if a == top && b == bottom => (upper, lower),
            Some((_, _, b, lower)) if b == top => {
                let next = horizontal(bottom);
                (lower, next)
            }
            _ => (horizontal(top), horizontal(bottom)),
        };
        out.extend(upper.iter().zip(&lower).map(|(&s0, &s1)| {
            // OpenCV's vector arithmetic: each row's sum shifted by four, high multiplied by
            // its weight, added, and shifted by two with rounding.
            let sum = (((s0 >> 4) * tap.near) >> 16) + (((s1 >> 4) * tap.far) >> 16);
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped to a byte"
            )]
            let value = ((sum + 2) >> 2).clamp(0, 255) as u8;
            value
        }));
        cache = Some((top, upper, bottom, lower));
    }
    Ok(out)
}

/// Halves a picture by averaging each 2 × 2 block, rounding half up, as OpenCV's area
/// resize does when a picture is made exactly half as wide and high.
fn halve(
    pixels: &[u8],
    width: usize,
    channels: usize,
    to_width: usize,
    to_height: usize,
) -> Vec<u8> {
    let at = |x: usize, y: usize, c: usize| -> u32 {
        u32::from(
            pixels
                .get((y * width + x) * channels + c)
                .copied()
                .unwrap_or(0),
        )
    };
    let mut out = Vec::with_capacity(to_width * to_height * channels);
    for y in 0..to_height {
        for x in 0..to_width {
            for c in 0..channels {
                let sum = at(2 * x, 2 * y, c)
                    + at(2 * x + 1, 2 * y, c)
                    + at(2 * x, 2 * y + 1, c)
                    + at(2 * x + 1, 2 * y + 1, c);
                #[allow(clippy::cast_possible_truncation, reason = "the mean of four bytes")]
                out.push(((sum + 2) >> 2) as u8);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_size_is_the_same_picture() {
        let pixels: Vec<u8> = (0..=255).cycle().take(5 * 4 * 3).collect();
        assert_eq!(resize(&pixels, 5, 4, 3, 5, 4).unwrap(), pixels);
    }

    #[test]
    fn halving_averages_blocks_rounding_half_up() {
        let pixels = [0, 1, 2, 3, 10, 10, 10, 11];
        // Two blocks of one channel: (0, 1, 10, 10) and (2, 3, 10, 11).
        assert_eq!(resize(&pixels, 4, 2, 1, 2, 1).unwrap(), [5, 7]);
    }

    #[test]
    fn a_flat_picture_stays_flat() {
        let pixels = vec![77u8; 13 * 7 * 3];
        let out = resize(&pixels, 13, 7, 3, 29, 5).unwrap();
        assert_eq!(out.len(), 29 * 5 * 3);
        assert!(out.iter().all(|&v| v == 77));
    }

    #[test]
    fn known_values_match_opencv() {
        // cv2.resize(np.arange(12, dtype=np.uint8).reshape(3, 4) * 20, (3, 2)) under OpenCV
        // 4.10: [[23, 50, 76], [143, 170, 196]].
        let pixels: Vec<u8> = (0..12).map(|v| v * 20).collect();
        assert_eq!(
            resize(&pixels, 4, 3, 1, 3, 2).unwrap(),
            [23, 50, 76, 143, 170, 196]
        );
    }

    #[test]
    fn a_wrong_size_is_refused() {
        assert!(resize(&[0; 10], 2, 2, 3, 1, 1).is_err());
        assert!(resize(&[0; 12], 2, 2, 3, 0, 1).is_err());
    }
}
