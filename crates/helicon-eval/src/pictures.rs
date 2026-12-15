//! The pictures the PP-OCRv6 fixtures are made from, built by the same formula as
//! `fixtures/pp-ocrv6/pictures.py`: a background from a formula, then layers of one colour
//! each painted where their mask is set. The masks are text the fixtures' script rendered, kept
//! as the lengths of alternating unset and set runs, row by row, starting with an unset one.

use serde::Deserialize;

use crate::beats::splitmix;

/// A picture as the fixtures describe it.
#[derive(Deserialize)]
pub(crate) struct Spec {
    pub(crate) name: String,
    pub(crate) width: usize,
    pub(crate) height: usize,
    background: Background,
    layers: Vec<Layer>,
}

/// How the background is made.
#[derive(Deserialize)]
struct Background {
    kind: String,
    colours: Vec<[u8; 3]>,
    #[serde(default)]
    amplitude: i64,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    size: usize,
}

/// One colour painted where a mask is set.
#[derive(Deserialize)]
struct Layer {
    colour: [u8; 3],
    runs: Vec<usize>,
}

impl Spec {
    /// The picture's pixels, row by row, each red, green and blue.
    pub(crate) fn rgb(&self) -> Result<Vec<u8>, String> {
        let mut out = self.background()?;
        let area = self.width * self.height;
        for layer in &self.layers {
            let mut at = 0;
            for (i, &run) in layer.runs.iter().enumerate() {
                if i % 2 == 1 {
                    let pixels = out
                        .get_mut(at * 3..(at + run) * 3)
                        .ok_or(format!("{}: a layer runs past the picture", self.name))?;
                    for pixel in pixels.as_chunks_mut::<3>().0 {
                        *pixel = layer.colour;
                    }
                }
                at += run;
            }
            if at != area {
                return Err(format!(
                    "{}: a layer covers {at} of {area} pixels",
                    self.name
                ));
            }
        }
        Ok(out)
    }

    /// The background's pixels.
    fn background(&self) -> Result<Vec<u8>, String> {
        let (width, height) = (self.width, self.height);
        let spec = &self.background;
        let colour = |i: usize| {
            spec.colours
                .get(i)
                .copied()
                .ok_or(format!("{}: too few colours", self.name))
        };
        let mut out = Vec::with_capacity(width * height * 3);
        match spec.kind.as_str() {
            "plain" => {
                let c = colour(0)?;
                for _ in 0..width * height {
                    out.extend_from_slice(&c);
                }
            }
            "gradient" => {
                let (a, b) = (colour(0)?, colour(1)?);
                let span = width + height - 2;
                for y in 0..height {
                    for x in 0..width {
                        let t = x + y;
                        for (&a, &b) in a.iter().zip(&b) {
                            let v = (usize::from(a) * (span - t) + usize::from(b) * t) / span;
                            out.push(u8::try_from(v).unwrap_or(u8::MAX));
                        }
                    }
                }
            }
            "noise" => {
                let base = colour(0)?;
                let mut state = spec.seed;
                let spread = u64::try_from(2 * spec.amplitude + 1).map_err(|e| e.to_string())?;
                for _ in 0..width * height {
                    let bits;
                    (state, bits) = splitmix(state);
                    let noise = i64::try_from(bits % spread).unwrap_or(0) - spec.amplitude;
                    for &c in &base {
                        let v = (i64::from(c) + noise).clamp(0, 255);
                        out.push(u8::try_from(v).unwrap_or(u8::MAX));
                    }
                }
            }
            "blocks" => {
                let size = spec.size.max(1);
                let across = width.div_ceil(size);
                for y in 0..height {
                    for x in 0..width {
                        let block = (y / size) * across + x / size;
                        let (_, bits) = splitmix(spec.seed + block as u64);
                        let pick = usize::try_from(bits % spec.colours.len() as u64).unwrap_or(0);
                        out.extend_from_slice(&colour(pick)?);
                    }
                }
            }
            other => return Err(format!("{}: no background {other:?}", self.name)),
        }
        Ok(out)
    }
}
