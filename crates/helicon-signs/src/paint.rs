//! Painting: a styled sign as a layer of colour and coverage (fill, outlines, shadow, glow),
//! laid into a picture through a projective transform and a slight bend, and the picture then
//! worn as video wears it (scaled down and up, blurred, compressed, noisy).

use crate::picture::Picture;
use crate::plane::Plane;
use crate::shape::{Homography, Point, Rng, apply, invert};

/// A colour, each part from 0 to 1.
pub type Colour = [f32; 3];

/// A sign ready to lay into a picture: premultiplied red, green, blue and coverage, from 0
/// to 1.
pub struct Layer {
    /// Red, green, blue (each already multiplied by the coverage) and the coverage.
    pub planes: [Plane; 4],
}

/// How a sign's letters are filled.
#[derive(Clone, Copy, Debug)]
pub enum Fill {
    /// One colour.
    Solid(Colour),
    /// From the first colour at the top to the second at the bottom.
    Down(Colour, Colour),
    /// From the first colour at the left to the second at the right.
    Across(Colour, Colour),
}

impl Fill {
    fn at(&self, x: usize, y: usize, width: usize, height: usize) -> Colour {
        let blend = |a: Colour, b: Colour, t: f32| {
            [0, 1, 2].map(|i| {
                a.get(i).copied().unwrap_or(0.0) * (1.0 - t) + b.get(i).copied().unwrap_or(0.0) * t
            })
        };
        #[allow(clippy::cast_precision_loss, reason = "picture sides")]
        match *self {
            Fill::Solid(c) => c,
            Fill::Down(a, b) => blend(a, b, y as f32 / height.max(1) as f32),
            Fill::Across(a, b) => blend(a, b, x as f32 / width.max(1) as f32),
        }
    }
}

/// How a sign looks, in ems where a size is asked.
#[derive(Clone, Debug)]
pub struct Style {
    /// The letters' fill.
    pub fill: Fill,
    /// Outlines from the innermost out: how far each reaches past the one inside it, in ems,
    /// and its colour.
    pub outlines: Vec<(f32, Colour)>,
    /// A shadow: how far it falls across and down in ems, how soft it is in ems, its colour
    /// and how dark.
    pub shadow: Option<([f32; 2], f32, Colour, f32)>,
    /// A glow round everything: how far it reaches in ems, its colour and how strong.
    pub glow: Option<(f32, Colour, f32)>,
    /// How opaque the whole sign is.
    pub opacity: f32,
}

/// A colour at random: often white, black or a strong colour, as signs are.
pub fn colour(rng: &mut Rng) -> Colour {
    #[allow(clippy::cast_possible_truncation, reason = "a colour")]
    match rng.weighted(&[0.2, 0.15, 0.4, 0.25]) {
        0 => [1.0, 1.0, 1.0],
        1 => [0.02, 0.02, 0.03],
        2 => hsv(
            rng.unit() as f32,
            rng.range(0.6, 1.0) as f32,
            rng.range(0.7, 1.0) as f32,
        ),
        _ => [rng.unit() as f32, rng.unit() as f32, rng.unit() as f32],
    }
}

/// A colour from hue, saturation and value, each from 0 to 1.
fn hsv(h: f32, s: f32, v: f32) -> Colour {
    let h6 = (h * 6.0) % 6.0;
    let c = v * s;
    let x = c * (1.0 - ((h6 % 2.0) - 1.0).abs());
    let m = v - c;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a sixth"
    )]
    let [r, g, b] = match h6 as u32 {
        0 => [c, x, 0.0],
        1 => [x, c, 0.0],
        2 => [0.0, c, x],
        3 => [0.0, x, c],
        4 => [x, 0.0, c],
        _ => [c, 0.0, x],
    };
    [r + m, g + m, b + m]
}

/// A colour far enough from `other` to read against it: its opposite when they're close.
fn contrasting(rng: &mut Rng, other: Colour) -> Colour {
    let c = colour(rng);
    let lum = |c: Colour| 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
    if (lum(c) - lum(other)).abs() < 0.35 {
        if lum(other) > 0.5 {
            [0.02, 0.02, 0.03]
        } else {
            [1.0, 1.0, 1.0]
        }
    } else {
        c
    }
}

/// A style at random: outlines in up to three layers, sometimes a shadow, a glow or a
/// gradient.
pub fn style(rng: &mut Rng) -> Style {
    let base = colour(rng);
    #[allow(clippy::cast_possible_truncation, reason = "a colour")]
    let fill = match rng.weighted(&[0.65, 0.25, 0.1]) {
        0 => Fill::Solid(base),
        1 => Fill::Down(base, colour(rng)),
        _ => Fill::Across(base, colour(rng)),
    };
    let layers = rng.weighted(&[0.25, 0.4, 0.25, 0.1]);
    let mut outlines = Vec::with_capacity(layers);
    let mut inside = base;
    for _ in 0..layers {
        #[allow(clippy::cast_possible_truncation, reason = "a small width")]
        let width = rng.range(0.025, 0.1) as f32;
        let c = contrasting(rng, inside);
        outlines.push((width, c));
        inside = c;
    }
    #[allow(clippy::cast_possible_truncation, reason = "small sizes")]
    let shadow = rng.chance(0.35).then(|| {
        let fall = [rng.range(-0.08, 0.08) as f32, rng.range(0.02, 0.1) as f32];
        (
            fall,
            rng.range(0.0, 0.06) as f32,
            [0.0, 0.0, 0.02],
            rng.range(0.5, 0.95) as f32,
        )
    });
    #[allow(clippy::cast_possible_truncation, reason = "small sizes")]
    let glow = rng.chance(0.15).then(|| {
        (
            rng.range(0.05, 0.2) as f32,
            colour(rng),
            rng.range(0.5, 1.0) as f32,
        )
    });
    #[allow(clippy::cast_possible_truncation, reason = "an opacity")]
    let opacity = if rng.chance(0.85) {
        1.0
    } else {
        rng.range(0.6, 1.0) as f32
    };
    Style {
        fill,
        outlines,
        shadow,
        glow,
        opacity,
    }
}

/// The brightness, from 0 to 1, of a style's outside edge: its outermost outline, or the
/// letters' fill when it has none.
pub fn edge_shade(style: &Style) -> f32 {
    let shade = |c: Colour| 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
    match (style.outlines.last(), style.fill) {
        (Some((_, c)), _) => shade(*c),
        (None, Fill::Solid(c)) => shade(c),
        (None, Fill::Down(a, b) | Fill::Across(a, b)) => (shade(a) + shade(b)) / 2.0,
    }
}

/// How far past the letters a style reaches, in ems.
pub fn reach(style: &Style) -> f32 {
    let outlines: f32 = style.outlines.iter().map(|(w, _)| w).sum();
    let shadow = style.shadow.map_or(0.0, |([x, y], soft, _, _)| {
        x.abs().max(y.abs()) + 2.0 * soft
    });
    let glow = style.glow.map_or(0.0, |(r, _, _)| 2.0 * r);
    outlines + shadow.max(glow)
}

/// The letters' coverage `mask` (with room round it for the style) painted with `style` at
/// `size` pixels to the em, and the coverage of the letters and their outlines, which is what
/// a label bounds.
pub fn paint(mask: &Plane, style: &Style, size: f32) -> (Layer, Plane) {
    let (w, h) = (mask.width, mask.height);
    let mut layer = Layer {
        planes: [0, 1, 2, 3].map(|_| Plane::new(w, h)),
    };
    // The outlines, each reaching past the last.
    let mut grown = Vec::with_capacity(style.outlines.len());
    let mut reach = 0.0;
    for (width, colour) in &style.outlines {
        reach += width * size;
        grown.push((mask.grow(reach), *colour));
    }
    let outer = grown
        .last()
        .map_or_else(|| mask.clone(), |(p, _)| p.clone());
    if let Some((radius, colour, strength)) = style.glow {
        let glow = outer.grow(radius * size).blur(radius * size);
        layer.over(&glow, |_, _| colour, strength);
    }
    if let Some(([fx, fy], soft, colour, darkness)) = style.shadow {
        #[allow(clippy::cast_possible_truncation, reason = "a small offset")]
        let (dx, dy) = ((fx * size).round() as isize, (fy * size).round() as isize);
        let shadow = outer.shifted(dx, dy).blur(soft * size);
        layer.over(&shadow, |_, _| colour, darkness);
    }
    for (plane, colour) in grown.iter().rev() {
        layer.over(plane, |_, _| *colour, 1.0);
    }
    let fill = style.fill;
    layer.over(mask, |x, y| fill.at(x, y, w, h), 1.0);
    if style.opacity < 1.0 {
        for plane in &mut layer.planes {
            plane.data.iter_mut().for_each(|v| *v *= style.opacity);
        }
    }
    (layer, outer)
}

impl Layer {
    /// Paints colour where `cover` is, times `strength`, over what's there.
    fn over(&mut self, cover: &Plane, colour: impl Fn(usize, usize) -> Colour, strength: f32) {
        let w = cover.width.max(1);
        let [r, g, b, a] = &mut self.planes;
        for (i, &c) in cover.data.iter().enumerate() {
            let alpha = (c * strength).clamp(0.0, 1.0);
            if alpha <= 0.0 {
                continue;
            }
            let paint = colour(i % w, i / w);
            for (plane, value) in [&mut *r, &mut *g, &mut *b].into_iter().zip(paint) {
                if let Some(v) = plane.data.get_mut(i) {
                    *v = value * alpha + *v * (1.0 - alpha);
                }
            }
            if let Some(v) = a.data.get_mut(i) {
                *v = alpha + *v * (1.0 - alpha);
            }
        }
    }
}

/// A bend: how far down a point `x` across a layer `width` wide is moved, `amount` pixels at
/// the middle, nothing at the ends.
pub fn bend(amount: f32, x: f64, width: f64) -> f64 {
    f64::from(amount) * (std::f64::consts::PI * x / width.max(1.0)).sin()
}

/// Where a point of the layer lands in the picture: bent, then through `h`.
pub fn forward(h: &Homography, amount: f32, width: f64, [x, y]: Point) -> Point {
    apply(h, [x, y + bend(amount, x, width)])
}

/// Lays `layer` into `picture` through `h` (layer to picture) after bending it by `amount`.
pub fn lay(picture: &mut Picture, layer: &Layer, h: &Homography, amount: f32) {
    let Some(back) = invert(h) else {
        return;
    };
    let [_, _, _, coverage] = &layer.planes;
    let (lw, lh) = (coverage.width, coverage.height);
    #[allow(clippy::cast_precision_loss, reason = "picture sides")]
    let (wf, hf) = (lw as f64, lh as f64);
    let corners = [[0.0, 0.0], [wf, 0.0], [wf, hf], [0.0, hf]].map(|p| apply(h, p));
    let spread = f64::from(amount.abs()) + 2.0;
    let [l, t, r, b] = crate::shape::bounds(&corners);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "clamped into the picture"
    )]
    let clamp = |v: f64, limit: usize| v.clamp(0.0, limit as f64) as usize;
    let (x0, x1) = (
        clamp(l - spread, picture.width),
        clamp(r + spread + 1.0, picture.width),
    );
    let (y0, y1) = (
        clamp(t - spread, picture.height),
        clamp(b + spread + 1.0, picture.height),
    );
    let width = picture.width;
    for y in y0..y1 {
        for x in x0..x1 {
            #[allow(clippy::cast_precision_loss, reason = "picture sides")]
            let [u, v] = apply(&back, [x as f64 + 0.5, y as f64 + 0.5]);
            let v = v - bend(amount, u, wf);
            #[allow(clippy::cast_possible_truncation, reason = "inside a layer")]
            let (su, sv) = ((u - 0.5) as f32, (v - 0.5) as f32);
            let alpha = coverage.sample(su, sv);
            if alpha <= 0.0 {
                continue;
            }
            let i = y * width + x;
            for (plane, colour) in picture.planes.iter_mut().zip(&layer.planes) {
                let painted = colour.sample(su, sv) * 255.0;
                if let Some(p) = plane.data.get_mut(i) {
                    *p = painted + *p * (1.0 - alpha.min(1.0));
                }
            }
        }
    }
}

/// Wears the picture as video wears it, each step at random: scaled down and back up,
/// blurred, compressed in 8 × 8 blocks with halved colour, and noise.
pub fn wear(picture: &mut Picture, rng: &mut Rng) {
    if rng.chance(0.5) {
        #[allow(clippy::cast_possible_truncation, reason = "a scale")]
        let scale = rng.range(0.5, 0.95) as f32;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "picture sides"
        )]
        let small = [
            ((picture.width as f32 * scale) as usize).max(1),
            ((picture.height as f32 * scale) as usize).max(1),
        ];
        let down = picture.window(scale, [0.0, 0.0], small, false);
        *picture = down.window(
            1.0 / scale,
            [0.0, 0.0],
            [picture.width, picture.height],
            false,
        );
    }
    if rng.chance(0.3) {
        #[allow(clippy::cast_possible_truncation, reason = "a small blur")]
        let sigma = rng.range(0.4, 1.3) as f32;
        for plane in &mut picture.planes {
            *plane = plane.blur(sigma);
        }
    }
    if rng.chance(0.7) {
        #[allow(clippy::cast_possible_truncation, reason = "a quality")]
        let quality = rng.range(25.0, 92.0) as f32;
        crate::blocks::compress(picture, quality);
    }
    if rng.chance(0.3) {
        let sigma = rng.range(1.0, 4.0);
        for plane in &mut picture.planes {
            for v in &mut plane.data {
                #[allow(clippy::cast_possible_truncation, reason = "noise")]
                let n = (rng.normal() * sigma) as f32;
                *v = (*v + n).clamp(0.0, 255.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layer_laid_straight_lands_where_it_should() {
        let mut picture = Picture::from_rgb(&vec![0; 20 * 10 * 3], 20, 10);
        let mut mask = Plane::new(4, 4);
        mask.data.iter_mut().for_each(|v| *v = 1.0);
        let style = Style {
            fill: Fill::Solid([1.0, 1.0, 1.0]),
            outlines: vec![],
            shadow: None,
            glow: None,
            opacity: 1.0,
        };
        let (layer, _) = paint(&mask, &style, 10.0);
        // Moved 5 across and 3 down.
        let h = [1.0, 0.0, 5.0, 0.0, 1.0, 3.0, 0.0, 0.0, 1.0];
        lay(&mut picture, &layer, &h, 0.0);
        let rgb = picture.to_rgb();
        let at = |x: usize, y: usize| rgb[(y * 20 + x) * 3];
        assert_eq!(at(6, 4), 255);
        assert_eq!(at(8, 6), 255);
        assert_eq!(at(3, 4), 0);
        assert_eq!(at(11, 4), 0);
    }

    #[test]
    fn outlines_reach_past_the_letters() {
        let mut mask = Plane::new(30, 30);
        mask.data[15 * 30 + 15] = 1.0;
        let style = Style {
            fill: Fill::Solid([1.0, 0.0, 0.0]),
            outlines: vec![(0.2, [0.0, 0.0, 0.0])],
            shadow: None,
            glow: None,
            opacity: 1.0,
        };
        let (layer, outer) = paint(&mask, &style, 20.0);
        assert_eq!(outer.at(18, 15), 1.0);
        assert_eq!(layer.planes[3].at(18, 15), 1.0);
        assert_eq!(layer.planes[0].at(18, 15), 0.0);
        assert_eq!(layer.planes[0].at(15, 15), 1.0);
    }
}
