//! `helicon-eval check pp-ocrv6-crops`: Helicon's crops of tilted lines against the
//! publisher's own.
//!
//! The reference is fixtures made once with the publisher's Python code
//! (`fixtures/pp-ocrv6/make_crops.py`): pictures of tilted text rebuilt here from the same
//! numbers (`pictures.rs`), and crops cut from them by four corners each, as the text finder
//! gives them. For every crop the least-area rectangle's corners must be the publisher's to
//! the last bit, then the crop, turned when tall, its size and its pixels' SHA-256.

use std::path::Path;

use helicon_models::text_reader::{crop, crop_rectangle, upright};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::pictures::Spec;

/// The fixtures.
#[derive(Deserialize)]
struct Fixtures {
    pictures: Vec<Picture>,
}

/// A picture and the crops cut from it.
#[derive(Deserialize)]
struct Picture {
    #[serde(flatten)]
    spec: Spec,
    crops: Vec<Crop>,
}

/// One crop: the corners it's cut by and what the publisher's code made of them.
#[derive(Deserialize)]
struct Crop {
    corners: Vec<[i32; 2]>,
    rectangle: [[f64; 2]; 4],
    size: [usize; 2],
    sha256: String,
}

/// Checks every crop the fixtures describe, printing each picture's agreement.
pub fn run(fixtures: &Path) -> Result<(), String> {
    let text = std::fs::read_to_string(fixtures)
        .map_err(|e| format!("{} can't be read: {e}", fixtures.display()))?;
    let fixtures: Fixtures =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", fixtures.display()))?;
    let mut failures = Vec::new();
    let mut total = 0;
    for picture in &fixtures.pictures {
        let rgb = picture.spec.rgb()?;
        let mut same = 0;
        for (i, reference) in picture.crops.iter().enumerate() {
            match check(&rgb, &picture.spec, reference) {
                Ok(()) => same += 1,
                Err(why) => failures.push(format!("{} crop {i}: {why}", picture.spec.name)),
            }
        }
        total += picture.crops.len();
        println!(
            "{}: {same} of {} crops the same to the last bit",
            picture.spec.name,
            picture.crops.len()
        );
    }
    if failures.is_empty() {
        println!("all {total} crops match the publisher's");
        Ok(())
    } else {
        Err(failures.join("\n"))
    }
}

/// One crop against the publisher's.
fn check(rgb: &[u8], spec: &Spec, reference: &Crop) -> Result<(), String> {
    let rectangle = crop_rectangle(&reference.corners).ok_or("no rectangle")?;
    let expected = reference.rectangle.map(|p| p.map(|v| v as f32));
    if rectangle != expected {
        return Err(format!(
            "rectangle {rectangle:?}, the publisher's {expected:?}"
        ));
    }
    let (pixels, width, height) =
        crop(rgb, spec.width, spec.height, &reference.corners).map_err(|e| e.to_string())?;
    let (pixels, width, height) = upright(&pixels, width, height).map_err(|e| e.to_string())?;
    if [width, height] != reference.size {
        return Err(format!(
            "{width}×{height}, the publisher's {}×{}",
            reference.size[0], reference.size[1]
        ));
    }
    let digest = format!("{:x}", Sha256::digest(&pixels));
    if digest != reference.sha256 {
        return Err("the pixels differ".to_owned());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_crops_match_the_publishers() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/pp-ocrv6/crops.json");
        assert_eq!(run(&fixtures), Ok(()));
    }
}
