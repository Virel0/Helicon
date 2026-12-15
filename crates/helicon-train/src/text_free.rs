//! Which background frames have no text the text finder can find, so the made-up signs are
//! the only text in a training picture.

use std::path::Path;

use burn::tensor::Device;
use helicon_models::TextFinder;
use helicon_models::text_finder::Settings;
use helicon_models::text_finder::boxes::boxes;

use helicon_signs::files::read_png;

/// The threshold frames are searched at: below the publisher's 0.2, so fainter text counts.
pub const THRESHOLD: f32 = 0.1;

/// The name of the list written into the frames' folder.
pub const LIST: &str = "text-free.txt";

/// Runs the text finder in `finder` over every PNG frame in `folder` and writes the names of
/// those where it finds nothing to `folder/text-free.txt`; gives how many were kept of how
/// many.
pub fn run(finder: &Path, folder: &Path, device: &Device) -> Result<(usize, usize), String> {
    let bytes =
        std::fs::read(finder).map_err(|e| format!("{} can't be read: {e}", finder.display()))?;
    let finder = TextFinder::load(bytes, device).map_err(|e| e.to_string())?;
    let entries = std::fs::read_dir(folder)
        .map_err(|e| format!("{} can't be read: {e}", folder.display()))?;
    let mut names: Vec<String> = entries
        .filter_map(Result::ok)
        .filter_map(|e| e.file_name().to_str().map(str::to_owned))
        .filter(|n| n.ends_with(".png"))
        .collect();
    names.sort();
    let settings = Settings {
        threshold: THRESHOLD,
        ..Settings::default()
    };
    let mut kept = Vec::new();
    for name in &names {
        let (rgb, width, height) = read_png(&folder.join(name))?;
        let input = TextFinder::prepare(&rgb, width, height, device).map_err(|e| e.to_string())?;
        let [_, _, map_height, map_width] = input.dims();
        let map = finder
            .probabilities(input)
            .into_data()
            .try_into_vec::<f32>()
            .map_err(|e| format!("the map can't be read: {e:?}"))?;
        if boxes(&map, (map_width, map_height), (width, height), &settings).is_empty() {
            kept.push(name.as_str());
        }
    }
    let mut list = kept.join("\n");
    list.push('\n');
    let out = folder.join(LIST);
    std::fs::write(&out, list).map_err(|e| format!("{} can't be written: {e}", out.display()))?;
    Ok((kept.len(), names.len()))
}
