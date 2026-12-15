//! Pictures read from and written to PNG files.

use std::path::Path;

/// A PNG file's pixels, red, green and blue row by row, and its size. Alpha is dropped, grey
/// is copied to all three and 16-bit samples keep their high byte.
pub fn read_png(path: &Path) -> Result<(Vec<u8>, usize, usize), String> {
    let file =
        std::fs::File::open(path).map_err(|e| format!("{} can't be read: {e}", path.display()))?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| format!("{}: too large", path.display()))?;
    let mut buffer = vec![0; size];
    let info = reader
        .next_frame(&mut buffer)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let (width, height) = (info.width as usize, info.height as usize);
    let channels = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => {
            return Err(format!("{}: palette left unexpanded", path.display()));
        }
    };
    let pixels = buffer
        .get(..width * height * channels)
        .ok_or_else(|| format!("{}: short picture", path.display()))?;
    let rgb = pixels
        .chunks_exact(channels)
        .flat_map(|p| match *p {
            [grey] | [grey, _] => [grey, grey, grey],
            [r, g, b, ..] => [r, g, b],
            _ => [0, 0, 0],
        })
        .collect();
    Ok((rgb, width, height))
}

/// Writes `rgb`, `width` × `height` pixels of red, green and blue row by row, as a PNG file.
pub fn write_png(path: &Path, rgb: &[u8], width: usize, height: usize) -> Result<(), String> {
    let file = std::fs::File::create(path)
        .map_err(|e| format!("{} can't be written: {e}", path.display()))?;
    let (w, h) = (
        u32::try_from(width).map_err(|e| e.to_string())?,
        u32::try_from(height).map_err(|e| e.to_string())?,
    );
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    let mut writer = encoder
        .write_header()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    writer
        .write_image_data(rgb)
        .map_err(|e| format!("{}: {e}", path.display()))
}
