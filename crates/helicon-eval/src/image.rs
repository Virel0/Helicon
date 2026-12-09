//! Helicon's image encoder against candle's MobileNetV4 (Hugging Face's Rust implementation)
//! reading the publisher's `model.safetensors` as it is: the same pictures through both, the
//! pooled numbers and ImageNet's class scores compared. Pictures are generated, square and
//! 16:9, plus any binary PPM files given (`ffmpeg -i video -frames:v 1 frame.ppm` writes one).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use burn::tensor::{Device, Tensor};
use candle_core::Module as _;
use candle_transformers::models::mobilenetv4 as reference;
use helicon_models::ImageEncoder;
use helicon_models::image_encoder::SIZE;

/// The least the cosine between Helicon's numbers and candle's may be, for the pooled numbers
/// and for the class scores. The convolutions are stored at 16 bits, which turns the numbers by
/// far less; a wrong weight, padding or stride turns them by far more.
const AGREEMENT: f32 = 0.9999;

/// Checks the converted `file` against the publisher's weights in `source`, on generated
/// pictures and on each PPM in `pictures`, printing each one's agreement.
pub fn run(source: &Path, file: &Path, pictures: &[PathBuf]) -> Result<(), String> {
    let bytes =
        std::fs::read(file).map_err(|e| format!("{} can't be read: {e}", file.display()))?;
    let device = Device::flex();
    let ours = ImageEncoder::load(bytes, &device).map_err(|e| e.to_string())?;
    let theirs = Reference::load(&source.join("model.safetensors"))?;

    let mut checked = generated();
    for path in pictures {
        checked.push(ppm(path)?);
    }
    let mut passed = true;
    let mut timed = Duration::ZERO;
    let mut read = 0_u32;
    for picture in &checked {
        let input = ImageEncoder::pixels(&picture.rgb, picture.width, picture.height, &device)
            .map_err(|e| e.to_string())?;
        let started = Instant::now();
        let pooled = values(ours.pooled(input.clone()))?;
        if picture.width == SIZE && picture.height == SIZE {
            timed += started.elapsed();
            read += 1;
        }
        let logits = values(ours.logits(input.clone()))?;
        let (their_pooled, their_logits) = theirs.run(&input)?;
        let pooled_agree = cosine(&pooled, &their_pooled);
        let logits_agree = cosine(&logits, &their_logits);
        let (top, their_top) = (best(&logits), best(&their_logits));
        let ok = pooled_agree >= AGREEMENT && logits_agree >= AGREEMENT && top == their_top;
        passed &= ok;
        println!(
            "{}  pooled {pooled_agree:.6}  classes {logits_agree:.6}  top {top:>4} / {their_top:>4}  {}×{}  {}",
            if ok { "ok  " } else { "FAIL" },
            picture.width,
            picture.height,
            picture.name
        );
    }
    if read > 0 {
        println!(
            "one {SIZE}×{SIZE} picture to its pooled numbers: {:.1} ms on the CPU",
            timed.as_secs_f64() * 1000.0 / f64::from(read)
        );
    }
    if passed {
        Ok(())
    } else {
        Err(format!(
            "some pictures differ from candle's (cosine under {AGREEMENT} or another top class)"
        ))
    }
}

/// A picture: row by row, each pixel red, green and blue.
struct Picture {
    name: String,
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

/// Generated pictures, each at [`SIZE`] square and at 256×144.
fn generated() -> Vec<Picture> {
    type Draw = fn(usize, usize, usize, usize) -> [u8; 3];
    let draws: [(&str, Draw); 6] = [
        ("grey", |_, _, _, _| [128, 128, 128]),
        ("gradient", |x, y, w, h| {
            [byte(x, w), byte(y, h), byte(x + y, w + h)]
        }),
        ("checkerboard", |x, y, _, _| {
            if (x / 16 + y / 16) % 2 == 0 {
                [255; 3]
            } else {
                [0; 3]
            }
        }),
        ("noise", |x, y, _, _| {
            let mut v = u32::try_from(x * 7919 + y * 104_729 + 1).unwrap_or(1);
            v ^= v << 13;
            v ^= v >> 17;
            v ^= v << 5;
            let [r, g, b, _] = v.to_le_bytes();
            [r, g, b]
        }),
        // White words in lines on black, as rolling credits look.
        ("credits", |x, y, w, h| {
            let line = y * 12 / h;
            let in_line = (y * 12) % h < h / 3;
            let word = (x / 12 + line) % 5 != 0;
            let margin = x > w / 5 && x < w * 4 / 5;
            if in_line && word && margin && line % 2 == 0 {
                [235; 3]
            } else {
                [8; 3]
            }
        }),
        ("colour bars", |x, _, w, _| {
            let bars = [
                [192, 192, 192],
                [192, 192, 0],
                [0, 192, 192],
                [0, 192, 0],
                [192, 0, 192],
                [192, 0, 0],
                [0, 0, 192],
            ];
            bars.get(x * 7 / w).copied().unwrap_or([0; 3])
        }),
    ];
    let mut pictures = Vec::new();
    for (width, height) in [(SIZE, SIZE), (256, 144)] {
        for (name, draw) in draws {
            let rgb = (0..height)
                .flat_map(|y| (0..width).flat_map(move |x| draw(x, y, width, height)))
                .collect();
            pictures.push(Picture {
                name: name.to_owned(),
                width,
                height,
                rgb,
            });
        }
    }
    pictures
}

/// `at` out of `of`, from 0 to 255.
fn byte(at: usize, of: usize) -> u8 {
    u8::try_from(at * 255 / of.max(1)).unwrap_or(u8::MAX)
}

/// A binary PPM (`P6`) with 8-bit colours.
fn ppm(path: &Path) -> Result<Picture, String> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))?;
    let bad = || format!("{} isn't a binary PPM with 8-bit colours", path.display());
    let mut fields = Vec::new();
    let mut at = 0;
    while fields.len() < 4 {
        while bytes.get(at).is_some_and(u8::is_ascii_whitespace) {
            at += 1;
        }
        if bytes.get(at) == Some(&b'#') {
            while bytes.get(at).is_some_and(|&b| b != b'\n') {
                at += 1;
            }
            continue;
        }
        let start = at;
        while bytes.get(at).is_some_and(|b| !b.is_ascii_whitespace()) {
            at += 1;
        }
        let field = bytes.get(start..at).ok_or_else(bad)?;
        if field.is_empty() {
            return Err(bad());
        }
        fields.push(String::from_utf8_lossy(field).into_owned());
    }
    // One whitespace byte ends the header.
    let pixels = bytes.get(at + 1..).ok_or_else(bad)?;
    let number = |i: usize| fields.get(i).and_then(|f| f.parse::<usize>().ok());
    match (
        fields.first().map(String::as_str),
        number(1),
        number(2),
        number(3),
    ) {
        (Some("P6"), Some(width), Some(height), Some(255))
            if pixels.len() == width * height * 3 =>
        {
            Ok(Picture {
                name: path.display().to_string(),
                width,
                height,
                rgb: pixels.to_vec(),
            })
        }
        _ => Err(bad()),
    }
}

fn values(t: Tensor<2>) -> Result<Vec<f32>, String> {
    t.into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("{e:?}"))
}

/// The cosine between two vectors.
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let length = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()
        / (length(a) * length(b)).max(f32::MIN_POSITIVE)
}

/// The place of the highest score.
fn best(scores: &[f32]) -> usize {
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

/// candle's MobileNetV4 conv small from the publisher's file.
struct Reference {
    pooled: candle_nn::Func<'static>,
    classes: candle_nn::Func<'static>,
}

impl Reference {
    fn load(weights: &Path) -> Result<Self, String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        let device = candle_core::Device::Cpu;
        let tensors = candle_core::safetensors::load(weights, &device).map_err(fail)?;
        let vb = candle_nn::VarBuilder::from_tensors(tensors, candle_core::DType::F32, &device);
        let config = reference::Config::small();
        Ok(Self {
            pooled: reference::mobilenetv4_no_final_layer(&config, vb.clone()).map_err(fail)?,
            classes: reference::mobilenetv4(&config, 1000, vb).map_err(fail)?,
        })
    }

    /// The pooled numbers and the class scores for the same input Helicon read.
    fn run(&self, input: &Tensor<4>) -> Result<(Vec<f32>, Vec<f32>), String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        let dims = input.dims();
        let data = input
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("{e:?}"))?;
        let x = candle_core::Tensor::from_vec(data, dims.to_vec(), &candle_core::Device::Cpu)
            .map_err(fail)?;
        let read = |f: &candle_nn::Func<'static>| {
            f.forward(&x)
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(fail)
        };
        Ok((read(&self.pooled)?, read(&self.classes)?))
    }
}
