//! `helicon-eval check qwen3-tts-12hz-codec-encoder`: Helicon's speech codec encoder against
//! the publisher's `qwen_tts` code.
//!
//! The reference is fixtures made once with the publisher's code at full precision on the CPU
//! (`fixtures/qwen3-tts/make_codec.py`) over a recording made of tones from a formula both
//! sides follow: every frame's sixteen codes, and what the quantizers read at four frames. Candle's
//! Mimi, read from the publisher's `model.safetensors`, encodes the same recording as a second
//! reference, its attention let see the whole recording as the publisher's code does (candle's
//! keeps 250 frames by default).
//!
//! A code is the nearest of 2,048 codebook entries, and each acoustic codebook reads what the
//! ones before it left, so two sides summing in different orders can pick different entries
//! where two are almost equally near, and a different pick moves every later codebook's input.
//! The check asks for every frame's first (semantic) code to agree and nearly all of the others.

use std::collections::BTreeMap;
use std::path::Path;

use burn::tensor::{Device, Tensor, TensorData};
use helicon_models::speech::CodecConfig;
use helicon_models::speech::codec::SAMPLE_RATE;
use serde::Deserialize;

use crate::beats::widest;

/// The most a value the quantizers read may differ from the reference's, for values of up to
/// about 30. Both sides work at 32 bits, summing in different orders.
const LATENT_TOLERANCE: f32 = 1.0e-3;

/// The fewest codes, of all sixteen codebooks', that must agree with the reference's.
const AGREEMENT: f64 = 0.99;

/// The fixtures.
#[derive(Deserialize)]
struct Fixtures {
    samples: usize,
    codes: Vec<Vec<i64>>,
    latent: BTreeMap<String, Vec<f32>>,
}

/// The recording at sample `n`, as `make_codec.py` makes it.
fn sample(n: usize) -> f32 {
    use std::f64::consts::TAU;
    #[allow(clippy::cast_precision_loss, reason = "seconds of samples")]
    let t = n as f64 / f64::from(SAMPLE_RATE);
    let tones = 0.3 * (TAU * 155.0 * t + 3.0 * (TAU * 0.9 * t).sin()).sin()
        + 0.12 * (TAU * 1230.0 * t).sin() * (0.6 + 0.4 * (TAU * 2.3 * t).sin())
        + 0.05 * (TAU * 4100.0 * t + 0.5).sin();
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the reference reads 32 bits"
    )]
    let value = (tones * (0.55 + 0.45 * (TAU * 0.3 * t).sin())) as f32;
    value
}

/// Checks the converted `file` against the fixtures and candle's Mimi reading the publisher's
/// files in `source`, on `device`.
pub fn run(source: &Path, file: &Path, fixtures: &Path, device: &Device) -> Result<(), String> {
    let read = |path: &Path| {
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let fixtures: Fixtures =
        serde_json::from_slice(&read(fixtures)?).map_err(|e| format!("the fixtures: {e}"))?;
    let config = CodecConfig::qwen3_tts_12hz();
    let encoder = config
        .load(read(file)?, device)
        .map_err(|e| e.to_string())?;
    let samples: Vec<f32> = (0..fixtures.samples).map(sample).collect();
    let started = std::time::Instant::now();
    let sound = Tensor::<2>::from_data(TensorData::new(samples, [1, fixtures.samples]), device);
    let latent = encoder.latent(sound);
    let [_, width, frames] = latent.dims();
    let codes = encoder
        .quantize(latent.clone())
        .into_data()
        .convert::<i64>()
        .try_to_vec::<i64>()
        .map_err(|e| format!("{e:?}"))?;
    let seconds = started.elapsed().as_secs_f64();
    let mut failures = Vec::new();
    let candle = reference(
        source,
        &(0..fixtures.samples).map(sample).collect::<Vec<_>>(),
    )?;
    if frames != fixtures.codes.len() || frames != config.frames(fixtures.samples) {
        return Err(format!(
            "{frames} frames, the reference has {}",
            fixtures.codes.len()
        ));
    }
    let latent = latent
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("{e:?}"))?;
    let mut gap = 0.0_f32;
    for (frame, theirs) in &fixtures.latent {
        let f: usize = frame
            .parse()
            .map_err(|_| format!("frame {frame} isn't a number"))?;
        if f >= frames {
            return Err(format!("no frame {f}"));
        }
        let ours: Vec<f32> = (0..width)
            .filter_map(|c| latent.get(c * frames + f).copied())
            .collect();
        gap = gap.max(widest(&ours, theirs)?);
    }
    let latent_ok = gap <= LATENT_TOLERANCE;
    println!(
        "what the quantizers read: {} frames of {width}, largest gap {gap:.2e}  {}",
        fixtures.latent.len(),
        if latent_ok { "agrees" } else { "DIFFERS" }
    );
    if !latent_ok {
        failures.push("what the quantizers read");
    }
    let books = config.codebooks;
    let ours: Vec<Vec<i64>> = codes.chunks(books).map(<[i64]>::to_vec).collect();
    for (name, theirs) in [
        ("the publisher's code", &fixtures.codes),
        ("candle", &candle),
    ] {
        if !agree(name, &ours, theirs, books)? {
            failures.push(name);
        }
    }
    println!("encoded in {seconds:.1} s");
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!("differs from {}", failures.join(" and ")))
    }
}

/// Whether `ours` (frames × codebooks) agree with `theirs`, `name`'s, enough: every first code
/// and [`AGREEMENT`] of all of them. Prints how many agree.
fn agree(name: &str, ours: &[Vec<i64>], theirs: &[Vec<i64>], books: usize) -> Result<bool, String> {
    if ours.len() != theirs.len() {
        return Err(format!(
            "{} frames, {name} has {}",
            ours.len(),
            theirs.len()
        ));
    }
    let mut same = vec![0_usize; books];
    for (a, b) in ours.iter().zip(theirs) {
        if b.len() != books {
            return Err(format!("a frame of {name}'s has {} codes", b.len()));
        }
        for (k, (x, y)) in a.iter().zip(b).enumerate() {
            if let Some(count) = same.get_mut(k)
                && x == y
            {
                *count += 1;
            }
        }
    }
    let frames = ours.len();
    #[allow(clippy::cast_precision_loss, reason = "a few thousand codes")]
    let rate = |count: usize, of: usize| count as f64 / of as f64;
    let all = rate(same.iter().sum(), frames * books);
    let semantic = same.first().copied().unwrap_or(0) == frames;
    let ok = semantic && all >= AGREEMENT;
    println!(
        "codes against {name}: {frames} frames of {books}; {:.2}% agree, the first codebook's {}  {}",
        all * 100.0,
        if semantic { "all" } else { "not all" },
        if ok { "agrees" } else { "DIFFERS" }
    );
    println!(
        "  each codebook: {}",
        same.iter()
            .map(|&s| format!("{:.3}", rate(s, frames)))
            .collect::<Vec<_>>()
            .join(" ")
    );
    Ok(ok)
}

/// Candle's Mimi codes of `samples` (frames × codebooks), its encoder read from the
/// publisher's `model.safetensors` in `source` (the speech tokenizer's, its encoder's weights
/// under `encoder.`).
fn reference(source: &Path, samples: &[f32]) -> Result<Vec<Vec<i64>>, String> {
    use candle_core::Module;
    use candle_transformers::models::mimi::{
        Config, conv::ConvDownsample1d, quantization::SplitResidualVectorQuantizer,
        seanet::SeaNetEncoder, transformer::ProjectedTransformer,
    };
    let fail = |e: candle_core::Error| format!("the candle reference failed: {e}");
    let device = candle_core::Device::Cpu;
    let weights =
        candle_core::safetensors::load(source.join("model.safetensors"), &device).map_err(fail)?;
    let vb = candle_nn::VarBuilder::from_tensors(weights, candle_core::DType::F32, &device)
        .pp("encoder");
    let mut config = Config::v0_1(Some(16));
    // The publisher's code attends over the whole recording.
    config.transformer.context = config.transformer.max_seq_len;
    let dim = config.seanet.dimension;
    let seanet = SeaNetEncoder::new(&config.seanet, vb.pp("encoder")).map_err(fail)?;
    let mut transformer = ProjectedTransformer::new(
        dim,
        &[dim],
        &config.transformer,
        vb.pp("encoder_transformer"),
    )
    .map_err(fail)?;
    let downsample =
        ConvDownsample1d::new(2, dim, true, true, vb.pp("downsample")).map_err(fail)?;
    let quantizer = SplitResidualVectorQuantizer::new(
        config.quantizer_dim,
        Some(dim),
        Some(dim),
        config.quantizer_n_q,
        config.quantizer_bins,
        vb.pp("quantizer"),
    )
    .map_err(fail)?;
    let sound =
        candle_core::Tensor::from_slice(samples, (1, 1, samples.len()), &device).map_err(fail)?;
    let x = seanet.forward(&sound).map_err(fail)?;
    let x = transformer
        .forward(&x)
        .map_err(fail)?
        .into_iter()
        .next()
        .ok_or("the candle reference's transformer gave nothing")?;
    let x = downsample.forward(&x).map_err(fail)?;
    let codes = quantizer
        .encode(&x)
        .and_then(|c| c.squeeze(0))
        .and_then(|c| c.t())
        .and_then(|c| c.to_dtype(candle_core::DType::I64))
        .and_then(|c| c.to_vec2::<i64>())
        .map_err(fail)?;
    Ok(codes)
}
