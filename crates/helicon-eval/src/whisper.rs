//! Helicon's Whisper against its references, recording by recording.
//!
//! The network is checked against candle's Whisper (Hugging Face's Rust implementation) reading
//! the publisher's `model.safetensors`, both given the same spectrogram: the encoder's output
//! frame by frame, then the language probabilities. Candle's own spectrogram follows
//! whisper.cpp rather than OpenAI, so the front end is checked apart: its filters against
//! OpenAI's `mel_filters.npz`, and its spectrogram against a plain transform in 64-bit floats
//! written here from OpenAI's definition.

use std::path::{Path, PathBuf};

use burn::tensor::{Device, Tensor};
use candle_transformers::models::whisper as reference;
use helicon_models::WhisperConfig;
use helicon_models::whisper::text::WhisperText;
use helicon_models::whisper::{
    BLANK, END, FIRST_LANGUAGE, LONGEST, NON_SPEECH, START, mel, no_timestamps_token,
    transcribe_token,
};

use crate::voice;

/// The least the encoder's frames may agree with the reference's on average (cosine). A wrong
/// weight, norm or position moves every frame far more.
const AGREEMENT: f32 = 0.9999;

/// The least any one frame may agree. Candle's GELU is the tanh approximation, where OpenAI's
/// is exact, which moves a few of 1,500 frames further than the rest.
const WORST_FRAME: f32 = 0.99;

/// The most a language's probability may differ from the reference's.
const PROBABILITY: f32 = 0.01;

/// The most a filter weight may differ from OpenAI's (they're stored as 32-bit floats).
const FILTER: f32 = 1.0e-6;

/// The most a spectrogram value may differ from the plain transform's.
const SPECTROGRAM: f32 = 1.0e-3;

/// The preset called `name`.
pub fn preset(name: &str) -> Option<WhisperConfig> {
    match name {
        "whisper-tiny" => Some(WhisperConfig::tiny()),
        "whisper-large-v3-turbo" => Some(WhisperConfig::large_v3_turbo()),
        _ => None,
    }
}

/// Checks the converted `file` of the preset `name` against the publisher's files in `source`
/// (with OpenAI's mel filters, `mel_80.npy` or `mel_128.npy`), on generated recordings and each
/// 16 kHz mono WAV in `recordings`.
pub fn run(
    name_of_preset: &str,
    source: &Path,
    file: &Path,
    recordings: &[PathBuf],
) -> Result<(), String> {
    let name = name_of_preset;
    let config = preset(name).ok_or_else(|| format!("no Whisper preset called {name:?}"))?;
    let device = Device::flex();
    let read = |path: &Path| {
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let bytes = read(file)?;
    let ours = config
        .load(bytes.clone(), &device)
        .map_err(|e| e.to_string())?;

    let openai = openai_filters(&source.join(format!("mel_{}.npy", config.mel_bands)))?;
    let filters_differ = max_difference(&mel::filters(config.mel_bands), &openai);
    println!("{filters_differ:.2e}  mel filters against OpenAI's");
    if filters_differ > FILTER {
        return Err(format!(
            "the mel filters differ from OpenAI's by {filters_differ:.2e}"
        ));
    }
    let codes = ours.language_codes();
    let mut theirs = Reference::load(source, codes.len())?;
    let transcripts = Transcripts::new(&ours, &config, bytes, source, &device)?;
    let front = mel::Front::new(config.mel_bands, &device);

    let mut checked = voice::generated();
    for path in recordings {
        checked.push((path.display().to_string(), voice::wav(path)?));
    }
    let mut failed = Vec::new();
    let mut timed = std::time::Duration::ZERO;
    let mut transcribing = std::time::Duration::ZERO;
    for (name, samples) in &checked {
        let spectrogram = front.spectrogram(samples, &device);
        let values = to_vec(spectrogram.clone())?;
        let spectrogram_differs = max_difference(&values, &plain_spectrogram(samples, &openai));
        let theirs_audio = theirs.encode(&values)?;
        let (agreement, worst) = frames_agree(
            &to_vec(ours.encode(spectrogram.clone()))?,
            &theirs_audio,
            config.width,
        );
        let (like_agreement, like_worst) = frames_agree(
            &to_vec(transcripts.like_candle.encode(spectrogram))?,
            &theirs_audio,
            config.width,
        );
        let started = std::time::Instant::now();
        let ours_languages = ours
            .languages(samples, &device)
            .map_err(|e| e.to_string())?;
        timed += started.elapsed();
        let theirs_languages = theirs.languages()?;
        let exact_languages_differ = max_difference(&ours_languages, &theirs_languages);
        let like_languages = transcripts
            .like_candle
            .languages(samples, &device)
            .map_err(|e| e.to_string())?;
        let like_languages_differ = max_difference(&like_languages, &theirs_languages);
        let languages_differ = if exact_gelu_close(name_of_preset) {
            exact_languages_differ
        } else {
            like_languages_differ
        };
        let (found, p) = top(&ours_languages, &codes);
        let (expected, _) = top(&theirs_languages, &codes);
        println!(
            "{spectrogram_differs:.2e} mel  {agreement:.6} encoder (worst {worst:.4}), {like_agreement:.6} with candle's GELU (worst {like_worst:.4})  {exact_languages_differ:.2e} languages, {like_languages_differ:.2e} with candle's GELU  {found} {p:.2} ({expected})  {name}"
        );
        let exact_differs =
            exact_gelu_close(name_of_preset) && (agreement < AGREEMENT || worst < WORST_FRAME);
        if spectrogram_differs > SPECTROGRAM
            || exact_differs
            || like_agreement < AGREEMENT
            || like_worst < WORST_FRAME
            || languages_differ > PROBABILITY
            || found != expected
        {
            failed.push(name.clone());
        }
        // The transcript, in the language both found most likely.
        let language = codes.iter().position(|code| *code == expected);
        let (agrees, took) = transcripts.compare(&mut theirs, samples, language, &device)?;
        transcribing += took;
        if !agrees {
            failed.push(format!("{name} (transcript)"));
        }
    }
    #[allow(clippy::cast_precision_loss, reason = "a handful of recordings")]
    let each = timed.as_secs_f64() / checked.len().max(1) as f64;
    println!("{each:.2} s a recording for its languages on the CPU");
    #[allow(clippy::cast_precision_loss, reason = "a handful of recordings")]
    let each = transcribing.as_secs_f64() / checked.len().max(1) as f64;
    println!("{each:.2} s a recording for its transcript on the CPU");
    if !failed.is_empty() {
        return Err(format!("{name} disagrees on {}", failed.join(", ")));
    }
    println!(
        "{name}: the spectrogram, the encoder, the languages and the transcripts agree on every recording"
    );
    Ok(())
}

/// Helicon's transcripts, and what they're compared with.
struct Transcripts<'a> {
    ours: &'a helicon_models::Whisper,
    like_candle: helicon_models::Whisper,
    words: WhisperText,
    general: tokenizers::Tokenizer,
}

impl Transcripts<'_> {
    /// Helicon's `ours`, the same weights (`bytes`, of `config`) with candle's GELU, and the
    /// tokenizer in `source`.
    fn new<'b>(
        ours: &'b helicon_models::Whisper,
        config: &WhisperConfig,
        bytes: Vec<u8>,
        source: &Path,
        device: &Device,
    ) -> Result<Transcripts<'b>, String> {
        Ok(Transcripts {
            // The same weights with candle's GELU, the tanh approximation: its transcripts must be
            // candle's, token for token.
            like_candle: WhisperConfig {
                approximate_gelu: true,
                ..config.clone()
            }
            .load(bytes, device)
            .map_err(|e| e.to_string())?,
            ours,
            words: WhisperText::from_bytes(
                &std::fs::read(source.join("tokenizer.json"))
                    .map_err(|e| format!("tokenizer.json can't be read: {e}"))?,
            )
            .map_err(|e| e.to_string())?,
            general: tokenizers::Tokenizer::from_file(source.join("tokenizer.json"))
                .map_err(|e| format!("tokenizer.json: {e}"))?,
        })
    }

    /// Prints the transcript of `samples` and how it compares; whether Helicon's model with
    /// candle's GELU wrote candle's tokens, or parted from them only where candle's probabilities
    /// for the two tokens were within [`PROBABILITY`] of each other (a tie either could break
    /// its way), and Helicon's text is the `tokenizers` crate's; and how long Helicon's model
    /// took.
    fn compare(
        &self,
        theirs: &mut Reference,
        samples: &[f32],
        language: Option<usize>,
        device: &Device,
    ) -> Result<(bool, std::time::Duration), String> {
        let started = std::time::Instant::now();
        let ours_tokens = self
            .ours
            .transcribe(samples, language, device)
            .map_err(|e| e.to_string())?;
        let took = started.elapsed();
        let theirs_tokens = theirs.transcribe(language.unwrap_or(0))?;
        let candle_like_tokens = self
            .like_candle
            .transcribe(samples, language, device)
            .map_err(|e| e.to_string())?;
        let text = self.words.text(&ours_tokens);
        let general_text = self
            .general
            .decode(&ours_tokens, true)
            .map_err(|e| format!("tokenizer.json: {e}"))?;
        let shared = ours_tokens
            .iter()
            .zip(&theirs_tokens)
            .take_while(|(a, b)| a == b)
            .count();
        let same = if candle_like_tokens == theirs_tokens {
            "candle's tokens with its GELU"
        } else {
            "OTHER TOKENS than candle's with its GELU"
        };
        let shown: String = text.chars().take(60).collect();
        println!(
            "    {} tokens, the first {shared} as candle's; {same}: {shown:?}",
            ours_tokens.len()
        );
        let mut tied = false;
        if candle_like_tokens != theirs_tokens {
            let parted = candle_like_tokens
                .iter()
                .zip(&theirs_tokens)
                .take_while(|(a, b)| a == b)
                .count();
            let show =
                |tokens: &[u32]| -> String { self.words.text(tokens).chars().take(80).collect() };
            // Where one transcript ended, its next token was the end.
            let next = |tokens: &[u32]| tokens.get(parted).copied().unwrap_or(END);
            let gap = theirs.gap(
                language.unwrap_or(0),
                theirs_tokens.get(..parted).unwrap_or_default(),
                next(&candle_like_tokens),
                next(&theirs_tokens),
            )?;
            tied = gap <= PROBABILITY;
            println!(
                "    with candle's GELU, parted from candle at token {parted}, where candle's probabilities for the two are {gap:.4} apart ({}): {:?}\n    candle: {:?}",
                if tied { "a tie" } else { "NOT a tie" },
                show(&candle_like_tokens),
                show(&theirs_tokens)
            );
        }
        Ok((
            (candle_like_tokens == theirs_tokens || tied) && text == general_text,
            took,
        ))
    }
}

/// OpenAI's mel filters: `mel_80.npy` or `mel_128.npy` from its `mel_filters.npz` (a zip;
/// `unzip` gives them).
fn openai_filters(path: &Path) -> Result<Vec<f32>, String> {
    let fail = |e: candle_core::Error| format!("{} can't be read: {e}", path.display());
    candle_core::Tensor::read_npy(path)
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(fail)
}

/// OpenAI's `log_mel_spectrogram` for the first 30 seconds, written plainly: each centred,
/// windowed frame's one-sided power by a direct transform in 64-bit floats, through `filters`,
/// the logarithm floored 8 below its highest value, shifted and scaled. Bands by frames.
fn plain_spectrogram(samples: &[f32], filters: &[f32]) -> Vec<f32> {
    let (window, hop, frames) = (mel::WINDOW, mel::HOP, mel::FRAMES);
    let bins = window / 2 + 1;
    let half = window / 2;
    let heard: Vec<f64> = samples
        .iter()
        .take(mel::SAMPLES)
        .map(|&s| f64::from(s))
        .collect();
    let sample = |i: usize| heard.get(i).copied().unwrap_or(0.0);
    // Centred: the start padded by reflection (sample 200 first, then 199 ... 1).
    let padded = |i: usize| {
        if i < half {
            sample(half - i)
        } else {
            sample(i - half)
        }
    };
    let tau = std::f64::consts::TAU;
    #[allow(clippy::cast_precision_loss, reason = "a few hundred")]
    let angle = |turn: usize| tau * turn as f64 / window as f64;
    let hann: Vec<f64> = (0..window).map(|n| 0.5 * (1.0 - angle(n).cos())).collect();
    let rows: Vec<&[f32]> = filters.chunks(bins).collect();
    let mut log: Vec<Vec<f64>> = vec![Vec::with_capacity(frames); rows.len()];
    for t in 0..frames {
        let frame: Vec<f64> = hann
            .iter()
            .enumerate()
            .map(|(n, w)| padded(t * hop + n) * w)
            .collect();
        let power: Vec<f64> = (0..bins)
            .map(|k| {
                let (re, im) = frame
                    .iter()
                    .enumerate()
                    .fold((0.0, 0.0), |(re, im), (n, x)| {
                        let phase = angle((n * k) % window);
                        (re + x * phase.cos(), im - x * phase.sin())
                    });
                re * re + im * im
            })
            .collect();
        for (row, out) in rows.iter().zip(log.iter_mut()) {
            let energy: f64 = row.iter().zip(&power).map(|(f, p)| f64::from(*f) * p).sum();
            out.push(energy.max(1.0e-10).log10());
        }
    }
    let floor = log
        .iter()
        .flatten()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        - 8.0;
    #[allow(
        clippy::cast_possible_truncation,
        reason = "back to the model's precision"
    )]
    log.iter()
        .flatten()
        .map(|&v| ((v.max(floor) + 4.0) / 4.0) as f32)
        .collect()
}

/// candle's Whisper from the publisher's files.
struct Reference {
    model: reference::model::Whisper,
    audio: Option<candle_core::Tensor>,
    /// The languages the model knows.
    languages: usize,
}

impl Reference {
    fn load(source: &Path, languages: usize) -> Result<Self, String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        let json = std::fs::read(source.join("config.json")).map_err(|e| e.to_string())?;
        let config: reference::Config = serde_json::from_slice(&json).map_err(|e| e.to_string())?;
        let device = candle_core::Device::Cpu;
        let weights = candle_core::safetensors::load(source.join("model.safetensors"), &device)
            .map_err(fail)?;
        let vb = candle_nn::VarBuilder::from_tensors(weights, candle_core::DType::F32, &device);
        let model = reference::model::Whisper::load(&vb, config).map_err(fail)?;
        Ok(Self {
            model,
            audio: None,
            languages,
        })
    }

    /// The encoder's output for a spectrogram (bands by frames), frame by frame; kept for
    /// [`Self::languages`].
    fn encode(&mut self, spectrogram: &[f32]) -> Result<Vec<f32>, String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        let frames = mel::FRAMES;
        let bands = spectrogram.len() / frames;
        let mel = candle_core::Tensor::from_slice(
            spectrogram,
            (1, bands, frames),
            &candle_core::Device::Cpu,
        )
        .map_err(fail)?;
        let audio = self.model.encoder.forward(&mel, true).map_err(fail)?;
        let values = audio
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(fail)?;
        self.audio = Some(audio);
        Ok(values)
    }

    /// The transcript's tokens for the audio last encoded, by the same greedy steps as
    /// Helicon's: from the start, language, transcribe and no-timestamps tokens, leaving out the
    /// same tokens, and each step run over every token so far (candle keeps only the audio's
    /// keys and values from the first step on).
    fn transcribe(&mut self, language: usize) -> Result<Vec<u32>, String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        let audio = self.audio.clone().ok_or("nothing encoded yet")?;
        let mut tokens = self.prompt(language);
        let prompt = tokens.len();
        for step in 0..LONGEST {
            let ids = candle_core::Tensor::new(tokens.as_slice(), &candle_core::Device::Cpu)
                .and_then(|t| t.unsqueeze(0))
                .map_err(fail)?;
            let hidden = self
                .model
                .decoder
                .forward(&ids, &audio, step == 0)
                .map_err(fail)?;
            let last = hidden.narrow(1, tokens.len() - 1, 1).map_err(fail)?;
            let scores = self
                .model
                .decoder
                .final_linear(&last)
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(fail)?;
            let next = scores
                .iter()
                .enumerate()
                .filter(|(id, _)| !barred(*id, step == 0))
                .max_by(|a, b| a.1.total_cmp(b.1))
                .and_then(|(id, _)| u32::try_from(id).ok())
                .unwrap_or(END);
            if next == END {
                break;
            }
            tokens.push(next);
        }
        Ok(tokens.split_off(prompt))
    }

    /// The tokens a transcript in `language` starts from.
    fn prompt(&self, language: usize) -> Vec<u32> {
        vec![
            START,
            FIRST_LANGUAGE + u32::try_from(language).unwrap_or(0),
            transcribe_token(self.languages),
            no_timestamps_token(self.languages),
        ]
    }

    /// How far apart candle's probabilities for `one` and `other` are as the next token of a
    /// transcript in `language` that has `written` so far, among the tokens it may take there,
    /// for the audio last encoded.
    fn gap(
        &mut self,
        language: usize,
        written: &[u32],
        one: u32,
        other: u32,
    ) -> Result<f32, String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        let audio = self.audio.clone().ok_or("nothing encoded yet")?;
        let mut tokens = self.prompt(language);
        tokens.extend_from_slice(written);
        let ids = candle_core::Tensor::new(tokens.as_slice(), &candle_core::Device::Cpu)
            .and_then(|t| t.unsqueeze(0))
            .map_err(fail)?;
        let hidden = self
            .model
            .decoder
            .forward(&ids, &audio, true)
            .map_err(fail)?;
        let scores = hidden
            .narrow(1, tokens.len() - 1, 1)
            .and_then(|t| self.model.decoder.final_linear(&t))
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(fail)?;
        let first = written.is_empty();
        let most = scores
            .iter()
            .enumerate()
            .filter(|(id, _)| !barred(*id, first))
            .map(|(_, s)| *s)
            .fold(f32::NEG_INFINITY, f32::max);
        let total: f32 = scores
            .iter()
            .enumerate()
            .filter(|(id, _)| !barred(*id, first))
            .map(|(_, s)| (s - most).exp())
            .sum();
        let probability = |token: u32| {
            usize::try_from(token)
                .ok()
                .filter(|&id| !barred(id, first))
                .and_then(|id| scores.get(id))
                .map_or(0.0, |s| (s - most).exp() / total)
        };
        Ok((probability(one) - probability(other)).abs())
    }

    /// Each language's probability after the start token, for the audio last encoded.
    fn languages(&mut self) -> Result<Vec<f32>, String> {
        let fail = |e: candle_core::Error| format!("the reference failed: {e}");
        let audio = self.audio.as_ref().ok_or("nothing encoded yet")?;
        let start =
            candle_core::Tensor::new(&[[START]], &candle_core::Device::Cpu).map_err(fail)?;
        let hidden = self
            .model
            .decoder
            .forward(&start, audio, true)
            .map_err(fail)?;
        let logits = self.model.decoder.final_linear(&hidden).map_err(fail)?;
        let all = logits
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(fail)?;
        let first = FIRST_LANGUAGE as usize;
        let scores = all
            .get(first..first + self.languages)
            .ok_or("the reference gave too few scores")?;
        let most = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f32> = scores.iter().map(|s| (s - most).exp()).collect();
        let total: f32 = exp.iter().sum();
        Ok(exp.iter().map(|e| e / total).collect())
    }
}

/// Whether Helicon's encoder and language probabilities with Whisper's exact GELU must agree
/// with candle's, which uses the tanh approximation, as closely as the build with candle's GELU
/// must. In tiny's 4 layers the two GELUs part only slightly; through turbo's 32 they part far
/// more on some frames (to a cosine of 0.06 on a pure tone) and move a language's probability by
/// up to 0.05, so there the build with candle's GELU is what's held to it. The exact build must
/// still find the same most likely language.
fn exact_gelu_close(preset: &str) -> bool {
    preset == "whisper-tiny"
}

/// Whether a transcript may not take token `id`, as Helicon's decoder leaves it out: special
/// tokens but the end, Whisper's non-speech tokens, and at the `first` step a lone space and the
/// end.
fn barred(id: usize, first: bool) -> bool {
    let id = u32::try_from(id).unwrap_or(u32::MAX);
    id > END || NON_SPEECH.contains(&id) || (first && (id == BLANK || id == END))
}

/// The mean and the lowest cosine between two encoders' frames, each `width` wide.
fn frames_agree(a: &[f32], b: &[f32], width: usize) -> (f32, f32) {
    let frames: Vec<f32> = a
        .chunks(width)
        .zip(b.chunks(width))
        .map(|(x, y)| cosine(x, y))
        .collect();
    let worst = frames.iter().copied().fold(f32::INFINITY, f32::min);
    #[allow(clippy::cast_precision_loss, reason = "1,500 frames")]
    let mean = frames.iter().sum::<f32>() / frames.len().max(1) as f32;
    (mean, worst)
}

/// The most likely of `codes` and its probability.
fn top(probabilities: &[f32], codes: &[&'static str]) -> (&'static str, f32) {
    probabilities
        .iter()
        .zip(codes.iter().copied())
        .max_by(|a, b| a.0.total_cmp(b.0))
        .map_or(("none", 0.0), |(p, code)| (code, *p))
}

fn to_vec<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>, String> {
    t.into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("{e:?}"))
}

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return f32::INFINITY;
    }
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// How alike two vectors are, whatever their lengths: 1 when they point the same way.
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let length = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (length(a) * length(b)).max(1.0e-12)
}

/// Prints the timestamped segments of each recording (16 kHz mono WAV), read by the converted
/// `file` of the preset `name` with the `tokenizer.json` in `source` on `device`, and how long
/// it took.
pub fn segments(
    name: &str,
    source: &Path,
    file: &Path,
    recordings: &[PathBuf],
    device: &Device,
) -> Result<(), String> {
    let config = preset(name).ok_or_else(|| format!("no Whisper preset called {name:?}"))?;
    let read = |path: &Path| {
        std::fs::read(path).map_err(|e| format!("{} can't be read: {e}", path.display()))
    };
    let model = config
        .load(read(file)?, device)
        .map_err(|e| e.to_string())?;
    let words = WhisperText::from_bytes(&read(&source.join("tokenizer.json"))?)
        .map_err(|e| e.to_string())?;
    for path in recordings {
        let samples = voice::wav(path)?;
        let started = std::time::Instant::now();
        let found = model
            .segments(&samples, None, device)
            .map_err(|e| e.to_string())?;
        #[allow(clippy::cast_precision_loss, reason = "seconds of audio")]
        let seconds = samples.len() as f64 / 16_000.0;
        println!(
            "{}: {seconds:.1} s read in {:.1} s",
            path.display(),
            started.elapsed().as_secs_f64()
        );
        for segment in found {
            println!(
                "  {:7.2} {:7.2}  {}",
                segment.start,
                segment.end,
                words.text(&segment.tokens)
            );
        }
    }
    Ok(())
}
