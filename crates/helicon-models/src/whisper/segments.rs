//! Timestamped speech to text over a whole recording, as OpenAI's own decoding does it at
//! temperature 0: each 30-second window is decoded with timestamps, cut into segments at its
//! timestamp pairs, and the next window starts where the last full segment ended. A window whose
//! no-speech token is likely and whose text is unlikely is skipped.

use burn::tensor::activation::softmax;
use burn::tensor::{Device, Int, Tensor, TensorData};

use super::{END, FIRST_LANGUAGE, NON_SPEECH, START, Whisper, mel, most_likely};
use crate::Error;

/// Seconds between two timestamp tokens.
pub const TIMESTAMP_STEP: f32 = 0.02;

/// Spectrogram frames a timestamp step spans.
const FRAMES_PER_STEP: usize = 2;

/// The latest the first timestamp may be, in steps: one second.
const FIRST_LATEST: u32 = 50;

/// A window is skipped when its no-speech token is more likely than this…
const NO_SPEECH: f32 = 0.6;

/// …and its text's mean log probability is under this, as OpenAI's defaults have it.
const UNLIKELY: f32 = -1.0;

/// A stretch of speech: when it starts and ends, in seconds from the start of the recording, and
/// its text's tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    /// When it starts, in seconds.
    pub start: f32,
    /// When it ends, in seconds.
    pub end: f32,
    /// Its text's tokens, without timestamps.
    pub tokens: Vec<u32>,
}

/// The token of the first timestamp (0.00 s) in a model that knows `languages`: the task tokens
/// follow the languages, and the timestamps follow the task tokens.
#[allow(
    clippy::cast_possible_truncation,
    reason = "a model knows about a hundred languages"
)]
pub const fn first_timestamp(languages: usize) -> u32 {
    FIRST_LANGUAGE + languages as u32 + 6
}

/// The no-speech token in a model that knows `languages`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "a model knows about a hundred languages"
)]
pub const fn no_speech_token(languages: usize) -> u32 {
    FIRST_LANGUAGE + languages as u32 + 4
}

/// The token to write next, from `scores` over the whole vocabulary after `written` (the tokens
/// of this window so far, without the prompt), by OpenAI's rules: no non-speech or special token
/// but the end and timestamps; at the first step neither a space alone nor the end, and only a
/// timestamp no later than a second; timestamps in pairs that never go back; and a timestamp
/// whenever all of them together are more likely than any one text token. (OpenAI also leaves
/// out a space alone and the end at the first step; only timestamps are allowed there anyway.) Gives the token and
/// its log probability among those allowed.
pub fn next_token(scores: &[f32], written: &[u32], timestamps: u32) -> (u32, f32) {
    let allowed = allowed(scores.len(), written, timestamps);
    let mut scores: Vec<f32> = scores
        .iter()
        .zip(&allowed)
        .map(|(&s, &ok)| if ok { s } else { f32::NEG_INFINITY })
        .collect();
    let first = timestamps as usize;
    let log = log_softmax(&scores);
    let (text_log, time_log) = log.split_at(first.min(log.len()));
    let best_text = text_log.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if log_sum_exp(time_log) > best_text {
        scores
            .iter_mut()
            .take(first)
            .for_each(|s| *s = f32::NEG_INFINITY);
    }
    let token = most_likely(&scores);
    let chosen = log_softmax(&scores)
        .get(token)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);
    (u32::try_from(token).unwrap_or(END), chosen)
}

/// Which of `vocab` tokens may come next after `written`.
fn allowed(vocab: usize, written: &[u32], timestamps: u32) -> Vec<bool> {
    let is_time = |t: u32| t >= timestamps;
    let last = written.last().copied();
    let last_was_time = last.is_some_and(is_time);
    // Before any token, the "one before" counts as a timestamp, as in OpenAI's rules.
    let before_was_time =
        written.len() < 2 || written.iter().rev().nth(1).copied().is_some_and(is_time);
    let latest = written.iter().rev().copied().find(|&t| is_time(t));
    // Timestamps never go back; after a lone one (closing a segment), the next may repeat it to
    // open the next segment.
    let earliest = match latest {
        Some(t) if last_was_time && !before_was_time => t,
        Some(t) => t + 1,
        None => timestamps,
    };
    (0..vocab)
        .map(|id| {
            let id = u32::try_from(id).unwrap_or(u32::MAX);
            let ordinary = id < END && !NON_SPEECH.contains(&id);
            let time = is_time(id);
            if written.is_empty() {
                return time && id <= timestamps + FIRST_LATEST;
            }
            if last_was_time && before_was_time && time {
                return false;
            }
            if last_was_time && !before_was_time && !time && id != END {
                return false;
            }
            (ordinary || id == END || time) && (!time || id >= earliest)
        })
        .collect()
}

fn log_softmax(scores: &[f32]) -> Vec<f32> {
    let total = log_sum_exp(scores);
    scores.iter().map(|s| s - total).collect()
}

fn log_sum_exp(values: &[f32]) -> f32 {
    let most = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if most == f32::NEG_INFINITY {
        return most;
    }
    most + values.iter().map(|v| (v - most).exp()).sum::<f32>().ln()
}

/// What one window's tokens give: its segments, `offset` seconds into the recording, and how
/// many spectrogram frames to move on, out of the `frames` the window holds. A timestamp past
/// the window's audio, as the model can write in the last, shorter window, is taken as its end.
pub fn cut(tokens: &[u32], timestamps: u32, offset: f32, frames: usize) -> (Vec<Segment>, usize) {
    let is_time = |t: &u32| *t >= timestamps;
    #[allow(clippy::cast_precision_loss, reason = "at most 3,000 frames")]
    let audio_end = offset + frames as f32 / 100.0;
    #[allow(clippy::cast_precision_loss, reason = "at most 1,500 steps")]
    let seconds = |t: u32| (offset + (t - timestamps) as f32 * TIMESTAMP_STEP).min(audio_end);
    let text = |part: &[u32]| {
        part.iter()
            .copied()
            .filter(|t| !is_time(t))
            .collect::<Vec<u32>>()
    };
    // Where one segment's closing timestamp meets the next one's opening timestamp.
    let meets: Vec<usize> = (1..tokens.len())
        .filter(|&i| tokens.get(i - 1).is_some_and(is_time) && tokens.get(i).is_some_and(is_time))
        .collect();
    let ends_alone = tokens.len() >= 2
        && tokens.last().is_some_and(is_time)
        && !tokens.iter().rev().nth(1).is_some_and(is_time);
    if meets.is_empty() {
        let mut end = audio_end;
        if let Some(&last) = tokens.iter().rev().find(|t| is_time(t))
            && last != timestamps
        {
            end = seconds(last);
        }
        let words = text(tokens);
        let segments = if words.is_empty() {
            Vec::new()
        } else {
            vec![Segment {
                start: offset,
                end,
                tokens: words,
            }]
        };
        return (segments, frames);
    }
    let mut cuts = meets.clone();
    if ends_alone {
        cuts.push(tokens.len());
    }
    let mut segments = Vec::new();
    let mut from = 0;
    for &to in &cuts {
        let part = tokens.get(from..to).unwrap_or_default();
        if let (Some(&open), Some(&close)) = (part.first(), part.last())
            && is_time(&open)
            && is_time(&close)
        {
            let words = text(part);
            if !words.is_empty() {
                segments.push(Segment {
                    start: seconds(open),
                    end: seconds(close),
                    tokens: words,
                });
            }
        }
        from = to;
    }
    let advance = if ends_alone {
        frames
    } else {
        // The next window starts at the last full segment's closing timestamp.
        let close = meets
            .last()
            .and_then(|&i| tokens.get(i - 1))
            .map_or(timestamps, |&t| t);
        ((close - timestamps) as usize * FRAMES_PER_STEP).clamp(1, frames)
    };
    (segments, advance)
}

impl Whisper {
    /// The timestamped segments of everything said in `samples` (16 kHz, from -1 to 1, of any
    /// length), in `language` (its place in [`Whisper::language_codes`]) or else the most
    /// likely one, found in the first window.
    ///
    /// # Errors
    ///
    /// The scores can't be read back from the device.
    pub fn segments(
        &self,
        samples: &[f32],
        language: Option<usize>,
        device: &Device,
    ) -> Result<Vec<Segment>, Error> {
        let front = mel::Front::new(self.mel_bands, device);
        let total = samples.len() / mel::HOP;
        let mut language = language;
        let mut seek = 0;
        let mut found = Vec::new();
        while seek < total {
            let window = samples.get(seek * mel::HOP..).unwrap_or_default();
            let frames = (total - seek).min(mel::FRAMES);
            let audio = self.encode(front.spectrogram(window, device));
            let chosen = match language {
                Some(chosen) => chosen,
                None => most_likely(&self.languages_of(audio.clone(), device)?),
            };
            language = Some(chosen);
            let (tokens, no_speech, mean_log) = self.decode_timestamped(audio, chosen, device)?;
            #[allow(clippy::cast_precision_loss, reason = "spectrogram frames")]
            let offset = seek as f32 / 100.0;
            if no_speech > NO_SPEECH && mean_log < UNLIKELY {
                seek += frames;
                continue;
            }
            let (segments, advance) = cut(&tokens, first_timestamp(self.languages), offset, frames);
            found.extend(segments);
            seek += advance;
        }
        Ok(found)
    }

    /// One window's tokens with timestamps, after the start, language and transcribe tokens;
    /// the no-speech token's probability at the start; and the tokens' mean log probability.
    fn decode_timestamped(
        &self,
        audio: Tensor<3>,
        language: usize,
        device: &Device,
    ) -> Result<(Vec<u32>, f32, f32), Error> {
        let read = |t: Tensor<2>| {
            t.into_data()
                .try_to_vec::<f32>()
                .map_err(|e| Error::Output(format!("{e:?}")))
        };
        let language = FIRST_LANGUAGE + u32::try_from(language).unwrap_or(0);
        let prompt = [START, language, super::transcribe_token(self.languages)];
        let timestamps = first_timestamp(self.languages);
        let table = self.decoder.embed_tokens.weight.val().transpose();
        let [width, vocab] = table.dims();
        let room = self
            .text_positions
            .saturating_sub(prompt.len())
            .min(super::LONGEST);
        let mut cache = self.start_decoding(audio);
        let mut unread: Vec<u32> = prompt.to_vec();
        let mut written: Vec<u32> = Vec::new();
        let mut no_speech = 0.0;
        let mut total_log = 0.0;
        for step in 0..room {
            let count = unread.len();
            let ids: Vec<i64> = unread.iter().map(|&t| i64::from(t)).collect();
            let ids = Tensor::<2, Int>::from_data(TensorData::new(ids, [1, count]), device);
            let hidden = self.decode_next(ids, &mut cache);
            if step == 0 {
                let at_start = hidden.clone().narrow(1, 0, 1).reshape([1, width]);
                let probabilities = read(softmax(at_start.matmul(table.clone()), 1))?;
                no_speech = probabilities
                    .get(no_speech_token(self.languages) as usize)
                    .copied()
                    .unwrap_or(0.0);
            }
            let last = hidden.narrow(1, count - 1, 1).reshape([1, width]);
            let scores = read(last.matmul(table.clone()))?;
            let (next, log) = next_token(
                scores.get(..vocab).unwrap_or_default(),
                &written,
                timestamps,
            );
            total_log += log;
            if next == END {
                break;
            }
            written.push(next);
            unread = vec![next];
        }
        #[allow(clippy::cast_precision_loss, reason = "at most 224 tokens")]
        let mean = total_log / (written.len() + 1) as f32;
        Ok((written, no_speech, mean))
    }
}

#[cfg(test)]
mod tests;
