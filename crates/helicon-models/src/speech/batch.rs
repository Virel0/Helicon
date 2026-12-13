//! Lines laid out side by side for the talker to read, as the publisher's fine-tuning lays them
//! out (`finetuning/dataset.py`, `collate_fn`).
//!
//! Each position holds two tokens, one from the text and one from the codec, whose embeddings
//! are added. A line of `n` prompt ids (the first three being `<|im_start|>assistant\n`) and
//! `f` frames takes `8 + n + f` positions:
//!
//! | Positions | Text | Codec |
//! |---|---|---|
//! | 0–2 | the prompt's first three ids | nothing |
//! | 3–6 | text padding | no thinking, thinking starts, thinking ends, the speaker's vector |
//! | 7 | text starts | codec padding |
//! | 8 to `n + 4` | the rest of the prompt | codec padding |
//! | `n + 5` | text ends | codec padding |
//! | `n + 6` | text padding | codec starts |
//! | `n + 7` to `n + 6 + f` | text padding | each frame's first code, with its other 15 codes' embeddings added |
//! | `n + 7 + f` | text padding | codec ends |
//!
//! The talker learns each position's next first code: frame `k`'s from the position before it,
//! and the end from the last frame's. Shorter lines are padded at the end, where causal
//! attention keeps the padding out of what the line's own positions read.

use crate::Error;

use super::{GROUPS, SpeechConfig};

/// Positions before the prompt's text: its first three ids, then the codec's thinking tokens and
/// the speaker.
const PREFIX: usize = 8;

/// Where the speaker's vector goes.
const SPEAKER: usize = 6;

/// A line to read: its prompt's ids and its frames' codes.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    /// The prompt's ids: `<|im_start|>assistant\n` and the text's own (`Bpe::ids`).
    pub ids: Vec<u32>,
    /// Each frame's codes, one from each codebook.
    pub codes: Vec<[u32; GROUPS]>,
}

/// Lines laid out side by side, ready for [`super::Speech::read`].
#[derive(Debug, Clone, PartialEq)]
pub struct Batch {
    /// Lines.
    pub rows: usize,
    /// Positions in each, the longest line's.
    pub length: usize,
    /// The text channel's id at each position.
    pub(crate) text: Vec<i64>,
    /// 1 where the text channel is read.
    pub(crate) text_on: Vec<f32>,
    /// The codec channel's id at each position.
    pub(crate) codec: Vec<i64>,
    /// 1 where the codec channel is read.
    pub(crate) codec_on: Vec<f32>,
    /// 1 where the speaker's vector goes.
    pub(crate) speaker_on: Vec<f32>,
    /// Codebooks 1 to 15's codes at each position, codebook by codebook.
    pub(crate) residual: Vec<Vec<i64>>,
    /// 1 at each frame.
    pub(crate) frame_on: Vec<f32>,
    /// The first code each position should be followed by, or 0.
    pub(crate) next: Vec<i64>,
    /// 1 where a position has a next code to learn.
    pub(crate) next_on: Vec<f32>,
    /// For each frame, in order, the position before it (row by row).
    pub(crate) before: Vec<i64>,
    /// Each frame's codes, in the same order, codebook by codebook.
    pub(crate) frames: Vec<Vec<i64>>,
}

impl Batch {
    /// `lines` laid out for a model of shape `config`.
    ///
    /// # Errors
    ///
    /// No lines; a line with fewer than three prompt ids or no frames; an id or a code the
    /// model has no embedding for.
    pub fn new(config: &SpeechConfig, lines: &[Line]) -> Result<Self, Error> {
        let mut length = 0;
        for line in lines {
            check(config, line)?;
            length = length.max(PREFIX + line.ids.len() + line.codes.len());
        }
        if lines.is_empty() {
            return Err(Error::Input("no lines to lay out".to_owned()));
        }
        let rows = lines.len();
        let cells = rows * length;
        let mut batch = Self {
            rows,
            length,
            text: vec![0; cells],
            text_on: vec![0.0; cells],
            codec: vec![0; cells],
            codec_on: vec![0.0; cells],
            speaker_on: vec![0.0; cells],
            residual: vec![vec![0; cells]; GROUPS - 1],
            frame_on: vec![0.0; cells],
            next: vec![0; cells],
            next_on: vec![0.0; cells],
            before: Vec::new(),
            frames: vec![Vec::new(); GROUPS],
        };
        for (row, line) in lines.iter().enumerate() {
            batch.lay(config, row, line);
        }
        Ok(batch)
    }

    /// Lays `line` out in `row`.
    fn lay(&mut self, config: &SpeechConfig, row: usize, line: &Line) {
        let s = &config.specials;
        let n = line.ids.len();
        let f = line.codes.len();
        let at = |p: usize| row * self.length + p;
        let set = |v: &mut Vec<i64>, p: usize, id: u32| {
            if let Some(cell) = v.get_mut(at(p)) {
                *cell = i64::from(id);
            }
        };
        let on = |v: &mut Vec<f32>, p: usize| {
            if let Some(cell) = v.get_mut(at(p)) {
                *cell = 1.0;
            }
        };
        let mut text = line.ids.iter().copied();
        for p in 0..PREFIX + n + f {
            let id = match p {
                0..3 => text.next().unwrap_or(0),
                3..7 => s.text_pad,
                7 => s.text_start,
                _ if p < n + PREFIX - 3 => text.next().unwrap_or(0),
                _ if p == n + PREFIX - 3 => s.text_end,
                _ => s.text_pad,
            };
            set(&mut self.text, p, id);
            on(&mut self.text_on, p);
        }
        let frame = n + PREFIX - 1;
        for p in 3..PREFIX + n + f {
            let id = match p {
                3 => s.no_thinking,
                4 => s.thinking_start,
                5 => s.thinking_end,
                SPEAKER => 0,
                _ if p < frame - 1 => s.codec_pad,
                _ if p == frame - 1 => s.codec_start,
                _ if p < frame + f => line.codes.get(p - frame).map_or(0, |c| c[0]),
                _ => s.codec_end,
            };
            set(&mut self.codec, p, id);
            if p == SPEAKER {
                on(&mut self.speaker_on, p);
            } else {
                on(&mut self.codec_on, p);
            }
        }
        for (k, codes) in line.codes.iter().enumerate() {
            let p = frame + k;
            for (group, &code) in codes.iter().enumerate().skip(1) {
                if let Some(v) = self.residual.get_mut(group - 1) {
                    set(v, p, code);
                }
            }
            on(&mut self.frame_on, p);
            set(&mut self.next, p - 1, codes[0]);
            on(&mut self.next_on, p - 1);
            #[allow(clippy::cast_possible_wrap, reason = "positions number thousands")]
            self.before.push((at(p) - 1) as i64);
            for (group, &code) in codes.iter().enumerate() {
                if let Some(v) = self.frames.get_mut(group) {
                    v.push(i64::from(code));
                }
            }
        }
        set(&mut self.next, frame + f - 1, s.codec_end);
        on(&mut self.next_on, frame + f - 1);
    }

    /// Frames in the batch.
    pub fn frames(&self) -> usize {
        self.before.len()
    }

    /// Where `row`'s codec starts: the position whose next code is its first frame's.
    pub fn codec_start(&self, row: usize, ids: usize) -> usize {
        row * self.length + PREFIX + ids - 2
    }
}

/// Whether `line` can be laid out for a model of shape `config`.
fn check(config: &SpeechConfig, line: &Line) -> Result<(), Error> {
    if line.ids.len() < 3 || line.codes.is_empty() {
        return Err(Error::Input(format!(
            "a line needs at least 3 prompt ids and a frame; this one has {} and {}",
            line.ids.len(),
            line.codes.len()
        )));
    }
    let text_vocab = config.text_vocab;
    if let Some(id) = line.ids.iter().find(|&&id| id as usize >= text_vocab) {
        return Err(Error::Input(format!(
            "id {id} is past the {text_vocab} the model reads"
        )));
    }
    let codes = config.code_vocab;
    if let Some(code) = line.codes.iter().flatten().find(|&&c| c as usize >= codes) {
        return Err(Error::Input(format!(
            "code {code} is past the {codes} each codebook has"
        )));
    }
    Ok(())
}
