//! Beam search, as the publishers' `generate` runs it for these models (Hugging Face
//! transformers' beam search with its defaults: a length penalty of 1 and its heuristic for
//! stopping early). Each step scores every token after each of the beams kept, keeps the best
//! twice as many continuations, sets aside those that end as finished translations, scored by
//! their total log-probability divided by their length, and carries the best that don't end on
//! as the next beams. It stops when no beam left could beat the worst of the finished ones, or
//! at the longest translation allowed, where every beam ends. m2m100's config also asks it to
//! stop as soon as there are as many finished translations as beams (`early_stopping`), and
//! OPUS-MT's to write only the end token at the longest.

use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Int, Tensor, TensorData};

use super::{Family, Translator, ids_tensor};
use crate::Error;

/// A score no translation reaches: a slot not yet filled, or a continuation not to follow.
const NEVER: f32 = -1.0e9;

/// How to search for a translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Search {
    /// The beams kept at each step; 1 is greedy decoding.
    pub beams: usize,
    /// The most tokens written, the end token included.
    pub longest: usize,
}

/// A sequence of tokens and its score.
#[derive(Debug, Clone)]
struct Scored {
    tokens: Vec<u32>,
    score: f32,
}

/// One continuation: a beam, the token after it and their total log-probability.
#[derive(Debug, Clone, Copy)]
struct Continuation {
    beam: usize,
    token: u32,
    score: f32,
}

impl Translator {
    /// The tokens of the translation of `source` (as [`super::text::Text::source_ids`] gives
    /// them) by beam search, as described above, never writing padding (for OPUS-MT). The
    /// tokens given back are the translation's alone, without the token it started from or
    /// the end.
    ///
    /// # Errors
    ///
    /// `source` is empty or longer than the encoder reads, `search` keeps no beams, or the
    /// scores can't be read back from the device.
    pub fn translate_beams(
        &self,
        source: &[u32],
        search: Search,
        device: &Device,
    ) -> Result<Vec<u32>, Error> {
        self.beam_search(source, None, search, device)
    }

    /// The tokens of the translation of `source` into the language whose token is `language`,
    /// as [`super::languages::ManyText`] gives both, by beam search as
    /// [`Self::translate_beams`] does, every beam's first token being `language`'s (with a
    /// log-probability of 0). The tokens given back are the translation's alone, without the
    /// language's token.
    ///
    /// # Errors
    ///
    /// As [`Self::translate_beams`].
    pub fn translate_beams_into(
        &self,
        source: &[u32],
        language: u32,
        search: Search,
        device: &Device,
    ) -> Result<Vec<u32>, Error> {
        let mut written = self.beam_search(source, Some(language), search, device)?;
        if !written.is_empty() {
            written.remove(0);
        }
        Ok(written)
    }

    /// Beam search, every beam's first token being `first` if it's given.
    fn beam_search(
        &self,
        source: &[u32],
        first: Option<u32>,
        search: Search,
        device: &Device,
    ) -> Result<Vec<u32>, Error> {
        self.check_source(source)?;
        let beams = search.beams;
        if beams == 0 {
            return Err(Error::Input("a search keeps at least one beam".to_owned()));
        }
        // The longest sequence the decoder reads, the token it starts from included.
        let longest = 1 + search.longest.min(self.positions.saturating_sub(1));
        let encoded = self.encode(ids_tensor(source, device));
        let mut cache = self.start_decoding(encoded.repeat_dim(0, beams));
        let mut running: Vec<Scored> = (0..beams)
            .map(|beam| Scored {
                tokens: Vec::new(),
                score: if beam == 0 { 0.0 } else { NEVER },
            })
            .collect();
        // The best finished translations so far, best first; slots not yet filled score NEVER.
        let mut finished: Vec<Option<Scored>> = vec![None; beams];
        let mut can_improve = true;
        let mut read = 1;
        loop {
            let last: Vec<u32> = running
                .iter()
                .map(|beam| beam.tokens.last().copied().unwrap_or(self.start()))
                .collect();
            let hidden = self.decode_next(column(&last, device), &mut cache);
            let forced = first.filter(|_| read == 1);
            let rows = self.log_probabilities(hidden, read + 1 == longest, forced)?;
            let vocab = rows.len() / beams;
            let previous = std::mem::take(&mut running);
            let kept = best_continuations(&rows, &previous, vocab, 2 * beams);
            let (end, at_longest) = (self.end, read + 1 >= longest);
            let ends = move |c: &Continuation| c.token == end || at_longest;
            let sequence = |c: &Continuation| {
                let mut tokens = previous
                    .get(c.beam)
                    .map(|b| b.tokens.clone())
                    .unwrap_or_default();
                tokens.push(c.token);
                tokens
            };
            // The best continuations that don't end carry on; those that end are kept only if
            // they're among the best `beams` and could still improve on what's finished.
            #[allow(
                clippy::cast_precision_loss,
                reason = "a translation is a few hundred tokens"
            )]
            let length = read as f32;
            let mut candidates: Vec<Option<Scored>> = finished.clone();
            for c in kept.iter().take(beams).filter(|c| ends(c)) {
                if can_improve {
                    candidates.push(Some(Scored {
                        tokens: sequence(c),
                        score: c.score / length,
                    }));
                }
            }
            finished = best_slots(candidates, beams);
            let mut carried: Vec<(f32, usize)> = kept
                .iter()
                .enumerate()
                .map(|(at, c)| (if ends(c) { c.score + NEVER } else { c.score }, at))
                .collect();
            carried.sort_by(|a, b| b.0.total_cmp(&a.0));
            carried.truncate(beams);
            let order: Vec<i64> = carried
                .iter()
                .filter_map(|&(_, at)| kept.get(at))
                .map(|c| i64::try_from(c.beam).unwrap_or(0))
                .collect();
            running = carried
                .iter()
                .filter_map(|&(score, at)| {
                    kept.get(at).map(|c| Scored {
                        tokens: sequence(c),
                        score,
                    })
                })
                .collect();
            cache.reorder(Tensor::<1, Int>::from_data(
                TensorData::new(order, [running.len()]),
                device,
            ));
            read += 1;
            let best_running = running.first().map_or(NEVER, |b| b.score);
            #[allow(
                clippy::cast_precision_loss,
                reason = "a translation is a few hundred tokens"
            )]
            let best_possible = best_running / (read - 1) as f32;
            can_improve = can_improve && best_possible > worst(&finished);
            let full = self.family == Family::M2m100 && finished.iter().all(Option::is_some);
            if !can_improve || full || kept.iter().all(ends) {
                break;
            }
        }
        let best = finished
            .into_iter()
            .flatten()
            .next()
            .map(|s| s.tokens)
            .unwrap_or_default();
        Ok(best.into_iter().filter(|&t| t != self.end).collect())
    }

    /// The log-probability of every token after each beam's decoder output `hidden`
    /// (`[beams, 1, width]`), flattened beam by beam, as the publishers' configs ask. For
    /// OPUS-MT: padding never, only the end at the last step, then normalised again. When the
    /// token is `forced`, it alone, with a log-probability of 0.
    fn log_probabilities(
        &self,
        hidden: Tensor<3>,
        last_step: bool,
        forced: Option<u32>,
    ) -> Result<Vec<f32>, Error> {
        let scores = self.scores(hidden);
        let [beams, _, vocab] = scores.dims();
        let mut rows = log_softmax(scores.reshape([beams, vocab]), 1)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| Error::Output(format!("{e:?}")))?;
        for row in rows.chunks_mut(vocab.max(1)) {
            if let Some(token) = forced {
                for (id, value) in row.iter_mut().enumerate() {
                    let id = u32::try_from(id).unwrap_or(u32::MAX);
                    *value = if id == token { 0.0 } else { f32::NEG_INFINITY };
                }
            } else if self.family == Family::Marian {
                for (id, value) in row.iter_mut().enumerate() {
                    let id = u32::try_from(id).unwrap_or(u32::MAX);
                    if id == self.pad || (last_step && id != self.end) {
                        *value = f32::NEG_INFINITY;
                    }
                }
                renormalize(row);
            }
        }
        Ok(rows)
    }
}

/// `row` made log-probabilities again: each minus the log of the sum of their exponentials.
fn renormalize(row: &mut [f32]) {
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !top.is_finite() {
        return;
    }
    let total: f32 = row.iter().map(|v| (v - top).exp()).sum();
    let shift = top + total.ln();
    for value in row.iter_mut() {
        *value -= shift;
    }
}

/// The `count` best continuations of `running`, scored by each beam's score plus the token's
/// log-probability in `rows`, best first.
fn best_continuations(
    rows: &[f32],
    running: &[Scored],
    vocab: usize,
    count: usize,
) -> Vec<Continuation> {
    let mut best: Vec<Continuation> = Vec::with_capacity(count + 1);
    for (beam, row) in rows.chunks(vocab.max(1)).enumerate() {
        let base = running.get(beam).map_or(NEVER, |b| b.score);
        for (token, &value) in row.iter().enumerate() {
            let score = base + value;
            if best.len() == count && best.last().is_some_and(|worst| score <= worst.score) {
                continue;
            }
            let at = best.partition_point(|c| c.score >= score);
            best.insert(
                at,
                Continuation {
                    beam,
                    token: u32::try_from(token).unwrap_or(u32::MAX),
                    score,
                },
            );
            best.truncate(count);
        }
    }
    best
}

/// The `count` best of `slots`, best first, empty slots last.
fn best_slots(mut slots: Vec<Option<Scored>>, count: usize) -> Vec<Option<Scored>> {
    slots.sort_by(|a, b| {
        let score = |s: &Option<Scored>| s.as_ref().map_or(NEVER, |s| s.score);
        score(b).total_cmp(&score(a))
    });
    slots.truncate(count);
    slots
}

/// The worst score among `slots`, an empty one scoring NEVER.
fn worst(slots: &[Option<Scored>]) -> f32 {
    slots
        .iter()
        .map(|slot| slot.as_ref().map_or(NEVER, |s| s.score))
        .fold(f32::INFINITY, f32::min)
}

/// One token per beam: `[beams, 1]`.
fn column(tokens: &[u32], device: &Device) -> Tensor<2, Int> {
    let values: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
    Tensor::from_data(TensorData::new(values, [tokens.len(), 1]), device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuations_are_the_best_scores_across_beams() {
        let running = [
            Scored {
                tokens: vec![],
                score: 0.0,
            },
            Scored {
                tokens: vec![],
                score: -1.0,
            },
        ];
        let rows = [-0.1, -2.0, -0.5, -0.2, -3.0, -0.3];
        let best = best_continuations(&rows, &running, 3, 3);
        let got: Vec<(usize, u32)> = best.iter().map(|c| (c.beam, c.token)).collect();
        assert_eq!(got, [(0, 0), (0, 2), (1, 0)]);
        assert!((best[2].score + 1.2).abs() < 1e-6);
    }

    #[test]
    fn renormalising_makes_probabilities_sum_to_one() {
        let mut row = [0.0_f32.ln(), 0.25_f32.ln(), 0.25_f32.ln()];
        renormalize(&mut row);
        assert!((row[1].exp() - 0.5).abs() < 1e-6 && row[0] == f32::NEG_INFINITY);
        let mut gone = [f32::NEG_INFINITY; 2];
        renormalize(&mut gone);
        assert!(gone.iter().all(|v| *v == f32::NEG_INFINITY));
    }

    #[test]
    fn the_best_slots_come_first_with_empty_ones_last() {
        let scored = |score| {
            Some(Scored {
                tokens: vec![],
                score,
            })
        };
        let slots = best_slots(vec![None, scored(-2.0), scored(-1.0), None], 3);
        let scores: Vec<Option<f32>> = slots.iter().map(|s| s.as_ref().map(|s| s.score)).collect();
        assert_eq!(scores, [Some(-1.0), Some(-2.0), None]);
    }
}
