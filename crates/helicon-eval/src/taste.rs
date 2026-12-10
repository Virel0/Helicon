//! How well a taste model ranks titles for people whose tastes are known: synthetic people,
//! as no real household's history may be used. Each likes a few topics of the training set's
//! invented titles (or one genre group broadly), starts titles mostly to their taste, finishes
//! or abandons them by how well each fits, sometimes likes one, and passes some suggestions by.
//! From that history each way of ranking orders the titles they haven't seen, and is scored by
//! how many of the first ten are to their taste, and by how often a title to their taste ranks
//! above one that isn't (AUC).
//!
//! The people are seeded, so every run makes the same ones. Settings are chosen on the
//! development people only; the test people, made from other seeds, are read once to report.
//! What this shows is that a model recovers a taste from noisy behaviour when tastes follow
//! the titles' topics. Real tastes are messier, so it can't say how good the picks will feel.

use std::path::Path;

use helicon_models::taste::{crowding, score};
use helicon_models::title_text;
use serde::Deserialize;

use crate::encoder::{Encoder, Role};

/// The history lengths measured: titles started (skips come on top, half as many).
const LENGTHS: [usize; 4] = [3, 10, 30, 100];
/// People made for each history length.
const PEOPLE: usize = 200;
/// The first ranks looked at, as many as "Featured for you" shows.
const FIRST: usize = 10;
/// A title fits a person's taste at least this well to count as to their taste.
const TO_TASTE: f64 = 0.6;

/// The training set as `helicon-teach collect` writes it; only its titles are read.
#[derive(Deserialize)]
struct File {
    titles: Vec<FileTitle>,
}

#[derive(Deserialize)]
struct FileTitle {
    id: String,
    name: String,
    #[serde(default)]
    genres: Vec<String>,
    #[serde(default)]
    keywords: Vec<String>,
    description: String,
}

/// A title: its vector, its genre group and its topic.
struct Title {
    vector: Vec<f32>,
    group: u32,
    topic: u32,
}

/// Which people are made.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// The people settings are chosen on.
    Development,
    /// The people reported on, read once.
    Test,
}

/// Ranks titles for synthetic people with each way, using `encoder`'s vectors of the titles
/// in `training_set` (kept in `vectors` when given, and read from it after the first run).
pub fn run(
    encoder: &str,
    folder: &Path,
    training_set: &Path,
    vectors: Option<&Path>,
    part: Part,
) -> Result<(), String> {
    let titles = read_titles(encoder, folder, training_set, vectors)?;
    println!("{} titles", titles.len());
    let crowds = crowds(&titles);
    let methods = [
        ("random", Method::Random),
        ("like the last one", Method::Last),
        ("centroid", Method::Centroid),
        ("neighbours, not crowding", Method::Neighbours),
        ("taste", Method::Taste),
    ];
    let first_seed = match part {
        Part::Development => 0,
        Part::Test => 1_000_000,
    };
    print!(
        "{:<44}",
        "first ten to their taste / AUC, by titles started"
    );
    for length in LENGTHS {
        print!("  {length:>13}");
    }
    println!();
    for (name, method) in methods {
        print!("{name:<44}");
        for (l, &length) in LENGTHS.iter().enumerate() {
            let seeds: Vec<u64> = (0..PEOPLE as u64)
                .map(|p| first_seed + (l as u64) * 10_000 + p)
                .collect();
            let (precision, auc) = measure(&titles, &crowds, &seeds, length, method)?;
            print!("  {precision:>5.3} / {auc:>5.3}");
        }
        println!();
    }
    Ok(())
}

/// The vectors of the titles in `training_set`, read from `vectors` when it exists, else
/// encoded and written there.
fn read_titles(
    encoder: &str,
    folder: &Path,
    training_set: &Path,
    vectors: Option<&Path>,
) -> Result<Vec<Title>, String> {
    let bytes = std::fs::read(training_set)
        .map_err(|e| format!("{} can't be read: {e}", training_set.display()))?;
    let file: File =
        serde_json::from_slice(&bytes).map_err(|e| format!("the training set: {e}"))?;
    let places = file
        .titles
        .iter()
        .map(|t| place(&t.id).ok_or_else(|| format!("{:?} isn't a training-set title id", t.id)))
        .collect::<Result<Vec<_>, _>>()?;
    let kept = vectors.and_then(|path| std::fs::read(path).ok());
    let encoded: Vec<Vec<f32>> = if let Some(kept) = kept {
        let (chunks, rest) = kept.as_chunks::<4>();
        if !rest.is_empty() {
            return Err("the kept vectors aren't whole numbers".to_owned());
        }
        let numbers: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
        let width = numbers.len() / file.titles.len().max(1);
        if width == 0 || width * file.titles.len() != numbers.len() {
            return Err("the kept vectors don't fit the training set".to_owned());
        }
        numbers.chunks(width).map(<[f32]>::to_vec).collect()
    } else {
        let encoder = Encoder::open(encoder, folder, burn::tensor::Device::flex())?;
        let texts: Vec<String> = file
            .titles
            .iter()
            .map(|t| title_text(&t.name, &t.genres, &t.keywords, &t.description))
            .collect();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let encoded = encoder.encode(&texts, Role::Passage)?;
        if let Some(path) = vectors {
            let bytes: Vec<u8> = encoded
                .iter()
                .flatten()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            std::fs::write(path, bytes)
                .map_err(|e| format!("{} can't be written: {e}", path.display()))?;
        }
        encoded
    };
    Ok(encoded
        .into_iter()
        .zip(places)
        .map(|(vector, (group, topic))| Title {
            vector,
            group,
            topic,
        })
        .collect())
}

/// The genre group and topic of a training-set title id such as `g03-t17-film-2`.
fn place(id: &str) -> Option<(u32, u32)> {
    let mut parts = id.split('-');
    let group: u32 = parts.next()?.strip_prefix('g')?.parse().ok()?;
    let topic: u32 = parts.next()?.strip_prefix('t')?.parse().ok()?;
    Some((group, group * 1000 + topic))
}

/// A way of ranking titles from someone's history.
#[derive(Clone, Copy)]
enum Method {
    /// In no order: what any way must beat.
    Random,
    /// By likeness to the last title they finished or liked.
    Last,
    /// By likeness to the mean of the titles they finished or liked.
    Centroid,
    /// By the taste's closeness to what they finished or liked, leaving out the library's
    /// crowding.
    Neighbours,
    /// By `helicon_models::taste`.
    Taste,
}

/// What a synthetic person did with a title.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Did {
    Liked,
    Finished,
    Abandoned,
    Skipped,
}

/// Mean first-ten precision and AUC over the people made from `seeds`.
fn measure(
    titles: &[Title],
    crowds: &[f32],
    seeds: &[u64],
    length: usize,
    method: Method,
) -> Result<(f64, f64), String> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let results: Vec<(f64, f64)> = std::thread::scope(|scope| {
        let handles: Vec<_> = seeds
            .chunks(seeds.len().div_ceil(threads).max(1))
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|&seed| one_person(titles, crowds, seed, length, method))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(std::thread::ScopedJoinHandle::join)
            .collect::<Result<Vec<_>, _>>()
    })
    .map_err(|_| "a thread failed".to_owned())?
    .into_iter()
    .flatten()
    .collect();
    let count = results.len().max(1) as f64;
    let (precision, auc) = results
        .iter()
        .fold((0.0, 0.0), |sum, r| (sum.0 + r.0, sum.1 + r.1));
    Ok((precision / count, auc / count))
}

/// One synthetic person's first-ten precision and AUC.
fn one_person(
    titles: &[Title],
    crowds: &[f32],
    seed: u64,
    length: usize,
    method: Method,
) -> (f64, f64) {
    let mut random = Random(seed);
    let fit = taste_of(titles, &mut random);
    let mut seen = vec![false; titles.len()];
    let mut history: Vec<(usize, Did)> = Vec::new();
    for _ in 0..length {
        let Some(title) = random.pick(titles.len(), |i| {
            if seen.get(i) == Some(&true) {
                0.0
            } else {
                fit.get(i).map_or(0.0, |f| f * f)
            }
        }) else {
            break;
        };
        if let Some(slot) = seen.get_mut(title) {
            *slot = true;
        }
        let fits = fit.get(title).copied().unwrap_or(0.0);
        let signal = if random.chance(fits) {
            if random.chance(0.4 * fits) {
                Did::Liked
            } else {
                Did::Finished
            }
        } else {
            Did::Abandoned
        };
        history.push((title, signal));
    }
    for _ in 0..length / 2 {
        let Some(title) = random.pick(titles.len(), |i| {
            if seen.get(i) == Some(&true) {
                0.0
            } else {
                1.0 - fit.get(i).copied().unwrap_or(0.0)
            }
        }) else {
            break;
        };
        if let Some(slot) = seen.get_mut(title) {
            *slot = true;
        }
        history.push((title, Did::Skipped));
    }
    let unseen: Vec<usize> = (0..titles.len())
        .filter(|&i| seen.get(i) == Some(&false))
        .collect();
    let scores = rank(titles, crowds, &history, &unseen, method, &mut random);
    let good: Vec<bool> = unseen
        .iter()
        .map(|&i| fit.get(i).is_some_and(|&f| f >= TO_TASTE))
        .collect();
    (first_precision(&scores, &good), auc(&scores, &good))
}

/// How well each title fits a new person's taste, between 0 and 1: three topics from one or
/// two genre groups, or one group broadly and one topic elsewhere.
fn taste_of(titles: &[Title], random: &mut Random) -> Vec<f64> {
    let mut groups: Vec<u32> = titles.iter().map(|t| t.group).collect();
    groups.sort_unstable();
    groups.dedup();
    let mut topics: Vec<u32> = titles.iter().map(|t| t.topic).collect();
    topics.sort_unstable();
    topics.dedup();
    let pick_group =
        |random: &mut Random| groups.get(random.below(groups.len())).copied().unwrap_or(0);
    let topic_in = |random: &mut Random, group: u32| {
        let inside: Vec<u32> = topics
            .iter()
            .copied()
            .filter(|t| t / 1000 == group)
            .collect();
        inside.get(random.below(inside.len())).copied().unwrap_or(0)
    };
    let (liked_topics, liked_group) = if random.chance(0.6) {
        let first = pick_group(random);
        let second = if random.chance(0.5) {
            pick_group(random)
        } else {
            first
        };
        let topics = vec![
            topic_in(random, first),
            topic_in(random, first),
            topic_in(random, second),
        ];
        (topics, None)
    } else {
        let group = pick_group(random);
        let elsewhere = pick_group(random);
        (vec![topic_in(random, elsewhere)], Some(group))
    };
    titles
        .iter()
        .map(|t| {
            if liked_topics.contains(&t.topic) {
                0.9
            } else if liked_group == Some(t.group) {
                0.6
            } else if liked_topics.iter().any(|&l| l / 1000 == t.group) {
                0.25
            } else {
                0.05
            }
        })
        .collect()
}

/// A score for each title in `unseen` from `history`, higher first.
fn rank(
    titles: &[Title],
    crowds: &[f32],
    history: &[(usize, Did)],
    unseen: &[usize],
    method: Method,
    random: &mut Random,
) -> Vec<f32> {
    let vector = |i: usize| titles.get(i).map_or(&[][..], |t| t.vector.as_slice());
    let liked: Vec<&[f32]> = history
        .iter()
        .filter(|h| matches!(h.1, Did::Finished | Did::Liked))
        .map(|h| vector(h.0))
        .collect();
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let by = |direction: &[f32]| unseen.iter().map(|&i| dot(direction, vector(i))).collect();
    match method {
        Method::Random => unseen.iter().map(|_| random.unit() as f32).collect(),
        Method::Last => by(liked.last().copied().unwrap_or_default()),
        Method::Centroid => {
            let mut sum = vec![0.0_f32; titles.first().map_or(0, |t| t.vector.len())];
            for v in &liked {
                for (s, x) in sum.iter_mut().zip(*v) {
                    *s += x;
                }
            }
            by(&sum)
        }
        Method::Neighbours => unseen
            .iter()
            .map(|&i| score(vector(i), 1.0, &liked))
            .collect(),
        Method::Taste => unseen
            .iter()
            .map(|&i| score(vector(i), crowds.get(i).copied().unwrap_or(1.0), &liked))
            .collect(),
    }
}

/// Each title's crowding in the whole library.
fn crowds(titles: &[Title]) -> Vec<f32> {
    let library: Vec<&[f32]> = titles.iter().map(|t| t.vector.as_slice()).collect();
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        let library = &library;
        let handles: Vec<_> = library
            .chunks(library.len().div_ceil(threads).max(1))
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|t| crowding(t, library))
                        .collect::<Vec<f32>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    })
}

/// The share of the first ten by score that are `good`; ties go to the title listed first.
fn first_precision(scores: &[f32], good: &[bool]) -> f64 {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        let score = |i: usize| scores.get(i).copied().unwrap_or(f32::NEG_INFINITY);
        score(b).total_cmp(&score(a))
    });
    let first = order
        .iter()
        .take(FIRST)
        .filter(|&&i| good.get(i) == Some(&true))
        .count();
    first as f64 / FIRST as f64
}

/// How often a good title scores above one that isn't, ties counting half.
fn auc(scores: &[f32], good: &[bool]) -> f64 {
    let mut pairs: Vec<(f32, bool)> = scores.iter().copied().zip(good.iter().copied()).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut below, mut wins, mut goods) = (0.0, 0.0, 0.0);
    let mut i = 0;
    while i < pairs.len() {
        let mut j = i;
        let (mut tied_good, mut tied_bad) = (0.0, 0.0);
        while let Some(&(score, is_good)) = pairs.get(j) {
            if pairs.get(i).is_some_and(|p| p.0 != score) {
                break;
            }
            if is_good {
                tied_good += 1.0;
            } else {
                tied_bad += 1.0;
            }
            j += 1;
        }
        wins += tied_good * (below + 0.5 * tied_bad);
        below += tied_bad;
        goods += tied_good;
        i = j;
    }
    if goods == 0.0 || below == 0.0 {
        0.5
    } else {
        wins / (goods * below)
    }
}

/// SplitMix64: the same numbers from the same seed on any machine.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Between 0 and 1.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    /// Below `n` (0 when `n` is 0).
    fn below(&mut self, n: usize) -> usize {
        (self.unit() * n as f64) as usize % n.max(1)
    }

    /// One of `0..n` with chance in proportion to `weight`; None when every weight is 0.
    fn pick(&mut self, n: usize, weight: impl Fn(usize) -> f64) -> Option<usize> {
        let total: f64 = (0..n).map(&weight).sum();
        if total <= 0.0 {
            return None;
        }
        let mut target = self.unit() * total;
        for i in 0..n {
            let w = weight(i);
            if w > 0.0 {
                if target < w {
                    return Some(i);
                }
                target -= w;
            }
        }
        (0..n).rev().find(|&i| weight(i) > 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auc_counts_good_titles_above_others() {
        assert!((auc(&[3.0, 2.0, 1.0], &[true, false, false]) - 1.0).abs() < 1e-12);
        assert!((auc(&[1.0, 2.0, 3.0], &[true, false, false]) - 0.0).abs() < 1e-12);
        assert!((auc(&[1.0, 1.0], &[true, false]) - 0.5).abs() < 1e-12);
        assert!((auc(&[2.0, 3.0, 1.0], &[true, false, false]) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn precision_reads_the_first_ten() {
        let scores: Vec<f32> = (0..20).map(|i| i as f32).collect();
        let good: Vec<bool> = (0..20).map(|i| i >= 15).collect();
        assert!((first_precision(&scores, &good) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn ids_give_their_group_and_topic() {
        assert_eq!(place("g03-t17-film-2"), Some((3, 3017)));
        assert_eq!(place("x"), None);
    }
}
