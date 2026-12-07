//! An encoder scored on the test set, and timed.

use std::path::Path;
use std::time::{Duration, Instant};

use burn::tensor::Device;

use crate::cosine;
use crate::encoder::{Encoder, Role};
use crate::testset::{self, Query, TestSet};

/// How well one group of queries did.
#[derive(Debug, Default, PartialEq)]
pub struct Tally {
    /// Queries in the group.
    pub queries: usize,
    /// Queries whose first result is one they should find.
    pub top1: usize,
    /// … with one in the first five.
    pub top5: usize,
    /// … with one in the first ten.
    pub top10: usize,
    /// The sum of 1 / the rank of the first right title, counting only the first ten.
    pub reciprocal: f64,
}

impl Tally {
    /// Counts a query whose first right title came at `rank` (1 is first), if any.
    pub fn add(&mut self, rank: Option<usize>) {
        self.queries += 1;
        let Some(rank) = rank else { return };
        self.top1 += usize::from(rank <= 1);
        self.top5 += usize::from(rank <= 5);
        self.top10 += usize::from(rank <= 10);
        if rank <= 10 {
            #[allow(clippy::cast_precision_loss, reason = "a rank is at most ten")]
            let rank = rank as f64;
            self.reciprocal += 1.0 / rank;
        }
    }

    /// One line: hit@1, hit@5, hit@10 as percentages, and MRR@10.
    pub fn line(&self, name: &str) -> String {
        #[allow(clippy::cast_precision_loss, reason = "a few hundred queries")]
        let share = |n: usize| 100.0 * n as f64 / self.queries.max(1) as f64;
        #[allow(clippy::cast_precision_loss, reason = "a few hundred queries")]
        let mrr = self.reciprocal / self.queries.max(1) as f64;
        format!(
            "{name:<16} {:>4}  {:>6.1} {:>6.1} {:>6.1}  {mrr:.3}",
            self.queries,
            share(self.top1),
            share(self.top5),
            share(self.top10)
        )
    }
}

/// The rank (1 is first) of the first title in `finds` when titles are sorted by how alike
/// their vector is to `query`, or none if no title is one it finds.
pub fn first_right(query: &[f32], titles: &[Vec<f32>], right: &[usize]) -> Option<usize> {
    let best = right
        .iter()
        .filter_map(|&i| titles.get(i).map(|t| cosine(query, t)))
        .fold(f32::NEG_INFINITY, f32::max);
    if best == f32::NEG_INFINITY {
        return None;
    }
    // Ties count against the right title, so an encoder giving every text the same vector
    // can't score.
    let ahead = titles
        .iter()
        .enumerate()
        .filter(|(i, t)| !right.contains(i) && cosine(query, t) >= best)
        .count();
    Some(ahead + 1)
}

/// The groups a query counts in.
fn groups(query: &Query, set: &TestSet) -> Vec<&'static str> {
    let mut groups = vec!["all"];
    groups.push(if query.language == "en" {
        "english"
    } else {
        "other language"
    });
    let crosses = query.finds.iter().any(|id| {
        set.titles
            .iter()
            .any(|t| &t.id == id && t.language != query.language)
    });
    if crosses {
        groups.push("cross-language");
    }
    if query.finds.len() > 1 {
        groups.push("several right");
    }
    groups
}

/// The middle and the 90th-percentile time of `times`.
fn percentiles(mut times: Vec<Duration>) -> (Duration, Duration) {
    times.sort();
    let at = |share: usize| {
        times
            .get(times.len().saturating_sub(1) * share / 100)
            .copied()
            .unwrap_or_default()
    };
    (at(50), at(90))
}

/// The most memory this process has held, from Linux's /proc, if it can be read.
fn peak_memory() -> Option<String> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(format!("{} MB", kb / 1024))
}

/// Scores and times the encoder `name` from `folder` on `device`, printing a report.
pub fn run(name: &str, folder: &Path, device: Device) -> Result<(), String> {
    let set = testset::load()?;
    let started = Instant::now();
    let encoder = Encoder::open(name, folder, device)?;
    let loaded = started.elapsed();

    let passages: Vec<String> = set
        .titles
        .iter()
        .map(|t| format!("{}. {}", t.name, t.description))
        .collect();
    let passages: Vec<&str> = passages.iter().map(String::as_str).collect();
    // Once to warm up (a GPU compiles its kernels on first use), then timed.
    encoder.encode(&passages, Role::Passage)?;
    let started = Instant::now();
    let titles = encoder.encode(&passages, Role::Passage)?;
    let batch = started.elapsed();

    let mut tallies: Vec<(&str, Tally)> = Vec::new();
    let mut times = Vec::with_capacity(set.queries.len());
    for query in &set.queries {
        let started = Instant::now();
        let vector = encoder.encode(&[query.text.as_str()], Role::Query)?;
        times.push(started.elapsed());
        let right: Vec<usize> = set
            .titles
            .iter()
            .enumerate()
            .filter(|(_, t)| query.finds.contains(&t.id))
            .map(|(i, _)| i)
            .collect();
        let rank = vector.first().and_then(|v| first_right(v, &titles, &right));
        for group in groups(query, &set) {
            match tallies.iter_mut().find(|(g, _)| *g == group) {
                Some((_, tally)) => tally.add(rank),
                None => {
                    let mut tally = Tally::default();
                    tally.add(rank);
                    tallies.push((group, tally));
                }
            }
        }
    }

    let (median, p90) = percentiles(times);
    println!(
        "{name}: {} titles, {} queries",
        set.titles.len(),
        set.queries.len()
    );
    println!("{}n   hit@1  hit@5 hit@10  MRR@10", " ".repeat(20));
    for (group, tally) in &tallies {
        println!("{}", tally.line(group));
    }
    #[allow(clippy::cast_precision_loss, reason = "a few hundred titles")]
    let per_second = passages.len() as f64 / batch.as_secs_f64().max(1e-9);
    println!("load           {:.2} s", loaded.as_secs_f64());
    println!(
        "titles         {:.2} s for {}, {per_second:.1} a second",
        batch.as_secs_f64(),
        passages.len()
    );
    println!(
        "one query      {:.1} ms median, {:.1} ms at p90",
        median.as_secs_f64() * 1e3,
        p90.as_secs_f64() * 1e3
    );
    println!(
        "peak memory    {}",
        peak_memory().unwrap_or_else(|| "unknown".to_owned())
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rank_is_where_the_best_right_title_lands() {
        let titles = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.6, 0.8]];
        assert_eq!(first_right(&[0.0, 1.0], &titles, &[1]), Some(1));
        assert_eq!(first_right(&[0.0, 1.0], &titles, &[0]), Some(3));
        assert_eq!(first_right(&[0.0, 1.0], &titles, &[0, 2]), Some(2));
        assert_eq!(first_right(&[0.0, 1.0], &titles, &[]), None);
    }

    #[test]
    fn a_tie_counts_against_the_right_title() {
        let same = vec![vec![1.0, 0.0]; 4];
        assert_eq!(first_right(&[1.0, 0.0], &same, &[2]), Some(4));
    }

    #[test]
    fn a_tally_counts_hits_and_reciprocal_ranks() {
        let mut tally = Tally::default();
        for rank in [Some(1), Some(4), Some(10), Some(11), None] {
            tally.add(rank);
        }
        assert_eq!(
            (tally.queries, tally.top1, tally.top5, tally.top10),
            (5, 1, 2, 3)
        );
        assert!((tally.reciprocal - (1.0 + 0.25 + 0.1)).abs() < 1e-9);
    }

    #[test]
    fn percentiles_pick_the_middle_and_the_ninetieth() {
        let times: Vec<Duration> = (1..=11).map(Duration::from_millis).collect();
        assert_eq!(
            percentiles(times),
            (Duration::from_millis(6), Duration::from_millis(10))
        );
    }
}
