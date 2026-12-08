//! How well the held-back searches find their titles among the held-back titles: a check on
//! training that never looks at the test set.

use std::collections::BTreeMap;

use burn::tensor::Device;
use helicon_models::TextEncoder;

use crate::data::Part;

/// Texts encoded at once.
const CHUNK: usize = 64;

/// The share of held-back searches that rank their title first, and the mean reciprocal rank
/// of their title in the first ten, by how the search is phrased and overall.
pub fn held_back(model: &TextEncoder, part: &Part, device: &Device) -> Result<String, String> {
    let titles = encode(model, &part.titles, device)?;
    let queries: Vec<Vec<u32>> = part.searches.iter().map(|s| s.0.clone()).collect();
    let queries = encode(model, &queries, device)?;
    // (searches, ranked first, reciprocal ranks summed) per kind.
    let mut tally: BTreeMap<&str, (usize, usize, f64)> = BTreeMap::new();
    for ((_, title, kind), query) in part.searches.iter().zip(&queries) {
        let rank = rank_of(query, &titles, *title);
        for key in [kind.as_str(), "all"] {
            let entry = tally.entry(key).or_default();
            entry.0 += 1;
            entry.1 += usize::from(rank == 1);
            if rank <= 10 {
                #[allow(clippy::cast_precision_loss, reason = "a rank of at most 10")]
                let reciprocal = 1.0 / rank as f64;
                entry.2 += reciprocal;
            }
        }
    }
    let lines: Vec<String> = tally
        .iter()
        .map(|(kind, (n, first, reciprocal))| {
            #[allow(clippy::cast_precision_loss, reason = "thousands of searches")]
            let n_f = (*n).max(1) as f64;
            #[allow(clippy::cast_precision_loss, reason = "thousands of searches")]
            let first_f = *first as f64;
            format!(
                "  {kind:<14}{n:>6}  hit@1 {:>5.1}  MRR@10 {:.3}",
                100.0 * first_f / n_f,
                reciprocal / n_f
            )
        })
        .collect();
    Ok(lines.join("\n"))
}

/// One vector per text, in order.
fn encode(
    model: &TextEncoder,
    texts: &[Vec<u32>],
    device: &Device,
) -> Result<Vec<Vec<f32>>, String> {
    let mut vectors = Vec::with_capacity(texts.len());
    for chunk in texts.chunks(CHUNK) {
        vectors.extend(model.encode(chunk, device).map_err(|e| e.to_string())?);
    }
    Ok(vectors)
}

/// Where `right` ranks among `titles` for `query`, from 1; a tie counts against it.
fn rank_of(query: &[f32], titles: &[Vec<f32>], right: usize) -> usize {
    let score = |t: &Vec<f32>| t.iter().zip(query).map(|(a, b)| a * b).sum::<f32>();
    let Some(mine) = titles.get(right).map(score) else {
        return usize::MAX;
    };
    1 + titles
        .iter()
        .enumerate()
        .filter(|&(i, t)| i != right && score(t) >= mine)
        .count()
}

#[cfg(test)]
mod tests;
