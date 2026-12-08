//! How well the held-back searches find their titles among the held-back titles: a check on
//! training that never looks at the test set.

use std::collections::BTreeMap;

use burn::tensor::Device;
use helicon_models::TextEncoder;

use crate::data::{Links, Part};

/// Texts encoded at once.
const CHUNK: usize = 64;

/// The share of held-back searches that rank a title they suit first, and the mean reciprocal
/// rank of the first such title in the first ten, by how the search is phrased and overall.
/// `links` holds each search's other titles, as the training set gives them (none past its
/// end).
pub fn held_back(
    model: &TextEncoder,
    part: &Part,
    links: &[Links],
    device: &Device,
) -> Result<String, String> {
    let titles = encode(model, &part.titles, device)?;
    let queries: Vec<Vec<u32>> = part.searches.iter().map(|s| s.0.clone()).collect();
    let queries = encode(model, &queries, device)?;
    // (searches, ranked first, reciprocal ranks summed) per kind.
    let mut tally: BTreeMap<&str, (usize, usize, f64)> = BTreeMap::new();
    let none = Links::default();
    for (i, ((_, title, kind), query)) in part.searches.iter().zip(&queries).enumerate() {
        let l = links.get(i).unwrap_or(&none);
        let mut right = vec![*title];
        right.extend(&l.also);
        let rank = rank_among(query, &titles, &right, &l.unsure);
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
#[cfg(test)]
fn rank_of(query: &[f32], titles: &[Vec<f32>], right: usize) -> usize {
    rank_among(query, titles, &[right], &[])
}

/// Where the best of `right` ranks among `titles` for `query`, from 1, leaving out the titles
/// in `unsure`; a tie counts against it. `usize::MAX` when none of `right` is a title.
fn rank_among(query: &[f32], titles: &[Vec<f32>], right: &[usize], unsure: &[usize]) -> usize {
    let score = |t: &Vec<f32>| t.iter().zip(query).map(|(a, b)| a * b).sum::<f32>();
    let Some(best) = right
        .iter()
        .filter_map(|&r| titles.get(r).map(score))
        .reduce(f32::max)
    else {
        return usize::MAX;
    };
    1 + titles
        .iter()
        .enumerate()
        .filter(|&(i, t)| !right.contains(&i) && !unsure.contains(&i) && score(t) >= best)
        .count()
}

#[cfg(test)]
mod tests;
