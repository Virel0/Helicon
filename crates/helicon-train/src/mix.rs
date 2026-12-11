//! Training the mix head (`helicon_models::mix_rules`) on the set `helicon-teach mix-collect`
//! writes. The text encoder is frozen: its vectors are in the set, so training is a few
//! thousand rows on the CPU. Held-back descriptions and genre names are never read; one
//! training description in ten is set aside to choose the thresholds.

use burn::module::Module;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::activation::{log_sigmoid, log_softmax, sigmoid};
use burn::tensor::{Device, Tensor, TensorData};
use helicon_models::MixRules;
use helicon_models::mix_rules::{DECADES, History, Length, MixSet, decades_of, years_of};

/// Passes over the training descriptions: 120 did a little better than 60 on descriptions
/// held back from training data only, and no worse on any output.
pub const ROUNDS: usize = 120;

/// Descriptions in a batch.
pub const BATCH: usize = 64;

/// The learning rate.
pub const RATE: f64 = 1.0e-3;

/// Weight decay, which keeps the learned comparison of description and genre name small, so
/// the head leans on what the vectors share rather than on remembering the training names.
pub const WEIGHT_DECAY: f32 = 0.05;

/// How much a genre that fits counts against one that doesn't: a description fits a few of a
/// few hundred, and without it the head learns to choose none.
pub const FIT_WEIGHT: f32 = 4.0;

/// The seed of the head's random starting weights, so a training run can be repeated.
pub const SEED: u64 = 77;

/// One training description in this many sets the thresholds instead.
pub const DEV_ONE_IN: usize = 10;

/// The training rows: descriptions' vectors and what each asks, with the genres trained on.
pub struct Rows {
    /// Each description's vector.
    pub phrases: Vec<Vec<f32>>,
    /// Each trained genre name's vector.
    pub genres: Vec<Vec<f32>>,
    /// For each description, whether each trained genre fits.
    pub fits: Vec<Vec<f32>>,
    /// For each description, 0 for each trained genre neither right nor wrong for it, 1 for
    /// the rest.
    pub known: Vec<Vec<f32>>,
    /// For each description, which decades it asks for.
    pub decades: Vec<[bool; DECADES]>,
    /// For each description, its length limit's place.
    pub length: Vec<usize>,
    /// For each description, its history wish's place.
    pub history: Vec<usize>,
}

impl Rows {
    /// The training rows of `set` (neither held-back descriptions nor genres), split into the
    /// rows trained on and the rows the thresholds are set on.
    pub fn from_set(set: &MixSet) -> (Rows, Rows) {
        let trained: Vec<usize> = (0..set.genres.len())
            .filter(|&g| set.genres.get(g).is_some_and(|g| !g.held_back))
            .collect();
        let genres: Vec<Vec<f32>> = trained
            .iter()
            .filter_map(|&g| set.genres.get(g).map(|g| g.vector.clone()))
            .collect();
        let mut train = Rows::empty(genres.clone());
        let mut dev = Rows::empty(genres);
        let kept = set.descriptions.iter().filter(|d| !d.held_back);
        for (i, d) in kept.enumerate() {
            let rows = if i % DEV_ONE_IN == DEV_ONE_IN - 1 {
                &mut dev
            } else {
                &mut train
            };
            rows.phrases.push(d.vector.clone());
            rows.fits.push(
                trained
                    .iter()
                    .map(|g| f32::from(u8::from(d.wish.genres.contains(g))))
                    .collect(),
            );
            rows.known.push(
                trained
                    .iter()
                    .map(|g| f32::from(u8::from(!d.unsure.contains(g))))
                    .collect(),
            );
            rows.decades.push(decades_of(d.wish.years));
            rows.length.push(d.wish.length.index());
            rows.history.push(d.wish.history.index());
        }
        (train, dev)
    }

    fn empty(genres: Vec<Vec<f32>>) -> Rows {
        Rows {
            phrases: Vec::new(),
            genres,
            fits: Vec::new(),
            known: Vec::new(),
            decades: Vec::new(),
            length: Vec::new(),
            history: Vec::new(),
        }
    }
}

/// A matrix of `rows`, each `width` wide.
fn matrix(rows: &[&[f32]], width: usize, device: &Device) -> Tensor<2> {
    let flat: Vec<f32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
    Tensor::from_data(TensorData::new(flat, [rows.len(), width]), device)
}

/// One-hot rows for the places in `picked`, `classes` wide.
fn one_hot(picked: &[usize], classes: usize, device: &Device) -> Tensor<2> {
    let mut flat = vec![0.0_f32; picked.len() * classes];
    for (row, &c) in picked.iter().enumerate() {
        if let Some(v) = flat.get_mut(row * classes + c) {
            *v = 1.0;
        }
    }
    Tensor::from_data(TensorData::new(flat, [picked.len(), classes]), device)
}

/// The loss on the rows `batch` of `rows`: the genres' and decades' weighted cross-entropy,
/// one for each fit or not, and the length's and history's, one for each class.
pub fn loss(head: &MixRules, rows: &Rows, batch: &[usize], device: &Device) -> Option<Tensor<1>> {
    let width = rows.phrases.first()?.len();
    let pick = |i: &usize| rows.phrases.get(*i).map(Vec::as_slice);
    let phrases: Vec<&[f32]> = batch.iter().filter_map(pick).collect();
    if phrases.len() != batch.len() || rows.genres.is_empty() {
        return None;
    }
    let genres: Vec<&[f32]> = rows.genres.iter().map(Vec::as_slice).collect();
    let scores = head.forward(
        matrix(&phrases, width, device),
        matrix(&genres, width, device),
    );
    let fits: Vec<&[f32]> = batch
        .iter()
        .filter_map(|&i| rows.fits.get(i).map(Vec::as_slice))
        .collect();
    let fits = matrix(&fits, genres.len(), device);
    let known: Vec<&[f32]> = batch
        .iter()
        .filter_map(|&i| rows.known.get(i).map(Vec::as_slice))
        .collect();
    let known = matrix(&known, genres.len(), device);
    let decades: Vec<Vec<f32>> = batch
        .iter()
        .filter_map(|&i| rows.decades.get(i))
        .map(|d| d.iter().map(|&b| f32::from(u8::from(b))).collect())
        .collect();
    let decades: Vec<&[f32]> = decades.iter().map(Vec::as_slice).collect();
    let decades = matrix(&decades, DECADES, device);
    let binary = |scores: Tensor<2>, right: Tensor<2>, weight: f32, known: Tensor<2>| {
        let yes = log_sigmoid(scores.clone()) * right.clone();
        let no = log_sigmoid(scores.neg()) * right.neg().add_scalar(1.0);
        ((yes.mul_scalar(weight) + no) * known).mean().neg()
    };
    let classes = |scores: Tensor<2>, picked: Vec<usize>, count: usize| {
        let right = one_hot(&picked, count, device);
        (log_softmax(scores, 1) * right).sum_dim(1).mean().neg()
    };
    let pick_all =
        |v: &[usize]| -> Vec<usize> { batch.iter().filter_map(|&i| v.get(i).copied()).collect() };
    let genre_loss =
        binary(scores.genres, fits, FIT_WEIGHT, known).mul_scalar(genres.len() as f64 / 10.0);
    let decade_loss = binary(scores.decades, decades.clone(), 1.0, decades.ones_like())
        .mul_scalar(DECADES as f64 / 4.0);
    let length_loss = classes(scores.length, pick_all(&rows.length), Length::ALL.len());
    let history_loss = classes(scores.history, pick_all(&rows.history), History::ALL.len());
    Some(genre_loss + decade_loss + length_loss + history_loss)
}

/// The batches of one round, `count` rows dealt in an order that `round` shuffles the same
/// way every time.
pub fn batches(count: usize, round: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..count).collect();
    let mut state = 0x9e37_79b9_u64.wrapping_mul(round as u64 + 1);
    for i in (1..order.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = usize::try_from(state % (i as u64 + 1)).unwrap_or(0);
        order.swap(i, j);
    }
    order.chunks(BATCH).map(<[usize]>::to_vec).collect()
}

/// The head trained on `train`, its thresholds set on `dev`, reporting as it goes.
pub fn run(train: &Rows, dev: &Rows, device: &Device) -> Result<MixRules, String> {
    let width = train
        .phrases
        .first()
        .map(Vec::len)
        .ok_or("nothing to train on")?;
    device.seed(SEED);
    let mut head = MixRules::init(width, device).train();
    let mut optimizer = AdamWConfig::new().with_weight_decay(WEIGHT_DECAY).init();
    println!(
        "{} descriptions to train on, {} to set thresholds, {} genres",
        train.phrases.len(),
        dev.phrases.len(),
        train.genres.len()
    );
    for round in 0..ROUNDS {
        let mut losses = Vec::new();
        for batch in batches(train.phrases.len(), round) {
            let Some(l) = loss(&head, train, &batch, device) else {
                continue;
            };
            losses.push(l.clone().into_scalar::<f32>());
            let grads = GradientsParams::from_grads(l.backward(), &head);
            head = optimizer.step(RATE, head, grads);
        }
        if (round + 1) % 10 == 0 {
            #[allow(clippy::cast_precision_loss, reason = "a few hundred losses")]
            let mean = losses.iter().sum::<f32>() / losses.len().max(1) as f32;
            let all: Vec<usize> = (0..dev.phrases.len()).collect();
            let dev_loss =
                loss(&head.valid(), dev, &all, device).map_or(f32::NAN, |l| l.into_scalar::<f32>());
            println!(
                "round {}: loss {mean:.4}, set-aside loss {dev_loss:.4}",
                round + 1
            );
        }
    }
    let head = head.valid();
    let (genres, decades, report) = thresholds(&head, dev, device)?;
    println!("{report}");
    Ok(head.with_thresholds(genres, decades))
}

/// The genre threshold with the best F1 over every description and genre in `rows`, and the
/// decade threshold with the most year ranges exactly right; with a report.
pub fn thresholds(
    head: &MixRules,
    rows: &Rows,
    device: &Device,
) -> Result<(f32, f32, String), String> {
    let width = rows.phrases.first().map_or(0, Vec::len);
    let phrases: Vec<&[f32]> = rows.phrases.iter().map(Vec::as_slice).collect();
    let genres: Vec<&[f32]> = rows.genres.iter().map(Vec::as_slice).collect();
    let scores = head.forward(
        matrix(&phrases, width, device),
        matrix(&genres, width, device),
    );
    let read = |t: Tensor<2>| {
        t.into_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("{e:?}"))
    };
    let genre_p = read(sigmoid(scores.genres))?;
    let decade_p = read(sigmoid(scores.decades))?;
    let fits: Vec<f32> = rows.fits.iter().flatten().copied().collect();
    let known: Vec<f32> = rows.known.iter().flatten().copied().collect();
    let candidates: Vec<f32> = (1..100).map(|i| i as f32 / 100.0).collect();
    let (genre_t, genre_f1) = best(&candidates, |t| f1(&genre_p, &fits, &known, t));
    let (decade_t, exact) = best(&candidates, |t| {
        let right = decade_p
            .chunks(DECADES)
            .zip(&rows.decades)
            .filter(|(p, want)| {
                let chosen: Vec<bool> = p.iter().map(|&p| p > t).collect();
                years_of(&chosen) == years_of(want.as_slice())
            })
            .count();
        right as f32 / rows.decades.len().max(1) as f32
    });
    let right = |scores: Tensor<2>, wanted: &[usize]| -> Result<f32, String> {
        let picked = read(scores.argmax(1).float())?;
        let hits = picked
            .iter()
            .zip(wanted)
            .filter(|(p, w)| (**p - **w as f32).abs() < 0.5)
            .count();
        Ok(hits as f32 / wanted.len().max(1) as f32)
    };
    let length = right(scores.length, &rows.length)?;
    let history = right(scores.history, &rows.history)?;
    Ok((
        genre_t,
        decade_t,
        format!(
            "set aside: genres F1 {genre_f1:.3} at {genre_t:.2}; years exactly right \
             {exact:.3} at {decade_t:.2}; length {length:.3}; history {history:.3}"
        ),
    ))
}

/// The candidate with the highest `score`, and the score; the first of equals.
fn best(candidates: &[f32], score: impl Fn(f32) -> f32) -> (f32, f32) {
    candidates
        .iter()
        .map(|&t| (t, score(t)))
        .fold(
            (0.5, f32::NEG_INFINITY),
            |a, b| if b.1 > a.1 { b } else { a },
        )
}

/// F1 of choosing what's past `threshold` in `p` against `right` (1 for each that fits),
/// leaving out those `known` marks 0.
pub fn f1(p: &[f32], right: &[f32], known: &[f32], threshold: f32) -> f32 {
    let (mut hit, mut chosen, mut wanted) = (0.0_f32, 0.0_f32, 0.0_f32);
    for ((&p, &r), &k) in p.iter().zip(right).zip(known) {
        if k == 0.0 {
            continue;
        }
        let picked = p > threshold;
        hit += f32::from(u8::from(picked)) * r;
        chosen += f32::from(u8::from(picked));
        wanted += r;
    }
    if chosen + wanted == 0.0 {
        return 1.0;
    }
    2.0 * hit / (chosen + wanted)
}

#[cfg(test)]
mod tests;
