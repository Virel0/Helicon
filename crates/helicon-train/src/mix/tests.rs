use burn::tensor::Device;
use helicon_models::mix_rules::{SetDescription, SetGenre, Wish};

use super::*;

fn axis(width: usize, i: usize) -> Vec<f32> {
    let mut v = vec![0.0; width];
    v[i % width] = 1.0;
    v
}

fn genre(name: &str, held_back: bool, vector: Vec<f32>) -> SetGenre {
    SetGenre {
        name: name.to_owned(),
        held_back,
        vector,
    }
}

/// Descriptions along axis `i` fit genre `i % 3`, ask for the 1980s when `i` is even, and
/// want favourites when `i` is a multiple of three.
fn set() -> MixSet {
    let width = 8;
    let genres = vec![
        genre("a", false, axis(width, 5)),
        genre("b", false, axis(width, 6)),
        genre("held", true, axis(width, 7)),
        genre("c", false, axis(width, 4)),
    ];
    let descriptions = (0..40)
        .map(|n| {
            let i = n % 4;
            SetDescription {
                id: format!("d{n}"),
                language: "en".to_owned(),
                text: String::new(),
                held_back: n >= 36,
                wish: Wish {
                    genres: vec![[0, 1, 3, 2][i]],
                    years: (i % 2 == 0).then_some((1980, 1989)),
                    length: if i == 1 {
                        Length::Under(4)
                    } else {
                        Length::Any
                    },
                    history: if i == 3 {
                        History::Favourites
                    } else {
                        History::Any
                    },
                },
                unsure: Vec::new(),
                vector: axis(width, i),
            }
        })
        .collect();
    MixSet {
        genres,
        descriptions,
    }
}

#[test]
fn rows_leave_out_held_back_descriptions_and_genres() {
    let (train, dev) = Rows::from_set(&set());
    assert_eq!(train.phrases.len() + dev.phrases.len(), 36);
    assert_eq!(dev.phrases.len(), 3);
    assert_eq!(train.genres.len(), 3);
    // The description fitting only the held-back genre fits none trained on.
    for (fits, phrase) in train.fits.iter().zip(&train.phrases) {
        let along = phrase.iter().position(|x| *x == 1.0).unwrap();
        let expected: Vec<f32> = match along {
            0 => vec![1.0, 0.0, 0.0],
            1 => vec![0.0, 1.0, 0.0],
            2 => vec![0.0, 0.0, 1.0],
            _ => vec![0.0, 0.0, 0.0],
        };
        assert_eq!(fits, &expected);
    }
}

#[test]
fn every_row_is_in_one_batch_each_round() {
    for round in 0..3 {
        let mut seen: Vec<usize> = batches(150, round).into_iter().flatten().collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..150).collect::<Vec<_>>());
    }
    assert_ne!(batches(150, 0), batches(150, 1));
}

#[test]
fn training_lowers_the_loss_and_learns_every_output() {
    let device = Device::flex();
    let (train, _) = Rows::from_set(&set());
    let all: Vec<usize> = (0..train.phrases.len()).collect();
    let mut head = MixRules::init(8, &device).train();
    let mut optimizer = AdamWConfig::new().init();
    let first = loss(&head, &train, &all, &device)
        .unwrap()
        .into_scalar::<f32>();
    for _ in 0..200 {
        let l = loss(&head, &train, &all, &device).unwrap();
        let grads = GradientsParams::from_grads(l.backward(), &head);
        head = optimizer.step(1.0e-2, head, grads);
    }
    let last = loss(&head, &train, &all, &device)
        .unwrap()
        .into_scalar::<f32>();
    assert!(last < first * 0.2, "{first} -> {last}");
    let head = head.valid();
    let genres: Vec<&[f32]> = train.genres.iter().map(Vec::as_slice).collect();
    let r = head.read(&axis(8, 1), &genres, &device).unwrap();
    assert_eq!(r.wish.genres, [1]);
    assert_eq!(r.wish.years, None);
    assert_eq!(r.wish.length, Length::Under(4));
    let r = head.read(&axis(8, 2), &genres, &device).unwrap();
    assert_eq!(r.wish.genres, [2]);
    assert_eq!(r.wish.years, Some((1980, 1989)));
    let r = head.read(&axis(8, 3), &genres, &device).unwrap();
    assert!(r.wish.genres.is_empty());
    assert_eq!(r.wish.history, History::Favourites);
}

#[test]
fn f1_counts_what_passes_the_threshold() {
    let p = [0.9, 0.6, 0.4, 0.1];
    let right = [1.0, 0.0, 1.0, 0.0];
    let all = [1.0; 4];
    assert!((f1(&p, &right, &all, 0.5) - 0.5).abs() < 1e-6);
    assert!((f1(&p, &right, &all, 0.3) - 0.8).abs() < 1e-6);
    assert!((f1(&p, &[0.0; 4], &all, 0.95) - 1.0).abs() < 1e-6);
    // The second, chosen and not fitting, is left out: neither right nor wrong.
    assert!((f1(&p, &right, &[1.0, 0.0, 1.0, 1.0], 0.5) - 2.0 / 3.0).abs() < 1e-6);
    let (t, best_f1) = best(&[0.3, 0.5, 0.7], |t| f1(&p, &right, &all, t));
    assert!((t - 0.3).abs() < 1e-6 && (best_f1 - 0.8).abs() < 1e-6);
}

#[test]
fn genres_only_one_label_chose_count_for_nothing() {
    let mut set = set();
    for d in &mut set.descriptions {
        d.unsure = vec![1];
    }
    let (train, _) = Rows::from_set(&set);
    assert!(train.known.iter().all(|k| k == &[1.0, 0.0, 1.0]));
    // Whatever genre b scores, the loss is the same.
    let device = Device::flex();
    let head = MixRules::init(8, &device);
    let all: Vec<usize> = (0..train.phrases.len()).collect();
    let before = loss(&head, &train, &all, &device)
        .unwrap()
        .into_scalar::<f32>();
    let mut moved = train;
    moved.genres[1] = axis(8, 0);
    let after = loss(&head, &moved, &all, &device)
        .unwrap()
        .into_scalar::<f32>();
    assert!((before - after).abs() < 1e-5, "{before} {after}");
}
