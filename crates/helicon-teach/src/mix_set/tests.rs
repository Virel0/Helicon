use helicon_models::mix_rules::{History, Wish};

use super::*;

fn description(id: &str, held_back: bool, vector: Vec<f32>) -> SetDescription {
    SetDescription {
        id: id.to_owned(),
        language: "en".to_owned(),
        text: id.to_owned(),
        held_back,
        wish: Wish {
            genres: Vec::new(),
            years: None,
            length: Length::Any,
            history: History::Any,
        },
        unsure: Vec::new(),
        vector,
    }
}

#[test]
fn training_descriptions_too_like_a_held_back_one_are_dropped() {
    let along = |x: f32| {
        let y = (1.0 - x * x).sqrt();
        vec![x, y]
    };
    let mut set = MixSet {
        genres: Vec::new(),
        descriptions: vec![
            description("held", true, along(1.0)),
            description("same", false, along(0.99)),
            description("near", false, along(0.96)),
            description("apart", false, along(0.9)),
            description("held too", true, along(0.0)),
        ],
    };
    assert_eq!(screen(&mut set), 2);
    let kept: Vec<&str> = set.descriptions.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(kept, ["held", "apart", "held too"]);
}
