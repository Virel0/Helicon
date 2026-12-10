use super::*;

#[test]
fn an_embedding_has_unit_length_and_the_model_round_trips() {
    let device = Device::flex();
    let encoder = DescriptionEncoder::init(&device);
    let texts = vec![vec![0, 100, 200, 2], vec![0, 300, 2]];
    let embeddings = encoder.encode(&texts, &device).unwrap();
    assert_eq!(embeddings.len(), 2);
    for embedding in &embeddings {
        assert_eq!(embedding.len(), crate::sound_encoder::EMBEDDING);
        let length: f32 = embedding.iter().map(|x| x * x).sum();
        assert!((length - 1.0).abs() < 1e-4);
    }
    // A text gives the same embedding alone as beside a longer one.
    let alone = encoder.encode(&texts[1..], &device).unwrap();
    let gap = alone[0]
        .iter()
        .zip(&embeddings[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(gap < 1e-5, "{gap}");
    let path = std::env::temp_dir().join(format!("helicon-description-{}.bpk", std::process::id()));
    let _ = std::fs::remove_file(&path);
    encoder.save(&path).unwrap();
    let loaded = DescriptionEncoder::load(std::fs::read(&path).unwrap(), &device).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(loaded.encode(&texts, &device).unwrap(), embeddings);
    assert!(encoder.encode(&[], &device).unwrap().is_empty());
}
