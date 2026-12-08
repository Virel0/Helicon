use super::*;

/// A text encoder small enough to build in a test, of the given layout.
fn tiny(positions: Positions, pooling: Pooling) -> TextEncoderConfig {
    TextEncoderConfig {
        vocab_size: 40,
        hidden_size: 16,
        layers: 2,
        heads: 4,
        intermediate_size: 32,
        max_positions: 24,
        type_vocab_size: 2,
        layer_norm_eps: 1e-12,
        padding_id: 1,
        positions,
        pooling,
        query_prefix: "",
        passage_prefix: "",
    }
}

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
}

#[test]
fn each_text_becomes_one_unit_vector_in_order() {
    let device = Device::flex();
    let model = tiny(Positions::Roberta, Pooling::Cls).init(&device);
    let vectors = model
        .encode(&[vec![0, 5, 6, 2], vec![0, 7, 2]], &device)
        .unwrap();
    assert_eq!(vectors.len(), 2);
    for v in &vectors {
        assert_eq!(v.len(), 16);
        let length: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((length - 1.0).abs() < 1e-4, "{length}");
    }
    assert!(!close(&vectors[0], &vectors[1]));
}

#[test]
fn padding_changes_nothing_for_either_layout_or_pooling() {
    let device = Device::flex();
    for (positions, pooling) in [
        (Positions::Roberta, Pooling::Cls),
        (Positions::Roberta, Pooling::Mean),
        (Positions::Bert, Pooling::Cls),
        (Positions::Bert, Pooling::Mean),
    ] {
        let model = tiny(positions, pooling).init(&device);
        let short = vec![0, 9, 2];
        let alone = model.encode(std::slice::from_ref(&short), &device).unwrap();
        let beside_a_long_one = model
            .encode(&[vec![0, 3, 4, 5, 6, 7, 8, 2], short], &device)
            .unwrap();
        assert!(
            close(&alone[0], &beside_a_long_one[1]),
            "{positions:?} {pooling:?}: padding leaked into the vector"
        );
    }
}

#[test]
fn word_order_counts() {
    let device = Device::flex();
    let model = tiny(Positions::Bert, Pooling::Mean).init(&device);
    let vectors = model
        .encode(&[vec![0, 5, 6, 7, 2], vec![0, 7, 6, 5, 2]], &device)
        .unwrap();
    assert!(!close(&vectors[0], &vectors[1]));
}

#[test]
fn nothing_to_encode_gives_nothing() {
    let device = Device::flex();
    let model = tiny(Positions::Roberta, Pooling::Cls).init(&device);
    assert!(model.encode(&[], &device).unwrap().is_empty());
    assert_eq!(
        model.encode(&[Vec::new()], &device).unwrap(),
        [Vec::<f32>::new()]
    );
}

#[test]
fn positions_follow_each_layout() {
    let roberta = Padded::new(&[vec![0, 5, 2], vec![0, 2]], 3, 1, true);
    assert_eq!(roberta.ids, [0, 5, 2, 0, 2, 1]);
    assert_eq!(roberta.positions, [2, 3, 4, 2, 3, 1]);
    assert_eq!(roberta.mask, [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]);
    let bert = Padded::new(&[vec![101, 7, 102], vec![101, 102]], 3, 0, false);
    assert_eq!(bert.ids, [101, 7, 102, 101, 102, 0]);
    assert_eq!(bert.positions, [0, 1, 2, 0, 1, 2]);
}

#[test]
fn the_presets_read_as_long_as_their_positions_allow() {
    let granite = TextEncoderConfig::granite_107m_multilingual();
    assert_eq!(granite.longest(), 512);
    assert_eq!((granite.layers, granite.pooling), (6, Pooling::Cls));
    let e5 = TextEncoderConfig::e5_small_multilingual();
    assert_eq!(e5.longest(), 512);
    assert_eq!(
        (e5.layers, e5.pooling, e5.query_prefix),
        (12, Pooling::Mean, "query: ")
    );
}

#[test]
fn saved_weights_load_back_to_the_same_vectors() {
    let device = Device::flex();
    let config = tiny(Positions::Roberta, Pooling::Cls);
    let model = config.init(&device);
    let mut store = BurnpackStore::from_bytes(None);
    model.save_into(&mut store).unwrap();
    let bytes = store.get_bytes().unwrap().to_vec();
    let loaded = config.load(bytes, &device).unwrap();
    let text = [vec![0, 5, 6, 2]];
    assert!(close(
        &model.encode(&text, &device).unwrap()[0],
        &loaded.encode(&text, &device).unwrap()[0]
    ));
}

#[test]
fn weights_of_another_shape_or_no_weights_are_refused() {
    let device = Device::flex();
    let mut store = BurnpackStore::from_bytes(None);
    tiny(Positions::Roberta, Pooling::Cls)
        .init(&device)
        .save_into(&mut store)
        .unwrap();
    let bytes = store.get_bytes().unwrap().to_vec();
    let mut wider = tiny(Positions::Roberta, Pooling::Cls);
    wider.intermediate_size = 64;
    assert!(matches!(
        wider.load(bytes.clone(), &device),
        Err(Error::Weights(_))
    ));
    let mut deeper = tiny(Positions::Roberta, Pooling::Cls);
    deeper.layers = 3;
    assert!(matches!(
        deeper.load(bytes, &device),
        Err(Error::Weights(_))
    ));
    let garbage = b"not a burnpack".to_vec();
    assert!(
        tiny(Positions::Bert, Pooling::Mean)
            .load(garbage, &device)
            .is_err()
    );
}

#[test]
fn a_16_bit_token_table_stays_16_bit_and_gives_the_same_vectors() {
    let device = Device::flex();
    let config = tiny(Positions::Roberta, Pooling::Cls);
    let model = config.init(&device);
    // Saved as the converter saves: every weight at 16-bit.
    let mut store =
        BurnpackStore::from_bytes(None).with_to_adapter(FloatCastAdapter::to(DType::F16));
    model.save_into(&mut store).unwrap();
    let bytes = store.get_bytes().unwrap().to_vec();
    let loaded = config.load(bytes.clone(), &device).unwrap();
    assert_eq!(loaded.embeddings.word.weight.val().dtype(), DType::F16);
    assert_eq!(loaded.embeddings.position.weight.val().dtype(), DType::F32);
    // Widening the whole file to 32-bit gives the same vectors: holding the table at 16-bit
    // loses nothing the file had.
    let mut wide = config.init(&device);
    let mut file = BurnpackStore::from_bytes(Some(Bytes::from_bytes_vec(bytes)))
        .with_from_adapter(FloatCastAdapter::to(DType::F32));
    wide.load_from(&mut file).unwrap();
    let texts = [vec![0, 5, 6, 2], vec![0, 7, 8, 9, 3, 2]];
    let (a, b) = (
        loaded.encode(&texts, &device).unwrap(),
        wide.encode(&texts, &device).unwrap(),
    );
    assert!(a.iter().zip(&b).all(|(x, y)| close(x, y)));
}

#[test]
fn a_saved_model_is_16_bit_and_the_same_bytes_every_time() {
    let device = Device::flex();
    let config = tiny(Positions::Roberta, Pooling::Cls);
    let model = config.init(&device);
    let folder = std::env::temp_dir().join(format!("helicon-save-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let (first, second) = (folder.join("a.bpk"), folder.join("b.bpk"));
    model.save(&first).unwrap();
    model.save(&second).unwrap();
    let bytes = std::fs::read(&first).unwrap();
    let again = std::fs::read(&second).unwrap();
    std::fs::remove_dir_all(&folder).unwrap();
    assert_eq!(bytes, again);
    let loaded = config.load(bytes, &device).unwrap();
    assert_eq!(loaded.embeddings.word.weight.val().dtype(), DType::F16);
    let text = [vec![0, 5, 6, 2]];
    let (a, b) = (
        model.encode(&text, &device).unwrap(),
        loaded.encode(&text, &device).unwrap(),
    );
    // 16-bit weights round a little.
    assert!(a[0].iter().zip(&b[0]).all(|(x, y)| (x - y).abs() < 1e-2));
}

#[test]
fn training_changes_the_layers_and_leaves_a_frozen_token_table() {
    use burn::optim::{AdamWConfig, GradientsParams};
    let device = Device::flex();
    let model = tiny(Positions::Roberta, Pooling::Cls)
        .init(&device)
        .freeze_token_table()
        .train();
    assert!(model.forward_texts(&[], &device).is_none());
    assert!(model.forward_texts(&[vec![]], &device).is_none());
    let table = model.embeddings.word.weight.val().into_data();
    let query = model.layers[0].query.weight.val().into_data();
    let vectors = model
        .forward_texts(&[vec![0, 5, 6, 2], vec![0, 7, 2]], &device)
        .unwrap();
    let loss = vectors.slice([0..2, 0..1]).sum();
    let grads = GradientsParams::from_grads(loss.backward(), &model);
    let mut optim = AdamWConfig::new().init();
    let model = optim.step(1.0e-2, model, grads);
    assert_eq!(model.embeddings.word.weight.val().into_data(), table);
    assert_ne!(model.layers[0].query.weight.val().into_data(), query);
}
