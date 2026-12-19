//! Test helpers: a folder of its own for each test, removed afterwards, and file listings made
//! from the bytes written.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use sha2::{Digest, Sha256};

use crate::files::{FileSpec, ModelSpec};

/// A folder for one test, removed when dropped.
pub struct Folder(PathBuf);

impl Folder {
    /// A new, empty folder.
    pub fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("helicon-device-test-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    /// Where it is.
    pub fn path(&self) -> &Path {
        &self.0
    }

    /// `bytes` written as `name`, and their listing.
    pub fn write(&self, name: &str, bytes: &[u8]) -> FileSpec {
        std::fs::write(self.0.join(name), bytes).unwrap();
        spec(name, bytes)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The listing of `bytes` named `name`.
pub fn spec(name: &str, bytes: &[u8]) -> FileSpec {
    FileSpec {
        name: name.to_owned(),
        bytes: bytes.len() as u64,
        sha256: Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
    }
}

/// A model `id` of `files`.
pub fn model(id: &str, files: Vec<FileSpec>) -> ModelSpec {
    ModelSpec {
        id: id.to_owned(),
        files,
    }
}

/// The tokenizer `helicon-models` tests with: a Unigram one over a dozen pieces.
const TOKENIZER: &[u8] = include_bytes!("../../helicon-models/src/tokens/tiny.json");

/// A tiny encoder of the kind Granite is, with random weights.
pub fn tiny() -> helicon_models::TextEncoderConfig {
    use helicon_models::{Pooling, Positions, TextEncoderConfig};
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
        positions: Positions::Roberta,
        pooling: Pooling::Cls,
        query_prefix: "",
        passage_prefix: "",
    }
}

/// A tiny encoder (weights, tokenizer and licence) and an untrained head (weights and
/// licence) written to `folder`, listed as the server lists them.
pub fn tiny_models(folder: &Folder) -> (ModelSpec, ModelSpec) {
    let device = burn::tensor::Device::flex();
    let weights = folder.path().join("test-encoder-1.bpk");
    tiny().init(&device).save(&weights).unwrap();
    let head = folder.path().join("test-head-1.bpk");
    helicon_models::MixRules::init(tiny().hidden_size, &device)
        .save(&head)
        .unwrap();
    let read = |path: &Path| std::fs::read(path).unwrap();
    let encoder = model(
        "test-encoder-1",
        vec![
            spec("test-encoder-1.bpk", &read(&weights)),
            folder.write("test-encoder-1-tokenizer.json", TOKENIZER),
            folder.write("test-encoder-1-licence.txt", b"Apache-2.0"),
        ],
    );
    let head = model(
        "test-head-1",
        vec![
            spec("test-head-1.bpk", &read(&head)),
            folder.write("test-head-1-licence.txt", b"Apache-2.0"),
        ],
    );
    (encoder, head)
}

/// An answerer over [`tiny_models`] in `folder`.
pub fn tiny_answerer(folder: &Folder) -> crate::Answerer {
    let (encoder, head) = tiny_models(folder);
    crate::Answerer::for_tests(folder.path().to_path_buf(), encoder, tiny(), head).unwrap()
}
