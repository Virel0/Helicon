//! `models.toml` follows its rules (`helicon-manifest`): every model listed once, under a
//! permissive licence, with its file's name, size and checksum.

#![allow(clippy::panic, reason = "a test stops at the first surprise")]

use std::path::Path;

#[test]
fn the_manifest_follows_its_rules() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models.toml");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("{} can't be read: {err}", path.display()));
    if let Err(err) = helicon_manifest::read(&text) {
        panic!("{err}");
    }
}
