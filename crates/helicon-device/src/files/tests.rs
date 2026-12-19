use super::*;
use crate::testing::{Folder, spec};

#[test]
fn only_the_bytes_the_server_gave_are_read() {
    let folder = Folder::new();
    let file = folder.write("head-1.bpk", b"weights");
    assert_eq!(read_checked(folder.path(), &file).unwrap(), b"weights");
    assert_eq!(check(folder.path(), &file), FileState::Ready);

    // Swapped for other bytes of the same size.
    std::fs::write(folder.path().join("head-1.bpk"), b"WEIGHTS").unwrap();
    assert_eq!(
        read_checked(folder.path(), &file),
        Err(FileState::WrongChecksum)
    );
    assert_eq!(check(folder.path(), &file), FileState::WrongChecksum);

    // Cut short, or grown.
    std::fs::write(folder.path().join("head-1.bpk"), b"weigh").unwrap();
    assert_eq!(
        read_checked(folder.path(), &file),
        Err(FileState::WrongSize)
    );
    assert_eq!(check(folder.path(), &file), FileState::WrongSize);
    std::fs::write(folder.path().join("head-1.bpk"), b"weights and more").unwrap();
    assert_eq!(check(folder.path(), &file), FileState::WrongSize);

    std::fs::remove_file(folder.path().join("head-1.bpk")).unwrap();
    assert_eq!(read_checked(folder.path(), &file), Err(FileState::Missing));
    assert_eq!(check(folder.path(), &file), FileState::Missing);
}

#[test]
fn a_name_never_reaches_outside_the_folder() {
    let outer = Folder::new();
    let inner = outer.path().join("models");
    std::fs::create_dir(&inner).unwrap();
    outer.write("secret.bpk", b"x");
    let mut file = spec("../secret.bpk", b"x");
    assert_eq!(read_checked(&inner, &file), Err(FileState::Missing));
    assert_eq!(check(&inner, &file), FileState::Missing);
    file.name = outer.path().join("secret.bpk").display().to_string();
    assert_eq!(read_checked(&inner, &file), Err(FileState::Missing));
    // A folder is no file.
    std::fs::create_dir(inner.join("dir.bpk")).unwrap();
    let dir = spec("dir.bpk", b"");
    assert_eq!(read_checked(&inner, &dir), Err(FileState::Missing));
    assert_eq!(check(&inner, &dir), FileState::Missing);
}

#[test]
fn names_and_checksums_are_written_plainly() {
    for name in [
        "text-encoder-1.bpk",
        "text-encoder-1-tokenizer.json",
        "a_b.txt",
    ] {
        assert!(plain_name(name), "{name}");
    }
    for name in [
        "",
        ".hidden",
        "../up",
        "a/b",
        "a\\b",
        "c:x",
        "é.bpk",
        &"a".repeat(256),
    ] {
        assert!(!plain_name(name), "{name}");
    }
    assert!(plain_sha256(&"0f".repeat(32)));
    assert!(!plain_sha256(&"0F".repeat(32)));
    assert!(!plain_sha256(&"0f".repeat(31)));
    assert!(!plain_sha256(&"0g".repeat(32)));
}
