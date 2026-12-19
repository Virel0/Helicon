//! Model files as the device's server lists them (`GET /api/v1/ai/device`), and their checks: a
//! file is used only when its size and SHA-256 are the ones the server gave. A file is read
//! whole and checked, and the model is made from those same bytes, so what's loaded is what was
//! checked. Nothing here deletes, moves or fetches a file: the app does that.

use std::io::{ErrorKind, Read};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// One file of a model, as the server lists it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileSpec {
    /// Its name in the models folder: letters, digits, `.`, `-` and `_` only.
    pub name: String,
    /// Its size in bytes.
    pub bytes: u64,
    /// Its SHA-256, in lower-case hex.
    pub sha256: String,
}

/// A model, as the server lists it: its id and its files. Other fields the server gives
/// (licence, attribution, each file's URL) are the app's to show and aren't read here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    /// Its id, such as `text-encoder-1`.
    pub id: String,
    /// Its files, each checked before every load.
    pub files: Vec<FileSpec>,
}

/// How a file in the models folder stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileState {
    /// Not in the folder.
    Missing,
    /// There, but it can't be read.
    Unreadable,
    /// Not the size the server gave: another version, or a download cut short.
    WrongSize,
    /// The right size, but other bytes: damaged, or swapped.
    WrongChecksum,
    /// The file the server gave.
    Ready,
}

/// Whether `name` is a plain file name, so a listing can never point outside the models
/// folder: 1 to 255 letters, digits, `.`, `-` and `_`, not starting with a dot.
pub fn plain_name(name: &str) -> bool {
    (1..=255).contains(&name.len())
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
}

/// Whether `sha256` is written as a SHA-256 in lower-case hex.
pub fn plain_sha256(sha256: &str) -> bool {
    sha256.len() == 64
        && sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// `digest` in lower-case hex.
fn hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// The bytes of `file` in `folder`, when they're the ones the server gave.
///
/// # Errors
///
/// The file's [`FileState`] when it isn't ready; [`FileState::Missing`] for a name that isn't
/// a plain file name.
pub fn read_checked(folder: &Path, file: &FileSpec) -> Result<Vec<u8>, FileState> {
    if !plain_name(&file.name) {
        return Err(FileState::Missing);
    }
    let path = folder.join(&file.name);
    match std::fs::metadata(&path) {
        Ok(meta) if !meta.is_file() => return Err(FileState::Missing),
        Ok(meta) if meta.len() != file.bytes => return Err(FileState::WrongSize),
        Ok(_) => {}
        Err(err) if err.kind() == ErrorKind::NotFound => return Err(FileState::Missing),
        Err(_) => return Err(FileState::Unreadable),
    }
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == ErrorKind::NotFound => return Err(FileState::Missing),
        Err(_) => return Err(FileState::Unreadable),
    };
    if bytes.len() as u64 != file.bytes {
        return Err(FileState::WrongSize);
    }
    if hex(&Sha256::digest(&bytes)) != file.sha256 {
        return Err(FileState::WrongChecksum);
    }
    Ok(bytes)
}

/// How `file` in `folder` stands, read a piece at a time so checking a download doesn't hold
/// it all in memory: for the app, after a download and before keeping it.
pub fn check(folder: &Path, file: &FileSpec) -> FileState {
    if !plain_name(&file.name) {
        return FileState::Missing;
    }
    let mut opened = match std::fs::File::open(folder.join(&file.name)) {
        Ok(opened) if opened.metadata().is_ok_and(|m| m.is_file()) => opened,
        Ok(_) => return FileState::Missing,
        Err(err) if err.kind() == ErrorKind::NotFound => return FileState::Missing,
        Err(_) => return FileState::Unreadable,
    };
    let mut hasher = Sha256::new();
    let mut piece = vec![0_u8; 1 << 20];
    let mut read: u64 = 0;
    loop {
        match opened.read(&mut piece) {
            Ok(0) => break,
            Ok(n) => {
                hasher.update(piece.get(..n).unwrap_or_default());
                read += n as u64;
                if read > file.bytes {
                    return FileState::WrongSize;
                }
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(_) => return FileState::Unreadable,
        }
    }
    if read != file.bytes {
        return FileState::WrongSize;
    }
    if hex(&hasher.finalize()) != file.sha256 {
        return FileState::WrongChecksum;
    }
    FileState::Ready
}

#[cfg(test)]
mod tests;
