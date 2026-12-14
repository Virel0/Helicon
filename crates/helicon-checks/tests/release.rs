//! The release workflow (`.github/workflows/release.yml`) makes every model `models.toml` lists,
//! each once, so a release can't leave one out or build one twice; the weights Helicon trains
//! are stored in `weights/`, are the files `models.toml` lists, and are published from there by
//! the one job that fetches Git LFS; and every workflow runs actions pinned to a full commit,
//! never to a tag that can be moved.

#![allow(
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test stops at the first surprise"
)]

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

/// GitHub refuses a file over 100 MiB in a commit: one that size is stored with Git LFS.
const GITHUB_LIMIT: u64 = 100 * 1024 * 1024;

/// How a file stored with Git LFS starts when LFS hasn't fetched it.
const LFS_POINTER: &str = "version https://git-lfs.github.com/spec/v1\n";

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_else(|err| panic!("{} can't be read: {err}", path.display()))
}

#[test]
fn the_release_makes_every_model_once() {
    let root = repository();
    let manifest = helicon_manifest::read(&read(&root.join("models.toml"))).unwrap();
    let workflow = read(&root.join(".github/workflows/release.yml"));
    let built: Vec<&str> = workflow
        .lines()
        .filter_map(|line| line.trim().strip_prefix("- model: "))
        .collect();
    let listed: Vec<&str> = manifest.models.iter().map(|m| m.name.as_str()).collect();
    for name in &listed {
        let times = built.iter().filter(|b| *b == name).count();
        assert_eq!(times, 1, "release.yml makes {name} {times} times");
    }
    for name in &built {
        assert!(
            listed.contains(name),
            "release.yml makes {name}, which models.toml doesn't list"
        );
    }
}

/// The lines of one job in the workflow's `jobs`, its header aside.
fn job<'a>(workflow: &'a str, name: &str) -> Vec<&'a str> {
    let header = format!("  {name}:");
    let lines: Vec<&str> = workflow
        .lines()
        .skip_while(|line| *line != "jobs:")
        .skip_while(|line| *line != header)
        .skip(1)
        .take_while(|line| line.trim().is_empty() || line.starts_with("    "))
        .collect();
    assert!(!lines.is_empty(), "release.yml has no {name} job");
    lines
}

/// The models a job's matrix makes.
fn models<'a>(lines: &[&'a str]) -> Vec<&'a str> {
    lines
        .iter()
        .filter_map(|line| line.trim().strip_prefix("- model: "))
        .collect()
}

/// The names of the files in `weights/`.
fn stored() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(repository().join("weights"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

#[test]
fn the_release_publishes_the_stored_weights_of_every_trained_model() {
    let root = repository();
    let manifest = helicon_manifest::read(&read(&root.join("models.toml"))).unwrap();
    let workflow = read(&root.join(".github/workflows/release.yml"));
    let build = job(&workflow, "build");
    let trained = job(&workflow, "trained");
    let release = job(&workflow, "release");

    // Every model is converted or trained, and only the trained ones come from weights/.
    let everything = workflow
        .lines()
        .filter(|line| line.trim().starts_with("- model: "))
        .count();
    assert_eq!(
        models(&build).len() + models(&trained).len(),
        everything,
        "release.yml makes a model outside its build and trained jobs"
    );
    let mut from_weights: Vec<String> = models(&trained)
        .iter()
        .map(|name| {
            let model = manifest.model(name).unwrap_or_else(|| {
                panic!("release.yml trains {name}, which models.toml doesn't list")
            });
            model.file.clone()
        })
        .collect();
    from_weights.sort();
    assert_eq!(
        from_weights,
        stored(),
        "the trained job publishes exactly the weights stored in weights/"
    );

    // Only the trained job fetches Git LFS, and it checks sizes and checksums and attests.
    let lfs = |lines: &[&str]| lines.iter().filter(|l| l.trim() == "lfs: true").count();
    assert_eq!(lfs(&trained), 1, "the trained job checks out with Git LFS");
    assert_eq!(
        workflow.lines().filter(|l| l.trim() == "lfs: true").count(),
        1,
        "only the trained job fetches Git LFS"
    );
    let text = trained.join("\n");
    for step in [
        "helicon-manifest sizes models.toml \"$MODEL\"",
        "helicon-manifest checksums models.toml \"$MODEL\"",
        "sha256sum --check --strict",
        "uses: actions/attest@",
    ] {
        assert!(text.contains(step), "the trained job doesn't run {step:?}");
    }

    // Nothing is attached by hand: the draft holds every file models.toml lists, or none.
    let release = release.join("\n");
    assert!(release.contains("sha256sum --check --strict ../SHA256SUMS"));
    assert!(
        !workflow.contains("--ignore-missing"),
        "release.yml lets a listed file be missing"
    );
}

/// The SHA-256 and size a stored file has, read from its Git LFS pointer when LFS hasn't
/// fetched it; `None` for a pointer when `pointer_allowed` is false.
fn digest_and_size(path: &Path, pointer_allowed: bool) -> Option<(String, u64)> {
    let bytes = std::fs::read(path).unwrap();
    if bytes.starts_with(LFS_POINTER.as_bytes()) {
        if !pointer_allowed {
            return None;
        }
        let pointer = String::from_utf8(bytes).unwrap();
        let field = |key: &str| {
            pointer
                .lines()
                .find_map(|line| line.strip_prefix(key))
                .unwrap_or_else(|| panic!("{}: a pointer with no {key:?}", path.display()))
                .to_owned()
        };
        return Some((field("oid sha256:"), field("size ").parse().unwrap()));
    }
    let digest: String = Sha256::digest(&bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Some((digest, u64::try_from(bytes.len()).unwrap()))
}

#[test]
fn stored_weights_are_the_files_models_toml_lists() {
    let root = repository();
    let manifest = helicon_manifest::read(&read(&root.join("models.toml"))).unwrap();
    let attributes = read(&root.join(".gitattributes"));
    let mut in_lfs: Vec<&str> = attributes
        .lines()
        .filter(|line| !line.starts_with('#') && line.contains("filter=lfs"))
        .map(|line| line.split_whitespace().next().unwrap())
        .collect();
    in_lfs.sort_unstable();

    let mut too_big = Vec::new();
    let names = stored();
    assert!(
        !names.is_empty(),
        "weights/ holds nothing: the walk is wrong"
    );
    for name in &names {
        let model = manifest
            .models
            .iter()
            .find(|model| model.file == *name)
            .unwrap_or_else(|| panic!("weights/{name} isn't a model's file in models.toml"));
        let path = format!("weights/{name}");
        let lfs = in_lfs.contains(&path.as_str());
        if model.bytes > GITHUB_LIMIT {
            too_big.push(path.clone());
        }
        let (digest, bytes) = digest_and_size(&root.join(&path), lfs)
            .unwrap_or_else(|| panic!("{path} is a Git LFS pointer, but not tracked by LFS"));
        assert_eq!(bytes, model.bytes, "{path}'s size isn't models.toml's");
        assert_eq!(digest, model.sha256, "{path}'s SHA-256 isn't models.toml's");
    }
    // Git LFS holds exactly the stored files GitHub would refuse, each named, no pattern.
    assert_eq!(
        in_lfs, too_big,
        ".gitattributes must name exactly the files over GitHub's limit"
    );
}

#[test]
fn workflows_pin_actions_to_a_commit() {
    let folder = repository().join(".github/workflows");
    let mut checked = 0;
    for entry in std::fs::read_dir(&folder).unwrap() {
        let path = entry.unwrap().path();
        for line in read(&path).lines() {
            let Some(action) = line.trim().trim_start_matches("- ").strip_prefix("uses: ") else {
                continue;
            };
            let commit = action
                .split_once('@')
                .map(|(_, rest)| rest.split_whitespace().next().unwrap_or(""));
            let pinned =
                commit.is_some_and(|c| c.len() == 40 && c.chars().all(|c| c.is_ascii_hexdigit()));
            assert!(
                pinned,
                "{}: {action} isn't pinned to a commit",
                path.display()
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "no workflow uses an action");
}
