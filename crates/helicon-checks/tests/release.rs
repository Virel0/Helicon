//! The release workflow (`.github/workflows/release.yml`) makes every model `models.toml` lists,
//! each once, so a release can't leave one out or build one twice; and every workflow runs
//! actions pinned to a full commit, never to a tag that can be moved.

#![allow(
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test stops at the first surprise"
)]

use std::path::{Path, PathBuf};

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
