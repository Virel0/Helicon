//! Every decision record in `docs/decisions/` (its README aside) has the three fields the README
//! describes, in order: `Decision:`, `Why:` and `Date:` with a YYYY-MM-DD date, and nothing
//! before the first.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a test stops at the first surprise"
)]

use std::path::Path;

/// What's wrong with a decision record's text, if anything.
fn problem(text: &str) -> Option<String> {
    let fields = ["Decision:", "Why:", "Date:"];
    let starts: Vec<Option<usize>> = fields
        .iter()
        .map(|f| text.lines().position(|l| l.starts_with(f)))
        .collect();
    let Some(positions) = starts.iter().copied().collect::<Option<Vec<usize>>>() else {
        return Some("needs a Decision:, a Why: and a Date: line".to_owned());
    };
    if positions[0] != 0 || !positions.windows(2).all(|w| w[0] < w[1]) {
        return Some("must start with Decision:, then Why:, then Date:".to_owned());
    }
    let date = text.lines().nth(positions[2]).unwrap()["Date:".len()..].trim();
    let digits: Vec<&str> = date.split('-').collect();
    let shape = digits.len() == 3
        && [4, 2, 2].iter().zip(&digits).all(|(n, d)| d.len() == *n)
        && digits.iter().all(|d| d.chars().all(|c| c.is_ascii_digit()));
    if !shape {
        return Some(format!("its date {date:?} isn't YYYY-MM-DD"));
    }
    None
}

#[test]
fn every_decision_record_has_its_three_fields() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/decisions");
    let mut wrong = Vec::new();
    let mut seen = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if name == "README.md" || !name.ends_with(".md") {
            continue;
        }
        seen += 1;
        if let Some(why) = problem(&std::fs::read_to_string(&path).unwrap()) {
            wrong.push(format!("docs/decisions/{name}: {why}"));
        }
    }
    assert!(seen > 0, "found no decision records: the walk is wrong");
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

#[test]
fn spots_a_record_out_of_shape() {
    assert_eq!(
        problem("Decision: A.\n\nWhy: B.\n\nDate: 2026-12-04\n"),
        None
    );
    assert!(problem("Why: B.\n\nDecision: A.\n\nDate: 2026-12-04\n").is_some());
    assert!(problem("Decision: A.\n\nDate: 2026-12-04\n").is_some());
    assert!(problem("Decision: A.\n\nWhy: B.\n\nDate: 4 December 2026\n").is_some());
    assert!(problem("Intro.\nDecision: A.\n\nWhy: B.\n\nDate: 2026-12-04\n").is_some());
}
