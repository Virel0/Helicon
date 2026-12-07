use super::*;

const DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn made_from(licence: &str, attribution: Option<&str>) -> String {
    let attribution = attribution.map_or(String::new(), |a| format!("attribution = {a:?}\n"));
    format!(
        r#"
[[model]]
name = "text-encoder"
version = 2
tier = 1
task = "Text into vectors"
file = "text-encoder-2.mpk"
sha256 = "{DIGEST}"
bytes = 1024
licence = "{licence}"

[model.source]
name = "A published encoder"
url = "https://example.org/encoder"
licence = "{licence}"
sha256 = "{DIGEST}"
{attribution}"#
    )
}

fn trained(licence: &str) -> String {
    format!(
        r#"
[[model]]
name = "mix-rules"
version = 1
tier = 1
task = "A mood into mix rules"
file = "mix-rules-1.mpk"
sha256 = "{DIGEST}"
bytes = 2048
licence = "{licence}"
"#
    )
}

fn problems(text: &str) -> Vec<String> {
    match read(text) {
        Ok(_) => Vec::new(),
        Err(Error::Problems(problems)) => problems.iter().map(ToString::to_string).collect(),
        Err(err) => vec![err.to_string()],
    }
}

#[test]
fn an_empty_manifest_lists_nothing() {
    assert_eq!(read("").unwrap(), Manifest::default());
}

#[test]
fn a_model_made_from_permissive_weights_is_read() {
    let manifest = read(&made_from("MIT", Some("Copyright (c) its authors"))).unwrap();
    let model = &manifest.models[0];
    assert_eq!(
        (model.name.as_str(), model.version, model.tier),
        ("text-encoder", 2, 1)
    );
    assert_eq!(model.source.as_ref().unwrap().licence, "MIT");
}

#[test]
fn a_model_helicon_trains_is_apache_2_0() {
    assert!(read(&trained("Apache-2.0")).is_ok());
    assert_eq!(
        problems(&trained("MIT")),
        ["mix-rules: a model Helicon trains is published under Apache-2.0"]
    );
}

#[test]
fn weights_that_arent_permissive_are_refused() {
    for licence in [
        "CC-BY-NC-4.0",
        "GPL-3.0-only",
        "Llama-3.1-Community",
        "OpenRAIL-M",
    ] {
        let found = problems(&made_from(licence, Some("Its authors")));
        assert!(
            found.iter().any(|p| p.contains("isn't permissive")),
            "{licence}: {found:?}"
        );
    }
}

#[test]
fn a_model_keeps_its_sources_licence_and_attribution() {
    let relicensed = made_from("MIT", Some("Its authors")).replacen(
        "licence = \"MIT\"",
        "licence = \"Apache-2.0\"",
        1,
    );
    assert_eq!(
        problems(&relicensed),
        ["text-encoder: it's published under \"Apache-2.0\", but its source is \"MIT\""]
    );
    assert_eq!(
        problems(&made_from("CC-BY-4.0", None)),
        ["text-encoder: its source's licence \"CC-BY-4.0\" needs an attribution"]
    );
    // CC0 asks for none.
    assert!(read(&made_from("CC0-1.0", None)).is_ok());
}

#[test]
fn names_files_digests_and_sizes_are_checked() {
    let entry = trained("Apache-2.0");
    let cases = [
        (
            "name = \"mix-rules\"",
            "name = \"Mix_Rules\"",
            "its name must be",
        ),
        (
            "file = \"mix-rules-1.mpk\"",
            "file = \"../mix-rules-1.mpk\"",
            "its file must be named mix-rules-1",
        ),
        (
            "file = \"mix-rules-1.mpk\"",
            "file = \"mix-rules-2.mpk\"",
            "its file must be named mix-rules-1",
        ),
        ("version = 1", "version = 0", "its version starts at 1"),
        ("tier = 1", "tier = 3", "its tier is 3"),
        ("bytes = 2048", "bytes = 0", "can't be 0 bytes"),
    ];
    for (from, to, expected) in cases {
        let found = problems(&entry.replacen(from, to, 1));
        assert!(
            found.iter().any(|p| p.contains(expected)),
            "{to}: {found:?}"
        );
    }
    let upper = entry.replacen(DIGEST, &DIGEST.to_uppercase(), 1);
    assert!(
        problems(&upper)
            .iter()
            .any(|p| p.contains("its sha256 must be"))
    );
}

#[test]
fn a_source_is_https_and_a_model_is_listed_once() {
    let http = made_from("MIT", Some("Its authors")).replacen("https://", "http://", 1);
    assert_eq!(
        problems(&http),
        ["text-encoder: its source's address must be https"]
    );
    let twice = format!("{0}{0}", trained("Apache-2.0"));
    assert_eq!(problems(&twice), ["mix-rules: is listed twice"]);
}

#[test]
fn unknown_fields_and_wrong_types_make_it_unreadable() {
    let extra = trained("Apache-2.0") + "colour = \"blue\"\n";
    assert!(matches!(read(&extra), Err(Error::Unreadable(_))));
    let negative = trained("Apache-2.0").replacen("bytes = 2048", "bytes = -1", 1);
    assert!(matches!(read(&negative), Err(Error::Unreadable(_))));
}
