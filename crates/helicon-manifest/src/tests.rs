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

fn with_extras(extras: &str) -> String {
    format!(
        "{}{extras}",
        made_from("Apache-2.0", Some("\"Its authors\""))
    )
}

fn extra(file: &str, what: &str, digest: &str, bytes: u64) -> String {
    format!(
        "\n[[model.extra]]\nfile = {file:?}\nwhat = {what:?}\nsha256 = {digest:?}\nbytes = {bytes}\n"
    )
}

#[test]
fn files_beside_the_weights_are_read_and_checked_like_them() {
    let tokenizer = extra("text-encoder-2-tokenizer.json", "Its tokenizer", DIGEST, 9);
    let licence = extra("text-encoder-2-licence.txt", "Its licence", DIGEST, 11);
    let text = with_extras(&format!("{tokenizer}{licence}"));
    let manifest = read(&text).unwrap();
    let files: Vec<&str> = manifest.models[0]
        .extras
        .iter()
        .map(|e| e.file.as_str())
        .collect();
    assert_eq!(
        files,
        [
            "text-encoder-2-tokenizer.json",
            "text-encoder-2-licence.txt"
        ]
    );
    // A model with none still reads, as before.
    assert!(
        read(&made_from("MIT", Some("\"Its authors\"")))
            .unwrap()
            .models[0]
            .extras
            .is_empty()
    );
}

#[test]
fn a_file_beside_the_weights_is_named_for_its_model_and_listed_once() {
    for (file, why) in [
        ("other-2-tokenizer.json", "another model's"),
        ("text-encoder-1-tokenizer.json", "another version's"),
        ("text-encoder-2.json", "no part"),
        ("text-encoder-2-Tokenizer.json", "upper case"),
        ("text-encoder-2-tokenizer.", "no extension"),
        ("text-encoder-2-tokenizer.tar.gz", "not a plain extension"),
    ] {
        let found = problems(&with_extras(&extra(file, "Its tokenizer", DIGEST, 9)));
        assert_eq!(found.len(), 1, "{why}: {found:?}");
        assert!(found[0].contains("must be named"), "{why}: {found:?}");
    }
    let twice = extra("text-encoder-2-tokenizer.json", "Its tokenizer", DIGEST, 9);
    let found = problems(&with_extras(&format!("{twice}{twice}")));
    assert_eq!(
        found,
        ["text-encoder: its extra text-encoder-2-tokenizer.json is listed twice"]
    );
}

#[test]
fn a_file_beside_the_weights_has_a_digest_a_size_and_a_one_line_description() {
    let file = "text-encoder-2-tokenizer.json";
    let found = problems(&with_extras(&extra(file, "Its\ntokenizer", "ABC", 0)));
    assert_eq!(found.len(), 3, "{found:?}");
    assert!(found.iter().any(|p| p.contains("one line")));
    assert!(found.iter().any(|p| p.contains("sha256")));
    assert!(found.iter().any(|p| p.contains("0 bytes")));
}

#[test]
fn a_release_checks_every_file_of_the_models_it_names() {
    let tokenizer = extra("text-encoder-2-tokenizer.json", "Its tokenizer", DIGEST, 9);
    let text = format!("{}{}", with_extras(&tokenizer), trained("Apache-2.0"));
    let manifest = read(&text).unwrap();
    let encoder =
        format!("{DIGEST}  text-encoder-2.mpk\n{DIGEST}  text-encoder-2-tokenizer.json\n");
    let rules = format!("{DIGEST}  mix-rules-1.mpk\n");
    assert_eq!(
        manifest.checksums(&[]).unwrap(),
        format!("{encoder}{rules}")
    );
    assert_eq!(manifest.checksums(&["mix-rules"]).unwrap(), rules);
    // The manifest's order, whatever order they're asked for in.
    assert_eq!(
        manifest.checksums(&["mix-rules", "text-encoder"]).unwrap(),
        format!("{encoder}{rules}")
    );
    assert_eq!(
        manifest.checksums(&["mix-rules", "speech-to-text"]),
        Err("models.toml doesn't list \"speech-to-text\"".to_owned())
    );
    let files = manifest.model("text-encoder").unwrap().files();
    assert_eq!(
        files,
        [
            Published {
                file: "text-encoder-2.mpk",
                sha256: DIGEST,
                bytes: 1024
            },
            Published {
                file: "text-encoder-2-tokenizer.json",
                sha256: DIGEST,
                bytes: 9
            }
        ]
    );
    assert!(manifest.model("speech-to-text").is_none());
}

#[test]
fn a_release_checks_the_size_of_every_file_of_the_models_it_names() {
    let tokenizer = extra("text-encoder-2-tokenizer.json", "Its tokenizer", DIGEST, 9);
    let text = format!("{}{}", with_extras(&tokenizer), trained("Apache-2.0"));
    let manifest = read(&text).unwrap();
    let encoder = "1024  text-encoder-2.mpk\n9  text-encoder-2-tokenizer.json\n";
    let rules = "2048  mix-rules-1.mpk\n";
    assert_eq!(manifest.sizes(&[]).unwrap(), format!("{encoder}{rules}"));
    assert_eq!(manifest.sizes(&["mix-rules"]).unwrap(), rules);
    assert_eq!(
        manifest.sizes(&["mix-rules", "text-encoder"]).unwrap(),
        format!("{encoder}{rules}")
    );
    assert_eq!(
        manifest.sizes(&["speech-to-text"]),
        Err("models.toml doesn't list \"speech-to-text\"".to_owned())
    );
}
