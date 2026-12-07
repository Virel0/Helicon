//! The test set for search by description: invented titles with descriptions, and search
//! phrases with the titles they should find.

use std::collections::HashSet;

use serde::Deserialize;

/// The test set, built into the binary.
const TEXT_SEARCH: &str = include_str!("../data/text-search.toml");

/// Every title and search phrase.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TestSet {
    /// The titles searched.
    #[serde(rename = "title")]
    pub titles: Vec<Title>,
    /// The search phrases.
    #[serde(rename = "query")]
    pub queries: Vec<Query>,
}

/// An invented title.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Title {
    /// Its id, which queries name.
    pub id: String,
    /// A film or a series.
    pub kind: String,
    /// Its name.
    pub name: String,
    /// The language of its name and description.
    pub language: String,
    /// What it's about.
    pub description: String,
}

/// A search phrase.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Query {
    /// What someone types.
    pub text: String,
    /// The language it's typed in.
    pub language: String,
    /// The titles a good search ranks first.
    pub finds: Vec<String>,
}

/// The test set, checked: ids unique, every query finding titles that exist.
pub fn load() -> Result<TestSet, String> {
    let set: TestSet = toml::from_str(TEXT_SEARCH).map_err(|e| format!("test set: {e}"))?;
    let mut ids = HashSet::new();
    for title in &set.titles {
        if !ids.insert(title.id.as_str()) {
            return Err(format!("test set: {} is listed twice", title.id));
        }
        if !matches!(title.kind.as_str(), "film" | "series") {
            return Err(format!("test set: {} is a {:?}", title.id, title.kind));
        }
    }
    for query in &set.queries {
        if query.finds.is_empty() {
            return Err(format!("test set: {:?} finds nothing", query.text));
        }
        if let Some(missing) = query.finds.iter().find(|id| !ids.contains(id.as_str())) {
            return Err(format!(
                "test set: {:?} finds {missing}, not a title",
                query.text
            ));
        }
    }
    Ok(set)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_test_set_reads_and_every_query_finds_real_titles() {
        let set = super::load().unwrap();
        assert!(set.titles.len() >= 250, "{}", set.titles.len());
        assert!(set.queries.len() >= 300, "{}", set.queries.len());
    }
}
