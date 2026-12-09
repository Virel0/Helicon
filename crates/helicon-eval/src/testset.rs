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
    /// The group of near-identical titles it belongs to, if any: titles a vague memory could
    /// mix up, such as four heist films that differ in one detail.
    pub cluster: Option<String>,
    /// Its name.
    pub name: String,
    /// The language of its name and description.
    pub language: String,
    /// Its genres, from the catalogue's list for its kind.
    #[serde(default)]
    pub genres: Vec<String>,
    /// Its keywords, as a catalogue lists them.
    #[serde(default)]
    pub keywords: Vec<String>,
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
    /// How it's phrased.
    #[serde(rename = "type")]
    pub kind: QueryType,
    /// The titles a good search ranks first.
    pub finds: Vec<String>,
}

/// How a search phrase is phrased.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QueryType {
    /// A half-remembered plot, told loosely: "that movie where the grandma…".
    Recollection,
    /// The premise in other words.
    Paraphrase,
    /// One plot detail, setting or period: "submarine during a war".
    Detail,
    /// A feeling or an occasion rather than a plot: "something cozy for a rainy night".
    Mood,
    /// One to four words.
    Short,
    /// Twenty words or more, rambling, often with a wrong detail.
    Long,
}

impl QueryType {
    /// Every type.
    #[cfg(test)]
    pub const ALL: [Self; 6] = [
        Self::Recollection,
        Self::Paraphrase,
        Self::Detail,
        Self::Mood,
        Self::Short,
        Self::Long,
    ];

    /// Its name in reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::Recollection => "recollection",
            Self::Paraphrase => "paraphrase",
            Self::Detail => "detail",
            Self::Mood => "mood",
            Self::Short => "short",
            Self::Long => "long",
        }
    }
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
    for cluster in set.titles.iter().filter_map(|t| t.cluster.as_deref()) {
        let size = set
            .titles
            .iter()
            .filter(|t| t.cluster.as_deref() == Some(cluster))
            .count();
        if size < 2 {
            return Err(format!("test set: the cluster {cluster} has one title"));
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
        for kind in super::QueryType::ALL {
            let n = set.queries.iter().filter(|q| q.kind == kind).count();
            assert!(n >= 20, "only {n} {} queries", kind.name());
        }
        let clustered = set.titles.iter().filter(|t| t.cluster.is_some()).count();
        assert!(clustered >= 100, "only {clustered} titles in clusters");
    }
}
