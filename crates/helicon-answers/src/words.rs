//! Words as they're compared: what someone typed against a library's genres and artists.

/// Text as compared: lower case, accents dropped ("Amélie" is "Amelie"), apostrophes dropped
/// ("Charlotte's" is "Charlottes"), "&" as "and", other punctuation as spaces, and a leading
/// "the", "a" or "an" left out.
pub(crate) fn comparable(text: &str) -> String {
    let folded: String = text.to_lowercase().chars().filter_map(fold).collect();
    let spaced = folded.replace('&', " and ");
    let mut words: Vec<&str> = spaced
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    if words.len() > 1
        && words
            .first()
            .is_some_and(|w| ["the", "a", "an"].contains(w))
    {
        words.remove(0);
    }
    words.join(" ")
}

/// A lower-case letter without its accent; apostrophes go.
fn fold(c: char) -> Option<char> {
    Some(match c {
        '\'' | '’' | '`' => return None,
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
        'ç' | 'ć' | 'č' => 'c',
        'ď' | 'đ' => 'd',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ė' | 'ę' | 'ě' => 'e',
        'ì' | 'í' | 'î' | 'ï' | 'ī' | 'į' | 'ı' => 'i',
        'ł' | 'ľ' | 'ĺ' => 'l',
        'ñ' | 'ń' | 'ň' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ő' => 'o',
        'ŕ' | 'ř' => 'r',
        'ś' | 'š' | 'ş' | 'ș' => 's',
        'ť' | 'ţ' | 'ț' => 't',
        'ù' | 'ú' | 'û' | 'ü' | 'ū' | 'ů' | 'ű' | 'ų' => 'u',
        'ý' | 'ÿ' => 'y',
        'ź' | 'ż' | 'ž' => 'z',
        other => other,
    })
}

/// Whether `words` (compared, with a space at each end) hold `wanted` as whole words.
pub(crate) fn holds(words: &str, wanted: &str) -> bool {
    !wanted.is_empty() && words.contains(&format!(" {wanted} "))
}
