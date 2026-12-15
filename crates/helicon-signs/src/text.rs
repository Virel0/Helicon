//! What the made-up signs say: invented Japanese, Latin and mixed text, drawn from the
//! characters the fonts have rather than from any real text. Signs in anime are often one to
//! three large characters (a sound effect, a single word, a mark), so those come most often.

use crate::shape::Rng;

/// What a piece of text is for, which sets how long and how large it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// One to three large characters: a sound effect, a single word, a mark.
    Big,
    /// A short decorative line: a title, a shop sign, a word or two.
    Line,
    /// A longer plain line, smaller: a caption, a notice.
    Caption,
}

/// Which characters a piece of text is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Script {
    /// Kana and kanji.
    Japanese,
    /// Letters and digits.
    Latin,
    /// Japanese with Latin letters or digits in it.
    Mixed,
}

/// Hiragana commonly seen at full size (small ones left out).
const HIRAGANA: &str = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんがぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ";

/// Katakana commonly seen at full size, with the long-vowel mark.
const KATAKANA: &str = "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲンガギグゲゴザジズゼゾダヂヅデドバビブベボパピプペポヴー";

/// Small kana that follow another.
const SMALL_KANA: &str = "ゃゅょっャュョッァィゥェォ";

/// Marks that end or wrap a sign.
const MARKS: [&str; 12] = [
    "！", "？", "！！", "！？", "…", "♪", "「", "」", "『", "』", "〜", "。",
];

/// Latin consonants and vowels for invented words, with a few doubled letters.
const CONSONANTS: &str = "bcdfghjklmnprstvwyzbcdlmnrst";
const VOWELS: &str = "aeiouaeioy";

/// Makes invented text from the characters in the fonts.
pub struct Writer {
    /// Kanji every Japanese font has, in code point order.
    pub kanji: Vec<char>,
}

impl Writer {
    /// A writer using `kanji`, the kanji every Japanese font has.
    pub fn new(kanji: Vec<char>) -> Self {
        Self { kanji }
    }

    /// A piece of text of `kind` in `script`.
    pub fn text(&self, rng: &mut Rng, kind: Kind, script: Script) -> String {
        match (kind, script) {
            (Kind::Big, Script::Latin) => big_latin(rng),
            (Kind::Big, _) => self.big_japanese(rng),
            (Kind::Line, Script::Latin) => latin_words(rng, 1, 2),
            (Kind::Caption, Script::Latin) => latin_words(rng, 2, 6),
            (Kind::Line, Script::Japanese) => self.japanese(rng, 3, 8),
            (Kind::Caption, Script::Japanese) => self.japanese(rng, 6, 16),
            (_, Script::Mixed) => self.mixed(rng, kind),
        }
    }

    /// One to three large Japanese characters, sometimes with a mark.
    fn big_japanese(&self, rng: &mut Rng) -> String {
        let count = 1 + rng.weighted(&[0.65, 0.25, 0.1]);
        let mut out = String::new();
        match rng.weighted(&[0.35, 0.3, 0.2, 0.15]) {
            // Kanji: a word or a single character.
            0 => (0..count).for_each(|_| out.push(self.kanji_char(rng))),
            // A sound effect: one katakana repeated, or a few.
            1 => {
                let c = pick_char(rng, KATAKANA);
                (0..count).for_each(|_| out.push(c));
            }
            2 => (0..count).for_each(|_| out.push(pick_char(rng, KATAKANA))),
            _ => (0..count).for_each(|_| out.push(pick_char(rng, HIRAGANA))),
        }
        if rng.chance(0.15) {
            out.push_str(rng.pick(&MARKS[..6]).copied().unwrap_or("！"));
        }
        out
    }

    /// A kanji every Japanese font has.
    fn kanji_char(&self, rng: &mut Rng) -> char {
        rng.pick(&self.kanji).copied().unwrap_or('日')
    }

    /// Invented Japanese of `low` to `high` characters: runs of kanji, hiragana and katakana,
    /// as words and endings come.
    fn japanese(&self, rng: &mut Rng, low: usize, high: usize) -> String {
        let length = low + rng.below(high - low + 1);
        let mut out = String::new();
        let mut count = 0;
        if rng.chance(0.15) {
            out.push(if rng.chance(0.5) { '「' } else { '『' });
        }
        while count < length {
            let run = 1 + rng.below(4);
            match rng.weighted(&[0.45, 0.35, 0.2]) {
                0 => (0..run).for_each(|_| out.push(self.kanji_char(rng))),
                1 => {
                    for _ in 0..run {
                        out.push(pick_char(rng, HIRAGANA));
                        if rng.chance(0.08) {
                            out.push(pick_char(rng, SMALL_KANA));
                        }
                    }
                }
                _ => {
                    for _ in 0..run {
                        out.push(pick_char(rng, KATAKANA));
                    }
                    if rng.chance(0.3) {
                        out.push('ー');
                    }
                }
            }
            count += run;
        }
        if out.starts_with('「') {
            out.push('」');
        } else if out.starts_with('『') {
            out.push('』');
        } else if rng.chance(0.15) {
            out.push_str(rng.pick(&MARKS).copied().unwrap_or("！"));
        }
        out
    }

    /// Japanese with a number or a Latin word in it.
    fn mixed(&self, rng: &mut Rng, kind: Kind) -> String {
        let (low, high) = if kind == Kind::Caption {
            (4, 10)
        } else {
            (2, 5)
        };
        let japanese = self.japanese(rng, low, high);
        let latin = if rng.chance(0.5) {
            (1 + rng.below(2024)).to_string()
        } else {
            latin_words(rng, 1, 1).to_uppercase()
        };
        match rng.below(3) {
            0 => format!("{latin}{japanese}"),
            1 => format!("{japanese}{latin}"),
            _ => format!("{}{latin}{}", self.kanji_char(rng), japanese),
        }
    }
}

/// One to three large Latin letters, digits or marks.
fn big_latin(rng: &mut Rng) -> String {
    let count = 1 + rng.weighted(&[0.65, 0.25, 0.1]);
    let mut out: String = (0..count)
        .map(|_| {
            if rng.chance(0.8) {
                pick_char(rng, "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
            } else {
                pick_char(rng, "0123456789")
            }
        })
        .collect();
    if rng.chance(0.3) {
        out.push_str(rng.pick(&["!", "!!", "?!", "?"]).copied().unwrap_or("!"));
    }
    out
}

/// `low` to `high` invented Latin words, in capitals, title case or lower case.
fn latin_words(rng: &mut Rng, low: usize, high: usize) -> String {
    let words = low + rng.below(high - low + 1);
    let case = rng.weighted(&[0.5, 0.35, 0.15]);
    let mut out = Vec::with_capacity(words);
    for _ in 0..words {
        let syllables = 1 + rng.below(3);
        let mut word = String::new();
        for _ in 0..syllables {
            if rng.chance(0.85) {
                word.push(pick_char(rng, CONSONANTS));
            }
            word.push(pick_char(rng, VOWELS));
            if rng.chance(0.3) {
                word.push(pick_char(rng, CONSONANTS));
            }
        }
        if rng.chance(0.1) {
            word = (1 + rng.below(99)).to_string();
        }
        out.push(match case {
            0 => word.to_uppercase(),
            1 => title(&word),
            _ => word,
        });
    }
    let mut line = out.join(" ");
    if rng.chance(0.15) {
        line.push_str(rng.pick(&["!", ".", "?", "!!"]).copied().unwrap_or("!"));
    }
    line
}

/// A word with its first letter in capitals.
fn title(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// One character of `set`, at random.
fn pick_char(rng: &mut Rng, set: &str) -> char {
    let count = set.chars().count();
    set.chars().nth(rng.below(count)).unwrap_or('ア')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn big_text_is_one_to_three_characters_and_a_mark() {
        let writer = Writer::new(vec!['日', '本', '語']);
        let mut rng = Rng::new(3);
        for _ in 0..500 {
            let t = writer.text(&mut rng, Kind::Big, Script::Japanese);
            let n = t.chars().count();
            assert!((1..=5).contains(&n), "{t}");
            let t = writer.text(&mut rng, Kind::Big, Script::Latin);
            assert!((1..=5).contains(&t.chars().count()), "{t}");
        }
    }

    #[test]
    fn every_kind_and_script_writes_something() {
        let writer = Writer::new(vec!['日']);
        let mut rng = Rng::new(5);
        for kind in [Kind::Big, Kind::Line, Kind::Caption] {
            for script in [Script::Japanese, Script::Latin, Script::Mixed] {
                for _ in 0..50 {
                    assert!(!writer.text(&mut rng, kind, script).trim().is_empty());
                }
            }
        }
    }
}
