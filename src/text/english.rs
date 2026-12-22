//! English text to Kokoro phonemes, using the regional Misaki lexicons.
//!
//! Stress marks are retained, and Unicode scalars (including combining marks)
//! map straight into Kokoro's fixed phoneme vocabulary. The American and
//! British lexicons are compiled into the binary, gzip-compressed.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, LazyLock, OnceLock};

use flate2::read::GzDecoder;
use regex::Regex;
use serde::Deserialize;
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};
use unicode_segmentation::UnicodeSegmentation;

use crate::error::{Error, Result, ensure};
pub use crate::text::Phrase;
use crate::text::numbers::spell_out;
use crate::text::{MAX_PHONEMES, Phonemizer, Vocabulary};

/// The American lexicon (`misaki` `us_gold` + `us_silver`), gzip-compressed JSON.
static AMERICAN: &[u8] = include_bytes!("../../assets/en-us.json.gz");
/// The British lexicon (`misaki` `gb_gold` + `gb_silver`), gzip-compressed JSON.
static BRITISH: &[u8] = include_bytes!("../../assets/en-gb.json.gz");
/// Longest text accepted by [`English::phonemes`], in UTF-8 bytes.
const MAX_TEXT_BYTES: usize = 8192;

const NAMES: &[(&str, &str)] = &[
    ("epi", "ˈɛpi"),
    ("macos", "mˈæk ˌOˈɛs"),
    ("ios", "ˌIˌOˈɛs"),
    ("ipad", "ˈIpˌæd"),
    ("iphone", "ˈIfˌOn"),
    ("xcode", "ˈɛks kˌOd"),
    ("mlx", "ˌɛmˌɛlˈɛks"),
    ("siri", "sˈɪɹi"),
    ("kokoro", "kˈOkəɹO"),
    ("qwen", "kwˈɛn"),
    ("github", "ɡˈɪthˌʌb"),
    ("wifi", "wˈIfˌI"),
];
const SYMBOL_WORDS: &[(&str, &str)] = &[
    ("%", "percent"),
    ("&", "and"),
    ("@", "at"),
    ("+", "plus"),
    ("=", "equals"),
    ("/", "slash"),
    ("#", "number"),
    ("_", "underscore"),
    ("°", "degrees"),
    ("×", "times"),
    ("→", "to"),
];
const CURRENCIES: &[(char, &str)] = &[('$', "dollar"), ('£', "pound"), ('€', "euro")];
const PUNCTUATION: &str = ".,;:!?()—…";
const PAST_PARTICIPLE_CUES: &[&str] =
    &["had", "has", "have", "already", "just", "previously", "last", "you've", "i've"];
const NOUN_CUES: &[&str] = &["a", "an", "the", "this", "that", "my", "your", "our", "its"];
const VERB_CUES: &[&str] =
    &["to", "please", "can", "could", "would", "should", "will", "must", "may", "let's", "i'll", "we'll", "then"];
const VERB_FOLLOWERS: &[&str] = &["a", "an", "the", "my", "your", "this", "it", "that"];
const LOCATIONS: &[&str] = &["in", "on", "at", "near", "with"];
const VOWELS: &str = "AEIOUQWYæɛɪɑɒəɐɔɜʊʌaeiou";

static TOKENS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[$£€]?[0-9]+(?:,[0-9]{3})*(?:[.:][0-9]+)?|\p{L}+(?:'\p{L}+)*|\S").expect("valid token pattern")
});
static MERIDIEM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b([AaPp])\.[Mm]\.").expect("valid meridiem pattern"));
static LETTER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\p{L}").expect("valid letter pattern"));

fn lookup(table: &[(&'static str, &'static str)], key: &str) -> Option<&'static str> {
    table.iter().find(|(name, _)| *name == key).map(|(_, value)| *value)
}

fn starts_with_letter(token: &str) -> bool {
    LETTER.is_match(token)
}

/// Split `s` after its first `n` characters.
fn split_chars(s: &str, n: usize) -> (&str, &str) {
    let at = s.char_indices().nth(n).map_or(s.len(), |(i, _)| i);
    s.split_at(at)
}

fn drop_last(s: &str, n: usize) -> &str {
    split_chars(s, s.chars().count().saturating_sub(n)).0
}

fn last_char(s: &str) -> Option<char> {
    s.chars().next_back()
}

/// A lexicon table as stored on disk.
#[derive(Deserialize)]
struct Table {
    vocab: HashMap<String, i32>,
    words: HashMap<String, String>,
    variants: Option<HashMap<String, HashMap<String, String>>>,
    region: Option<String>,
}

/// A regional pronunciation lexicon with the phoneme vocabulary it was built for.
#[derive(Debug)]
pub struct English {
    vocab: Vocabulary,
    words: HashMap<String, String>,
    variants: Option<HashMap<String, HashMap<String, String>>>,
    region: Option<String>,
}

/// Decompress and parse an embedded lexicon once per process.
fn embedded(cell: &'static OnceLock<std::result::Result<Arc<English>, String>>, gz: &[u8]) -> Result<Arc<English>> {
    cell.get_or_init(|| {
        let mut json = Vec::new();
        GzDecoder::new(gz).read_to_end(&mut json).map_err(|e| e.to_string())?;
        English::from_json(&json).map(Arc::new).map_err(|e| e.to_string())
    })
    .clone()
    .map_err(|e| Error::invalid(format!("embedded lexicon: {e}")))
}

impl English {
    /// American English (`en-US`), from the embedded lexicon.
    pub fn american() -> Result<Arc<Self>> {
        static CELL: OnceLock<std::result::Result<Arc<English>, String>> = OnceLock::new();
        embedded(&CELL, AMERICAN)
    }

    /// British English (`en-GB`), from the embedded lexicon.
    pub fn british() -> Result<Arc<Self>> {
        static CELL: OnceLock<std::result::Result<Arc<English>, String>> = OnceLock::new();
        embedded(&CELL, BRITISH)
    }

    /// Load a lexicon table in the same JSON format from a file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_json(&std::fs::read(path)?)
    }

    /// Parse a lexicon table: `{"vocab": {…}, "words": {…}, "variants": {…}, "region": "us"|"gb"}`.
    pub fn from_json(json: &[u8]) -> Result<Self> {
        let table: Table = serde_json::from_slice(json)?;
        Ok(Self {
            vocab: Vocabulary::new(table.vocab)?,
            words: table.words,
            variants: table.variants,
            region: table.region,
        })
    }

    /// The phoneme vocabulary the lexicon was written for. Models use their
    /// own `config.json` vocabulary; this one serves [`encode`](Self::encode).
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocab
    }

    fn is_british(&self) -> bool {
        self.region.as_deref() == Some("gb")
    }

    /// The past-tense or plural ending after a stem, per region.
    fn schwa_ending(&self, ending: &str) -> String {
        format!("{}{ending}", if self.is_british() { "ɪ" } else { "ᵻ" })
    }

    fn variant(&self, word: &str, form: &str) -> Option<&str> {
        self.variants.as_ref()?.get(word)?.get(form).map(String::as_str)
    }

    fn sound(&self, token: &str, previous: &str, next: &str) -> String {
        let lower = token.to_lowercase();
        if let Some(special) = lookup(NAMES, &lower) {
            return if self.is_british() { special.replace('O', "Q") } else { special.to_string() };
        }
        match lower.as_str() {
            "i" => return "ˌI".into(),
            "a" => return "ə".into(),
            _ => {}
        }
        if let Some(phones) = self.contextual(&lower, previous, next) {
            return phones.to_string();
        }
        if let Some(value) = self.words.get(token) {
            return value.clone();
        }
        if token != token.to_uppercase()
            && let Some(value) = self.words.get(&lower)
        {
            return value.clone();
        }
        if let Some(phones) = self.inflected(&lower, token) {
            return phones;
        }
        let letters = token.chars().count();
        if letters > 1 && token == token.to_uppercase() && letters <= 5 {
            return self.spell(token);
        }
        if let Some(value) = self.words.get(&lower) {
            return value.clone();
        }
        self.compound(&lower).unwrap_or_else(|| self.spell(token))
    }

    /// Heteronyms: choose the verb, noun or past participle from the words around.
    fn contextual(&self, lower: &str, previous: &str, next: &str) -> Option<&str> {
        let pick = |when: bool, form: &str| when.then(|| self.variant(lower, form)).flatten();
        let past = pick(lower == "read" && PAST_PARTICIPLE_CUES.contains(&previous), "VBN");
        let noun = pick(NOUN_CUES.contains(&previous) && lower != "close", "NOUN");
        let verb = VERB_CUES.contains(&previous)
            || (previous.is_empty() && VERB_FOLLOWERS.contains(&next))
            || (["live", "lives"].contains(&lower) && LOCATIONS.contains(&next));
        past.or(noun).or(pick(verb, "VERB"))
    }

    /// The lexicons omit many regular inflections. Preserve the stem's stress.
    fn inflected(&self, lower: &str, token: &str) -> Option<String> {
        let letters = lower.chars().count();
        if letters > 4 && (lower.ends_with("ed") || lower.ends_with("ing")) {
            let past = lower.ends_with("ed");
            let stem = drop_last(lower, if past { 2 } else { 3 });
            let mut forms = vec![stem.to_string(), format!("{stem}e")];
            let mut tail = stem.chars().rev();
            if tail.next() == tail.next() {
                forms.insert(0, drop_last(stem, 1).to_string());
            }
            if past && stem.ends_with('i') {
                forms.insert(0, format!("{}y", drop_last(stem, 1)));
            }
            for form in forms {
                let verb = self.variant(&form, "VERB").or_else(|| self.words.get(&form).map(String::as_str));
                let Some(base) = verb else { continue };
                let Some(last) = last_char(base) else { continue };
                return Some(if !past {
                    format!("{base}ɪŋ")
                } else if "td".contains(last) {
                    format!("{base}{}", self.schwa_ending("d"))
                } else if "pkfθsʃʧ".contains(last) {
                    format!("{base}t")
                } else {
                    format!("{base}d")
                });
            }
        }
        if token.ends_with('s') {
            let stem = drop_last(lower, if token.ends_with("'s") { 2 } else { 1 });
            if let Some(base) = self.words.get(stem)
                && let Some(last) = last_char(base)
            {
                return Some(if "szʃʒʧʤ".contains(last) {
                    format!("{base}{}", self.schwa_ending("z"))
                } else if "ptkfθ".contains(last) {
                    format!("{base}s")
                } else {
                    format!("{base}z")
                });
            }
        }
        None
    }

    /// Try a compound before spelling an unfamiliar name or identifier.
    fn compound(&self, lower: &str) -> Option<String> {
        let letters = lower.chars().count();
        if !(6..=40).contains(&letters) {
            return None;
        }
        (3..=letters - 3).rev().find_map(|i| {
            let (head, tail) = split_chars(lower, i);
            Some(format!("{}{}", self.words.get(head)?, self.words.get(tail)?))
        })
    }

    fn spell(&self, word: &str) -> String {
        word.nfd()
            .filter(|c| !is_combining_mark(*c))
            .collect::<String>()
            .to_uppercase()
            .chars()
            .filter_map(|c| self.words.get(c.to_string().as_str()))
            .map(String::as_str)
            .collect()
    }

    /// Split text into pronounceable chunks of at most 510 phonemes each.
    pub fn phonemes(&self, text: &str) -> Result<Vec<String>> {
        ensure!(text.len() <= MAX_TEXT_BYTES, "Phrase is too long.");
        let tokens = self.tokenize(text);
        let mut output = Vec::new();
        let mut current = String::new();
        let mut current_len = 0;
        let word = |i: usize| tokens.get(i).map(|t| t.to_lowercase()).unwrap_or_default();
        for (index, token) in tokens.iter().enumerate() {
            if PUNCTUATION.contains(token.as_str()) {
                if !current.is_empty() && current_len < MAX_PHONEMES {
                    current.push_str(token);
                    current_len += token.chars().count();
                }
                continue;
            }
            let previous = if index > 0 { word(index - 1) } else { String::new() };
            let mut phones = self.sound(token, &previous, &word(index + 1));
            if matches!(word(index).as_str(), "the" | "to") {
                phones = self.article(token, phones, tokens.get(index + 1));
            }
            if phones.is_empty() {
                continue;
            }
            let length = phones.chars().count();
            ensure!(length <= MAX_PHONEMES, "Word exceeds Kokoro’s phoneme limit.");
            if current_len + length + 1 > MAX_PHONEMES && !current.is_empty() {
                output.push(std::mem::take(&mut current));
                current_len = 0;
            }
            if !current.is_empty() {
                current.push(' ');
                current_len += 1;
            }
            current.push_str(&phones);
            current_len += length;
        }
        if !current.is_empty() {
            output.push(current);
        }
        ensure!(!output.is_empty(), "No pronounceable text.");
        Ok(output)
    }

    /// "the" and "to" reduce before consonants, and "the" becomes "ði" before vowels.
    fn article(&self, token: &str, phones: String, following: Option<&String>) -> String {
        let next = following.map(|t| self.sound(t, "", "")).unwrap_or_default();
        let Some(first) = next.chars().find(|c| !"ˈˌ".contains(*c)) else {
            return phones;
        };
        let the = token.eq_ignore_ascii_case("the");
        if !VOWELS.contains(first) {
            (if the { "ðə" } else { "tə" }).into()
        } else if the {
            "ði".into()
        } else {
            phones
        }
    }

    /// Normalize text and split it into words, punctuation and spoken numbers.
    fn tokenize(&self, text: &str) -> Vec<String> {
        let text = text.replace(['’', '‘'], "'");
        let text = MERIDIEM.replace_all(&text, "${1}M");
        let mut tokens = Vec::new();
        for found in TOKENS.find_iter(&text) {
            let token = found.as_str();
            if token.chars().any(char::is_numeric) {
                append_number(&mut tokens, token);
            } else if let Some(name) = lookup(SYMBOL_WORDS, token) {
                append(&mut tokens, name);
            } else if starts_with_letter(token)
                && lookup(NAMES, &token.to_lowercase()).is_none()
                && !self.words.contains_key(token)
            {
                append(&mut tokens, &split_camel_case(token));
            } else if starts_with_letter(token) || PUNCTUATION.contains(token) {
                tokens.push(token.to_string());
            }
        }
        tokens
    }

    /// Phoneme ids for every chunk of `text`, using the lexicon's own vocabulary.
    pub fn encode(&self, text: &str) -> Result<Vec<Phrase>> {
        self.phonemes(text)?.iter().map(|phones| self.vocab.encode(phones)).collect()
    }
}

impl Phonemizer for English {
    fn language(&self) -> &str {
        if self.is_british() { "en-GB" } else { "en-US" }
    }

    fn phonemize(&self, text: &str) -> Result<Vec<String>> {
        self.phonemes(text)
    }
}

fn append(tokens: &mut Vec<String>, words: &str) {
    tokens.extend(
        words.split(|c: char| c.is_whitespace() || c == '-' || c == ',').filter(|w| !w.is_empty()).map(String::from),
    );
}

fn split_camel_case(token: &str) -> String {
    let mut out = String::with_capacity(token.len() + 2);
    let mut previous = None;
    for c in token.chars() {
        if previous.is_some_and(|p: char| p.is_ascii_lowercase()) && c.is_ascii_uppercase() {
            out.push(' ');
        }
        out.push(c);
        previous = Some(c);
    }
    out
}

/// Speak an integer. Long or zero-padded digit strings are read digit by digit.
fn integer(digits: &str) -> String {
    let padded = digits.starts_with('0') && digits.len() > 1;
    if let Ok(value) = digits.parse::<i64>()
        && digits.chars().count() <= 12
        && !padded
    {
        return spell_out(value.unsigned_abs());
    }
    digits.chars().filter_map(|c| c.to_digit(10)).map(|d| spell_out(u64::from(d))).collect::<Vec<_>>().join(" ")
}

/// Numbers, decimals, clock times and currency amounts become words.
fn append_number(tokens: &mut Vec<String>, token: &str) {
    let digits: String = token.chars().filter(|c| c.is_numeric() || matches!(c, '.' | ':')).collect();
    let parts: Vec<&str> = digits.split(['.', ':']).filter(|p| !p.is_empty()).collect();
    let Some(whole) = parts.first() else { return };
    append(tokens, &integer(whole));
    if digits.contains(':') && parts.len() == 2 {
        let minutes = parts[1];
        if minutes != "00" {
            if minutes.starts_with('0') {
                append(tokens, "oh");
            }
            append(tokens, &integer(minutes.trim_start_matches('0')));
        }
    } else if parts.len() > 1 {
        append(tokens, "point");
        for digit in parts[1].chars() {
            append(tokens, &integer(digit.encode_utf8(&mut [0; 4])));
        }
    }
    let currency = token.chars().next().and_then(|c| CURRENCIES.iter().find(|(symbol, _)| *symbol == c));
    if let Some((_, name)) = currency {
        append(tokens, &format!("{name}{}", if digits == "1" { "" } else { "s" }));
    }
}

/// Split speech into phrases. Prefer a complete sentence, then a natural
/// clause, with a bounded first phrase so audio can start early.
pub fn phrases(words: &str) -> Vec<String> {
    let mut phrases = Vec::new();
    for sentence in words.split_sentence_bounds() {
        let mut rest = sentence.trim();
        while !rest.is_empty() {
            let end = phrase_end(rest, if phrases.is_empty() { 86 } else { 220 });
            let phrase = rest[..end].trim();
            if !phrase.is_empty() {
                phrases.push(phrase.to_string());
            }
            rest = rest[end..].trim_start();
        }
    }
    phrases
}

/// Byte offset where the next phrase of at most `limit` characters ends.
fn phrase_end(rest: &str, limit: usize) -> usize {
    // Swift String.prefix counts extended grapheme clusters.
    let (mut clause, mut space) = (None, None);
    for (index, (offset, grapheme)) in rest.grapheme_indices(true).enumerate() {
        if index == limit {
            return clause.or(space).unwrap_or(offset);
        }
        if index >= limit / 3 && matches!(grapheme, "," | ";" | ":" | "—") {
            clause = Some(offset + grapheme.len());
        } else if grapheme.starts_with(char::is_whitespace) {
            space = Some(offset);
        }
    }
    rest.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_text_is_one_phrase() {
        assert_eq!(phrases("Hello there."), ["Hello there."]);
        assert_eq!(phrases("One. Two!  Three?"), ["One.", "Two!", "Three?"]);
        assert!(phrases("   ").is_empty());
    }

    #[test]
    fn phrase_limits_count_swift_characters() {
        let prefix = format!("{}e\u{301}", "a".repeat(85));
        assert_eq!(phrases(&format!("{prefix}letter")), [prefix, "letter".to_string()]);
    }

    #[test]
    fn long_sentences_break_at_the_last_clause() {
        let text = "This is a long opening sentence, with a clause that makes it run well beyond the first limit of eighty-six characters.";
        let parts = phrases(text);
        // The only clause mark inside the first 86 characters is the comma.
        assert_eq!(parts[0], "This is a long opening sentence,");
        assert_eq!(parts.join(" "), text);
    }

    #[test]
    fn embedded_vocabularies_match_the_kokoro_config() {
        let config: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/kokoro/config.json")).unwrap();
        let entries = config["vocab"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_i64().unwrap() as i32));
        let vocab = Vocabulary::new(entries).unwrap();
        assert_eq!(vocab.len(), 114);
        let (us, gb) = (English::american().unwrap(), English::british().unwrap());
        assert_eq!(us.vocabulary(), &vocab);
        assert_eq!(gb.vocabulary(), &vocab);
        assert_eq!((us.language(), gb.language()), ("en-US", "en-GB"));
        assert!(Arc::ptr_eq(&us, &English::american().unwrap()));
    }

    #[test]
    fn camel_case_splits_between_lower_and_upper() {
        assert_eq!(split_camel_case("myFileName"), "my File Name");
        assert_eq!(split_camel_case("URL"), "URL");
    }

    #[test]
    fn numbers_read_aloud() {
        let say = |token: &str| {
            let mut tokens = Vec::new();
            append_number(&mut tokens, token);
            tokens.join(" ")
        };
        assert_eq!(say("1,234"), "one thousand two hundred thirty four");
        assert_eq!(say("9:05"), "nine oh five");
        assert_eq!(say("10:00"), "ten");
        assert_eq!(say("3.14"), "three point one four");
        assert_eq!(say("$1"), "one dollar");
        assert_eq!(say("$25"), "twenty five dollars");
        assert_eq!(say("007"), "zero zero seven");
    }
}
