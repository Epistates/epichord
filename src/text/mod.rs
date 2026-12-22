//! Text front ends: normalization and grapheme-to-phoneme conversion.
//!
//! A [`Phonemizer`] turns written text of one language into phoneme strings,
//! and a model's [`Vocabulary`] turns those strings into token ids. Add a
//! language by implementing [`Phonemizer`] and routing it in [`phonemizer`].

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::{Error, Result, ensure};

pub mod english;
pub(crate) mod numbers;

/// Most phonemes Kokoro accepts in one phrase.
pub const MAX_PHONEMES: usize = 510;

/// Converts text in one language into phonemes.
pub trait Phonemizer: Send + Sync {
    /// The BCP 47 tag this phonemizer speaks, e.g. `"en-US"`.
    fn language(&self) -> &str;

    /// Split `text` into speakable phrases, in order. Each phrase is short
    /// enough to synthesize on its own, so audio can start early.
    fn phrases(&self, text: &str) -> Vec<String> {
        english::phrases(text)
    }

    /// Phoneme strings for `text`, each at most [`MAX_PHONEMES`] characters.
    fn phonemize(&self, text: &str) -> Result<Vec<String>>;
}

/// BCP 47 tags that have a [`Phonemizer`].
pub const LANGUAGES: [&str; 2] = ["en-US", "en-GB"];

/// The built-in phonemizer for a BCP 47 tag such as `"en-US"` (case-insensitive).
/// The first call for a language decompresses its embedded lexicon.
pub fn phonemizer(language: &str) -> Result<Arc<dyn Phonemizer>> {
    let english = match language.to_ascii_lowercase().as_str() {
        "en-us" => english::English::american()?,
        "en-gb" => english::English::british()?,
        _ => {
            return Err(Error::UnsupportedLanguage { language: language.into(), model: "the text front end".into() });
        }
    };
    Ok(english)
}

/// One synthesizable phrase: phoneme ids padded with the boundary token `0`,
/// and the number of phonemes, which selects the speaker style.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Phrase {
    /// Token ids, starting and ending with `0`.
    pub ids: Vec<i32>,
    /// Number of phonemes in the phrase, including any the model lacks.
    pub length: usize,
}

/// A model's phoneme-to-id table (Kokoro's `config.json` `vocab`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vocabulary {
    ids: HashMap<char, i32>,
}

impl Vocabulary {
    /// Build a table from single-character phonemes and positive ids. Id `0`
    /// is reserved for the phrase boundary.
    pub fn new<S: AsRef<str>>(entries: impl IntoIterator<Item = (S, i32)>) -> Result<Self> {
        let mut ids = HashMap::new();
        for (phoneme, id) in entries {
            let phoneme = phoneme.as_ref();
            let mut chars = phoneme.chars();
            let (Some(c), None) = (chars.next(), chars.next()) else {
                return Err(Error::checkpoint(format!("vocabulary entry {phoneme:?} is not one character")));
            };
            ensure!(id > 0, "vocabulary id {id} of {phoneme:?} is reserved");
            ids.insert(c, id);
        }
        Ok(Self { ids })
    }

    /// The id of one phoneme.
    pub fn id(&self, phoneme: char) -> Option<i32> {
        self.ids.get(&phoneme).copied()
    }

    /// Number of phonemes.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Largest id, or `0` when empty.
    pub fn max_id(&self) -> i32 {
        self.ids.values().copied().max().unwrap_or(0)
    }

    /// Ids for one phoneme string. Phonemes outside the table are skipped, as
    /// in the reference pipeline.
    pub fn encode(&self, phonemes: &str) -> Result<Phrase> {
        let tokens: Vec<i32> = phonemes.chars().filter_map(|c| self.id(c)).collect();
        ensure!(!tokens.is_empty(), "No supported phonemes.");
        let ids = std::iter::once(0).chain(tokens).chain(std::iter::once(0)).collect();
        Ok(Phrase { ids, length: phonemes.chars().count() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocabulary_encodes_with_boundaries() {
        let vocabulary = Vocabulary::new([("a", 3), ("ˈ", 7)]).unwrap();
        assert_eq!(vocabulary.len(), 2);
        assert_eq!(vocabulary.max_id(), 7);
        let phrase = vocabulary.encode("ˈa?a").unwrap();
        assert_eq!(phrase.ids, [0, 7, 3, 3, 0]);
        assert_eq!(phrase.length, 4);
        assert!(vocabulary.encode("??").is_err());
        assert!(Vocabulary::new([("ab", 1)]).is_err());
        assert!(Vocabulary::new([("a", 0)]).is_err());
    }

    #[test]
    fn languages_have_phonemizers() {
        for language in LANGUAGES {
            assert_eq!(phonemizer(language).unwrap().language(), language);
        }
        assert!(matches!(phonemizer("ja").err(), Some(Error::UnsupportedLanguage { .. })));
    }
}
