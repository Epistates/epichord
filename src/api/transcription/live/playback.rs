//! Epi-style text evidence for overlap with speaker playback.
use std::sync::Arc;
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

fn words(text: &str) -> Vec<String> {
    text.nfd()
        .filter(|c| !is_combining_mark(*c))
        .flat_map(char::to_lowercase)
        .collect::<String>()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

pub(super) struct Reference {
    tokens: Vec<String>,
    letters: Vec<char>,
}

impl Reference {
    pub(super) fn new(text: &str) -> Self {
        let tokens = words(text);
        let letters = tokens.iter().flat_map(|s| s.chars()).collect();
        Self { tokens, letters }
    }

    fn matches(&self, tokens: &[String]) -> bool {
        let query: Vec<_> = tokens.iter().flat_map(|s| s.chars()).collect();
        if query.is_empty() {
            return true;
        }
        if query.len() < 5 {
            // "no" in "notes" is not evidence of an echo.
            return if tokens.len() == 1 {
                self.tokens.contains(&tokens[0])
            } else {
                self.letters.windows(query.len()).any(|s| s == query)
            };
        }
        // Edit distance to any substring. A free prefix allows a microphone
        // to pick up playback that starts in the middle of a sentence.
        let tolerance = query.len() / 5;
        if query.len() > self.letters.len() + tolerance {
            return false;
        }
        let mut row = vec![0; self.letters.len() + 1];
        for (i, c) in query.iter().enumerate() {
            let mut diagonal = row[0];
            row[0] = i + 1;
            let mut best = row[0];
            for (j, other) in self.letters.iter().enumerate() {
                let above = row[j + 1];
                row[j + 1] = (diagonal + usize::from(c != other)).min(1 + above.min(row[j]));
                best = best.min(row[j + 1]);
                diagonal = above;
            }
            if best > tolerance {
                return false;
            }
        }
        true
    }
}

#[derive(Default)]
pub(super) struct Overlap {
    pub(super) reference: Option<Arc<Reference>>,
    candidate: bool,
    interrupted: bool,
}

impl Overlap {
    /// Hold ambiguous previews until another hypothesis supports them.
    /// Always check a final against the original playback, even after a stop.
    pub(super) fn accept(&mut self, text: &str, preview: bool, interrupt: &mut bool) -> bool {
        let Some(reference) = &self.reference else { return true };
        let tokens = words(text);
        if reference.matches(&tokens) {
            self.candidate = false;
            return false;
        }
        if preview && !self.interrupted {
            let control =
                tokens.len() == 1 && matches!(tokens[0].as_str(), "stop" | "cancel" | "pause" | "wait" | "no" | "hey");
            if !control {
                if tokens.len() == 1 && tokens[0].chars().count() < 6 {
                    self.candidate = false;
                    return false;
                }
                if !self.candidate {
                    self.candidate = true;
                    return false;
                }
            }
        }
        if !self.interrupted {
            *interrupt = true;
            self.interrupted = true;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excerpts_controls_and_revised_hypotheses() {
        let mut check = Overlap {
            reference: Some(Arc::new(Reference::new(
                "I saved your notes. I'll remind you to check the calendar. Epi, run it. 你好，今天天气很好。",
            ))),
            ..Default::default()
        };
        let mut stop = false;
        for echo in ["YOUR NOTES…", "I'll remind you to check a calendar.", "Ebi run it", "今天天气很好"] {
            assert!(!check.accept(echo, false, &mut stop));
        }
        assert!(!check.accept("Find my", true, &mut stop));
        assert!(!check.accept("your notes", true, &mut stop));
        assert!(!check.accept("Find my", true, &mut stop));
        assert!(!stop);
        assert!(check.accept("Find my notes", true, &mut stop));
        assert!(stop);
        assert!(!Reference::new("Notes").matches(&words("No!")));
        assert!(Reference::new("Say stop to interrupt").matches(&words("Stop!")));
    }
}
