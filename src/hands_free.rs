//! Helpers for a host-controlled hands-free session. No microphone, timer or
//! model runs here. Feed consecutive 10 ms frames to [WakeScanner], transcribe
//! candidates locally and verify [WakePhrase::body] again on the final text.
//! A matching phrase does not identify the speaker.

use crate::{Error, Result, Samples};
use std::collections::VecDeque;

/// Opening words accepted by [WakePhrase::body].
#[derive(Clone, Copy, Debug)]
pub enum WakePhrase<'a> {
    /// Epi or Epigram, optionally followed by a command.
    Epi,
    /// Require both the name and a command.
    Command,
    /// Say.
    Say,
    /// Write, right or wright.
    Write,
    /// Either command without a name.
    Either,
    /// A nonempty sequence of up to twelve words.
    Custom(&'a str),
}

impl WakePhrase<'_> {
    /// Return the original suffix, preserving case. A cue alone yields
    /// `Some("")`. Only whole words at the start can match.
    pub fn body(self, text: &str) -> Option<&str> {
        let delimiter = |c: char| !c.is_alphanumeric();
        let mut rest = text;
        let mut count = 0;
        let mut eat = |choices: &[&str]| {
            let start = rest.trim_start_matches(delimiter);
            let end = start.find(delimiter).unwrap_or(start.len());
            if count == 12 || end == 0 || !choices.contains(&start[..end].to_lowercase().as_str()) {
                return false;
            }
            rest = &start[end..];
            count += 1;
            true
        };
        let commands = &["write", "right", "wright", "say"];
        let matched = match self {
            Self::Say => eat(&["say"]),
            Self::Write => eat(&commands[..3]),
            Self::Either => eat(commands),
            Self::Custom(phrase) => {
                phrase.split(delimiter).filter(|s| !s.is_empty()).all(|w| eat(&[&w.to_lowercase()]))
            }
            Self::Epi | Self::Command => {
                let hey = eat(&["hey"]);
                let name = if eat(&["e"]) {
                    if !eat(&["p"]) || !eat(&["i"]) {
                        return None;
                    }
                    true
                } else {
                    eat(&["epi", "eppy", "eppie", "epigram"])
                };
                if name {
                    eat(commands) || matches!(self, Self::Epi)
                } else {
                    let ap = eat(&["ap"]);
                    (ap || eat(&["happy", "effie", "effy", "ephie", "ep", "hippie"]))
                        && (eat(commands) || (ap && hey && matches!(self, Self::Epi)))
                }
            }
        };
        (matched && count > 0)
            .then(|| rest.trim_start_matches(|c: char| c.is_whitespace() || ".,:;!?—-，。！？：".contains(c)))
    }
}

/// Bounded candidate capture. Create a new scanner when entering standby
/// or starting a follow-up window. Feed exactly [Self::frame_samples] per call.
pub struct WakeScanner {
    rate: u32,
    frame: usize,
    audio: VecDeque<f32>,
    floor: f32,
    threshold: f32,
    voiced: usize,
    quiet: usize,
    next: usize,
    follow_up: bool,
}

impl WakeScanner {
    /// Begin standby at the microphone rate (1000 Hz or higher).
    pub fn new(rate: u32) -> Result<Self> {
        if !(1000..=crate::audio::MAX_SAMPLE_RATE).contains(&rate) {
            return Err(Error::invalid("unsupported wake scanner sample rate"));
        }
        Ok(Self {
            rate,
            frame: ((rate + 50) / 100) as usize,
            audio: VecDeque::new(),
            floor: 0.001,
            threshold: 0.004,
            voiced: 0,
            quiet: 0,
            next: 80,
            follow_up: false,
        })
    }

    /// Accept 80 ms of voice in a rolling quarter second without waiting for
    /// a cue. The host decides when this mode is allowed and when it expires.
    pub fn follow_up(rate: u32, threshold: f32) -> Result<Self> {
        if !(threshold.is_finite() && threshold > 0.0) {
            return Err(Error::invalid("expected a positive finite RMS threshold"));
        }
        Ok(Self { follow_up: true, threshold, ..Self::new(rate)? })
    }

    /// Length of one microphone frame.
    pub fn frame_samples(&self) -> usize {
        self.frame
    }

    /// Current RMS threshold, useful for initializing [SpeechPause].
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Return a candidate after 800 ms, then every 500 ms and at a pause.
    /// Silence alone never requests inference. Standby restarts at three seconds.
    pub fn push(&mut self, frame: &[f32]) -> Result<Option<Samples>> {
        if frame.len() != self.frame || frame.iter().any(|x| !x.is_finite()) {
            return Err(Error::invalid("expected one finite microphone frame"));
        }
        let rms = level(frame);
        let loud = rms >= self.threshold;
        self.audio.extend(frame);
        if self.follow_up {
            if self.audio.len() > 25 * self.frame {
                let power = self.audio.drain(..self.frame).map(|x| f64::from(x).powi(2)).sum::<f64>();
                if (power / self.frame as f64).sqrt() as f32 >= self.threshold {
                    self.voiced -= 1;
                }
            }
            self.voiced += usize::from(loud);
            return Ok((self.voiced >= 8).then(|| self.snapshot()));
        }
        if !loud && self.voiced == 0 {
            self.floor = self.floor * 0.98 + rms * 0.02;
            self.threshold = (self.floor * 3.).clamp(0.003, 0.03);
            if self.audio.len() > 20 * self.frame {
                self.audio.drain(..self.frame);
            }
            return Ok(None);
        }
        if loud {
            self.voiced += 1;
            self.quiet = 0;
        } else {
            self.quiet += 1;
        }
        let frames = self.audio.len() / self.frame;
        let end = self.quiet >= 42;
        let result = (self.voiced >= 8 && (frames >= self.next || end)).then(|| self.snapshot());
        if result.is_some() {
            self.next = frames + 50;
        }
        if end || frames >= 300 {
            self.audio.clear();
            self.next = 80;
            self.voiced = 0;
            self.quiet = 0;
        }
        Ok(result)
    }

    fn snapshot(&self) -> Samples {
        Samples::new(self.audio.iter().copied().collect(), self.rate)
    }
}

fn level(frame: &[f32]) -> f32 {
    (frame.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / frame.len() as f64).sqrt() as f32
}

/// Count quiet frames while tolerating brief clicks and steady background noise.
pub struct SpeechPause {
    minimum: f32,
    threshold: f32,
    quiet: usize,
    burst: usize,
    window: VecDeque<f32>,
}

impl SpeechPause {
    /// Start with a positive RMS threshold, typically [WakeScanner::threshold].
    pub fn new(threshold: f32) -> Result<Self> {
        if !(threshold.is_finite() && threshold > 0.) {
            return Err(Error::invalid("expected a positive finite RMS threshold"));
        }
        Ok(Self { minimum: threshold, threshold, quiet: 0, burst: 0, window: VecDeque::with_capacity(36) })
    }

    /// Include one 10 ms frame, starting with any buffered wake audio.
    /// Returns the confirmed pause in milliseconds. A possible speech onset
    /// temporarily returns zero until it can be distinguished from a click.
    pub fn push(&mut self, frame: &[f32]) -> Result<usize> {
        if frame.is_empty() || frame.iter().any(|x| !x.is_finite()) {
            return Err(Error::invalid("expected a finite microphone frame"));
        }
        let rms = level(frame);
        if self.window.len() == 36 {
            self.window.pop_front();
        }
        self.window.push_back(rms);
        self.count(rms);
        if rms >= self.threshold && self.burst < 3 {
            return Ok(0);
        }
        if self.window.len() == 36 {
            let mut levels = [0.; 36];
            for (out, &v) in levels.iter_mut().zip(&self.window) {
                *out = v;
            }
            levels.sort_unstable_by(f32::total_cmp);
            let (low, high) = (levels[3], levels[28]);
            if high < self.minimum || (high <= 0.025 && high <= low * 1.85) {
                let old = self.threshold;
                self.threshold = self.minimum.max(high * 1.6);
                if high >= old && rms < self.threshold {
                    let previous = self.quiet;
                    self.burst = 0;
                    self.quiet = 0;
                    for i in 0..36 {
                        self.count(self.window[i]);
                    }
                    self.quiet = self.quiet.max(previous);
                }
            }
        }
        Ok(self.quiet * 10)
    }

    fn count(&mut self, rms: f32) {
        self.quiet += 1;
        if rms >= self.threshold {
            self.burst = (self.burst + 1).min(3);
            if self.burst == 3 {
                self.quiet = 0;
            }
        } else {
            self.burst = self.burst.saturating_sub(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_only_opening_words_and_recheck_finals() {
        for cue in ["Epi", "Hey Eppy", "Epigram", "E.P.I.", "AP Wright", "Happy right", "Effie say"] {
            assert_eq!(WakePhrase::Epi.body(&format!("{cue}, Send notes.")), Some("Send notes."));
        }
        for text in ["Happy birthday", "AP news", "epic", "I told Epi, write", "Effie called", "Send notes."] {
            assert_eq!(WakePhrase::Epi.body(text), None);
        }
        assert_eq!(WakePhrase::Command.body("Epi, hello"), None);
        assert_eq!(WakePhrase::Command.body("Epi say hello"), Some("hello"));
        assert_eq!(WakePhrase::Custom("take note").body("Take, NOTE! Ship it"), Some("Ship it"));
        assert_eq!(WakePhrase::Custom("  !").body("Ship it"), None);
        assert_eq!(WakePhrase::Write.body("Right. Hello"), Some("Hello"));
    }

    #[test]
    fn silence_never_decodes_and_follow_up_uses_a_rolling_window() {
        let mut scanner = WakeScanner::new(16000).unwrap();
        for _ in 0..600 {
            assert!(scanner.push(&[0.; 160]).unwrap().is_none());
        }
        let mut seeds = 0;
        for _ in 0..700 {
            if let Some(clip) = scanner.push(&[0.04; 160]).unwrap() {
                assert!(clip.duration() <= 3.);
                seeds += 1;
            }
        }
        assert!(seeds > 5);
        let mut scanner = WakeScanner::follow_up(16000, 0.01).unwrap();
        for _ in 0..60 {
            assert!(scanner.push(&[0.008; 160]).unwrap().is_none());
        }
        for _ in 0..7 {
            assert!(scanner.push(&[0.02; 160]).unwrap().is_none());
        }
        assert_eq!(scanner.push(&[0.02; 160]).unwrap().unwrap().len(), 4000);
        for _ in 0..25 {
            scanner.push(&[0.; 160]).unwrap();
        }
        assert_eq!(scanner.voiced, 0);
    }

    #[test]
    fn count_seed_tail_and_steady_noise_without_resetting_on_a_click() {
        for noise in [0., 0.008] {
            let mut pause = SpeechPause::new(0.004).unwrap();
            for _ in 0..40 {
                assert_eq!(pause.push(&[0.04; 160]).unwrap(), 0);
            }
            for i in 1..=150 {
                let elapsed = pause.push(&[if i == 124 { 0.06 } else { noise }; 160]).unwrap();
                assert_eq!(elapsed >= 1500, i == 150);
            }
        }
    }
}
