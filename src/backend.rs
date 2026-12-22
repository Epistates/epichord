//! Plug in a speech model on any target with standard library threads.
//!
//! Each constructor runs once, on its own worker thread, on first use.
//! Only the constructor must be `Send`. The model may keep thread-local state.
//! Poll [`crate::CancelToken::check`] during expensive work and propagate sink
//! errors. Avoid waiting on another request on the same worker.
//!
//! ```
//! use epichord::{CancelToken, Engine, Result, SpeechToTextInfo, Transcript};
//! use epichord::backend::{SpeechToText, SttRequest};
//!
//! struct Recognizer;
//! impl SpeechToText for Recognizer {
//!     fn transcribe(&mut self, request: &SttRequest, job: &CancelToken) -> Result<Transcript> {
//!         job.check()?;
//!         // Replace this sample counter with your decoder.
//!         Ok(Transcript::new(format!("{} samples", request.audio.len())))
//!     }
//! }
//! let mut info = SpeechToTextInfo::custom("counter", 30.0);
//! info.sample_rates = vec![16_000];
//! let engine = Engine::custom().speech_to_text(info, || Recognizer).build()?;
//! let result = engine.transcribe_pcm(&[0.0; 800], 8_000, Default::default()).wait()?;
//! assert_eq!(result.text, "1600 samples");
//! # Ok::<(), epichord::Error>(())
//! ```

use std::time::Duration;

use crate::api::{engine::Parts, validate};
pub use crate::models::{SpeechToText, SttKind, SttRequest, TextToSpeech};
use crate::{Architecture, Engine, Error, Result, SpeechToTextInfo, TextToSpeechInfo};

/// Configures the backends used by [`Engine::custom`]. Unspecified tasks are disabled.
#[must_use]
pub struct Builder(Parts);

impl Default for Builder {
    fn default() -> Self {
        Self(Parts::new())
    }
}

impl Builder {
    /// Supply a recognizer and its capabilities.
    pub fn speech_to_text<M: SpeechToText + 'static>(
        mut self,
        info: SpeechToTextInfo,
        make: impl FnOnce() -> M + Send + 'static,
    ) -> Self {
        self.0.stt = Some((info, Box::new(move || Box::new(make()))));
        self
    }

    /// Supply a synthesizer and its capabilities.
    pub fn text_to_speech<M: TextToSpeech + 'static>(
        mut self,
        info: TextToSpeechInfo,
        make: impl FnOnce() -> M + Send + 'static,
    ) -> Self {
        self.0.tts = Some((info, Box::new(move || Box::new(make()))));
        self
    }

    /// Maximum waiting requests per worker, six by default.
    pub fn queue_limit(mut self, limit: usize) -> Self {
        self.0.queue_limit = limit;
        self
    }

    /// When to call each idle model's `expire` hook, five seconds by default.
    pub fn idle_timeout(mut self, timeout: Duration) -> Self {
        self.0.idle = timeout;
        self
    }

    /// Check the model descriptions and prepare the worker threads.
    pub fn build(self) -> Result<Engine> {
        let parts = self.0;
        if parts.queue_limit == 0 {
            return Err(Error::invalid("queue_limit must be at least 1"));
        }
        if parts.stt.is_none() && parts.tts.is_none() {
            return Err(Error::NoModel("speech-to-text or text-to-speech"));
        }
        if let Some((info, _)) = &parts.stt {
            if info.architecture != Architecture::CustomSpeechToText
                || !info.max_seconds.is_finite()
                || info.max_seconds <= 0.0
                || info.default_window_seconds.is_some_and(|s| !(1.0..=info.max_seconds).contains(&s))
                || (!info.detects_language && info.languages.is_empty())
            {
                return Err(Error::invalid("invalid custom recognizer capabilities"));
            }
            for &rate in &info.sample_rates {
                validate::sample_rate(rate)?;
                if info.max_seconds * f64::from(rate) < 1.0 {
                    return Err(Error::invalid("recognizer window must fit at least one sample"));
                }
            }
        }
        if let Some((info, _)) = &parts.tts {
            validate::sample_rate(info.sample_rate)?;
            let (min, max) = info.speed;
            if info.architecture != Architecture::CustomTextToSpeech
                || info.voice(&info.default_voice).is_none()
                || !min.is_finite()
                || !max.is_finite()
                || min <= 0.0
                || !(min..=max).contains(&1.0)
            {
                return Err(Error::invalid("invalid custom synthesizer capabilities"));
            }
        }
        Ok(Engine::assemble(parts))
    }
}
