//! Plain data types shared by the public API and every model backend.

use std::fmt;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// A model architecture family this crate can run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Architecture {
    /// Cohere Transcribe 2.0 (`cohere_asr_v2`): nano and full, original BF16 or MLX-quantized.
    CohereAsr,
    /// Kokoro-82M (StyleTTS 2 with an iSTFTNet vocoder): MLX safetensors or the original PyTorch release.
    Kokoro,
    /// An application-provided recognizer.
    CustomSpeechToText,
    /// An application-provided synthesizer.
    CustomTextToSpeech,
}

impl Architecture {
    /// What the architecture does.
    pub fn task(self) -> Task {
        match self {
            Self::CohereAsr | Self::CustomSpeechToText => Task::SpeechToText,
            Self::Kokoro | Self::CustomTextToSpeech => Task::TextToSpeech,
        }
    }
}

impl fmt::Display for Architecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::CohereAsr => "cohere_asr_v2",
            Self::Kokoro => "kokoro",
            Self::CustomSpeechToText => "custom_stt",
            Self::CustomTextToSpeech => "custom_tts",
        })
    }
}

/// A modality an engine can serve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Task {
    /// Speech recognition.
    SpeechToText,
    /// Speech synthesis.
    TextToSpeech,
}

impl Task {
    /// A human-readable name such as `"speech-to-text"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::SpeechToText => "speech-to-text",
            Self::TextToSpeech => "text-to-speech",
        }
    }
}

/// A model snapshot found on disk, before its weights are loaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDir {
    /// The snapshot folder holding `config.json` and the weights.
    pub path: PathBuf,
    /// The Hugging Face repository id, when known (e.g. `CohereLabs/cohere-transcribe-2.0`).
    pub repo: Option<String>,
    /// The detected architecture.
    pub architecture: Architecture,
}

impl ModelDir {
    /// A short name for messages: the repository id, or the folder name.
    pub fn name(&self) -> String {
        self.repo.clone().unwrap_or_else(|| {
            self.path.file_name().map_or_else(|| self.path.display().to_string(), |n| n.to_string_lossy().into_owned())
        })
    }
}

/// How the recognizer should render a transcript.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum TranscriptMode {
    /// Every word as spoken, including disfluencies.
    #[default]
    Verbatim,
    /// Remove disfluencies such as "um" and false starts.
    Clean,
}

/// How to transcribe a clip. Deserializes from partial JSON, rejecting unknown fields.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct TranscribeOptions {
    /// ISO 639-1 code such as `"en"`. `None` lets the model identify the language.
    pub language: Option<String>,
    /// Verbatim or clean transcript.
    pub mode: TranscriptMode,
    /// Also return word timings, when the model supports them.
    pub timestamps: bool,
    /// Window for splitting recordings and retaining live preview context.
    /// Defaults to the engine's recommended duration for this model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_seconds: Option<f64>,
}

impl TranscribeOptions {
    /// Automatic language, verbatim, no timestamps.
    pub fn new() -> Self {
        Self::default()
    }

    /// Transcribe in this language (`"en"`, `"de"`, …).
    #[must_use]
    pub fn language(mut self, code: impl Into<String>) -> Self {
        self.language = Some(code.into());
        self
    }

    /// Remove disfluencies.
    #[must_use]
    pub fn clean(mut self) -> Self {
        self.mode = TranscriptMode::Clean;
        self
    }

    /// Override the window in seconds, from 1 through the checkpoint limit.
    #[must_use]
    pub fn window_seconds(mut self, seconds: f64) -> Self {
        self.window_seconds = Some(seconds);
        self
    }

    /// Request word timings.
    #[must_use]
    pub fn timestamps(mut self) -> Self {
        self.timestamps = true;
        self
    }
}

/// A timed word.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Word {
    /// The word as written in the transcript.
    pub text: String,
    /// Start, in seconds from the start of the audio.
    pub start: f64,
    /// End, in seconds from the start of the audio.
    pub end: f64,
}

/// What was heard.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Transcript {
    /// The words heard.
    pub text: String,
    /// Word timings, when requested and supported.
    pub words: Vec<Word>,
    /// Whether this is a provisional preview that may still change.
    pub preview: bool,
}

impl Transcript {
    /// A final transcript without timestamps.
    pub fn new(text: String) -> Self {
        Self { text, ..Self::default() }
    }
}

/// Timing for automatic turn detection. Milliseconds round up to 10 ms frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "LiveSettings")]
#[non_exhaustive]
pub struct LiveOptions {
    /// Keep soft input and carry the tail across quiet cuts at the turn cap.
    pub dictation: bool,
    /// Voiced input needed to begin a turn, in milliseconds.
    pub speech_onset_ms: u32,
    /// Quiet time before speculative decoding, in milliseconds. Zero disables preparation.
    pub prepare_after_ms: u32,
    /// Quiet time before committing a turn, in milliseconds.
    pub endpoint_ms: u32,
    /// Maximum duration of one turn in seconds, including lead-in.
    pub max_utterance_seconds: u32,
}

// Resolve omitted timings against the selected mode before applying overrides.
#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct LiveSettings {
    dictation: bool,
    speech_onset_ms: Option<u32>,
    prepare_after_ms: Option<u32>,
    endpoint_ms: Option<u32>,
    max_utterance_seconds: Option<u32>,
}

impl From<LiveSettings> for LiveOptions {
    fn from(settings: LiveSettings) -> Self {
        let defaults = if settings.dictation { Self::dictation() } else { Self::default() };
        Self {
            dictation: settings.dictation,
            speech_onset_ms: settings.speech_onset_ms.unwrap_or(defaults.speech_onset_ms),
            prepare_after_ms: settings.prepare_after_ms.unwrap_or(defaults.prepare_after_ms),
            endpoint_ms: settings.endpoint_ms.unwrap_or(defaults.endpoint_ms),
            max_utterance_seconds: settings.max_utterance_seconds.unwrap_or(defaults.max_utterance_seconds),
        }
    }
}

impl Default for LiveOptions {
    fn default() -> Self {
        Self {
            dictation: false,
            speech_onset_ms: 90,
            prepare_after_ms: 240,
            endpoint_ms: 480,
            max_utterance_seconds: 24,
        }
    }
}

impl LiveOptions {
    /// Capture dictated phrases, including soft starts, with a 750 ms pause.
    /// Onset controls when a pause can end a phrase, never which audio is kept.
    pub fn dictation() -> Self {
        Self { dictation: true, speech_onset_ms: 40, endpoint_ms: 750, ..Self::default() }
    }

    /// Start with the standard conversation timings.
    pub fn new() -> Self {
        Self::default()
    }
    /// Voiced input needed to begin a turn, in milliseconds.
    #[must_use]
    pub fn speech_onset_ms(mut self, value: u32) -> Self {
        self.speech_onset_ms = value;
        self
    }
    /// Quiet time before speculative decoding, in milliseconds. Zero disables preparation.
    #[must_use]
    pub fn prepare_after_ms(mut self, value: u32) -> Self {
        self.prepare_after_ms = value;
        self
    }
    /// Quiet time before committing a turn, in milliseconds.
    #[must_use]
    pub fn endpoint_ms(mut self, value: u32) -> Self {
        self.endpoint_ms = value;
        self
    }
    /// Maximum duration of one turn in seconds, including lead-in.
    #[must_use]
    pub fn max_utterance_seconds(mut self, value: u32) -> Self {
        self.max_utterance_seconds = value;
        self
    }
}

/// How to speak. Deserializes from partial JSON, rejecting unknown fields.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct SpeakOptions {
    /// Voice id such as `"af_heart"`. `None` picks the model's default voice.
    pub voice: Option<String>,
    /// Speaking rate, where `1.0` is the voice's natural pace.
    pub speed: f32,
    /// Maximum unread phrases for streaming synthesis. By default the queue
    /// is unbounded. Whole-clip synthesis has no phrase queue.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_buffered_phrases: Option<usize>,
    /// Silence between sentences in milliseconds. None preserves natural padding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sentence_pause_ms: Option<u32>,
    /// Silence at blank lines. None falls back to sentence timing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paragraph_pause_ms: Option<u32>,
    /// Interpret explicit break tags such as `<break time="500ms"/>`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ssml_breaks: bool,
}

impl Default for SpeakOptions {
    fn default() -> Self {
        Self {
            voice: None,
            speed: 1.0,
            max_buffered_phrases: None,
            sentence_pause_ms: None,
            paragraph_pause_ms: None,
            ssml_breaks: false,
        }
    }
}

impl SpeakOptions {
    /// The default voice at natural pace.
    pub fn new() -> Self {
        Self::default()
    }

    /// Speak as this voice.
    #[must_use]
    pub fn voice(mut self, id: impl Into<String>) -> Self {
        self.voice = Some(id.into());
        self
    }

    /// Pause the synthesis worker when this many phrases are awaiting playback.
    /// Use a positive limit. Drain or drop the stream before waiting on another
    /// synthesis request on the same engine.
    #[must_use]
    pub fn max_buffered_phrases(mut self, limit: usize) -> Self {
        self.max_buffered_phrases = Some(limit);
        self
    }

    /// Replace the pause between sentences, in milliseconds (0–60,000).
    #[must_use]
    pub fn sentence_pause_ms(mut self, ms: u32) -> Self {
        self.sentence_pause_ms = Some(ms);
        self
    }
    /// Override the pause at a blank line, in milliseconds (0–60,000).
    #[must_use]
    pub fn paragraph_pause_ms(mut self, ms: u32) -> Self {
        self.paragraph_pause_ms = Some(ms);
        self
    }
    /// Enable the explicit SSML break subset. Other SSML is unsupported.
    #[must_use]
    pub fn ssml_breaks(mut self, enabled: bool) -> Self {
        self.ssml_breaks = enabled;
        self
    }

    /// Speak faster (`> 1.0`) or slower (`< 1.0`).
    #[must_use]
    pub fn speed(mut self, speed: f32) -> Self {
        self.speed = speed;
        self
    }
}

/// Grammatical gender a voice was trained to present, when the model says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Gender {
    /// Female.
    Female,
    /// Male.
    Male,
}

/// An installed voice.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceInfo {
    /// Identifier passed to [`SpeakOptions::voice`], e.g. `"bf_emma"`.
    pub id: String,
    /// BCP 47 language tag such as `"en-US"` or `"en-GB"`.
    pub language: String,
    /// Presented gender, when known.
    pub gender: Option<Gender>,
}

/// What a loaded speech-to-text model can do.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SpeechToTextInfo {
    /// Repository id or folder name.
    pub model: String,
    /// Architecture family.
    pub architecture: Architecture,
    /// Language codes accepted by [`TranscribeOptions::language`].
    pub languages: Vec<String>,
    /// Whether `language: None` (automatic identification) is supported.
    pub detects_language: bool,
    /// Longest clip the model accepts in one pass, in seconds.
    pub max_seconds: f64,
    /// Recommended window in seconds. `None` uses the full model limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_window_seconds: Option<f64>,
    /// Input sample rates accepted without resampling on the CPU.
    pub sample_rates: Vec<u32>,
    /// Whether word timings are available.
    pub timestamps: bool,
    /// Whether rolling previews reuse earlier work.
    pub incremental_previews: bool,
}

impl SpeechToTextInfo {
    /// Window used for splitting and live preview context after request validation.
    pub fn window_seconds(&self, options: &TranscribeOptions) -> f64 {
        options.window_seconds.or(self.default_window_seconds).unwrap_or(self.max_seconds)
    }

    /// A custom recognizer that takes any input rate, detects language and
    /// accepts clips up to `max_seconds`. Set the public fields to refine it.
    pub fn custom(model: impl Into<String>, max_seconds: f64) -> Self {
        Self {
            model: model.into(),
            architecture: Architecture::CustomSpeechToText,
            languages: Vec::new(),
            detects_language: true,
            max_seconds,
            default_window_seconds: None,
            sample_rates: Vec::new(),
            timestamps: false,
            incremental_previews: false,
        }
    }
}

/// What a loaded text-to-speech model can do.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TextToSpeechInfo {
    /// Repository id or folder name.
    pub model: String,
    /// Architecture family.
    pub architecture: Architecture,
    /// Installed voices.
    pub voices: Vec<VoiceInfo>,
    /// The voice used when none is chosen.
    pub default_voice: String,
    /// Output sample rate.
    pub sample_rate: u32,
    /// Supported range for [`SpeakOptions::speed`].
    pub speed: (f32, f32),
}

impl TextToSpeechInfo {
    /// A single-voice synthesizer at natural speed. Add voices or adjust
    /// `speed` before passing the description to [`crate::Engine::custom`].
    pub fn custom(model: impl Into<String>, sample_rate: u32, voice: VoiceInfo) -> Self {
        Self {
            model: model.into(),
            architecture: Architecture::CustomTextToSpeech,
            default_voice: voice.id.clone(),
            voices: vec![voice],
            sample_rate,
            speed: (1.0, 1.0),
        }
    }

    /// The voice called `id`, if installed.
    pub fn voice(&self, id: &str) -> Option<&VoiceInfo> {
        self.voices.iter().find(|v| v.id == id)
    }
}
