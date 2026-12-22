//! Local speech with MLX or ONNX Runtime.
//! speech-to-text ([Cohere Transcribe](https://huggingface.co/CohereLabs)) and
//! text-to-speech ([Kokoro](https://huggingface.co/hexgrad/Kokoro-82M)) behind
//! one small [`Engine`].
//!
//! ```no_run
//! use epichord::prelude::*;
//!
//! # fn main() -> epichord::Result<()> {
//! // Finds the best installed models in the Hugging Face caches.
//! let engine = Engine::builder().build()?;
//!
//! // Text to speech: a whole clip…
//! let clip = engine.speak("Please open my notes.", SpeakOptions::new().voice("af_heart")).wait()?;
//! clip.write_wav("notes.wav")?;
//!
//! // …or phrase by phrase, as soon as each one is ready.
//! for phrase in engine.speak_stream("First sentence. Second sentence.", SpeakOptions::new()) {
//!     let phrase = phrase?;
//!     println!("{} samples at {} Hz", phrase.values.len(), phrase.rate);
//! }
//!
//! // Request word times when the alignment tokenizer is available.
//! let mut options = TranscribeOptions::new().language("en");
//! options.timestamps = engine.speech_to_text_info().is_some_and(|info| info.timestamps);
//! let heard = engine.transcribe(clip, options).wait()?;
//! println!("{}", heard.text);
//!
//! // Live: push audio as it is captured, preview while the speaker talks.
//! let mut session = engine.transcription(TranscribeOptions::new());
//! session.push(&[0.0; 1600]);
//! if let Ok(preview) = session.preview().wait() {
//!     println!("… {}", preview.text);
//! }
//! println!("{}", session.finish().wait()?.text);
//! # Ok(()) }
//! ```
//!
//! # Concepts
//!
//! * [`Engine`] owns one thread per loaded model and is cheap to clone. Build
//!   it with [`Engine::builder`]; see [`EngineBuilder`] for model discovery,
//!   quantization, downloads and limits, and [`EngineConfig`] for the same as
//!   data.
//! * Requests return a [`Pending`]: block on it, `.await` it in any async
//!   runtime, poll it, or cancel it (dropping it cancels).
//! * [`Transcription`] is a live session; [`SpeechStream`] streams synthesized
//!   phrases.
//! * What can be checked without the model is checked before a request is
//!   queued: unknown voices, languages the model lacks, bad speeds and unusable
//!   audio fail immediately with a typed [`Error`]. Limits only the model knows
//!   (a phrase that is too long, text it cannot pronounce) are reported when the
//!   request runs. Metal builds check for a GPU in `build()`.
//! * [`hub`] finds models on disk, [`audio`] holds [`Samples`] and the voice
//!   activity splitter, [`text`] the English phonemizer.
//!
//! # Platform
//!
//! Use MLX on Apple silicon or ONNX Runtime on Linux and Windows.
//! On other hosts use [`Engine::custom`] and [`backend`].
//!
//! # Features
//!
//! * `metal` (default) enables `mlx` and the GPU kernels.
//! * `mlx` alone runs inference on the CPU on Apple silicon Macs.
//! * `onnx` runs the FP32 ONNX exports on CPU. `cuda` enables NVIDIA acceleration.
//!   Both require a separate ONNX Runtime installation. See the README.
//! * `download` (opt-in): fetch missing models from the Hugging Face Hub
//!   ([`EngineBuilder::download`], `hub::download`).
//!
//! # Adding a model architecture
//!
//! See [`backend`] for implementing a recognizer or synthesizer.

#![warn(missing_docs)]

/// Whether this build includes the native MLX models. A device probe runs
/// separately when opening a model.
pub const HAS_MLX: bool = cfg!(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"));

/// Whether this build uses ONNX Runtime for the built-in models.
pub const HAS_ONNX: bool = cfg!(epichord_onnx);

/// Pinned Epi model revisions for Apple silicon. Parse with [`EngineConfig::from_json`].
pub const EPI_CONFIG_JSON: &str = include_str!("../assets/epi.json");

mod api;
pub mod audio;
pub mod backend;
mod error;
pub mod hands_free;
pub mod hub;
mod models;
pub mod prelude;
mod runtime;
pub mod text;
mod types;

pub use api::{
    ContinuousTranscription, Engine, EngineBuilder, EngineConfig, LiveTranscription, PendingSegment, SpeechStream,
    Transcription,
};
pub use audio::Samples;
pub use error::{Error, Result};
pub use models::detect;
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub use runtime::mlx::peak_memory;
#[cfg(not(all(feature = "mlx", target_os = "macos", target_arch = "aarch64")))]
/// Zero in portable builds, where MLX is absent.
pub fn peak_memory() -> usize {
    0
}
pub use runtime::{CancelToken, Pending};
pub use types::*;
