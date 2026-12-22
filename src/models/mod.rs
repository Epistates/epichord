//! Model architectures and the contracts every backend implements.
//!
//! # Adding an architecture
//!
//! 1. Add a variant to [`Architecture`](crate::Architecture) and teach [`detect`]
//!    to recognize its snapshot (usually from `config.json`).
//! 2. Add a module here with an `inspect(dir, settings) -> Result<…Info>` that only
//!    reads small files (it runs on the caller's thread), and a type implementing
//!    [`SpeechToText`] or [`TextToSpeech`] that loads its weights lazily in
//!    `load` (it runs on the model's worker thread).
//! 3. Route it in [`open_speech_to_text`] / [`open_text_to_speech`].
//! 4. Keep shape-specific Metal kernels in `kernels/<arch>/` and always keep a
//!    plain MLX fallback for shapes the kernels were not written for.

#[cfg(epichord_onnx)]
pub(crate) mod onnx;

use std::path::Path;

use serde_json::Value;

use crate::audio::Samples;
use crate::error::{Error, Result};
use crate::runtime::CancelToken;
use crate::types::{Architecture, SpeakOptions, TranscribeOptions, Transcript};
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
use crate::types::{ModelDir, SpeechToTextInfo, TextToSpeechInfo};

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod cohere;
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod kokoro;

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
/// Options that affect how weights are loaded.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct LoadOptions {
    /// Quantize unquantized linear layers to this many bits (4 or 8) at load time.
    /// Checkpoints that are already quantized are used as they are.
    pub quantize: Option<u8>,
    /// Keep quantized encoder projections unpacked on CPU.
    pub cpu_unpack_encoder: bool,
    /// Keep quantized decoder projections and embeddings unpacked on CPU. Uses more RAM.
    pub cpu_unpack_decoder: bool,
    /// Maximum extra threads for CPU Kokoro residual blocks, from 0 to 2. Defaults to automatic.
    pub cpu_vocoder_helpers: Option<usize>,
    /// Configured search paths for companion files.
    pub roots: Vec<std::path::PathBuf>,
}

/// One recognition request as the worker sees it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SttRequest {
    /// One model window. Long finals arrive in separate requests.
    pub audio: Samples,
    /// Normalized and validated options.
    pub options: TranscribeOptions,
    /// A full decode or a provisional update.
    pub kind: SttKind,
    /// For append-only previews, the index of the first sample within
    /// this utterance. Equal starts and utterance IDs guarantee a stable
    /// prefix. None for finals and CPU-resampled input.
    pub preview_start: Option<usize>,
    /// Text of the last preview of this utterance, which the model may verify
    /// in one batched pass instead of decoding token by token.
    pub draft: Option<String>,
}

/// How a recognizer can reuse earlier work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SttKind {
    /// Decode from scratch. This includes previews whose window has moved.
    Final,
    /// A provisional transcript of utterance `utterance`. The model may reuse
    /// state from the previous preview of the same utterance.
    Preview {
        /// Unique session utterance identifier.
        utterance: u64,
    },
}

/// A speech recognizer living on its worker thread.
pub trait SpeechToText {
    /// Optional warm-up. Normal requests must work even if warm-up was skipped.
    fn load(&mut self) -> Result<()> {
        Ok(())
    }
    /// Transcribe one request. The audio has already been checked against the
    /// model's [`crate::SpeechToTextInfo`] limits.
    fn transcribe(&mut self, request: &SttRequest, job: &CancelToken) -> Result<Transcript>;
    /// Drop audio-derived state after a quiet period. Weights stay loaded.
    fn expire(&mut self) {}
}

/// A speech synthesizer living on its worker thread.
pub trait TextToSpeech {
    /// Optional warm-up. Normal requests must work even if warm-up was skipped.
    fn load(&mut self) -> Result<()> {
        Ok(())
    }
    /// Speak `text`, handing each phrase's audio to `sink` as soon as it is
    /// ready. `options.voice` is always set and valid.
    fn synthesize(
        &mut self,
        text: &str,
        options: &SpeakOptions,
        job: &CancelToken,
        sink: &mut dyn FnMut(Samples) -> Result<()>,
    ) -> Result<()>;
    /// Drop caches after a quiet period. Weights stay loaded.
    fn expire(&mut self) {}
}

/// Builds the model on its worker thread.
pub(crate) type Make<M> = Box<dyn FnOnce() -> Box<M> + Send>;

/// Read `config.json` in `dir`, if present.
pub(crate) fn config(dir: &Path) -> Result<Option<Value>> {
    let path = dir.join("config.json");
    if !path.is_file() {
        return Ok(None);
    }
    Ok(Some(serde_json::from_slice(&std::fs::read(path)?)?))
}

/// Recognize the architecture of a snapshot folder.
pub fn detect(dir: &Path) -> Result<Architecture> {
    let unsupported = |reason: &str| Error::UnsupportedModel { path: dir.to_path_buf(), reason: reason.into() };
    let config = config(dir)?.ok_or_else(|| unsupported("no config.json"))?;
    if config.get("model_type").and_then(Value::as_str) == Some("cohere_asr_v2") {
        return Ok(Architecture::CohereAsr);
    }
    if (cfg!(epichord_onnx) && config["model_type"] == "style_text_to_speech_2")
        || config.get("istftnet").is_some() && config.get("plbert").is_some()
    {
        return Ok(Architecture::Kokoro);
    }
    Err(unsupported("config.json does not describe a supported architecture"))
}

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
/// Inspect a speech-to-text snapshot and prepare a constructor for its worker.
pub(crate) fn open_speech_to_text(
    dir: &ModelDir,
    options: &LoadOptions,
) -> Result<(SpeechToTextInfo, Make<dyn SpeechToText>)> {
    match dir.architecture {
        Architecture::CohereAsr => cohere::open(dir, options),
        other => Err(Error::UnsupportedModel {
            path: dir.path.clone(),
            reason: format!("{other} is not a speech-to-text architecture"),
        }),
    }
}

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
/// Inspect a text-to-speech snapshot and prepare a constructor for its worker.
pub(crate) fn open_text_to_speech(
    dir: &ModelDir,
    options: &LoadOptions,
) -> Result<(TextToSpeechInfo, Make<dyn TextToSpeech>)> {
    match dir.architecture {
        Architecture::Kokoro => kokoro::open(dir, options),
        other => Err(Error::UnsupportedModel {
            path: dir.path.clone(),
            reason: format!("{other} is not a text-to-speech architecture"),
        }),
    }
}
