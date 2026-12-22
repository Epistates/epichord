//! Errors shared by every layer of the engine.

use std::io;
use std::path::PathBuf;

/// Anything that can go wrong while finding models, loading them, transcribing or speaking.
///
/// The enum is `#[non_exhaustive]`: match the variants you care about and keep a
/// fallback arm.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The request was cancelled, or superseded by a more urgent one.
    #[error("cancelled")]
    Cancelled,
    /// Too many requests are already waiting for the model.
    #[error("the speech engine is busy")]
    Busy,
    /// The model worker shut down before the request finished.
    #[error("the speech engine stopped")]
    Closed,
    /// The engine was built without a model for this task.
    #[error("no {0} model is configured. {hint}", hint = model_hint(.0))]
    NoModel(&'static str),
    /// No usable snapshot of a model was found.
    #[error("model {model} not found (searched {})", display_paths(searched))]
    ModelNotFound {
        /// Repository id or path that was requested.
        model: String,
        /// Folders that were searched.
        searched: Vec<PathBuf>,
    },
    /// A folder or checkpoint is not an architecture this crate can run.
    #[error("unsupported model at {}: {reason}", path.display())]
    UnsupportedModel {
        /// The folder that was inspected.
        path: PathBuf,
        /// What was missing or unexpected.
        reason: String,
    },
    /// A file a model needs is missing from its snapshot.
    #[error("{model} is missing {file}")]
    MissingFile {
        /// The model.
        model: String,
        /// The file, relative to the snapshot.
        file: String,
    },
    /// A checkpoint has unexpected tensors, shapes or configuration.
    #[error("invalid checkpoint: {0}")]
    InvalidCheckpoint(String),
    /// The voice is not installed for this model.
    #[error("unknown voice {voice:?}")]
    UnknownVoice {
        /// The requested voice.
        voice: String,
        /// Voices that are available.
        available: Vec<String>,
    },
    /// The model cannot handle this language.
    #[error("language {language:?} is not supported by {model}")]
    UnsupportedLanguage {
        /// The requested language code.
        language: String,
        /// The model.
        model: String,
    },
    /// The audio has an unsupported sample rate, length or content.
    #[error("unsupported audio: {0}")]
    UnsupportedAudio(String),
    /// The text cannot be spoken: empty, unpronounceable or too long.
    #[error("unsupported text: {0}")]
    UnsupportedText(String),
    /// Any other invalid argument.
    #[error("{0}")]
    Invalid(String),
    /// A download failed (only with the `download` feature).
    #[error("download failed: {0}")]
    Download(String),
    /// This build has no native model backend.
    #[error("built-in speech models require mlx on Apple silicon or the onnx or cuda feature. See README for setup")]
    BackendUnavailable,
    /// A speech backend failed or its worker panicked.
    #[error("speech backend: {0}")]
    Backend(String),
    /// MLX reported a failure.
    #[error("MLX: {0}")]
    Mlx(String),
    /// A file could not be read or written.
    #[error(transparent)]
    Io(#[from] io::Error),
    /// A JSON file could not be decoded.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

fn model_hint(task: &str) -> String {
    let repos = crate::hub::DOWNLOAD_DEFAULTS
        .iter()
        .filter(|(t, _)| task.contains(t.name()))
        .map(|(_, repo)| *repo)
        .collect::<Vec<_>>()
        .join(" or ");
    let download =
        if cfg!(feature = "download") && (crate::HAS_MLX || crate::HAS_ONNX) { " or enable download=true" } else { "" };
    format!(
        "Provide a local model path or install {repos} in a Hugging Face cache{download}. See epichord models --supported"
    )
}

fn display_paths(paths: &[PathBuf]) -> String {
    if paths.is_empty() {
        return "nothing".into();
    }
    paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
}

/// The result type used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    pub(crate) fn checkpoint(message: impl Into<String>) -> Self {
        Self::InvalidCheckpoint(message.into())
    }

    /// Whether the request was cancelled or preempted rather than failing.
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }
}

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
macro_rules! from_mlx {
    ($($error:ty),+ $(,)?) => {$(
        impl From<$error> for Error {
            fn from(error: $error) -> Self {
                Self::Mlx(error.to_string())
            }
        }
    )+};
}

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
from_mlx!(
    mlx_rs::error::AsSliceError,
    mlx_rs::error::ConversionError,
    mlx_rs::error::Exception,
    mlx_rs::error::IoError,
    mlx_rs::ops::QuantizationError,
);

/// Return `Error::Invalid` unless the condition holds.
macro_rules! ensure {
    ($condition:expr, $($message:tt)+) => {
        if !$condition {
            return Err($crate::error::Error::invalid(format!($($message)+)));
        }
    };
}
pub(crate) use ensure;

/// Return the given error unless the condition holds.
#[allow(unused_macros)]
macro_rules! require {
    ($condition:expr, $error:expr) => {
        if !$condition {
            return Err($error);
        }
    };
}
#[allow(unused_imports)]
pub(crate) use require;
