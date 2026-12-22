//! Engine settings as plain data, for config files and foreign-language bindings.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::api::{Engine, EngineBuilder};
use crate::error::Result;

/// Everything [`EngineBuilder`] can be told, as serializable data. Every field
/// is optional; unknown fields are rejected so typos do not go unnoticed.
///
/// ```
/// let config = epichord::EngineConfig::from_json(r#"{ "quantize": 8, "no_text_to_speech": true }"#)?;
/// assert_eq!(config.quantize, Some(8));
/// # Ok::<(), epichord::Error>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct EngineConfig {
    /// Folders to search for models before the default caches.
    pub search_paths: Vec<PathBuf>,
    /// Search only `search_paths`, not the standard Hugging Face caches.
    pub no_default_search: bool,
    /// Speech-to-text model: repository id or folder. Absent: the best installed.
    pub speech_to_text: Option<String>,
    /// Text-to-speech model: repository id or folder. Absent: the best installed.
    pub text_to_speech: Option<String>,
    /// Do not load a speech-to-text model.
    pub no_speech_to_text: bool,
    /// Do not load a text-to-speech model.
    pub no_text_to_speech: bool,
    /// Quantize to 4 or 8 bits at load time.
    pub quantize: Option<u8>,
    /// Unpack quantized Cohere encoder matrices once on CPU. Uses more RAM.
    pub cpu_unpack_encoder: bool,
    /// Keep quantized decoder projections and embeddings unpacked on CPU. Uses more RAM.
    pub cpu_unpack_decoder: bool,
    /// Maximum extra threads for CPU Kokoro residual blocks, from 0 to 2. Defaults to automatic.
    pub cpu_vocoder_helpers: Option<usize>,
    /// Fetch missing models from the Hugging Face Hub.
    pub download: bool,
    /// Seconds of inactivity after which audio-derived caches are dropped.
    pub idle_timeout_seconds: Option<f64>,
    /// Requests that may wait behind the running one, per model.
    pub queue_limit: Option<usize>,
    /// Largest MLX buffer cache, in bytes.
    pub memory_cache_limit: Option<usize>,
}

impl EngineConfig {
    /// Parse a JSON object. An empty string is the default configuration.
    pub fn from_json(json: &str) -> Result<Self> {
        if json.trim().is_empty() {
            return Ok(Self::default());
        }
        Ok(serde_json::from_str(json)?)
    }

    /// Build the engine this configuration describes.
    pub fn build(&self) -> Result<Engine> {
        EngineBuilder::from_config(self)?.build()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_round_trips_and_rejects_typos() {
        assert_eq!(EngineConfig::from_json("").unwrap(), EngineConfig::default());
        assert_eq!(EngineConfig::from_json("{}").unwrap(), EngineConfig::default());
        let config = EngineConfig::from_json(r#"{"search_paths":["/models"],"download":true}"#).unwrap();
        assert_eq!(config.search_paths, [PathBuf::from("/models")]);
        let again = EngineConfig::from_json(&serde_json::to_string(&config).unwrap()).unwrap();
        assert_eq!(again, config);
        assert!(EngineConfig::from_json(r#"{"quantise": 8}"#).is_err());
        assert!(EngineConfig::from_json("[1]").is_err());
    }
}
