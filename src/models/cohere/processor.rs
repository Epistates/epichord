use super::tokenizer::Tokenizer;
use crate::{Error, Result, TranscribeOptions, TranscriptMode};
use serde::Deserialize;

/// The STFT and log-mel frontend.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Features {
    pub feature_size: i32,
    pub sampling_rate: u32,
    pub n_fft: i32,
    pub win_length: i32,
    pub hop_length: i32,
    pub preemphasis: f32,
    #[serde(default)]
    pub dither: f32,
    pub max_audio_clip_s: f64,
}

/// One slot of the decoder prompt template.
#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct Slot {
    pub values: Vec<String>,
    #[serde(default)]
    pub default: Option<String>,
    /// The value that asks the model to identify it (`unklang`).
    #[serde(default)]
    pub auto: Option<String>,
}

/// `processor_config.json`.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Processor {
    pub feature_extractor: Features,
    pub subsampling_factor: i32,
    pub prompt_template: Vec<String>,
    pub prompt_slots: std::collections::BTreeMap<String, Slot>,
    #[serde(default = "Processor::window")]
    pub word_boundary_window_frames: f64,
    #[serde(default = "Processor::penalty")]
    pub word_boundary_penalty: f64,
    #[serde(default = "Processor::duration")]
    pub word_boundary_min_duration_frames: usize,
}

impl Processor {
    fn window() -> f64 {
        48.0
    }
    fn penalty() -> f64 {
        0.05
    }
    fn duration() -> usize {
        6
    }

    pub(crate) fn languages(&self) -> &[String] {
        self.prompt_slots.get("language").map_or(&[], |slot| slot.values.as_slice())
    }
}

impl Processor {
    /// The language code to prompt with, or `None` to identify it.
    pub(crate) fn language(&self, name: &str, options: &TranscribeOptions) -> Result<Option<String>> {
        let Some(code) = &options.language else { return Ok(None) };
        let code = code.trim().to_ascii_lowercase();
        let primary = code.split(['-', '_']).next().unwrap_or_default().to_string();
        if self.languages().contains(&primary) {
            return Ok(Some(primary));
        }
        Err(Error::UnsupportedLanguage { language: code, model: name.to_owned() })
    }

    /// The decoder prompt: the template with its slots filled, one token per piece.
    pub(crate) fn prompt(&self, name: &str, tokenizer: &Tokenizer, options: &TranscribeOptions) -> Result<Vec<i32>> {
        let language = match self.language(name, options)? {
            Some(code) => code,
            None => self
                .prompt_slots
                .get("language")
                .and_then(|s| s.auto.clone())
                .ok_or_else(|| Error::UnsupportedLanguage { language: "auto".into(), model: name.to_owned() })?,
        };
        let mode = match options.mode {
            TranscriptMode::Clean => "clean",
            _ => "verbatim",
        };
        let mut ids = Vec::with_capacity(self.prompt_template.len());
        for piece in &self.prompt_template {
            let mut text = piece.clone();
            for (key, slot) in &self.prompt_slots {
                let marker = format!("{{{key}}}");
                if !text.contains(&marker) {
                    continue;
                }
                let value = match key.as_str() {
                    "language" => language.clone(),
                    "transcript_mode" if slot.values.iter().any(|v| v == mode) => mode.to_string(),
                    "transcript_mode" => return Err(Error::invalid(format!("{name} has no {mode} mode"))),
                    _ => slot
                        .default
                        .clone()
                        .ok_or_else(|| Error::checkpoint(format!("prompt slot {key} has no default")))?,
                };
                text = text.replace(&marker, &value);
            }
            let id =
                tokenizer.id(&text).ok_or_else(|| Error::checkpoint(format!("prompt piece {text} is not a token")))?;
            ids.push(id);
        }
        Ok(ids)
    }
}
