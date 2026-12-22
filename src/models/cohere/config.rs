//! `config.json` and `processor_config.json` of a `cohere_asr_v2` snapshot. Every dimension of
//! the graph and the frontend comes from here.

use serde::Deserialize;
use serde_json::Value;

use crate::error::{Error, Result};

fn invalid(message: impl Into<String>) -> Error {
    Error::checkpoint(message)
}

/// Rotary settings.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Rope {
    #[serde(default = "Rope::theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_type: Option<String>,
}

impl Rope {
    fn theta() -> f32 {
        10_000.0
    }
}

impl Default for Rope {
    fn default() -> Self {
        Self { rope_theta: Self::theta(), rope_type: None }
    }
}

/// The Conformer encoder.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Encoder {
    pub hidden_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    #[serde(default)]
    pub num_key_value_heads: Option<i32>,
    #[serde(default)]
    pub head_dim: Option<i32>,
    pub intermediate_size: i32,
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub rope_parameters: Rope,
    pub conv_kernel_size: i32,
    pub subsampling_factor: i32,
    pub subsampling_conv_channels: i32,
    pub subsampling_conv_kernel_size: i32,
    pub subsampling_conv_stride: i32,
    pub num_mel_bins: i32,
    #[serde(default = "half")]
    pub feed_forward_residual_scale: f32,
}

fn half() -> f32 {
    0.5
}

impl Encoder {
    pub(crate) fn head_dim(&self) -> i32 {
        self.head_dim.unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub(crate) fn kv_heads(&self) -> i32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// Strided subsampling convolutions: `log2(factor)`.
    pub(crate) fn subsampling_layers(&self) -> usize {
        self.subsampling_factor.max(1).ilog2() as usize
    }
}

/// The Transformer decoder.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Decoder {
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub rope_parameters: Rope,
    #[serde(default = "Decoder::positions")]
    pub max_position_embeddings: usize,
}

impl Decoder {
    fn positions() -> usize {
        4096
    }
}

/// The word timestamp (CTC) and word boundary heads.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Alignment {
    pub word_timestamp_layer: usize,
    pub vocab_size: i32,
    pub word_boundary_layer: usize,
    pub hidden_size: i32,
    pub kernel_size: i32,
    pub word_boundary_dilations: Vec<i32>,
    #[serde(default)]
    pub hidden_act: Option<String>,
}

/// Affine quantization of a converted checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub(crate) struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

/// The quantization block as written, which may name a mode.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct QuantizationBlock {
    pub group_size: i32,
    pub bits: i32,
    #[serde(default)]
    pub mode: Option<String>,
}

/// `config.json`.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Model {
    pub encoder_config: Encoder,
    pub decoder_config: Decoder,
    #[serde(default)]
    pub alignment_head_config: Option<Alignment>,
    pub eos_token_id: i32,
    pub decoder_start_token_id: i32,
    #[serde(default = "yes")]
    pub tie_word_embeddings: bool,
    /// Filled from `quantization` or `quantization_config` by [`Config::parse`].
    #[serde(skip)]
    pub quantization: Option<Quantization>,
}

#[derive(Deserialize)]
struct Blocks {
    #[serde(default)]
    quantization: Option<QuantizationBlock>,
    #[serde(default)]
    quantization_config: Option<QuantizationBlock>,
}

fn yes() -> bool {
    true
}

use super::processor::Processor;

/// Everything the model needs from the two configuration files.
#[derive(Clone, Debug)]
pub(crate) struct Config {
    pub model: Model,
    pub processor: Processor,
}

impl Config {
    /// Bound Nano's default context to reduce insertions on dense, repetitive
    /// speech. The checkpoint limit stays available per request. See AUDIT.md.
    pub(crate) fn window_seconds(&self) -> f64 {
        let e = &self.model.encoder_config;
        let limit = self.processor.feature_extractor.max_audio_clip_s;
        if (e.hidden_size, e.num_hidden_layers, e.head_dim()) == (768, 24, 96) { limit.min(20.0) } else { limit }
    }

    /// Parse and validate both files.
    pub(crate) fn parse(config: &Value, processor: &Value) -> Result<Self> {
        let mut model: Model = serde_json::from_value(config.clone())?;
        let blocks: Blocks = serde_json::from_value(config.clone())?;
        if let Some(block) = blocks.quantization.or(blocks.quantization_config) {
            if block.mode.as_deref().is_some_and(|mode| mode != "affine") || !matches!(block.bits, 2..=8) {
                return Err(invalid("only affine quantization is supported"));
            }
            model.quantization = Some(Quantization { group_size: block.group_size, bits: block.bits });
        }
        let processor: Processor = serde_json::from_value(processor.clone())?;
        let this = Self { model, processor };
        this.validate()?;
        Ok(this)
    }

    fn validate(&self) -> Result<()> {
        let (e, d, f) = (&self.model.encoder_config, &self.model.decoder_config, &self.processor.feature_extractor);
        let positive = [
            e.hidden_size,
            e.num_attention_heads,
            e.intermediate_size,
            e.conv_kernel_size,
            e.subsampling_conv_channels,
            e.subsampling_conv_kernel_size,
            e.subsampling_conv_stride,
            e.num_mel_bins,
            d.vocab_size,
            d.hidden_size,
            d.num_attention_heads,
            d.num_key_value_heads,
            d.head_dim,
            f.n_fft,
            f.win_length,
            f.hop_length,
        ];
        if positive.iter().any(|&v| v <= 0) || e.num_hidden_layers == 0 || d.num_hidden_layers == 0 {
            return Err(invalid("non-positive dimension in config.json"));
        }
        if e.head_dim() * e.num_attention_heads != e.hidden_size || e.head_dim() % 2 != 0 || d.head_dim % 2 != 0 {
            return Err(invalid("encoder heads do not divide the hidden size"));
        }
        if e.kv_heads() != e.num_attention_heads || d.num_attention_heads % d.num_key_value_heads != 0 {
            return Err(invalid("unsupported key/value head grouping"));
        }
        if e.subsampling_factor != self.processor.subsampling_factor
            || e.subsampling_factor < 2
            || !(e.subsampling_factor as u32).is_power_of_two()
            || e.subsampling_conv_stride != 2
        {
            return Err(invalid("unsupported subsampling"));
        }
        if e.conv_kernel_size % 2 == 0 || e.subsampling_conv_kernel_size % 2 == 0 {
            return Err(invalid("convolution kernels must have odd sizes"));
        }
        if e.num_mel_bins != f.feature_size || f.n_fft < f.win_length || f.sampling_rate == 0 {
            return Err(invalid("inconsistent feature settings"));
        }
        if e.num_mel_bins % (1 << e.subsampling_layers()) != 0 {
            return Err(invalid("mel bins do not divide by the subsampling"));
        }
        if !self.model.tie_word_embeddings {
            return Err(invalid("untied output embeddings are not supported"));
        }
        for rope in [&e.rope_parameters, &d.rope_parameters] {
            if rope.rope_type.as_deref().is_some_and(|t| t != "default") {
                return Err(invalid("only default rotary embeddings are supported"));
            }
        }
        if let Some(a) = &self.model.alignment_head_config
            && (a.hidden_size <= 0
                || a.word_timestamp_layer >= e.num_hidden_layers
                || a.word_boundary_layer >= e.num_hidden_layers
                || a.kernel_size % 2 == 0
                || a.hidden_act.as_deref().is_some_and(|act| act != "gelu"))
        {
            return Err(invalid("unsupported alignment_head_config"));
        }
        if !(1.0..=600.0).contains(&f.max_audio_clip_s) {
            return Err(invalid("max_audio_clip_s out of range"));
        }
        Ok(())
    }

    /// Spectrogram frames per second.
    pub(crate) fn frame_rate(&self) -> f64 {
        let f = &self.processor.feature_extractor;
        f64::from(f.sampling_rate) / f64::from(f.hop_length)
    }

    /// Encoder frames of a clip of `seconds`, plus one for the padding frame.
    pub(crate) fn encoder_frames(&self, seconds: f64) -> i32 {
        let mel = (seconds * self.frame_rate()).ceil() as i32 + 1;
        (mel + self.model.encoder_config.subsampling_factor - 1) / self.model.encoder_config.subsampling_factor + 1
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The configuration of Cohere Transcribe 2.0 Nano.
    pub(crate) fn nano() -> Config {
        let config: Value = serde_json::from_str(include_str!("../../../tests/fixtures/cohere/config.json")).unwrap();
        let processor: Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/cohere/processor_config.json")).unwrap();
        Config::parse(&config, &processor).unwrap()
    }

    #[test]
    fn reads_nano() {
        let config = nano();
        let e = &config.model.encoder_config;
        assert_eq!((e.hidden_size, e.head_dim(), e.num_hidden_layers, e.subsampling_layers()), (768, 96, 24, 3));
        assert_eq!(config.model.quantization, Some(Quantization { group_size: 64, bits: 8 }));
        assert_eq!(config.processor.languages().len(), 14);
        assert_eq!(config.processor.prompt_slots["language"].auto.as_deref(), Some("unklang"));
        assert_eq!(config.encoder_frames(35.0), 439);
        assert_eq!(config.window_seconds(), 20.0);
    }
}
