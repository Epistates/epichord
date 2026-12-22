//! Kokoro hyper-parameters from `config.json`.
//!
//! The same file ships with the original PyTorch release (`hexgrad/Kokoro-82M`)
//! and the MLX conversion (`mlx-community/Kokoro-82M-*`).

use std::path::Path;

use serde::Deserialize;

use crate::error::{Error, Result};
use crate::text::Vocabulary;

/// The PL-BERT (ALBERT) text encoder.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub(crate) struct Plbert {
    pub hidden_size: i32,
    pub num_attention_heads: i32,
    pub intermediate_size: i32,
    pub max_position_embeddings: i32,
    pub num_hidden_layers: i32,
}

/// The iSTFTNet vocoder.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub(crate) struct Istftnet {
    pub upsample_rates: Vec<i32>,
    pub upsample_kernel_sizes: Vec<i32>,
    pub upsample_initial_channel: i32,
    pub resblock_kernel_sizes: Vec<i32>,
    pub resblock_dilation_sizes: Vec<Vec<i32>>,
    pub gen_istft_n_fft: i32,
    pub gen_istft_hop_size: i32,
}

#[derive(Deserialize)]
struct Raw {
    n_token: i32,
    hidden_dim: i32,
    style_dim: i32,
    n_layer: i32,
    max_dur: i32,
    #[serde(default = "default_kernel")]
    text_encoder_kernel_size: i32,
    #[serde(default = "default_rate")]
    sample_rate: u32,
    plbert: Plbert,
    istftnet: Istftnet,
    vocab: std::collections::HashMap<String, i32>,
}

fn default_kernel() -> i32 {
    5
}

fn default_rate() -> u32 {
    24_000
}

/// Validated Kokoro configuration.
#[derive(Clone, Debug)]
pub(crate) struct Config {
    /// Phoneme vocabulary size, including the boundary token `0`.
    pub n_token: i32,
    /// Width of the prosody and text encoders.
    pub hidden_dim: i32,
    /// Width of each half of a voice's style vector.
    pub style_dim: i32,
    /// Depth of the text encoder and the duration encoder.
    pub n_layer: i32,
    /// Duration bins per phoneme.
    pub max_dur: i32,
    pub text_encoder_kernel_size: i32,
    pub sample_rate: u32,
    pub plbert: Plbert,
    pub istftnet: Istftnet,
    pub vocab: Vocabulary,
}

/// Harmonics of the sine source above the fundamental (Kokoro's generator fixes 8).
pub(crate) const HARMONICS: i32 = 9;

impl Config {
    /// Read and validate `config.json` in `dir`.
    pub(crate) fn read(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let unsupported = |reason: String| Error::UnsupportedModel { path: dir.to_path_buf(), reason };
        let bytes = std::fs::read(&path).map_err(|e| unsupported(format!("cannot read config.json: {e}")))?;
        Self::parse(&bytes).map_err(|e| match e {
            Error::Json(e) => unsupported(format!("config.json: {e}")),
            Error::Invalid(reason) | Error::InvalidCheckpoint(reason) => unsupported(reason),
            other => other,
        })
    }

    /// Parse and validate the contents of `config.json`.
    pub(crate) fn parse(json: &[u8]) -> Result<Self> {
        let raw: Raw = serde_json::from_slice(json)?;
        let config = Self {
            n_token: raw.n_token,
            hidden_dim: raw.hidden_dim,
            style_dim: raw.style_dim,
            n_layer: raw.n_layer,
            max_dur: raw.max_dur,
            text_encoder_kernel_size: raw.text_encoder_kernel_size,
            sample_rate: raw.sample_rate,
            plbert: raw.plbert,
            istftnet: raw.istftnet,
            vocab: Vocabulary::new(raw.vocab)?,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        let fail = |reason: &str| Err(Error::invalid(reason));
        let positive = [self.n_token, self.hidden_dim, self.style_dim, self.n_layer, self.max_dur];
        if positive.iter().any(|&v| v <= 0) || self.sample_rate == 0 {
            return fail("dimensions must be positive");
        }
        if self.vocab.is_empty() || self.vocab.max_id() >= self.n_token {
            return fail("vocab ids must be below n_token");
        }
        if self.text_encoder_kernel_size % 2 == 0 {
            return fail("text_encoder_kernel_size must be odd");
        }
        let bert = &self.plbert;
        if bert.num_attention_heads <= 0 || bert.hidden_size % bert.num_attention_heads != 0 {
            return fail("plbert.hidden_size must be a multiple of num_attention_heads");
        }
        if bert.num_hidden_layers <= 0 || bert.max_position_embeddings < 3 {
            return fail("plbert needs layers and at least three positions");
        }
        let net = &self.istftnet;
        let stages = net.upsample_rates.len();
        if stages == 0 || net.upsample_kernel_sizes.len() != stages {
            return fail("istftnet needs one kernel size per upsample rate");
        }
        if net.upsample_rates.iter().zip(&net.upsample_kernel_sizes).any(|(&u, &k)| u <= 0 || k < u || (k - u) % 2 != 0)
        {
            return fail("istftnet upsample kernels must exceed their rates by an even amount");
        }
        if net.upsample_initial_channel >> stages == 0 || net.upsample_initial_channel % (1 << stages) != 0 {
            return fail("istftnet upsample_initial_channel is too small");
        }
        if net.resblock_kernel_sizes.is_empty() || net.resblock_dilation_sizes.len() != net.resblock_kernel_sizes.len()
        {
            return fail("istftnet needs one dilation list per resblock kernel");
        }
        let (n_fft, hop) = (net.gen_istft_n_fft, net.gen_istft_hop_size);
        if hop <= 0 || n_fft <= 0 || n_fft % 2 != 0 || n_fft % hop != 0 {
            return fail("istftnet n_fft must be even and a multiple of the hop size");
        }
        Ok(())
    }

    /// Longest phrase, in phonemes (two positions hold the boundary tokens).
    pub(crate) fn max_phonemes(&self) -> usize {
        (self.plbert.max_position_embeddings - 2) as usize
    }

    /// Frequency bins of the inverse STFT.
    pub(crate) fn bins(&self) -> i32 {
        self.istftnet.gen_istft_n_fft / 2 + 1
    }

    /// Output samples per acoustic frame of the decoder (before its 2× upsampling).
    pub(crate) fn source_hop(&self) -> i32 {
        self.istftnet.upsample_rates.iter().product::<i32>() * self.istftnet.gen_istft_hop_size
    }

    /// Whether the custom Metal kernels were written for these shapes. They
    /// assume the released Kokoro-82M: 256-wide LSTMs, 256/128 generator
    /// channels, 11 bins at a 5-sample hop, 300 samples per frame at 24 kHz.
    #[cfg(any(test, feature = "metal"))]
    pub(crate) fn fits_kernels(&self) -> bool {
        let net = &self.istftnet;
        self.hidden_dim == 512
            && self.style_dim == 128
            && self.sample_rate == 24_000
            && net.upsample_rates == [10, 6]
            && net.upsample_initial_channel == 512
            && net.gen_istft_n_fft == 20
            && net.gen_istft_hop_size == 5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("../../../tests/fixtures/kokoro/config.json");

    #[test]
    fn reads_the_released_config() {
        let config = Config::parse(FIXTURE.as_bytes()).unwrap();
        assert_eq!((config.n_token, config.hidden_dim, config.style_dim, config.max_dur), (178, 512, 128, 50));
        assert_eq!(config.vocab.len(), 114);
        assert_eq!(config.vocab.id('ˈ'), Some(156));
        assert_eq!(config.max_phonemes(), 510);
        assert_eq!((config.bins(), config.source_hop()), (11, 300));
        assert!(config.fits_kernels());
    }

    #[test]
    fn rejects_inconsistent_configs() {
        let mut value: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
        value["n_token"] = 100.into();
        assert!(Config::parse(value.to_string().as_bytes()).is_err());
        let mut value: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
        value["istftnet"]["gen_istft_n_fft"] = 21.into();
        assert!(Config::parse(value.to_string().as_bytes()).is_err());
        let mut value: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
        value["istftnet"]["gen_istft_hop_size"] = 4.into();
        let config = Config::parse(value.to_string().as_bytes()).unwrap();
        assert!(!config.fits_kernels(), "other shapes take the plain MLX path");
        assert!(Config::parse(b"{}").is_err());
    }
}
