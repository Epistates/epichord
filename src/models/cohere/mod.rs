//! Speech to text: Cohere Transcribe 2.0 (`cohere_asr_v2`), nano and full, original BF16 or
//! MLX-quantized, with rolling previews, draft verification and word timestamps.
//!
//! Everything is sized by the snapshot's `config.json` and `processor_config.json`; prompts come
//! from the processor's `prompt_template` and `prompt_slots` and the snapshot's `tokenizer.json`.
//! Nano defaults to a 20-second request window. Other variants use
//! the checkpoint limit. The engine splits longer audio at pauses.

use std::path::PathBuf;

use crate::error::{Error, Result};
use crate::models::{LoadOptions, Make, SpeechToText, SttKind, SttRequest};
use crate::runtime::CancelToken;
use crate::runtime::mlx::setup;
use crate::types::{Architecture, ModelDir, SpeechToTextInfo, TranscribeOptions, Transcript, TranscriptMode};

use align::Aligner;
use config::Config;
use graph::{Model, Request, WARMUP};
use tokenizer::Tokenizer;

pub(crate) mod align;
pub(crate) mod checkpoint;
pub(crate) mod config;
mod filters;
pub(crate) mod graph;
#[cfg(test)]
mod parity;
mod processor;
pub(crate) mod tables;
pub(crate) mod tokenizer;

#[cfg(feature = "metal")]
pub(crate) mod kernels {
    crate::runtime::kernels! { "cohere" =>
        resample: ["pcm", "fir"] -> "output";
        rotary: ["packed", "scale", "rotation"] -> "out";
        conformer: ["signal", "weights", "bias", "mean", "inv", "gamma", "beta"] -> "out";
        verify: ["scores"] -> "prediction";
    }
}

/// Encoder frames a rolling preview keeps revisable.
const REVISE: usize = 24;
/// Longest proposal, in tokens.
const MAX_PROPOSAL: usize = graph::MAX_DRAFT;

/// What the last rolling preview left behind.
struct History {
    utterance: u64,
    /// Encoder frames cached in the model.
    frames: usize,
    /// Length and identity of the previous input.
    count: usize,
    prefix: PrefixIdentity,
    rate: u32,
    prompt: Vec<i32>,
    /// Where the next request's audio is cut: `WARMUP` frames before the cached ones end.
    offset: usize,
}

/// The text and tokens of the last preview, for draft verification.
struct Last {
    utterance: u64,
    text: String,
    ids: Vec<i32>,
}

/// What `open` learns from a snapshot; sent to the worker thread.
pub(crate) struct Spec {
    name: String,
    files: Vec<PathBuf>,
    config: Config,
    tokenizer: Tokenizer,
    aligner: Option<Aligner>,
    quantize: Option<u8>,
    cpu_unpack_encoder: bool,
    cpu_unpack_decoder: bool,
}

/// A Cohere Transcribe model on its worker thread.
pub(crate) struct Cohere {
    spec: Spec,
    model: Option<Model>,
    history: Option<History>,
    last: Option<Last>,
}

impl std::ops::Deref for Cohere {
    type Target = Spec;

    fn deref(&self) -> &Spec {
        &self.spec
    }
}

/// Session-owned input is append-only until the window moves. For
/// resampled input retain the content check, since its tail may change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefixIdentity {
    Window(usize),
    Fingerprint(u64),
}

impl PrefixIdentity {
    fn new(start: Option<usize>, samples: &[f32]) -> Self {
        match start {
            Some(start) => Self::Window(start),
            None => Self::Fingerprint(fingerprint(samples)),
        }
    }
}

/// FNV-1a over the bits of `samples`, to recognize the audio a preview continues.
fn fingerprint(samples: &[f32]) -> u64 {
    samples.iter().fold(0xcbf2_9ce4_8422_2325, |h, v| (h ^ u64::from(v.to_bits())).wrapping_mul(0x100_0000_01b3))
}

/// The MLX conversion retains the heads but omits the shared alignment
/// tokenizer. Prefer the snapshot itself, then its hub and configured roots.
fn alignment_tokenizer(snapshot: &std::path::Path, roots: &[PathBuf]) -> Option<Vec<u8>> {
    const FILE: &str = "alignment_tokenizer/tokenizer.json";
    if let Ok(bytes) = std::fs::read(snapshot.join(FILE)) {
        return Some(bytes);
    }
    let hub = snapshot.parent().filter(|dir| dir.ends_with("snapshots")).and_then(|dir| dir.parent()?.parent());
    for root in hub.into_iter().chain(roots.iter().map(PathBuf::as_path)) {
        for repo in ["CohereLabs/cohere-transcribe-2.0-nano", "CohereLabs/cohere-transcribe-2.0"] {
            for dir in crate::hub::snapshots(root, repo, None) {
                if let Ok(bytes) = std::fs::read(dir.join(FILE)) {
                    return Some(bytes);
                }
            }
        }
    }
    None
}

fn read(dir: &ModelDir, file: &str) -> Result<Vec<u8>> {
    std::fs::read(dir.path.join(file)).map_err(|error| match error.kind() {
        std::io::ErrorKind::NotFound => Error::MissingFile { model: dir.name(), file: file.into() },
        _ => error.into(),
    })
}

impl Spec {
    /// Inspect a snapshot: small files and safetensors headers only.
    pub(crate) fn inspect(dir: &ModelDir, options: &LoadOptions) -> Result<(SpeechToTextInfo, Self)> {
        if let Some(bits) = options.quantize
            && !matches!(bits, 4 | 8)
        {
            return Err(Error::invalid(format!("Cannot quantize to {bits} bits; use 4 or 8")));
        }
        let config_json = serde_json::from_slice(&read(dir, "config.json")?)?;
        let processor_json = serde_json::from_slice(&read(dir, "processor_config.json")?)?;
        let config = Config::parse(&config_json, &processor_json)?;
        let tokenizer = Tokenizer::from_json(&read(dir, "tokenizer.json")?)?;
        let files = checkpoint::files(&dir.path)?;
        for file in &files {
            if !file.is_file() {
                let file = file.strip_prefix(&dir.path).unwrap_or(file).display().to_string();
                return Err(Error::MissingFile { model: dir.name(), file });
            }
        }
        let header = checkpoint::headers(&files)?;
        let model = &config.model;
        let decoder = &model.decoder_config;
        let embeddings =
            ["model.decoder.embed_tokens.weight", "transf_decoder._decoder.embedding.token_embedding.weight"];
        if !embeddings.iter().any(|name| header.contains_key(*name)) {
            return Err(Error::checkpoint("no decoder embeddings in the weights"));
        }
        if model.quantization.is_none() && header.keys().any(|name| name.ends_with(".scales")) {
            return Err(Error::checkpoint("quantized weights without quantization settings in config.json"));
        }
        if tokenizer.len() > decoder.vocab_size as usize {
            return Err(Error::checkpoint("tokenizer.json is larger than the decoder vocabulary"));
        }
        let mut this = Self {
            name: dir.name(),
            files,
            config: config.clone(),
            tokenizer,
            aligner: None,
            quantize: options.quantize,
            cpu_unpack_encoder: options.cpu_unpack_encoder,
            cpu_unpack_decoder: options.cpu_unpack_decoder,
        };
        // The template starts with the decoder start token, which the reference prepends.
        let sample = match config.processor.languages().first() {
            Some(language) => TranscribeOptions::new().language(language.clone()),
            None => TranscribeOptions::new(),
        };
        if this.prompt(&sample)?.first() != Some(&model.decoder_start_token_id) {
            return Err(Error::checkpoint("the prompt does not start with decoder_start_token_id"));
        }
        // Every prompt must be expressible before the weights load.
        for mode in [TranscriptMode::Verbatim, TranscriptMode::Clean] {
            for language in config.processor.languages() {
                let mut options = TranscribeOptions::new().language(language.clone());
                options.mode = mode;
                this.prompt(&options)?;
            }
        }
        this.aligner = this.aligner(dir, &header, &options.roots)?;
        let f = &config.processor.feature_extractor;
        let auto = config.processor.prompt_slots.get("language").and_then(|s| s.auto.clone());
        let info = SpeechToTextInfo {
            model: dir.name(),
            architecture: Architecture::CohereAsr,
            languages: config.processor.languages().to_vec(),
            detects_language: auto.is_some(),
            max_seconds: f.max_audio_clip_s,
            default_window_seconds: Some(config.window_seconds()),
            sample_rates: tables::COMMON_RATES
                .into_iter()
                .filter(|&r| r == f.sampling_rate || tables::ratio(r, f.sampling_rate).is_some())
                .collect(),
            timestamps: this.aligner.is_some(),
            incremental_previews: true,
        };
        Ok((info, this))
    }

    /// The aligner, when the checkpoint has both heads and the snapshot their tokenizer.
    fn aligner(
        &self,
        dir: &ModelDir,
        header: &std::collections::HashMap<String, checkpoint::Entry>,
        roots: &[PathBuf],
    ) -> Result<Option<Aligner>> {
        let Some(head) = &self.config.model.alignment_head_config else { return Ok(None) };
        let layer = head.word_timestamp_layer;
        let names = [
            [format!("word_timestamp_head.{layer}.weight"), "word_boundary_head.classifier.weight".into()],
            [format!("aux_ctc.heads.{layer}.net.1.weight"), "aux_ctc.boundary_head.out.weight".into()],
        ];
        if !names.iter().any(|pair| pair.iter().all(|n| header.contains_key(n))) {
            return Ok(None);
        }
        let Some(bytes) = alignment_tokenizer(&dir.path, roots) else { return Ok(None) };
        let labels = Tokenizer::from_json(&bytes)?;
        let Some(blank) = labels.id(&tokenizer::WORD_START.to_string()) else { return Ok(None) };
        if blank + 1 != head.vocab_size {
            return Err(Error::checkpoint("the alignment tokenizer does not match the word timestamp head"));
        }
        let p = &self.config.processor;
        let f = &p.feature_extractor;
        Ok(Some(Aligner {
            labels,
            blank,
            subsampling: p.subsampling_factor as usize,
            hop: f64::from(f.hop_length) / f64::from(f.sampling_rate),
            window: p.word_boundary_window_frames,
            penalty: p.word_boundary_penalty,
            min_duration: p.word_boundary_min_duration_frames,
        }))
    }

    fn language(&self, options: &TranscribeOptions) -> Result<Option<String>> {
        self.config.processor.language(&self.name, options)
    }

    fn prompt(&self, options: &TranscribeOptions) -> Result<Vec<i32>> {
        self.config.processor.prompt(&self.name, &self.tokenizer, options)
    }

    /// Input samples per encoder frame at `rate`, when whole.
    fn frame(&self, rate: u32) -> Option<usize> {
        let f = &self.config.processor.feature_extractor;
        let numerator = u64::from(rate) * f.hop_length as u64 * self.config.processor.subsampling_factor as u64;
        numerator.is_multiple_of(u64::from(f.sampling_rate)).then(|| (numerator / u64::from(f.sampling_rate)) as usize)
    }
}

impl Cohere {
    pub(crate) fn new(spec: Spec) -> Self {
        Self { spec, model: None, history: None, last: None }
    }

    /// Inspect a snapshot and prepare the model without loading its weights.
    #[cfg(test)]
    pub(crate) fn inspect(dir: &ModelDir, options: &LoadOptions) -> Result<(SpeechToTextInfo, Self)> {
        let (info, spec) = Spec::inspect(dir, options)?;
        Ok((info, Self::new(spec)))
    }

    fn forget(&mut self) {
        if let Some(model) = &mut self.model {
            model.reset();
        }
        self.history = None;
        self.last = None;
    }
}

impl SpeechToText for Cohere {
    fn load(&mut self) -> Result<()> {
        if self.model.is_none() {
            setup()?;
            self.model = Some(Model::load(
                &self.spec.files,
                &self.spec.config,
                self.spec.quantize,
                self.spec.cpu_unpack_encoder,
                self.spec.cpu_unpack_decoder,
            )?);
        }
        Ok(())
    }

    fn transcribe(&mut self, request: &SttRequest, job: &CancelToken) -> Result<Transcript> {
        let prompt = self.prompt(&request.options)?;
        let language = self.language(&request.options)?;
        let timestamps = request.options.timestamps;
        if timestamps && self.aligner.is_none() {
            return Err(Error::invalid(format!("{} has no word timestamp heads", self.name)));
        }
        self.load()?;
        let samples = &request.audio;
        let (rate, count) = (samples.rate, samples.values.len());
        let f = &self.config.processor.feature_extractor;
        let rate_ok = rate == f.sampling_rate || tables::ratio(rate, f.sampling_rate).is_some();
        let longest = (f64::from(rate) * f.max_audio_clip_s) as usize;
        if !rate_ok || !(rate as usize / 100..=longest).contains(&count) {
            return Err(Error::UnsupportedAudio(format!(
                "{count} samples at {rate} Hz; {} takes 10 ms to {} s",
                self.name, f.max_audio_clip_s
            )));
        }
        let utterance = match request.kind {
            SttKind::Preview { utterance } => Some(utterance),
            SttKind::Final => None,
        };
        let frame = self.frame(rate);
        let (mut previous, mut offset) = (0, 0);
        if let (Some(utterance), Some(history)) = (utterance, &self.history)
            && history.utterance == utterance
            && history.rate == rate
            && history.prompt == prompt
            && count > history.count
            && !timestamps
            && history.prefix == PrefixIdentity::new(request.preview_start, &samples.values[..history.count])
        {
            (previous, offset) = (history.frames, history.offset);
        }
        // Keep REVISE encoder frames revisable; the next preview re-encodes WARMUP frames before
        // them for the filterbank. A final always starts at sample zero.
        let model = self.model.as_mut().ok_or_else(|| Error::invalid("model not loaded"))?;
        let keep = match (utterance, frame) {
            (Some(_), Some(frame)) => (count / frame).saturating_sub(REVISE).min(model.max_frames()),
            _ => 0,
        };
        let keep = if keep < previous { 0 } else { keep };
        if keep == 0 {
            (previous, offset) = (0, 0);
        }
        let proposal = match (&self.last, &request.draft) {
            (Some(last), Some(draft))
                if last.text == *draft && !draft.is_empty() && utterance.is_none_or(|u| u == last.utterance) =>
            {
                &last.ids[..last.ids.len().min(MAX_PROPOSAL)]
            }
            _ => &[],
        };
        let ids = [prompt.as_slice(), proposal].concat();
        self.history = None;
        self.last = None;
        job.check()?;
        let recognized = model.recognize(
            job,
            &Request {
                pcm: &samples.values[offset..],
                rate,
                ids: &ids,
                prompt: prompt.len(),
                partial: utterance.is_some(),
                previous,
                keep,
                align: timestamps,
            },
        )?;
        job.check()?;
        let text = self.tokenizer.decode(&recognized.tokens)?;
        let words = match (&self.aligner, &recognized.alignment) {
            (Some(aligner), Some(a)) => {
                aligner.align(&self.tokenizer, &text, language.as_deref(), &a.ctc, Some(&a.boundary), a.length).0
            }
            _ => Vec::new(),
        };
        if let Some(utterance) = utterance {
            self.last = Some(Last { utterance, text: text.clone(), ids: recognized.tokens });
            if let (true, Some(frame)) = (keep > 0, frame) {
                self.history = Some(History {
                    utterance,
                    frames: keep,
                    count,
                    prefix: PrefixIdentity::new(request.preview_start, &samples.values),
                    rate,
                    prompt,
                    offset: keep.saturating_sub(WARMUP as usize) * frame,
                });
            }
        }
        Ok(Transcript { text, words, preview: utterance.is_some() })
    }

    fn expire(&mut self) {
        self.forget();
    }
}

/// Inspect a Cohere Transcribe snapshot and prepare its constructor.
pub(crate) fn open(dir: &ModelDir, options: &LoadOptions) -> Result<(SpeechToTextInfo, Make<dyn SpeechToText>)> {
    let (info, spec) = Spec::inspect(dir, options)?;
    Ok((info, Box::new(move || Box::new(Cohere::new(spec)) as Box<dyn SpeechToText>)))
}

#[cfg(test)]
pub(crate) mod testing {
    use std::path::PathBuf;

    use crate::types::{Architecture, ModelDir};

    /// Hub folders to search: `EPICHORD_HF_HUB` (`:`-separated), then the standard cache.
    pub(crate) fn hubs() -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> =
            std::env::var_os("EPICHORD_HF_HUB").map(|v| std::env::split_paths(&v).collect()).unwrap_or_default();
        if let Some(home) = std::env::var_os("HOME") {
            out.push(PathBuf::from(home).join(".cache/huggingface/hub"));
        }
        out
    }

    /// The first snapshot of `org/name` with a `config.json`.
    pub(crate) fn snapshot(repo: &str) -> Option<ModelDir> {
        let folder = format!("models--{}", repo.replace('/', "--"));
        for hub in hubs() {
            let Ok(entries) = std::fs::read_dir(hub.join(&folder).join("snapshots")) else { continue };
            let mut found: Vec<PathBuf> =
                entries.flatten().map(|e| e.path()).filter(|p| p.join("config.json").is_file()).collect();
            found.sort();
            if let Some(path) = found.pop() {
                return Some(ModelDir { path, repo: Some(repo.into()), architecture: Architecture::CohereAsr });
            }
        }
        eprintln!("{repo} not found; set EPICHORD_HF_HUB");
        None
    }

    pub(crate) const MLX_NANO: &str = "mlx-community/cohere-transcribe-2.0-nano-8bit";
    pub(crate) const NANO: &str = "CohereLabs/cohere-transcribe-2.0-nano";
    pub(crate) const FULL: &str = "CohereLabs/cohere-transcribe-2.0";
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::testing::{FULL, MLX_NANO, NANO, snapshot};
    use super::*;

    fn reference() -> Value {
        serde_json::from_str(include_str!("../../../tests/fixtures/cohere/reference.json")).unwrap()
    }

    fn inspect(repo: &str) -> Option<(SpeechToTextInfo, Cohere)> {
        Some(Cohere::inspect(&snapshot(repo)?, &LoadOptions::default()).unwrap())
    }

    /// The prompts and detokenizer of the retired `assets/nano.json` table, recorded in
    /// `tests/fixtures/cohere/retired.json`.
    #[test]
    fn matches_the_retired_nano_table() {
        let Some((info, cohere)) = inspect(MLX_NANO) else { return };
        // The MLX conversion keeps both heads but not `alignment_tokenizer/`; a CohereLabs
        // snapshot in the same cache would stand in for it.
        assert!(info.detects_language && info.incremental_previews);
        assert_eq!(info.max_seconds, 35.0);
        assert_eq!(info.default_window_seconds, Some(20.0));
        let retired = tables::tests::retired();
        for (key, ids) in retired["prompts"].as_object().unwrap() {
            let (mode, language) = key.split_once(':').unwrap_or(("verbatim", key));
            let mut options = TranscribeOptions::new();
            if language != "auto" {
                options = options.language(language);
            }
            if mode == "clean" {
                options = options.clean();
            }
            assert_eq!(serde_json::to_value(cohere.prompt(&options).unwrap()).unwrap(), *ids, "{key}");
        }
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        for id in 0..cohere.tokenizer.len() as i32 {
            if !cohere.tokenizer.is_special(id) {
                hash.update(tokenizer::piece_bytes(cohere.tokenizer.piece(id).unwrap()));
            }
            hash.update([0xFF]);
        }
        let digest: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(digest, retired["pieces_sha256"].as_str().unwrap());
    }

    #[test]
    fn tokenizers_match_the_reference() {
        let Some((_, cohere)) = inspect(NANO) else { return };
        let reference = reference();
        for case in reference["cases"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            assert_eq!(cohere.tokenizer.normalize(text), case["normalized"].as_str().unwrap(), "{text}");
            assert_eq!(serde_json::to_value(cohere.tokenizer.encode(text)).unwrap(), case["ids"], "{text}");
            let aligner = cohere.aligner.as_ref().unwrap();
            let folded = case["folded"].as_str().unwrap();
            assert_eq!(aligner.labels.normalize(folded), case["align_normalized"].as_str().unwrap(), "{text}");
            assert_eq!(serde_json::to_value(aligner.labels.encode(folded)).unwrap(), case["align_ids"], "{text}");
            assert_eq!(align::chinese_or_japanese(text), case["no_space"].as_bool().unwrap(), "{text}");
            let targets = aligner.targets(&cohere.tokenizer, text, None);
            let targets: Vec<Value> = targets.into_iter().map(|(w, l)| serde_json::json!([w, l])).collect();
            assert_eq!(Value::Array(targets), case["words"], "{text}");
        }
        for case in reference["decode"].as_array().unwrap() {
            let ids: Vec<i32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(cohere.tokenizer.decode(&ids).unwrap(), case["text"].as_str().unwrap().trim());
        }
        for (key, ids) in reference["prompts"].as_object().unwrap() {
            let (language, mode) = key.split_once('/').unwrap();
            let mut options = TranscribeOptions::new();
            if language != "auto" {
                options = options.language(language);
            }
            if mode == "clean" {
                options = options.clean();
            }
            assert_eq!(serde_json::to_value(cohere.prompt(&options).unwrap()).unwrap(), *ids, "{key}");
        }
    }

    #[test]
    fn validates_languages() {
        let Some((info, cohere)) = inspect(MLX_NANO) else { return };
        assert_eq!(info.languages.len(), 14);
        assert!(info.sample_rates.contains(&44_100) && info.sample_rates.contains(&16_000));
        let language = |code: &str| cohere.language(&TranscribeOptions::new().language(code));
        assert_eq!(language("EN-us").unwrap().as_deref(), Some("en"));
        assert!(matches!(language("xx"), Err(Error::UnsupportedLanguage { .. })));
        assert_eq!(cohere.language(&TranscribeOptions::new()).unwrap(), None);
    }

    #[test]
    fn inspects_every_flavor() {
        for repo in [MLX_NANO, NANO, FULL] {
            let Some(dir) = snapshot(repo) else { continue };
            let (info, cohere) =
                Cohere::inspect(&dir, &LoadOptions { quantize: Some(4), ..Default::default() }).unwrap();
            assert!(info.timestamps || repo == MLX_NANO, "{repo}");
            assert_eq!(info.max_seconds, 35.0);
            assert_eq!(info.default_window_seconds, Some(if repo == FULL { 35.0 } else { 20.0 }));
            let e = &cohere.config.model.encoder_config;
            if repo == FULL {
                assert_eq!((e.hidden_size, e.head_dim(), e.num_hidden_layers), (1280, 160, 48));
            }
        }
        if let Some(dir) = snapshot(NANO) {
            assert!(Cohere::inspect(&dir, &LoadOptions { quantize: Some(3), ..Default::default() }).is_err());
        }
    }

    #[test]
    fn alignment_tokenizer_can_live_in_another_configured_cache() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("other");
        let snapshot = tmp.path().join("mlx");
        let file = root.join(
            "hub/models--CohereLabs--cohere-transcribe-2.0-nano/snapshots/abcdef0/alignment_tokenizer/tokenizer.json",
        );
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, b"fallback").unwrap();
        assert!(alignment_tokenizer(&snapshot, &[]).is_none());
        assert_eq!(alignment_tokenizer(&snapshot, std::slice::from_ref(&root)).unwrap(), b"fallback");
        std::fs::create_dir_all(snapshot.join("alignment_tokenizer")).unwrap();
        std::fs::write(snapshot.join("alignment_tokenizer/tokenizer.json"), b"local").unwrap();
        assert_eq!(alignment_tokenizer(&snapshot, &[root]).unwrap(), b"local");
    }

    #[test]
    fn preview_identity_separates_windows_and_checks_resampled_content() {
        let pcm = [0.0, 1.0];
        let moved = PrefixIdentity::new(Some(1600), &pcm);
        assert_ne!(PrefixIdentity::new(Some(0), &pcm), moved);
        assert_eq!(moved, PrefixIdentity::new(Some(1600), &pcm[..1]));
        let resampled = PrefixIdentity::new(None, &pcm);
        assert_ne!(resampled, moved);
        assert_ne!(resampled, PrefixIdentity::new(None, &[0.0, 0.999]));
        assert_eq!(resampled, PrefixIdentity::new(None, &pcm));
    }
}
