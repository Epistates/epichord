//! Configuring and building an [`Engine`].

use std::path::PathBuf;
use std::time::Duration;

use crate::api::Engine;
use crate::api::config::EngineConfig;
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
use crate::api::engine::Parts;
use crate::error::{Error, Result};
use crate::hub::{self, Search};
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
use crate::models::{self, LoadOptions};
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
use crate::runtime::mlx;
use crate::types::{ModelDir, Task};

/// Which model serves a task.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Choice {
    /// The best installed model (and, with downloads on, the preferred one).
    Auto,
    /// A repository id (`org/name`, optionally `@revision`) or a folder.
    Named(String),
    /// No model: the engine cannot do this task.
    Off,
}

/// Configures an [`Engine`]; start with [`Engine::builder`].
///
/// ```no_run
/// use std::time::Duration;
/// use epichord::Engine;
///
/// let engine = Engine::builder()
///     .search_path("/Volumes/Models/huggingface/hub")
///     .speech_to_text("CohereLabs/cohere-transcribe-2.0-nano")
///     .text_to_speech("hexgrad/Kokoro-82M")
///     .idle_timeout(Duration::from_secs(30))
///     .build()?;
/// # Ok::<(), epichord::Error>(())
/// ```
///
/// Models are located eagerly (so a wrong name fails in [`build`](Self::build))
/// but their weights load on first use, or at [`Engine::warm_up`].
#[derive(Clone, Debug)]
#[must_use]
pub struct EngineBuilder {
    paths: Vec<PathBuf>,
    defaults: bool,
    stt: Choice,
    tts: Choice,
    quantize: Option<u8>,
    cpu_unpack_encoder: bool,
    cpu_unpack_decoder: bool,
    cpu_vocoder_helpers: Option<usize>,
    download: bool,
    idle: Duration,
    queue_limit: usize,
    cache_limit: Option<usize>,
}

impl Default for EngineBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineBuilder {
    /// The defaults: best installed models for both tasks, searched in the
    /// standard Hugging Face caches, no downloads.
    pub fn new() -> Self {
        Self {
            paths: Vec::new(),
            defaults: true,
            stt: Choice::Auto,
            tts: Choice::Auto,
            quantize: None,
            cpu_unpack_encoder: false,
            cpu_unpack_decoder: false,
            cpu_vocoder_helpers: None,
            download: false,
            idle: crate::runtime::worker::IDLE,
            queue_limit: crate::runtime::worker::QUEUE_LIMIT,
            cache_limit: None,
        }
    }

    /// Apply a [`EngineConfig`], for example one read from a JSON file.
    pub fn from_config(config: &EngineConfig) -> Result<Self> {
        let mut builder = Self::new();
        builder.paths.clone_from(&config.search_paths);
        builder.defaults = !config.no_default_search;
        builder.stt = choice(config.speech_to_text.as_deref(), config.no_speech_to_text);
        builder.tts = choice(config.text_to_speech.as_deref(), config.no_text_to_speech);
        builder.quantize = config.quantize;
        builder.cpu_unpack_encoder = config.cpu_unpack_encoder;
        builder.cpu_unpack_decoder = config.cpu_unpack_decoder;
        builder.cpu_vocoder_helpers = config.cpu_vocoder_helpers;
        builder.download = config.download;
        if let Some(seconds) = config.idle_timeout_seconds {
            builder.idle = Duration::try_from_secs_f64(seconds).map_err(|_| {
                Error::invalid(format!("idle_timeout_seconds must be a non-negative number, not {seconds}"))
            })?;
        }
        if let Some(limit) = config.queue_limit {
            builder.queue_limit = limit;
        }
        builder.cache_limit = config.memory_cache_limit;
        Ok(builder)
    }

    /// Look for models in this folder first: a Hugging Face cache, an
    /// `HF_HOME`, a model folder, or a folder of model folders. Repeatable;
    /// folders are searched in the order given, before the default caches
    /// (`HF_HUB_CACHE`, `HF_HOME`, `~/.cache/huggingface/hub`).
    pub fn search_path(mut self, folder: impl Into<PathBuf>) -> Self {
        self.paths.push(folder.into());
        self
    }

    /// Search only the folders added with [`search_path`](Self::search_path),
    /// not the default Hugging Face caches (`true` by default).
    pub fn search_defaults(mut self, search: bool) -> Self {
        self.defaults = search;
        self
    }

    /// Use this speech-to-text model: a repository id such as
    /// `"CohereLabs/cohere-transcribe-2.0-nano"` (optionally `@revision`) or a
    /// model folder. Without this call the best installed one is used.
    pub fn speech_to_text(mut self, model: impl Into<String>) -> Self {
        self.stt = Choice::Named(model.into());
        self
    }

    /// Use this text-to-speech model; see [`speech_to_text`](Self::speech_to_text).
    pub fn text_to_speech(mut self, model: impl Into<String>) -> Self {
        self.tts = Choice::Named(model.into());
        self
    }

    /// Do not load any speech-to-text model.
    pub fn no_speech_to_text(mut self) -> Self {
        self.stt = Choice::Off;
        self
    }

    /// Do not load any text-to-speech model.
    pub fn no_text_to_speech(mut self) -> Self {
        self.tts = Choice::Off;
        self
    }

    /// Quantize unquantized linear layers to 4 or 8 bits when loading, to save
    /// memory. Checkpoints that are already quantized are used as they are.
    pub fn quantize(mut self, bits: u8) -> Self {
        self.quantize = Some(bits);
        self
    }

    /// Unpack quantized Cohere encoder projections to float32 once at load
    /// time for faster repeated CPU inference. Increases resident memory.
    /// Disabled by default. Has no effect on Metal or unquantized models.
    pub fn cpu_unpack_encoder(mut self, enabled: bool) -> Self {
        self.cpu_unpack_encoder = enabled;
        self
    }

    /// Keep quantized Cohere decoder projections and token embeddings in
    /// float32 for faster CPU generation. Independent of the encoder option.
    /// Disabled by default. Has no effect on Metal or unquantized models.
    pub fn cpu_unpack_decoder(mut self, enabled: bool) -> Self {
        self.cpu_unpack_decoder = enabled;
        self
    }

    /// Limit extra threads for the CPU Kokoro vocoder to 0, 1 or 2.
    /// The default uses up to two, subject to available parallelism and
    /// buffer size. Use zero for serial branches when sharing the CPU.
    /// This setting does not limit Accelerate or MLX threads or affect Metal.
    pub fn cpu_vocoder_helpers(mut self, limit: usize) -> Self {
        self.cpu_vocoder_helpers = Some(limit);
        self
    }

    /// Fetch missing models from the Hugging Face Hub into the first search
    /// folder (needs the `download` cargo feature). Applies to models named
    /// explicitly and, for tasks left on automatic, to the preferred model
    /// (see [`hub::DOWNLOAD_DEFAULTS`]). Off by default: nothing touches the network.
    pub fn download(mut self, download: bool) -> Self {
        self.download = download;
        self
    }

    /// Drop audio-derived caches after this long without requests (5 s by default).
    pub fn idle_timeout(mut self, idle: Duration) -> Self {
        self.idle = idle;
        self
    }

    /// How many requests may wait behind the running one per model (6 by
    /// default); more fail with [`Error::Busy`]. At least 1.
    pub fn queue_limit(mut self, limit: usize) -> Self {
        self.queue_limit = limit;
        self
    }

    /// Largest MLX buffer cache kept between requests, in bytes (384 MiB by
    /// default). MLX's cache is shared by the whole process.
    pub fn memory_cache_limit(mut self, bytes: usize) -> Self {
        self.cache_limit = Some(bytes);
        self
    }

    /// The model search this builder describes.
    pub fn search(&self) -> Search {
        let search = if self.defaults { Search::new() } else { Search::empty() };
        self.paths.iter().fold(search, |search, folder| search.path(folder))
    }

    /// Locate the models and create the engine.
    ///
    /// # Errors
    ///
    /// [`Error::ModelNotFound`] when a named model is not found (and, with
    /// [`download`](Self::download), could not be fetched);
    /// [`Error::NoModel`] when no model is available for either task;
    /// [`Error::UnsupportedModel`] when a folder is not a supported
    /// architecture or does the other task; [`Error::Invalid`] for bad
    /// settings.
    pub fn build(self) -> Result<Engine> {
        if self.queue_limit == 0 {
            return Err(Error::invalid("queue_limit must be at least 1"));
        }
        if self.cpu_vocoder_helpers.is_some_and(|n| n > 2) {
            return Err(Error::invalid("cpu_vocoder_helpers must be 0, 1 or 2"));
        }
        if self.quantize.is_some_and(|bits| bits != 4 && bits != 8) {
            return Err(Error::invalid("quantize must be 4 or 8 bits"));
        }
        let search = self.search();
        let installed =
            if self.stt == Choice::Auto || self.tts == Choice::Auto { search.discover() } else { Vec::new() };
        let stt = self.locate(&search, &installed, &self.stt, Task::SpeechToText)?;
        let tts = self.locate(&search, &installed, &self.tts, Task::TextToSpeech)?;
        if stt.is_none() && tts.is_none() {
            return Err(Error::NoModel(match (self.stt != Choice::Off, self.tts != Choice::Off) {
                (true, false) => "speech-to-text",
                (false, true) => "text-to-speech",
                _ => "speech-to-text or text-to-speech",
            }));
        }
        #[cfg(epichord_onnx)]
        {
            use crate::{api::engine::Parts, models::onnx};
            if self.quantize.is_some()
                || self.cpu_unpack_encoder
                || self.cpu_unpack_decoder
                || self.cpu_vocoder_helpers.is_some()
                || self.cache_limit.is_some()
            {
                return Err(Error::invalid(
                    "quantization, unpacking, vocoder helpers and memory_cache_limit are MLX-only settings",
                ));
            }
            let mut parts = Parts::new();
            parts.idle = self.idle;
            parts.queue_limit = self.queue_limit;
            parts.stt = stt.as_ref().map(onnx::recognizer).transpose()?;
            parts.tts = tts.as_ref().map(onnx::speaker).transpose()?;
            Ok(Engine::assemble(parts))
        }
        #[cfg(not(any(epichord_onnx, all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))))]
        {
            Err(Error::BackendUnavailable)
        }
        #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
        {
            #[cfg(feature = "metal")]
            mlx::probe_gpu()?;
            let load = LoadOptions {
                quantize: self.quantize,
                cpu_unpack_encoder: self.cpu_unpack_encoder,
                cpu_unpack_decoder: self.cpu_unpack_decoder,
                cpu_vocoder_helpers: self.cpu_vocoder_helpers,
                roots: search.roots().to_vec(),
            };
            let mut parts = Parts::new();
            parts.scope = mlx::on_device;
            parts.idle = self.idle;
            parts.queue_limit = self.queue_limit;
            if let Some(dir) = stt {
                parts.stt = Some(models::open_speech_to_text(&dir, &load)?);
            }
            if let Some(dir) = tts {
                parts.tts = Some(models::open_text_to_speech(&dir, &load)?);
            }
            if let Some(bytes) = self.cache_limit {
                mlx::set_cache_limit(bytes)?;
            }
            Ok(Engine::assemble(parts))
        }
    }

    /// Find (and with downloads on, fetch) the model for `task`.
    fn locate(&self, search: &Search, installed: &[ModelDir], choice: &Choice, task: Task) -> Result<Option<ModelDir>> {
        let dir = match choice {
            Choice::Off => return Ok(None),
            Choice::Named(model) => match search.resolve(model) {
                Ok(dir) => dir,
                Err(error @ (Error::ModelNotFound { .. } | Error::MissingFile { .. })) if self.download => {
                    fetch(search, model).map_err(|failure| if is_repo_id(model) { failure } else { error })?
                }
                Err(error) => return Err(error),
            },
            Choice::Auto => match hub::preferred(installed, task).cloned() {
                Some(dir) => dir,
                None if self.download => {
                    let preferred = hub::DOWNLOAD_DEFAULTS.iter().find(|(wanted, _)| *wanted == task);
                    match preferred {
                        Some((_, repo)) => fetch(search, repo)?,
                        None => return Ok(None),
                    }
                }
                None => return Ok(None),
            },
        };
        if dir.architecture.task() != task {
            return Err(Error::UnsupportedModel {
                path: dir.path,
                reason: format!(
                    "{} is a {} model, not a {} model",
                    dir.repo.as_deref().unwrap_or("this folder"),
                    dir.architecture.task().name(),
                    task.name()
                ),
            });
        }
        Ok(Some(dir))
    }
}

fn choice(model: Option<&str>, off: bool) -> Choice {
    match (off, model) {
        (true, _) => Choice::Off,
        (false, Some(model)) => Choice::Named(model.to_string()),
        (false, None) => Choice::Auto,
    }
}

/// `org/name`, optionally followed by `@revision`, and not an existing folder.
fn is_repo_id(model: &str) -> bool {
    let id = model.split('@').next().unwrap_or(model);
    id.split('/').count() == 2 && id.split('/').all(|part| !part.is_empty()) && !std::path::Path::new(id).exists()
}

/// Download `model` (`org/name[@revision]`) into the first search folder.
fn fetch(search: &Search, model: &str) -> Result<ModelDir> {
    if !is_repo_id(model) {
        return Err(Error::Download(format!("{model} is not a Hugging Face repository id")));
    }
    if !crate::HAS_MLX && !crate::HAS_ONNX {
        return Err(Error::BackendUnavailable);
    }
    let (repo, revision) = match model.split_once('@') {
        Some((repo, revision)) => (repo, Some(revision)),
        None => (model, None),
    };
    download(search, repo, revision)
}

#[cfg(feature = "download")]
fn download(search: &Search, repo: &str, revision: Option<&str>) -> Result<ModelDir> {
    search.download(repo, revision)
}

#[cfg(not(feature = "download"))]
fn download(_: &Search, repo: &str, _: Option<&str>) -> Result<ModelDir> {
    Err(Error::Download(format!("cannot fetch {repo}: epichord was built without the `download` feature")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hermetic() -> (tempfile::TempDir, EngineBuilder) {
        let dir = tempfile::tempdir().unwrap();
        let builder = Engine::builder().search_defaults(false).search_path(dir.path());
        (dir, builder)
    }

    #[test]
    fn empty_cache_suggests_only_relevant_models() {
        let error = Engine::builder().search_defaults(false).no_text_to_speech().build().unwrap_err();
        let hint = error.to_string();
        assert!(hint.contains(hub::DOWNLOAD_DEFAULTS[0].1) && hint.contains("models --supported"));
        assert!(!hint.contains("Kokoro"));
    }

    #[test]
    fn a_named_model_that_is_missing_reports_where_it_looked() {
        let (dir, builder) = hermetic();
        match builder.speech_to_text("nobody/nothing").build() {
            Err(Error::ModelNotFound { model, searched }) => {
                assert_eq!(model, "nobody/nothing");
                assert_eq!(searched, [dir.path().to_path_buf()]);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn an_empty_search_has_no_model() {
        let (_dir, builder) = hermetic();
        assert!(matches!(builder.build(), Err(Error::NoModel(_))));
        assert!(matches!(Engine::builder().no_speech_to_text().no_text_to_speech().build(), Err(Error::NoModel(_))));
    }

    #[test]
    fn settings_are_validated() {
        let (_dir, builder) = hermetic();
        assert!(matches!(builder.clone().queue_limit(0).build(), Err(Error::Invalid(_))));
        assert!(matches!(builder.clone().cpu_vocoder_helpers(3).build(), Err(Error::Invalid(_))));
        for limit in 0..=2 {
            assert!(matches!(builder.clone().cpu_vocoder_helpers(limit).build(), Err(Error::NoModel(_))));
        }
        assert!(matches!(builder.quantize(5).build(), Err(Error::Invalid(_))));
    }

    #[test]
    fn a_folder_that_does_not_exist_is_not_found() {
        let (_dir, builder) = hermetic();
        let result = builder.download(true).speech_to_text("/definitely/not/here").no_text_to_speech().build();
        assert!(matches!(result, Err(Error::ModelNotFound { .. })), "{result:?}");
    }

    #[test]
    fn repo_ids_are_told_from_paths() {
        assert!(is_repo_id("CohereLabs/cohere-transcribe-2.0-nano"));
        assert!(is_repo_id("org/name@abc123"));
        assert!(!is_repo_id("Kokoro-82M"));
        assert!(!is_repo_id("/tmp"));
        assert!(!is_repo_id("a/b/c"));
        assert!(!is_repo_id("/x"));
    }

    #[test]
    fn config_maps_onto_the_builder() {
        let config = EngineConfig::from_json(
            r#"{"search_paths":["/a","/b"],"speech_to_text":"x/y","no_text_to_speech":true,"quantize":8,"cpu_unpack_encoder":true,"cpu_unpack_decoder":true,
                "cpu_vocoder_helpers":0,"download":true,"idle_timeout_seconds":1.5,"queue_limit":2,"memory_cache_limit":1024}"#,
        )
        .unwrap();
        let builder = EngineBuilder::from_config(&config).unwrap();
        assert_eq!(builder.paths, [PathBuf::from("/a"), PathBuf::from("/b")]);
        assert_eq!(builder.stt, Choice::Named("x/y".into()));
        assert_eq!(builder.tts, Choice::Off);
        assert!(builder.cpu_unpack_encoder);
        assert!(builder.cpu_unpack_decoder);
        assert_eq!(builder.cpu_vocoder_helpers, Some(0));
        assert_eq!((builder.quantize, builder.download, builder.queue_limit), (Some(8), true, 2));
        assert_eq!((builder.idle, builder.cache_limit), (Duration::from_millis(1500), Some(1024)));
        let bad = EngineConfig { idle_timeout_seconds: Some(-1.0), ..EngineConfig::default() };
        assert!(EngineBuilder::from_config(&bad).is_err());
    }
}
