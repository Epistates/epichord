//! Text to speech: Kokoro-82M (StyleTTS 2 with an iSTFTNet vocoder).
//!
//! Loads either release, unmodified:
//!
//! * `mlx-community/Kokoro-82M-*`: `config.json`, `kokoro-v1_0.safetensors`,
//!   `voices/*.safetensors`;
//! * `hexgrad/Kokoro-82M`: `config.json`, `kokoro-v1_0.pth`, `voices/*.pt`,
//!   read by a restricted `torch.save` reader that never executes code.
//!
//! Hyper-parameters and the phoneme vocabulary come from `config.json`. Voices
//! are the packs found in `voices/` whose language has a built-in
//! [`Phonemizer`](crate::text::Phonemizer) (American and British English).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use mlx_rs::Array;

use crate::audio::Samples;
use crate::error::{Error, Result, ensure};
use crate::models::kokoro::checkpoint::Format;
use crate::models::kokoro::config::Config;
use crate::models::kokoro::graph::{Backend, Kokoro};
use crate::models::kokoro::voices::Voice;
use crate::models::{LoadOptions, Make, TextToSpeech};
use crate::runtime::CancelToken;
use crate::runtime::mlx::{StageTimer, setup};
use crate::text::{self, Phonemizer};
use crate::types::{Architecture, ModelDir, SpeakOptions, TextToSpeechInfo};

#[cfg(feature = "metal")]
mod cell;
pub(crate) mod checkpoint;
pub(crate) mod config;
mod cpu;
pub(crate) mod graph;
#[cfg(feature = "metal")]
mod mix;
#[cfg(test)]
mod parity;
pub(crate) mod torch;
pub(crate) mod voices;
#[cfg(any(test, feature = "metal"))]
mod windows;

/// Supported speaking rates, as multiples of the voice's natural pace.
pub(crate) const SPEED: (f32, f32) = (0.5, 2.0);

#[cfg(feature = "metal")]
pub(crate) mod kernels {
    crate::runtime::kernels! { "kokoro" =>
        scan: ["proj", "weights"] -> "history";
        moments: ["x"] -> "moments";
        snake: ["x", "stats", "affine", "alpha"] -> "y";
        overlap: ["magnitude", "phase", "basis", "window"] -> "audio";
    }
}

/// Custom Metal kernels on a GPU stream, Accelerate on the CPU.
fn current_backend() -> Backend {
    #[cfg(not(feature = "metal"))]
    {
        Backend::Cpu
    }
    #[cfg(feature = "metal")]
    {
        use mlx_rs::{DeviceType, Stream};
        let stream = Stream::thread_local_or_default();
        let on_gpu =
            stream.device().and_then(|device| device.get_type()).is_ok_and(|kind| matches!(kind, DeviceType::Gpu));
        if on_gpu { Backend::Metal } else { Backend::Cpu }
    }
}

/// Load the weights of a snapshot and repack them for the graph.
pub(crate) fn load_model(weights: &Path, format: Format, config: Config, backend: Backend) -> Result<Kokoro> {
    let mut timer = StageTimer::start();
    setup()?;
    let source = checkpoint::source(weights, format)?;
    let tensors = checkpoint::kokoro(&source, &config, backend.metal_kernels(&config))?;
    drop(source);
    let model = Kokoro::new(tensors, config, backend)?;
    timer.mark("load.tts", &[])?;
    Ok(model)
}
/// Inspect a Kokoro snapshot on the caller's thread: read `config.json` and
/// list `voices/`. The returned constructor loads nothing; weights load on
/// the worker at the first request or at [`TextToSpeech::load`].
///
/// Kokoro is small and its checkpoints are float32, so `options.quantize`
/// is ignored.
pub(crate) fn open(dir: &ModelDir, options: &LoadOptions) -> Result<(TextToSpeechInfo, Make<dyn TextToSpeech>)> {
    let snapshot = Snapshot::inspect(dir, &options.roots)?;
    let info = TextToSpeechInfo {
        model: snapshot.name.clone(),
        architecture: Architecture::Kokoro,
        voices: snapshot.voices.iter().map(|v| v.info.clone()).collect(),
        default_voice: snapshot.default_voice.clone(),
        sample_rate: snapshot.config.sample_rate,
        speed: SPEED,
    };
    let helpers = options.cpu_vocoder_helpers;
    Ok((info, Box::new(move || Box::new(Speaker::new(snapshot, helpers)))))
}

/// What a snapshot holds, read without touching the weights.
#[derive(Clone, Debug)]
pub(crate) struct Snapshot {
    name: String,
    weights: PathBuf,
    format: Format,
    config: Config,
    voices: Vec<Voice>,
    default_voice: String,
}

impl Snapshot {
    pub(crate) fn inspect(dir: &ModelDir, roots: &[PathBuf]) -> Result<Self> {
        let config = Config::read(&dir.path)?;
        let (weights, format) = checkpoint::weights_file(&dir.path)?
            .ok_or_else(|| Error::MissingFile { model: dir.name(), file: "kokoro-v1_0.safetensors".into() })?;
        let voices = voices::installed(&dir.path, roots)?;
        let default_voice = voices::default_voice(&voices)
            .ok_or_else(|| Error::UnsupportedModel {
                path: dir.path.clone(),
                reason: format!("no voices for {} in voices/", text::LANGUAGES.join(" or ")),
            })?
            .info
            .id
            .clone();
        Ok(Self { name: dir.name(), weights, format, config, voices, default_voice })
    }
}

/// Kokoro on its worker thread.
pub(crate) struct Speaker {
    snapshot: Snapshot,
    helpers: Option<usize>,
    model: Option<Kokoro>,
    /// Voice packs loaded so far, by id.
    packs: HashMap<String, Array>,
}

impl Speaker {
    fn new(snapshot: Snapshot, helpers: Option<usize>) -> Self {
        Self { snapshot, helpers, model: None, packs: HashMap::new() }
    }

    fn model(&mut self) -> Result<&Kokoro> {
        if self.model.is_none() {
            let snapshot = &self.snapshot;
            let mut model = load_model(&snapshot.weights, snapshot.format, snapshot.config.clone(), current_backend())?;
            if let Some(limit) = self.helpers {
                model.limit_block_helpers(limit);
            }
            self.model = Some(model);
        }
        self.model.as_ref().ok_or(Error::Closed)
    }

    fn voice(&self, id: &str) -> Result<&Voice> {
        let voices = &self.snapshot.voices;
        voices.iter().find(|v| v.info.id == id).ok_or_else(|| Error::UnknownVoice {
            voice: id.into(),
            available: voices.iter().map(|v| v.info.id.clone()).collect(),
        })
    }
}

impl TextToSpeech for Speaker {
    fn load(&mut self) -> Result<()> {
        self.model().map(drop)
    }

    fn synthesize(
        &mut self,
        text: &str,
        options: &SpeakOptions,
        job: &CancelToken,
        sink: &mut dyn FnMut(Samples) -> Result<()>,
    ) -> Result<()> {
        let speed = options.speed;
        ensure!(
            (SPEED.0..=SPEED.1).contains(&speed),
            "speed {speed} is outside {}..={} for {}",
            SPEED.0,
            SPEED.1,
            self.snapshot.name
        );
        let id = options.voice.clone().unwrap_or_else(|| self.snapshot.default_voice.clone());
        let voice = self.voice(&id)?.clone();
        let phonemizer = text::phonemizer(&voice.info.language)?;
        if !self.packs.contains_key(&id) {
            let pack = voices::load(&voice.path, self.snapshot.config.style_dim)?;
            mlx_rs::transforms::eval([&pack])?;
            self.packs.insert(id.clone(), pack);
        }
        self.model()?;
        let (Some(model), Some(pack)) = (&self.model, self.packs.get(&id)) else { return Err(Error::Closed) };
        speak(model, pack, phonemizer.as_ref(), text, speed, job, sink)
    }

    fn expire(&mut self) {
        self.packs.clear();
    }
}

/// Speak `text` phrase by phrase, handing each phrase's audio to `sink` as
/// soon as it is ready.
fn speak(
    model: &Kokoro,
    pack: &Array,
    phonemizer: &dyn Phonemizer,
    text: &str,
    speed: f32,
    job: &CancelToken,
    sink: &mut dyn FnMut(Samples) -> Result<()>,
) -> Result<()> {
    let rate = model.config().sample_rate;
    let mut spoken = false;
    for phrase in phonemizer.phrases(text) {
        // Stray punctuation between sentences has nothing to say.
        if !phrase.chars().any(char::is_alphanumeric) {
            continue;
        }
        for phonemes in phonemizer.phonemize(&phrase)? {
            job.check()?;
            let encoded = model.config().vocab.encode(&phonemes)?;
            let values = model.synthesize(job, &encoded.ids, encoded.length, pack, speed)?;
            sink(Samples { values, rate }.trim_kokoro_padding())?;
            spoken = true;
        }
    }
    if spoken { Ok(()) } else { Err(Error::UnsupportedText("nothing to say".into())) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_reads_only_the_config_and_the_voice_list() {
        let root = std::env::temp_dir().join(format!("epichord-kokoro-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(root.join("voices")).unwrap();
        std::fs::write(root.join("config.json"), include_str!("../../../tests/fixtures/kokoro/config.json")).unwrap();
        let dir = ModelDir {
            path: root.clone(),
            repo: Some("hexgrad/Kokoro-82M".into()),
            architecture: Architecture::Kokoro,
        };
        let error = open(&dir, &LoadOptions::default()).err().unwrap();
        assert!(matches!(error, Error::MissingFile { .. }), "{error}");
        // Weights are not read by `open`, so an empty file will do.
        std::fs::write(root.join("kokoro-v1_0.pth"), b"").unwrap();
        let error = open(&dir, &LoadOptions::default()).err().unwrap();
        assert!(matches!(error, Error::UnsupportedModel { .. }), "{error}");
        for voice in ["jf_alpha.pt", "bm_george.pt", "am_adam.pt"] {
            std::fs::write(root.join("voices").join(voice), b"style").unwrap();
        }
        let (info, _make) = open(&dir, &LoadOptions::default()).unwrap();
        let ids: Vec<&str> = info.voices.iter().map(|v| v.id.as_str()).collect();
        assert_eq!(ids, ["am_adam", "bm_george"]);
        assert_eq!((info.default_voice.as_str(), info.sample_rate, info.speed), ("am_adam", 24_000, SPEED));
        assert_eq!(info.model, "hexgrad/Kokoro-82M");
        std::fs::write(root.join("config.json"), b"{\"n_token\": 1}").unwrap();
        assert!(matches!(open(&dir, &LoadOptions::default()).err(), Some(Error::UnsupportedModel { .. })));
        std::fs::remove_dir_all(root).unwrap();
    }
}
