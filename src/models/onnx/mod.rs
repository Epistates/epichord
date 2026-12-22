//! FP32 onnx-community exports. Each worker creates its own sessions lazily.
use crate::{Architecture, Error, ModelDir, Result};
use ort::session::Session;
use std::path::Path;

#[path = "../cohere/align.rs"]
mod align;
mod cohere;
#[path = "../cohere/filters.rs"]
mod filters;
mod kokoro;
#[path = "../cohere/processor.rs"]
mod processor;
#[path = "../cohere/tokenizer.rs"]
mod tokenizer;

pub(crate) use cohere::recognizer;
pub(crate) use kokoro::speaker;

const KOKORO: &[&str] = &["onnx/model.onnx"];
const COHERE: &[&str] = &[
    "onnx/encoder_model.onnx",
    "onnx/encoder_model.onnx_data",
    "onnx/encoder_model.onnx_data_1",
    "onnx/decoder_model_merged.onnx",
    "onnx/decoder_model_merged.onnx_data",
];

#[cfg(feature = "download")]
pub(crate) fn graph_file(file: &str) -> bool {
    COHERE.contains(&file) || KOKORO.contains(&file)
}

pub(crate) fn missing(dir: &Path, architecture: Architecture) -> Option<String> {
    let files = match architecture {
        Architecture::CohereAsr => COHERE,
        Architecture::Kokoro => KOKORO,
        _ => return None,
    };
    let metadata = if architecture == Architecture::CohereAsr {
        &["tokenizer.json", "processor_config.json"][..]
    } else {
        &["tokenizer.json"][..]
    };
    for file in files.iter().chain(metadata) {
        if !dir.join(file).metadata().is_ok_and(|m| m.is_file() && m.len() > 0) {
            return Some(file.to_string());
        }
    }
    (architecture == Architecture::Kokoro && kokoro::voices(dir).is_empty()).then(|| "voices/af_heart.bin".into())
}

fn check(dir: &ModelDir) -> Result<()> {
    if let Some(file) = missing(&dir.path, dir.architecture) {
        return Err(Error::MissingFile { model: dir.name(), file });
    }
    Ok(())
}

fn backend(e: impl std::fmt::Display) -> Error {
    Error::Backend(format!("ONNX Runtime: {e}"))
}

fn session(path: &Path) -> Result<Session> {
    // ORT permits one environment per process, shared by all engines and workers.
    static ENV: std::sync::LazyLock<ort::Result<ort::environment::Environment>> =
        std::sync::LazyLock::new(|| ort::init().with_telemetry(false).build());
    let builder = Session::builder(ENV.as_ref().map_err(backend)?)?;
    #[cfg(not(feature = "cuda"))]
    let builder = builder.with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU).map_err(backend)?;
    #[cfg(feature = "cuda")]
    let builder = builder
        .with_execution_providers([ort::ep::CUDA::default().with_tf32(false).build().error_on_failure()])
        .map_err(|e| {
            backend(format!("CUDA provider failed. Check the GPU runtime, driver, CUDA and cuDNN versions: {e}"))
        })?;
    let mut builder = builder;
    builder.commit_from_file(path).map_err(|e| backend(format!("{}: {e}", path.display())))
}

impl From<ort::Error> for Error {
    fn from(e: ort::Error) -> Self {
        backend(e)
    }
}
