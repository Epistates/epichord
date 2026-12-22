//! Python bindings for epichord: `import epichord`.
//!
//! ```python
//! import epichord
//! engine = epichord.Engine()                       # best installed models
//! pcm, rate = engine.speak("Hello there.", voice="af_heart")
//! print(engine.transcribe(pcm, rate, language="en")["text"])
//! ```
//!
//! Calls block, but release the GIL while the model works and honour Ctrl-C.

use std::path::PathBuf;
use std::sync::Mutex;
use std::task::Poll;
use std::time::{Duration, Instant};

use epichord::{
    ContinuousTranscription, Engine, EngineConfig, Error, Pending, Samples, SpeakOptions, SpeechStream,
    TranscribeOptions, Transcript,
};
use pyo3::exceptions::{PyRuntimeError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

/// Bad arguments are `ValueError`; everything else is `RuntimeError`.
fn to_py(error: Error) -> PyErr {
    let message = error.to_string();
    match error {
        Error::UnknownVoice { .. }
        | Error::UnsupportedLanguage { .. }
        | Error::UnsupportedAudio(_)
        | Error::UnsupportedText(_)
        | Error::Invalid(_) => PyValueError::new_err(message),
        _ => PyRuntimeError::new_err(message),
    }
}

/// Wait for a request without holding the GIL, checking for Ctrl-C every 100 ms.
/// An interrupted request is cancelled.
fn wait<T: Send>(py: Python<'_>, mut pending: Pending<T>) -> PyResult<T> {
    wait_for(py, move |duration| pending.wait_timeout(duration))
}

fn wait_for<T: Send>(
    py: Python<'_>,
    mut poll: impl FnMut(Duration) -> Option<epichord::Result<T>> + Send,
) -> PyResult<T> {
    loop {
        if let Some(result) = py.detach(|| poll(Duration::from_millis(100))) {
            return result.map_err(to_py);
        }
        // The caller releases the outstanding request on interruption.
        py.check_signals()?;
    }
}

/// The raw bytes of a float32 container, without converting element by element:
/// `array.array('f')`, a float32 `memoryview` or a NumPy `float32` array (all via
/// `tobytes()`). `None` for anything else.
fn float32_buffer(object: &Bound<'_, PyAny>) -> PyResult<Option<Vec<f32>>> {
    let text = |name: &str| object.getattr(name).ok().and_then(|value| value.str().ok()).map(|text| text.to_string());
    let float32 = text("typecode").as_deref() == Some("f")
        || text("format").as_deref() == Some("f")
        || text("dtype").as_deref() == Some("float32");
    if !float32 || !object.hasattr("tobytes")? {
        return Ok(None);
    }
    if object.getattr("ndim").and_then(|n| n.extract::<usize>()).is_ok_and(|n| n != 1) {
        return Err(PyValueError::new_err("samples must be a one-dimensional mono array"));
    }
    let bytes = object.call_method0("tobytes")?;
    from_float32_bytes(bytes.cast::<PyBytes>()?.as_bytes()).map(Some)
}

/// Native-endian float32 samples from raw bytes.
fn from_float32_bytes(raw: &[u8]) -> PyResult<Vec<f32>> {
    let (samples, remainder) = raw.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(PyValueError::new_err("float32 bytes must be a multiple of 4 long"));
    }
    Ok(samples.iter().copied().map(f32::from_ne_bytes).collect())
}

/// Float32 samples from `bytes` of native-endian float32 (what `speak` returns),
/// a float32 `array.array`, `memoryview` or NumPy array (copied in bulk), or
/// any other iterable of numbers (a list; converted element by element, which is
/// slower). The buffer protocol is not part of the stable ABI before Python 3.11,
/// so containers are read through `tobytes()` instead.
fn samples(object: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    if let Ok(bytes) = object.cast::<PyBytes>() {
        return from_float32_bytes(bytes.as_bytes());
    }
    if let Some(pcm) = float32_buffer(object)? {
        return Ok(pcm);
    }
    object
        .extract::<Vec<f32>>()
        .map_err(|_| PyValueError::new_err("samples must be float32 bytes, a float32 array or a sequence of numbers"))
}

fn recognition_options(
    language: Option<String>,
    clean: bool,
    timestamps: bool,
    window_seconds: Option<f64>,
) -> TranscribeOptions {
    let mut options = TranscribeOptions::new();
    options.window_seconds = window_seconds;
    if let Some(language) = language {
        options = options.language(language);
    }
    if clean {
        options = options.clean();
    }
    if timestamps {
        options = options.timestamps();
    }
    options
}

fn transcript_dict(py: Python<'_>, transcript: Transcript) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("text", transcript.text)?;
    let words = PyList::empty(py);
    for word in transcript.words {
        let entry = PyDict::new(py);
        entry.set_item("text", word.text)?;
        entry.set_item("start", word.start)?;
        entry.set_item("end", word.end)?;
        words.append(entry)?;
    }
    result.set_item("words", words)?;
    Ok(result)
}

fn speech_options(
    voice: Option<String>,
    speed: f32,
    sentence_pause_ms: Option<u32>,
    paragraph_pause_ms: Option<u32>,
    ssml_breaks: bool,
) -> SpeakOptions {
    let mut options = SpeakOptions::new().speed(speed).ssml_breaks(ssml_breaks);
    options.sentence_pause_ms = sentence_pause_ms;
    options.paragraph_pause_ms = paragraph_pause_ms;
    if let Some(voice) = voice {
        options = options.voice(voice);
    }
    options
}

fn audio_tuple(py: Python<'_>, clip: Samples, as_list: bool) -> PyResult<(Py<PyAny>, u32)> {
    let samples = if as_list {
        PyList::new(py, &clip.values)?.into_any().unbind()
    } else {
        PyBytes::new_with(py, clip.values.len() * 4, |bytes| {
            for (out, sample) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&clip.values) {
                out.copy_from_slice(&sample.to_ne_bytes());
            }
            Ok(())
        })?
        .into_any()
        .unbind()
    };
    Ok((samples, clip.rate))
}

/// One speech request. Closing the stream discards unread phrases.
#[pyclass(name = "SpeechStream", module = "epichord")]
struct PySpeech {
    // The receiver is Send but not Sync. PyO3 enforces one mutable reader.
    stream: Mutex<Option<SpeechStream>>,
    as_list: bool,
}

impl PySpeech {
    fn inner(&mut self) -> &mut Option<SpeechStream> {
        self.stream.get_mut().unwrap_or_else(|e| e.into_inner())
    }
}

#[pymethods]
impl PySpeech {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(Py<PyAny>, u32)>> {
        self.read(py, None)
    }

    /// Read one (samples, rate) pair, or None at the end. Timeout is in
    /// seconds. Zero polls once. TimeoutError leaves the stream open.
    #[pyo3(signature = (timeout=None))]
    fn read(&mut self, py: Python<'_>, timeout: Option<f64>) -> PyResult<Option<(Py<PyAny>, u32)>> {
        let limit = timeout
            .map(Duration::try_from_secs_f64)
            .transpose()
            .map_err(|_| PyValueError::new_err("timeout must be finite, nonnegative and representable"))?;
        let Some(stream) = self.inner().as_mut() else { return Ok(None) };
        let start = Instant::now();
        let phrase = loop {
            let slice = Duration::from_millis(100);
            let wait = limit.map_or(slice, |t| slice.min(t.saturating_sub(start.elapsed())));
            match py.detach(|| stream.next_timeout(wait)) {
                Ok(Poll::Ready(Some(clip))) => break Some(clip),
                Ok(Poll::Ready(None)) => break None,
                Err(error) => {
                    self.close(py);
                    return Err(to_py(error));
                }
                Ok(Poll::Pending) => {
                    if let Err(signal) = py.check_signals() {
                        self.close(py);
                        return Err(signal);
                    }
                    if limit.is_some_and(|t| start.elapsed() >= t) {
                        return Err(PyTimeoutError::new_err("no speech phrase ready"));
                    }
                }
            }
        };
        let result = phrase.map(|clip| audio_tuple(py, clip, self.as_list)).transpose();
        if !matches!(result, Ok(Some(_))) {
            self.close(py);
        }
        result
    }

    /// Cancel outstanding work and release any queued audio.
    fn close(&mut self, py: Python<'_>) {
        let stream = self.inner().take();
        py.detach(move || drop(stream));
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(&mut self, py: Python<'_>, _ty: &Bound<'_, PyAny>, _value: &Bound<'_, PyAny>, _tb: &Bound<'_, PyAny>) {
        self.close(py);
    }
}

/// Automatic turn detection. Poll after every push and after flushing.
#[pyclass(name = "LiveTranscription", module = "epichord")]
struct PyLive {
    session: epichord::LiveTranscription,
}

#[pymethods]
impl PyLive {
    /// Set the current spoken phrase for text echo filtering. None ends playback.
    #[pyo3(signature = (text=None))]
    fn set_playback_text(&mut self, text: Option<&str>) {
        self.session.set_playback_text(text);
    }

    fn take_interruption(&mut self) -> bool {
        self.session.take_interruption()
    }

    #[getter]
    fn block_samples(&self) -> usize {
        self.session.block_samples()
    }
    #[getter]
    fn active(&self) -> bool {
        self.session.active()
    }
    #[getter]
    fn preparing(&self) -> bool {
        self.session.preparing()
    }
    #[getter]
    fn pending_finals(&self) -> usize {
        self.session.pending_finals()
    }

    #[pyo3(signature = (block, playing=false))]
    fn push(&mut self, block: &Bound<'_, PyAny>, playing: bool) -> PyResult<()> {
        self.session.push(&samples(block)?, playing).map_err(to_py)
    }

    /// Take a transcript with a boolean preview flag, or None without waiting.
    fn poll<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(result) = self.session.poll() else { return Ok(None) };
        let transcript = result.map_err(to_py)?;
        let preview = transcript.preview;
        let dict = transcript_dict(py, transcript)?;
        dict.set_item("preview", preview)?;
        Ok(Some(dict))
    }

    fn flush(&mut self) -> PyResult<()> {
        self.session.flush().map_err(to_py)
    }
    fn reset(&mut self) {
        self.session.reset()
    }
}

/// Bounded recognition. Drain next_segment() until None after each push.
#[pyclass(name = "ContinuousTranscription", module = "epichord")]
struct PyContinuous {
    session: ContinuousTranscription,
}

#[pymethods]
impl PyContinuous {
    #[getter]
    fn window_samples(&self) -> usize {
        self.session.window_samples()
    }

    #[getter]
    fn buffered_samples(&self) -> usize {
        self.session.buffered_samples()
    }

    fn push(&mut self, block: &Bound<'_, PyAny>) -> PyResult<()> {
        self.session.push(&samples(block)?).map_err(to_py)
    }

    fn preview<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        transcript_dict(py, wait(py, self.session.preview())?)
    }

    fn next_segment<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(mut segment) = self.session.next_segment() else { return Ok(None) };
        let transcript = wait_for(py, move |timeout| segment.wait_timeout(timeout))?;
        transcript_dict(py, transcript).map(Some)
    }

    fn finish<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut tail = self.session.finish();
        let transcript = wait_for(py, move |timeout| tail.wait_timeout(timeout))?;
        transcript_dict(py, transcript)
    }

    fn reset(&mut self) {
        self.session.reset();
    }
}

/// Local speech-to-text and text-to-speech.
///
/// `search_paths`: folders to look for models in (before the Hugging Face
/// caches). `stt` / `tts`: repository id or folder (default: best installed).
/// `quantize`: 4 or 8. `download`: fetch missing models.
/// `cpu_unpack_encoder`: unpack quantized encoder weights once for faster CPU inference.
/// `cpu_unpack_decoder`: unpack quantized decoder weights once for faster CPU inference.
/// `cpu_vocoder_helpers`: cap extra threads for CPU Kokoro residual blocks at 0, 1 or 2.
#[pyclass(name = "Engine", module = "epichord")]
struct PyEngine {
    engine: Engine,
}

#[pymethods]
impl PyEngine {
    #[new]
    #[pyo3(signature = (search_paths=None, stt=None, tts=None, quantize=None, download=false, cpu_unpack_encoder=false, cpu_unpack_decoder=false, cpu_vocoder_helpers=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        search_paths: Option<Vec<PathBuf>>,
        stt: Option<String>,
        tts: Option<String>,
        quantize: Option<u8>,
        download: bool,
        cpu_unpack_encoder: bool,
        cpu_unpack_decoder: bool,
        cpu_vocoder_helpers: Option<usize>,
    ) -> PyResult<Self> {
        let mut builder = Engine::builder()
            .download(download)
            .cpu_unpack_encoder(cpu_unpack_encoder)
            .cpu_unpack_decoder(cpu_unpack_decoder);
        if let Some(limit) = cpu_vocoder_helpers {
            builder = builder.cpu_vocoder_helpers(limit);
        }
        for folder in search_paths.unwrap_or_default() {
            builder = builder.search_path(folder);
        }
        if let Some(model) = stt {
            builder = builder.speech_to_text(model);
        }
        if let Some(model) = tts {
            builder = builder.text_to_speech(model);
        }
        if let Some(bits) = quantize {
            builder = builder.quantize(bits);
        }
        let engine = py.detach(move || builder.build()).map_err(to_py)?;
        Ok(Self { engine })
    }

    /// Build from the same JSON configuration as the Rust and C APIs.
    #[staticmethod]
    fn from_json(py: Python<'_>, config: &str) -> PyResult<Self> {
        let config = EngineConfig::from_json(config).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let engine = py.detach(move || config.build()).map_err(to_py)?;
        Ok(Self { engine })
    }

    /// Transcribe mono float samples recorded at `rate` Hz, of any length.
    ///
    /// Returns `{"text": str, "words": [{"text", "start", "end"}, ...]}`; the
    /// word list is empty unless `timestamps=True`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (samples, rate, language=None, clean=false, timestamps=false, *, window_seconds=None))]
    fn transcribe<'py>(
        &self,
        py: Python<'py>,
        samples: &Bound<'py, PyAny>,
        rate: u32,
        language: Option<String>,
        clean: bool,
        timestamps: bool,
        window_seconds: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let pcm = self::samples(samples)?;
        let options = recognition_options(language, clean, timestamps, window_seconds);
        let transcript = wait(py, self.engine.transcribe(Samples::new(pcm, rate), options))?;
        transcript_dict(py, transcript)
    }

    /// Detect conversation turns in mono PCM with automatic provisional decoding.
    #[pyo3(signature = (rate, language=None, clean=false, timestamps=false, *, window_seconds=None, threshold_db=None, speech_onset_ms=None, prepare_after_ms=240, endpoint_ms=None, max_utterance_seconds=24, dictation=false))]
    #[allow(clippy::too_many_arguments)]
    fn live_transcription(
        &self,
        rate: u32,
        language: Option<String>,
        clean: bool,
        timestamps: bool,
        window_seconds: Option<f64>,
        threshold_db: Option<f32>,
        speech_onset_ms: Option<u32>,
        prepare_after_ms: u32,
        endpoint_ms: Option<u32>,
        max_utterance_seconds: u32,
        dictation: bool,
    ) -> PyResult<PyLive> {
        let options = recognition_options(language, clean, timestamps, window_seconds);
        let defaults = if dictation { epichord::LiveOptions::dictation() } else { epichord::LiveOptions::new() };
        let timing = defaults
            .speech_onset_ms(speech_onset_ms.unwrap_or(defaults.speech_onset_ms))
            .prepare_after_ms(prepare_after_ms)
            .endpoint_ms(endpoint_ms.unwrap_or(defaults.endpoint_ms))
            .max_utterance_seconds(max_utterance_seconds);
        let mut session = self.engine.live_transcription_with(rate, options, timing).map_err(to_py)?;
        session.set_threshold_db(threshold_db).map_err(to_py)?;
        Ok(PyLive { session })
    }

    /// Start a bounded continuous transcription session for mono PCM.
    #[pyo3(signature = (rate, language=None, clean=false, timestamps=false, *, window_seconds=None))]
    fn continuous_transcription(
        &self,
        rate: u32,
        language: Option<String>,
        clean: bool,
        timestamps: bool,
        window_seconds: Option<f64>,
    ) -> PyResult<PyContinuous> {
        let options = recognition_options(language, clean, timestamps, window_seconds);
        let session = self.engine.continuous_transcription(rate, options).map_err(to_py)?;
        Ok(PyContinuous { session })
    }

    /// Speak `text`. Returns `(samples, rate)`: `samples` is `bytes` of
    /// native-endian float32 (use `array.array('f', samples)` or
    /// `numpy.frombuffer(samples, dtype=numpy.float32)`), or a `list` of floats
    /// with `as_list=True`.
    #[pyo3(signature = (text, voice=None, speed=1.0, as_list=false, *, sentence_pause_ms=None, paragraph_pause_ms=None, ssml_breaks=false))]
    #[allow(clippy::too_many_arguments)]
    fn speak(
        &self,
        py: Python<'_>,
        text: &str,
        voice: Option<String>,
        speed: f32,
        as_list: bool,
        sentence_pause_ms: Option<u32>,
        paragraph_pause_ms: Option<u32>,
        ssml_breaks: bool,
    ) -> PyResult<(Py<PyAny>, u32)> {
        let clip = wait(
            py,
            self.engine.speak(text, speech_options(voice, speed, sentence_pause_ms, paragraph_pause_ms, ssml_breaks)),
        )?;
        audio_tuple(py, clip, as_list)
    }

    /// Queue speech and iterate over (samples, rate) pairs, one per phrase.
    /// Use a with block to cancel pending synthesis when leaving the loop early.
    /// Set max_buffered_phrases to pause generation when that many phrases are unread.
    #[pyo3(signature = (text, voice=None, speed=1.0, as_list=false, *, max_buffered_phrases=None, sentence_pause_ms=None, paragraph_pause_ms=None, ssml_breaks=false))]
    #[allow(clippy::too_many_arguments)]
    fn speak_stream(
        &self,
        text: &str,
        voice: Option<String>,
        speed: f32,
        as_list: bool,
        max_buffered_phrases: Option<usize>,
        sentence_pause_ms: Option<u32>,
        paragraph_pause_ms: Option<u32>,
        ssml_breaks: bool,
    ) -> PyResult<PySpeech> {
        let mut options = speech_options(voice, speed, sentence_pause_ms, paragraph_pause_ms, ssml_breaks);
        options.max_buffered_phrases = max_buffered_phrases;
        let stream = self.engine.try_speak_stream(text, options).map_err(to_py)?;
        Ok(PySpeech { stream: Mutex::new(Some(stream)), as_list })
    }

    /// What the loaded models can do: `{"speech_to_text": {...} | None,
    /// "text_to_speech": {...} | None}`.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = PyDict::new(py);
        match self.engine.speech_to_text_info() {
            Some(info) => {
                let entry = PyDict::new(py);
                entry.set_item("model", &info.model)?;
                entry.set_item("architecture", info.architecture.to_string())?;
                entry.set_item("languages", &info.languages)?;
                entry.set_item("detects_language", info.detects_language)?;
                entry.set_item("max_seconds", info.max_seconds)?;
                entry.set_item("default_window_seconds", info.default_window_seconds)?;
                entry.set_item("sample_rates", &info.sample_rates)?;
                entry.set_item("timestamps", info.timestamps)?;
                entry.set_item("incremental_previews", info.incremental_previews)?;
                result.set_item("speech_to_text", entry)?;
            }
            None => result.set_item("speech_to_text", py.None())?,
        }
        match self.engine.text_to_speech_info() {
            Some(info) => {
                let entry = PyDict::new(py);
                entry.set_item("model", &info.model)?;
                entry.set_item("architecture", info.architecture.to_string())?;
                let voices = PyList::empty(py);
                for voice in &info.voices {
                    let item = PyDict::new(py);
                    item.set_item("id", &voice.id)?;
                    item.set_item("language", &voice.language)?;
                    item.set_item("gender", voice.gender.map(|gender| format!("{gender:?}").to_lowercase()))?;
                    voices.append(item)?;
                }
                entry.set_item("voices", voices)?;
                entry.set_item("default_voice", &info.default_voice)?;
                entry.set_item("sample_rate", info.sample_rate)?;
                entry.set_item("speed", info.speed)?;
                result.set_item("text_to_speech", entry)?;
            }
            None => result.set_item("text_to_speech", py.None())?,
        }
        Ok(result)
    }

    /// Load the models and compile common shapes in the background.
    fn warm_up(&self) {
        self.engine.warm_up();
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.engine)
    }
}

/// List compatible repositories without touching the cache or network.
#[pyfunction]
fn supported_models(py: Python<'_>) -> PyResult<Bound<'_, PyList>> {
    let list = PyList::empty(py);
    for model in epichord::hub::supported_models() {
        let item = PyDict::new(py);
        item.set_item("repo", model.repo)?;
        item.set_item("task", model.task)?;
        item.set_item("download_default", model.download_default)?;
        list.append(item)?;
    }
    Ok(list)
}

/// Highest MLX memory use of this process, in bytes.
#[pyfunction]
fn peak_memory() -> usize {
    epichord::peak_memory()
}

#[pymodule]
#[pyo3(name = "epichord")]
fn epichord_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngine>()?;
    m.add_class::<PyContinuous>()?;
    m.add_class::<PyLive>()?;
    m.add_class::<PySpeech>()?;
    m.add_function(wrap_pyfunction!(supported_models, m)?)?;
    m.add_function(wrap_pyfunction!(peak_memory, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
