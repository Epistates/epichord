//! The engine: speech recognition and synthesis on dedicated worker threads.

use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crate::api::speech::SpeechStream;
use crate::api::transcription::Transcription;
use crate::api::{EngineBuilder, recognize, validate};
use crate::audio::Samples;
use crate::error::{Error, Result};
use crate::models::{Make, SpeechToText, TextToSpeech};
use crate::runtime::worker::{Scope, Worker};
use crate::runtime::{CancelToken, Pending};
use crate::types::{SpeakOptions, SpeechToTextInfo, TextToSpeechInfo, TranscribeOptions, Transcript, VoiceInfo};

/// Text spoken, and then recognized, to compile the common shapes at warm-up.
const WARM_UP_TEXT: &str = "Ready when you are.";

/// Everything an engine is made of; produced by [`EngineBuilder`] and by tests.
pub(crate) struct Parts {
    pub stt: Option<(SpeechToTextInfo, Make<dyn SpeechToText>)>,
    pub tts: Option<(TextToSpeechInfo, Make<dyn TextToSpeech>)>,
    pub idle: Duration,
    pub queue_limit: usize,
    /// Runs each worker thread's loop; MLX scopes native models to a private stream.
    pub scope: Scope,
}

impl Parts {
    pub(crate) fn new() -> Self {
        Self {
            stt: None,
            tts: None,
            idle: crate::runtime::worker::IDLE,
            queue_limit: crate::runtime::worker::QUEUE_LIMIT,
            scope: |body| body(),
        }
    }
}

struct Recognizer {
    info: Arc<SpeechToTextInfo>,
    worker: Worker<Box<dyn SpeechToText>>,
}

struct Synthesizer {
    info: Arc<TextToSpeechInfo>,
    worker: Worker<Box<dyn TextToSpeech>>,
}

// Keep the warm-up handle outside the state its thread owns. Dropping the
// last public handle can then wait for warm-up before releasing the models.
struct Inner {
    models: Arc<Models>,
    warmup: Mutex<Option<thread::JoinHandle<()>>>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        let handle = self.warmup.get_mut().unwrap_or_else(|poisoned| poisoned.into_inner()).take();
        if let Some(handle) = handle {
            // A custom backend can release the engine inside a warm-up request.
            if self.models.stt.as_ref().is_some_and(|s| s.worker.is_current())
                || self.models.tts.as_ref().is_some_and(|s| s.worker.is_current())
            {
                return;
            }
            let _ = handle.join();
        }
    }
}

struct Models {
    stt: Option<Recognizer>,
    tts: Option<Synthesizer>,
    warmed: AtomicBool,
}

/// Local speech recognition and synthesis. Cloning is cheap and every clone
/// shares the same model threads; the engine is `Send + Sync`.
///
/// Build one with [`Engine::builder`]. Every request returns immediately with
/// a [`Pending`] (or a [`Transcription`] / [`SpeechStream`] for live use) that
/// can be waited on, awaited, polled or cancelled; dropping it cancels the
/// request. A model runs one request at a time on its own thread: further
/// requests queue (up to [`EngineBuilder::queue_limit`]), live previews are
/// refused while the model is busy, and a final request preempts a running
/// preview. Dropping the last engine handle waits for warm-up and queued
/// work to finish, then releases the models on their worker threads.
#[derive(Clone)]
pub struct Engine {
    inner: Arc<Inner>,
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine")
            .field("speech_to_text", &self.speech_to_text_info().map(|info| &info.model))
            .field("text_to_speech", &self.text_to_speech_info().map(|info| &info.model))
            .finish()
    }
}

impl Engine {
    /// Build an engine from application-supplied backends, without probing
    /// Metal or searching local caches. See [`crate::backend`].
    pub fn custom() -> crate::backend::Builder {
        crate::backend::Builder::default()
    }

    /// Start configuring an engine. With no further calls it uses the best
    /// speech-to-text and text-to-speech models found in the Hugging Face
    /// caches.
    pub fn builder() -> EngineBuilder {
        EngineBuilder::new()
    }

    /// Create the worker threads (started lazily by the first request).
    pub(crate) fn assemble(parts: Parts) -> Self {
        let Parts { stt, tts, idle, queue_limit, scope } = parts;
        let stt = stt.map(|(info, make)| Recognizer {
            info: Arc::new(info),
            worker: Worker::new("epichord-stt", scope, idle, queue_limit, make, |model| model.expire()),
        });
        let tts = tts.map(|(info, make)| Synthesizer {
            info: Arc::new(info),
            worker: Worker::new("epichord-tts", scope, idle, queue_limit, make, |model| model.expire()),
        });
        let models = Arc::new(Models { stt, tts, warmed: AtomicBool::new(false) });
        Self { inner: Arc::new(Inner { models, warmup: Mutex::default() }) }
    }

    /// What the speech-to-text model can do, or `None` when the engine was built without one.
    pub fn speech_to_text_info(&self) -> Option<&SpeechToTextInfo> {
        self.inner.models.stt.as_ref().map(|stt| &*stt.info)
    }

    /// What the text-to-speech model can do, or `None` when the engine was built without one.
    pub fn text_to_speech_info(&self) -> Option<&TextToSpeechInfo> {
        self.inner.models.tts.as_ref().map(|tts| &*tts.info)
    }

    /// The installed voices (empty without a text-to-speech model).
    pub fn voices(&self) -> &[VoiceInfo] {
        self.text_to_speech_info().map_or(&[], |info| &info.voices)
    }

    fn recognizer(&self) -> Result<&Recognizer> {
        self.inner.models.stt.as_ref().ok_or(Error::NoModel("speech-to-text"))
    }

    fn synthesizer(&self) -> Result<&Synthesizer> {
        self.inner.models.tts.as_ref().ok_or(Error::NoModel("text-to-speech"))
    }

    /// Transcribe a clip of any length and sample rate.
    ///
    /// Language, timestamps and the audio's basic validity are checked against
    /// [`speech_to_text_info`](Self::speech_to_text_info) before anything is
    /// queued. Audio at a rate the model does not take is
    /// resampled on the CPU. Audio longer than the chosen window is
    /// split at pauses, each piece transcribed in turn, the texts joined and the
    /// word times placed on the clip's timeline.
    pub fn transcribe(&self, samples: Samples, options: TranscribeOptions) -> Pending<Transcript> {
        match self.recognizer().and_then(|stt| {
            validate::audio(&samples)?;
            Ok((stt, validate::transcribe_options(&stt.info, &options)?))
        }) {
            Ok((stt, options)) => stt.submit(samples, options, recognize::Pass::Final, None, None),
            Err(error) => Pending::failed(error),
        }
    }

    /// Transcribe raw mono samples at `rate` Hz. Shorthand for [`transcribe`](Self::transcribe).
    pub fn transcribe_pcm(&self, pcm: &[f32], rate: u32, options: TranscribeOptions) -> Pending<Transcript> {
        self.transcribe(Samples::new(pcm.to_vec(), rate), options)
    }

    /// Read a WAV file and transcribe it. Shorthand for [`transcribe`](Self::transcribe).
    pub fn transcribe_wav(&self, path: impl AsRef<Path>, options: TranscribeOptions) -> Pending<Transcript> {
        match Samples::read_wav(path) {
            Ok(samples) => self.transcribe(samples, options),
            Err(error) => Pending::failed(error),
        }
    }

    /// Start a live transcription session fed with audio as it arrives. See [`Transcription`].
    pub fn transcription(&self, options: TranscribeOptions) -> Transcription {
        Transcription::new(self.clone(), options)
    }

    pub(crate) fn confirm_prediction(&self, prediction: &Pending<Transcript>) -> bool {
        self.recognizer().is_ok_and(|stt| stt.worker.promote(prediction.token()))
    }

    // Run a full decode at preview priority. A real final can always displace it.
    pub(crate) fn prepare_final(
        &self,
        samples: Samples,
        options: TranscribeOptions,
        draft: Option<String>,
    ) -> Pending<Transcript> {
        let Ok(stt) = self.recognizer() else { return Pending::failed(Error::NoModel("speech-to-text")) };
        let info = Arc::clone(&stt.info);
        stt.worker.run(true, move |model, job| {
            recognize::transcribe(model.as_mut(), &info, samples, &options, recognize::Pass::Final, draft, job)
        })
    }

    /// Check before scanning or copying a preview window on the capture thread.
    pub(crate) fn preview_info(&self, options: &TranscribeOptions) -> Result<&SpeechToTextInfo> {
        let stt = self.recognizer()?;
        if stt.worker.preview_blocked() {
            // Invalid options take precedence over cancellation, as in recognize_live.
            validate::transcribe_options(&stt.info, options)?;
            return Err(Error::Cancelled);
        }
        Ok(&stt.info)
    }

    /// Run a live-session request: the options were not checked yet.
    pub(crate) fn recognize_live(
        &self,
        samples: Samples,
        options: &TranscribeOptions,
        kind: recognize::Pass,
        draft: Option<String>,
        observer: Option<Observer>,
    ) -> Pending<Transcript> {
        match self.recognizer().and_then(|stt| {
            // Live sessions validate each block when appended.
            Ok((stt, validate::transcribe_options(&stt.info, options)?))
        }) {
            Ok((stt, options)) => stt.submit(samples, options, kind, draft, observer),
            Err(error) => Pending::failed(error),
        }
    }

    /// Speak `text`, returning the whole clip at the model's sample rate.
    ///
    /// The voice and speed are checked before anything is queued: an unknown
    /// voice fails with [`Error::UnknownVoice`], which lists the available ones.
    /// Limits only the model knows (a phrase that is too long, text it cannot
    /// pronounce) are reported when the request runs.
    pub fn speak(&self, text: &str, options: SpeakOptions) -> Pending<Samples> {
        let checked = self.synthesizer().and_then(|tts| Ok((tts, validate::speak_options(&tts.info, text, &options)?)));
        let (tts, options) = match checked {
            Ok(checked) => checked,
            Err(error) => return Pending::failed(error),
        };
        let (text, rate) = (text.to_string(), tts.info.sample_rate);
        tts.worker.run(false, move |model, job| synthesize_clip(model.as_mut(), &text, &options, rate, job))
    }

    /// Speak `text`, yielding each phrase's audio as soon as it is ready.
    /// Dropping the stream cancels the synthesis. See [`SpeechStream`].
    pub fn speak_stream(&self, text: &str, options: SpeakOptions) -> SpeechStream {
        self.try_speak_stream(text, options).unwrap_or_else(SpeechStream::failed)
    }

    /// Start a stream with immediate validation of the model, text, voice and speed.
    /// Queue and synthesis errors are still reported by the iterator.
    pub fn try_speak_stream(&self, text: &str, options: SpeakOptions) -> Result<SpeechStream> {
        let tts = self.synthesizer()?;
        let options = validate::speak_options(&tts.info, text, &options)?;
        let rate = tts.info.sample_rate;
        let (phrases, mut stream) = SpeechStream::channel(rate, Some(self.clone()));
        let mut throttle = options.max_buffered_phrases.map(|limit| stream.limit(limit));
        let text = text.to_string();
        let pending = tts.worker.run(false, move |model, job| {
            synthesize(model.as_mut(), &text, &options, rate, job, |phrase| {
                phrases.send(phrase)?;
                if let Some(wait) = &mut throttle {
                    wait(job)?;
                }
                Ok(())
            })
        });
        Ok(stream.started(pending))
    }

    /// Load the models and compile the common shapes in the background, so the
    /// first real request is fast. Returns immediately. The warm-up runs as
    /// speculative requests, so a real request takes priority and a busy model
    /// refuses it; in that case, or if it fails, the next call tries again.
    /// Once a warm-up has completed, further calls do nothing.
    pub fn warm_up(&self) {
        let mut handle = self.inner.warmup.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if self.inner.models.warmed.swap(true, Ordering::AcqRel) {
            return;
        }
        let inner = Arc::clone(&self.inner.models);
        let started = thread::Builder::new().name("epichord-warm-up".into()).spawn(move || {
            if inner.warm().is_err() {
                inner.warmed.store(false, Ordering::Release);
            }
        });
        match started {
            Ok(thread) => *handle = Some(thread),
            Err(_) => self.inner.models.warmed.store(false, Ordering::Release),
        }
    }
}

/// Called on the model thread with a successful result.
pub(crate) type Observer = Box<dyn FnOnce(&mut Transcript) + Send>;

impl Recognizer {
    /// Queue a checked request. Previews are speculative; finals are not.
    fn submit(
        &self,
        samples: Samples,
        options: TranscribeOptions,
        kind: recognize::Pass,
        draft: Option<String>,
        observer: Option<Observer>,
    ) -> Pending<Transcript> {
        let info = Arc::clone(&self.info);
        let speculative = matches!(kind, recognize::Pass::Preview { .. });
        self.worker.run(speculative, move |model, job| {
            let mut transcript = recognize::transcribe(model.as_mut(), &info, samples, &options, kind, draft, job)?;
            if let Some(observer) = observer {
                job.check()?;
                observer(&mut transcript);
            }
            Ok(transcript)
        })
    }
}

/// Check every backend's output before exposing it to a caller or player.
fn synthesize(
    model: &mut dyn TextToSpeech,
    text: &str,
    options: &SpeakOptions,
    rate: u32,
    job: &CancelToken,
    mut sink: impl FnMut(Samples) -> Result<()>,
) -> Result<()> {
    use super::pauses;
    if options.sentence_pause_ms.is_none() && options.paragraph_pause_ms.is_none() && !options.ssml_breaks {
        return render(model, text, options, rate, job, &mut sink);
    }
    let (parts, trailing) = pauses::plan(text, options)?;
    for (i, part) in parts.iter().enumerate() {
        job.check()?;
        let mut before = part.before;
        // Put each gap at the end of the preceding part, so playback can
        // consume it while the next sentence is being synthesized.
        let after = parts.get(i + 1).map_or(trailing, |next| next.before);
        let mut last = None;
        render(model, part.text, options, rate, job, &mut |mut phrase| {
            if let Some(ms) = before.take() {
                pauses::leading(&mut phrase, if i == 0 { ms } else { 0 });
            }
            if after.is_some() {
                if let Some(previous) = last.replace(phrase) {
                    sink(previous)?;
                }
                Ok(())
            } else {
                sink(phrase)
            }
        })?;
        if let (Some(mut phrase), Some(ms)) = (last, after) {
            job.check()?;
            pauses::trailing(&mut phrase, ms);
            sink(phrase)?;
        }
    }
    Ok(())
}

fn render(
    model: &mut dyn TextToSpeech,
    text: &str,
    options: &SpeakOptions,
    rate: u32,
    job: &CancelToken,
    sink: &mut dyn FnMut(Samples) -> Result<()>,
) -> Result<()> {
    let mut spoken = false;
    model.synthesize(text, options, job, &mut |phrase| {
        job.check()?;
        if phrase.rate != rate {
            return Err(Error::Backend(format!("expected {rate} Hz audio, received {} Hz", phrase.rate)));
        }
        validate::audio(&phrase)?;
        spoken = true;
        sink(phrase)
    })?;
    if spoken { Ok(()) } else { Err(Error::UnsupportedText("the text produced no speech".into())) }
}

/// Reuse the first buffer and release each subsequent phrase immediately.
fn synthesize_clip(
    model: &mut dyn TextToSpeech,
    text: &str,
    options: &SpeakOptions,
    rate: u32,
    job: &CancelToken,
) -> Result<Samples> {
    let mut values = Vec::new();
    synthesize(model, text, options, rate, job, |phrase| {
        if values.is_empty() {
            values = phrase.values;
        } else {
            values.extend(phrase.values);
        }
        Ok(())
    })?;
    Ok(Samples::new(values, rate))
}

impl Models {
    /// Load and compile in the background, as speculative requests that any
    /// real request preempts. `Err` when any step was refused, cancelled or failed.
    fn warm(&self) -> Result<()> {
        let load = self.stt.as_ref().map(|stt| stt.worker.run(true, |model, _| model.load()));
        let clip = self.tts.as_ref().map(|tts| {
            let rate = tts.info.sample_rate;
            let options = SpeakOptions::new().voice(tts.info.default_voice.clone());
            tts.worker
                .run(true, move |model, job| {
                    model.load()?;
                    synthesize_clip(model.as_mut(), WARM_UP_TEXT, &options, rate, job)
                })
                .wait()
        });
        let loaded = load.map(Pending::wait);
        let clip = clip.transpose()?;
        loaded.transpose()?;
        // Recognizing the model's own speech compiles the shapes real audio will use.
        let (Some(stt), Some(clip)) = (&self.stt, clip) else { return Ok(()) };
        let info = Arc::clone(&stt.info);
        stt.worker
            .run(true, move |model, job| {
                let mut options = TranscribeOptions::new();
                if !info.detects_language {
                    options.language = info.languages.first().cloned();
                }
                recognize::transcribe(model.as_mut(), &info, clip, &options, recognize::Pass::Final, None, job)
            })
            .wait()
            .map(drop)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Instant;

    use super::*;
    use crate::api::testing::{self, FakeStt, FakeTts};

    fn wait<T>(pending: Pending<T>) -> Result<T> {
        pending.wait()
    }

    #[test]
    fn a_missing_model_is_a_clear_error() {
        let engine = testing::engine(None, Some(testing::sentence_tts()));
        assert!(engine.speech_to_text_info().is_none());
        let error = wait(engine.transcribe(testing::tone(0.5, 16_000), TranscribeOptions::new())).unwrap_err();
        assert!(matches!(error, Error::NoModel("speech-to-text")), "{error}");
        let engine = testing::engine(Some(testing::counting_stt().0), None);
        let error = wait(engine.speak("hi", SpeakOptions::new())).unwrap_err();
        assert!(matches!(error, Error::NoModel("text-to-speech")));
        assert!(engine.voices().is_empty());
    }

    #[test]
    fn transcribe_validates_before_queueing() {
        let (model, log) = testing::counting_stt();
        let engine = testing::engine(Some(model), None);
        let clip = testing::tone(0.5, 16_000);
        let bad = engine.transcribe(clip.clone(), TranscribeOptions::new().language("xx"));
        assert!(matches!(bad.wait(), Err(Error::UnsupportedLanguage { .. })));
        let empty = engine.transcribe(Samples::new(vec![], 16_000), TranscribeOptions::new());
        assert!(matches!(empty.wait(), Err(Error::UnsupportedAudio(_))));
        assert!(log.lock().unwrap().is_empty());
        let ok = engine.transcribe(clip, TranscribeOptions::new().language("EN").timestamps()).wait().unwrap();
        assert_eq!(ok.text, "8000");
        assert_eq!(ok.words.len(), 1);
        assert_eq!(log.lock().unwrap()[0].language.as_deref(), Some("en"));
    }

    #[test]
    fn long_audio_at_odd_rates_is_conformed_and_split() {
        let (model, log) = testing::counting_stt();
        let engine = testing::engine(Some(model), None);
        let clip = testing::tone(5.0, 8_000);
        let transcript = engine.transcribe(clip, TranscribeOptions::new().timestamps()).wait().unwrap();
        let seen = log.lock().unwrap();
        assert!(seen.len() >= 3);
        assert!(seen.iter().all(|s| s.rate == 16_000 && s.samples <= 32_000));
        assert_eq!(transcript.words.len(), seen.len());
        assert!(transcript.words.last().unwrap().end <= 5.0 + 1e-3);
    }

    #[test]
    fn transcribe_pcm_matches_transcribe() {
        let engine = testing::engine(Some(testing::counting_stt().0), None);
        let text = engine.transcribe_pcm(&[0.1; 1600], 16_000, TranscribeOptions::new()).wait().unwrap().text;
        assert_eq!(text, "1600");
        let missing = engine.transcribe_wav("/nonexistent/clip.wav", TranscribeOptions::new());
        assert!(matches!(missing.wait(), Err(Error::Io(_))));
    }

    #[test]
    fn speaking_concatenates_phrases() {
        let engine = testing::engine(None, Some(testing::sentence_tts()));
        let clip = engine.speak("One. Two. Three.", SpeakOptions::new()).wait().unwrap();
        assert_eq!((clip.rate, clip.values.len()), (24_000, 1000 + 2000 + 3000));
    }

    #[test]
    fn speaking_validates_voice_and_speed() {
        let engine = testing::engine(None, Some(testing::sentence_tts()));
        let error = engine.speak("Hi.", SpeakOptions::new().voice("nobody")).wait().unwrap_err();
        assert!(matches!(&error, Error::UnknownVoice { available, .. } if available == &["af_heart", "bf_emma"]));
        assert!(engine.speak("Hi.", SpeakOptions::new().speed(9.0)).wait().is_err());
        assert!(matches!(engine.speak("", SpeakOptions::new()).wait(), Err(Error::UnsupportedText(_))));
    }

    #[test]
    fn the_default_voice_is_filled_in() {
        let (voices, heard) = mpsc::channel();
        let tts = FakeTts(Box::new(move |_, options, _, sink| {
            voices.send(options.voice.clone()).unwrap();
            sink(Samples::new(vec![0.0; 10], 24_000))
        }));
        let engine = testing::engine(None, Some(tts));
        engine.speak("Hello.", SpeakOptions::new()).wait().unwrap();
        assert_eq!(heard.recv().unwrap().as_deref(), Some("af_heart"));
    }

    #[test]
    fn a_synthesis_without_speech_is_an_error() {
        let tts = FakeTts(Box::new(|_, _, _, _| Ok(())));
        let engine = testing::engine(None, Some(tts));
        assert!(matches!(engine.speak("...", SpeakOptions::new()).wait(), Err(Error::UnsupportedText(_))));
    }

    #[test]
    fn model_errors_reach_the_caller_and_the_engine_survives() {
        let mut fail = true;
        let stt = FakeStt(Box::new(move |_, _| {
            if std::mem::take(&mut fail) { Err(Error::Mlx("boom".into())) } else { Ok(Transcript::default()) }
        }));
        let engine = testing::engine(Some(stt), None);
        let clip = testing::tone(0.5, 16_000);
        assert!(matches!(engine.transcribe(clip.clone(), TranscribeOptions::new()).wait(), Err(Error::Mlx(_))));
        assert!(engine.transcribe(clip, TranscribeOptions::new()).wait().is_ok());
    }

    #[test]
    fn cancelling_stops_a_running_request() {
        let (started, running) = mpsc::channel();
        let stt = FakeStt(Box::new(move |_, job| {
            started.send(()).unwrap();
            let deadline = Instant::now() + Duration::from_secs(10);
            while !job.is_cancelled() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(1));
            }
            Ok(Transcript::default())
        }));
        let engine = testing::engine(Some(stt), None);
        let pending = engine.transcribe(testing::tone(0.5, 16_000), TranscribeOptions::new());
        running.recv().unwrap();
        pending.cancel();
        assert!(pending.wait().unwrap_err().is_cancelled());
    }

    #[test]
    fn the_queue_limit_comes_from_the_settings() {
        let (started, running) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let stt = FakeStt(Box::new(move |_, _| {
            started.send(()).ok();
            released.recv().ok();
            Ok(Transcript::default())
        }));
        let engine = testing::engine_with(Some(stt), None, |parts| parts.queue_limit = 1);
        let clip = testing::tone(0.5, 16_000);
        let first = engine.transcribe(clip.clone(), TranscribeOptions::new());
        running.recv().unwrap();
        let queued = engine.transcribe(clip.clone(), TranscribeOptions::new());
        assert!(matches!(engine.transcribe(clip, TranscribeOptions::new()).wait(), Err(Error::Busy)));
        drop(release);
        first.wait().unwrap();
        queued.wait().unwrap();
    }

    #[test]
    fn clones_share_the_models() {
        let engine = testing::engine(Some(testing::counting_stt().0), Some(testing::sentence_tts()));
        let other = engine.clone();
        let handle = thread::spawn(move || other.speak("One.", SpeakOptions::new()).wait().unwrap().values.len());
        assert_eq!(handle.join().unwrap(), 1000);
        assert_eq!(engine.speech_to_text_info().unwrap().model, "fake/stt");
        assert!(format!("{engine:?}").contains("fake/tts"));
    }

    #[test]
    fn a_refused_warm_up_is_retried_by_the_next_call() {
        let (started, running) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let recognized = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = Arc::clone(&recognized);
        let stt = FakeStt(Box::new(move |request, _| {
            if request.audio.values.len() == 1600 {
                started.send(()).ok();
                released.recv().ok();
            } else {
                counted.fetch_add(1, Ordering::SeqCst);
            }
            Ok(Transcript::default())
        }));
        let engine = testing::engine(Some(stt), Some(testing::sentence_tts()));
        // Keep the recognizer busy, so the warm-up's speculative requests are refused.
        let busy = engine.transcribe_pcm(&[0.1; 1600], 16_000, TranscribeOptions::new());
        running.recv().unwrap();
        engine.warm_up();
        let deadline = Instant::now() + Duration::from_secs(10);
        while engine.inner.models.warmed.load(Ordering::SeqCst) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(!engine.inner.models.warmed.load(Ordering::SeqCst), "a refused warm-up must not count as done");
        assert_eq!(recognized.load(Ordering::SeqCst), 0);

        release.send(()).unwrap();
        busy.wait().unwrap();
        engine.warm_up();
        while recognized.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(recognized.load(Ordering::SeqCst), 1);
        // A completed warm-up is not repeated.
        while !engine.inner.models.warmed.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(2));
        }
        engine.warm_up();
        thread::sleep(Duration::from_millis(50));
        assert_eq!(recognized.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn the_last_engine_handle_waits_for_background_warmup() {
        let (model, seen) = testing::counting_stt();
        let engine = testing::engine(Some(model), Some(testing::sentence_tts()));
        engine.warm_up();
        drop(engine);
        assert_eq!(seen.lock().unwrap().len(), 1);
        assert_eq!(Arc::strong_count(&seen), 1);
    }

    #[test]
    fn warming_up_loads_both_models_once() {
        let loads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = Arc::clone(&loads);
        let stt = FakeStt(Box::new(move |request, _| {
            counted.fetch_add(1, Ordering::SeqCst);
            Ok(Transcript::new(request.audio.values.len().to_string()))
        }));
        let engine = testing::engine(Some(stt), Some(testing::sentence_tts()));
        engine.warm_up();
        engine.warm_up();
        let deadline = Instant::now() + Duration::from_secs(10);
        while loads.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(loads.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn requests_can_be_awaited_without_a_runtime() {
        let engine = testing::engine(Some(testing::counting_stt().0), Some(testing::sentence_tts()));
        let clip = testing::block_on(engine.speak("One. Two.", SpeakOptions::new())).unwrap();
        assert_eq!(clip.values.len(), 3000);
        let transcript = testing::block_on(engine.transcribe(clip, TranscribeOptions::new())).unwrap();
        assert!(transcript.text.parse::<usize>().unwrap().abs_diff(2000) <= 2, "{}", transcript.text);
        let failed = testing::block_on(engine.speak("One.", SpeakOptions::new().voice("nobody")));
        assert!(matches!(failed, Err(Error::UnknownVoice { .. })));
    }

    #[test]
    fn engines_are_send_and_sync() {
        fn check<T: Send + Sync + Clone>() {}
        check::<Engine>();
    }
}
