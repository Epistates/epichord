//! Fake models for CPU-only tests of the engine, sessions and streams.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::api::Engine;
use crate::api::engine::Parts;
use crate::audio::Samples;
use crate::error::Result;
use crate::models::{SpeechToText, SttRequest, TextToSpeech};
use crate::runtime::CancelToken;
use crate::types::{Architecture, Gender, SpeakOptions, SpeechToTextInfo, TextToSpeechInfo, Transcript, VoiceInfo};

pub(crate) fn stt_info() -> SpeechToTextInfo {
    SpeechToTextInfo {
        model: "fake/stt".into(),
        architecture: Architecture::CohereAsr,
        languages: vec!["en".into(), "de".into()],
        detects_language: true,
        max_seconds: 2.0,
        default_window_seconds: None,
        sample_rates: vec![16_000],
        timestamps: true,
        incremental_previews: true,
    }
}

pub(crate) fn tts_info() -> TextToSpeechInfo {
    let voice = |id: &str| VoiceInfo { id: id.into(), language: "en-US".into(), gender: Some(Gender::Female) };
    TextToSpeechInfo {
        model: "fake/tts".into(),
        architecture: Architecture::Kokoro,
        voices: vec![voice("af_heart"), voice("bf_emma")],
        default_voice: "af_heart".into(),
        sample_rate: 24_000,
        speed: (0.5, 2.0),
    }
}

type Transcribe = dyn FnMut(&SttRequest, &CancelToken) -> Result<Transcript> + Send;

/// A recognizer whose behavior is a closure.
pub(crate) struct FakeStt(pub Box<Transcribe>);

impl SpeechToText for FakeStt {
    fn load(&mut self) -> Result<()> {
        Ok(())
    }

    fn transcribe(&mut self, request: &SttRequest, job: &CancelToken) -> Result<Transcript> {
        (self.0)(request, job)
    }
}

type Synthesize =
    dyn FnMut(&str, &SpeakOptions, &CancelToken, &mut dyn FnMut(Samples) -> Result<()>) -> Result<()> + Send;

/// A synthesizer whose behavior is a closure.
pub(crate) struct FakeTts(pub Box<Synthesize>);

impl TextToSpeech for FakeTts {
    fn load(&mut self) -> Result<()> {
        Ok(())
    }

    fn synthesize(
        &mut self,
        text: &str,
        options: &SpeakOptions,
        job: &CancelToken,
        sink: &mut dyn FnMut(Samples) -> Result<()>,
    ) -> Result<()> {
        (self.0)(text, options, job, sink)
    }
}

/// What a fake recognizer saw.
#[derive(Clone, Debug)]
pub(crate) struct Seen {
    pub samples: usize,
    pub rate: u32,
    pub kind: crate::models::SttKind,
    pub preview_start: Option<usize>,
    pub draft: Option<String>,
    pub language: Option<String>,
}

pub(crate) type Log = Arc<Mutex<Vec<Seen>>>;

/// A recognizer that answers `"<samples>"` with one word spanning the clip and
/// records every request.
pub(crate) fn counting_stt() -> (FakeStt, Log) {
    let log = Log::default();
    let seen = Arc::clone(&log);
    let model = FakeStt(Box::new(move |request, _| {
        seen.lock().unwrap().push(Seen {
            samples: request.audio.values.len(),
            rate: request.audio.rate,
            kind: request.kind,
            preview_start: request.preview_start,
            draft: request.draft.clone(),
            language: request.options.language.clone(),
        });
        let text = request.audio.values.len().to_string();
        let end = request.audio.duration();
        let words = if request.options.timestamps {
            vec![crate::types::Word { text: text.clone(), start: 0.0, end }]
        } else {
            Vec::new()
        };
        Ok(Transcript { text, words, preview: matches!(request.kind, crate::models::SttKind::Preview { .. }) })
    }));
    (model, log)
}

/// A synthesizer that speaks one phrase per sentence, each `1000 * (index + 1)` samples of its index.
pub(crate) fn sentence_tts() -> FakeTts {
    FakeTts(Box::new(|text, _, job, sink| {
        for (index, _) in text.split_inclusive('.').filter(|phrase| !phrase.trim().is_empty()).enumerate() {
            job.check()?;
            sink(Samples::new(vec![index as f32 / 100.0; 1000 * (index + 1)], 24_000))?;
        }
        Ok(())
    }))
}

/// An engine over fake models, running its workers on plain threads.
pub(crate) fn engine(stt: Option<FakeStt>, tts: Option<FakeTts>) -> Engine {
    engine_with(stt, tts, |_| {})
}

pub(crate) fn engine_with(stt: Option<FakeStt>, tts: Option<FakeTts>, configure: impl FnOnce(&mut Parts)) -> Engine {
    let mut parts = Parts {
        stt: stt.map(|model| (stt_info(), Box::new(move || Box::new(model) as Box<dyn SpeechToText>) as _)),
        tts: tts.map(|model| (tts_info(), Box::new(move || Box::new(model) as Box<dyn TextToSpeech>) as _)),
        idle: Duration::from_secs(60),
        queue_limit: 6,
        scope: |body| body(),
    };
    configure(&mut parts);
    Engine::assemble(parts)
}

/// `seconds` of a constant tone.
pub(crate) fn tone(seconds: f64, rate: u32) -> Samples {
    Samples::new(vec![0.1; (seconds * f64::from(rate)) as usize], rate)
}

/// Drive a future to completion on this thread: poll, park until woken, repeat.
pub(crate) fn block_on<F: std::future::Future>(future: F) -> F::Output {
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};
    use std::time::Instant;

    struct Unpark(std::thread::Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }

    let mut future = std::pin::pin!(future);
    let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
            return value;
        }
        assert!(Instant::now() < deadline, "future never woke");
        std::thread::park_timeout(Duration::from_millis(50));
    }
}
