//! A downstream user must be able to supply both tasks without MLX.
use epichord::backend::{SpeechToText, SttRequest, TextToSpeech};
use epichord::prelude::*;
use epichord::{CancelToken, SpeechToTextInfo, TextToSpeechInfo, VoiceInfo};
use std::rc::Rc;
use std::thread;

// A non-Send decoder, created on the worker and confined to that thread.
struct Decoder(Rc<thread::ThreadId>);

impl SpeechToText for Decoder {
    fn transcribe(&mut self, request: &SttRequest, job: &CancelToken) -> Result<Transcript> {
        job.check()?;
        assert_eq!(*self.0, thread::current().id());
        assert_eq!(request.audio.rate, 16000);
        assert_eq!(request.options.language.as_deref(), Some("en"));
        Ok(Transcript::new(format!("{}:{}", request.audio.len(), request.draft.as_deref().unwrap_or(""))))
    }
}

struct Speaker;
impl TextToSpeech for Speaker {
    fn synthesize(
        &mut self,
        text: &str,
        options: &SpeakOptions,
        job: &CancelToken,
        sink: &mut dyn FnMut(Samples) -> Result<()>,
    ) -> Result<()> {
        assert_eq!(options.voice.as_deref(), Some("voice"));
        for word in text.split_whitespace() {
            job.check()?;
            let rate = if word == "wrong" { 24000 } else { 8000 };
            sink(Samples::new(vec![0.1; 800], rate))?;
        }
        Ok(())
    }
}

fn speaker() -> TextToSpeechInfo {
    TextToSpeechInfo::custom("test", 8000, VoiceInfo { id: "voice".into(), language: "en-US".into(), gender: None })
}

#[test]
fn downstream_models_share_streaming_and_live_sessions() -> Result<()> {
    let mut info = SpeechToTextInfo::custom("test", 2.0);
    info.sample_rates = vec![16000];
    info.languages = vec!["en".into()];
    info.detects_language = false;
    let caller = thread::current().id();
    let engine = Engine::custom()
        .speech_to_text(info, move || {
            assert_ne!(caller, thread::current().id());
            Decoder(Rc::new(thread::current().id()))
        })
        .text_to_speech(speaker(), || Speaker)
        .build()?;
    let mut session = engine.transcription(TranscribeOptions::new().language("en-US")).sample_rate(8000);
    let mut stream = engine.speak_stream("one two", Default::default());
    session.push_samples(&stream.next().unwrap()?);
    assert_eq!(session.preview().wait()?.text, "1600:");
    session.push_samples(&stream.next().unwrap()?);
    assert!(stream.next().is_none());
    assert_eq!(session.finish().wait()?.text, "3200:1600:");
    assert_eq!(engine.speak("one two", Default::default()).wait()?.len(), 1600);
    Ok(())
}

#[test]
fn invalid_capabilities_and_inconsistent_audio_fail() {
    assert!(Engine::custom().build().is_err());
    assert!(Engine::custom().queue_limit(0).text_to_speech(speaker(), || Speaker).build().is_err());
    assert!(
        Engine::custom()
            .speech_to_text(SpeechToTextInfo::custom("bad", f64::NAN), || Decoder(Rc::new(thread::current().id())))
            .build()
            .is_err()
    );
    let engine = Engine::custom().text_to_speech(speaker(), || Speaker).build().unwrap();
    assert!(matches!(engine.speak("wrong", Default::default()).wait(), Err(Error::Backend(_))));
    let mut stream = engine.speak_stream("ok wrong", Default::default());
    assert!(stream.next().unwrap().is_ok());
    assert!(matches!(stream.next(), Some(Err(Error::Backend(_)))));
    assert!(stream.next().is_none());
}
