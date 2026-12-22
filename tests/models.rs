//! Public-API round trips through the real models. They need a backend and
//! model files, so they are ignored by default:
//!
//! ```sh
//! EPICHORD_HF_HUB=/path/to/hub:/other/hub cargo test --release -- --ignored --test-threads=1
//! ```
//!
//! `EPICHORD_HF_HUB` lists extra hub caches or model folders separated by `:`;
//! the standard Hugging Face caches are always searched.

use std::sync::OnceLock;
use std::time::Duration;

use epichord::prelude::*;
use epichord::{Task, hub};

const WORDS: &str = "Please open my notes and find the summary.";

fn builder() -> EngineBuilder {
    with_caches(Engine::builder())
}

fn with_caches(mut builder: EngineBuilder) -> EngineBuilder {
    for folder in std::env::var_os("EPICHORD_HF_HUB").iter().flat_map(std::env::split_paths) {
        builder = builder.search_path(folder);
    }
    builder
}

/// One engine for all tests: loading the models is the slow part.
fn engine() -> &'static Engine {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    ENGINE.get_or_init(|| builder().build().expect("models; set EPICHORD_HF_HUB"))
}

#[test]
#[ignore = "needs model files and a built-in backend"]
fn the_default_search_finds_both_tasks() {
    let search = builder().search();
    assert!(search.best(Task::SpeechToText).is_some() && search.best(Task::TextToSpeech).is_some());
    let engine = engine();
    let (stt, tts) = (engine.speech_to_text_info().unwrap(), engine.text_to_speech_info().unwrap());
    assert!(stt.max_seconds > 1.0 && stt.languages.iter().any(|l| l == "en"));
    assert!(tts.voice(&tts.default_voice).is_some() && tts.sample_rate > 0);
    assert!(hub::PREFERRED.iter().any(|(task, _)| *task == Task::TextToSpeech));
}

#[test]
#[ignore = "needs model files and a built-in backend"]
fn speech_survives_a_round_trip() {
    check_round_trip(engine());
}

#[test]
#[ignore = "needs Epi's model files and MLX"]
fn epi_round_trip() {
    let config = epichord::EngineConfig::from_json(include_str!("../assets/epi.json")).unwrap();
    let engine = with_caches(EngineBuilder::from_config(&config).unwrap()).build().unwrap();
    check_round_trip(&engine);
}

fn check_round_trip(engine: &Engine) {
    let audio = engine.speak(WORDS, SpeakOptions::new()).wait().unwrap();
    assert_eq!(audio.rate, engine.text_to_speech_info().unwrap().sample_rate);
    let heard = engine.transcribe(audio, TranscribeOptions::new().language("en")).wait().unwrap();
    let text = heard.text.to_lowercase();
    assert!(text.contains("open my notes") && text.contains("find the summary"), "{text}");
}

#[test]
#[ignore = "needs model files and a built-in backend"]
fn streaming_speech_matches_the_whole_clip() {
    let engine = engine();
    let text = "First we open the folder. Then we rename it. Finally we stop.";
    let phrases: Vec<Samples> = engine.speak_stream(text, SpeakOptions::new()).collect::<Result<_>>().unwrap();
    let whole = engine.speak(text, SpeakOptions::new()).wait().unwrap();
    assert!(phrases.len() >= 2);
    let streamed: usize = phrases.iter().map(|phrase| phrase.values.len()).sum();
    assert!(streamed.abs_diff(whole.values.len()) * 100 <= whole.values.len());
}

#[test]
#[ignore = "needs model files and a built-in backend"]
fn voices_and_bad_requests() {
    let engine = engine();
    let tts = engine.text_to_speech_info().unwrap();
    let emma = tts.voice("bf_emma").map(|voice| voice.id.clone());
    if let Some(emma) = emma {
        let audio = engine.speak("The weather is lovely today.", SpeakOptions::new().voice(emma)).wait().unwrap();
        assert!(audio.level() > 0.001);
    }
    match engine.speak("Hello", SpeakOptions::new().voice("xx_nobody")).wait() {
        Err(Error::UnknownVoice { voice, available }) => {
            assert_eq!(voice, "xx_nobody");
            assert!(available.contains(&tts.default_voice));
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(engine.speak("", SpeakOptions::new()).wait(), Err(Error::UnsupportedText(_))));
    assert!(matches!(engine.speak("Hello", SpeakOptions::new().speed(100.0)).wait(), Err(Error::Invalid(_))));
    let clip = engine.speak("Hello there.", SpeakOptions::new()).wait().unwrap();
    let bad = engine.transcribe(clip, TranscribeOptions::new().language("xx")).wait();
    assert!(matches!(bad, Err(Error::UnsupportedLanguage { .. })));
}

#[test]
#[ignore = "needs model files and a built-in backend"]
fn live_sessions_preview_and_finish() {
    let engine = engine();
    let clip = engine.speak("Rename it to February and tell me what you see.", SpeakOptions::new()).wait().unwrap();
    let mut session = engine.transcription(TranscribeOptions::new()).sample_rate(clip.rate);
    let half = clip.values.len() / 2;
    session.push(&clip.values[..half]);
    let preview = session.preview().wait().unwrap();
    assert!(preview.preview);
    session.push(&clip.values[half..]);
    let done = session.finish().wait().unwrap();
    assert!(!done.preview && done.text.to_lowercase().contains("february"), "{}", done.text);
    assert!(session.is_empty());
}

#[test]
#[ignore = "needs model files and a built-in backend"]
fn audio_longer_than_the_model_limit_is_split() {
    let engine = engine();
    let limit = engine.speech_to_text_info().unwrap().max_seconds;
    let clip = engine.speak("Rename it to February. Then stop.", SpeakOptions::new()).wait().unwrap();
    let copies = (limit * 1.5 / clip.duration()).ceil() as usize + 1;
    let mut long = Samples::new(Vec::new(), clip.rate);
    for _ in 0..copies {
        long.values.extend_from_slice(&clip.values);
    }
    assert!(long.duration() > limit);
    let options = TranscribeOptions::new().language("en");
    let text = engine.transcribe(long, options).wait().unwrap().text.to_lowercase();
    assert!(text.matches("february").count() * 2 >= copies, "{text}");
}

#[test]
#[ignore = "needs model files and a built-in backend"]
fn requests_can_be_cancelled_and_timed_out() {
    let engine = engine();
    let slow = engine.speak(&"This is a long sentence. ".repeat(40), SpeakOptions::new());
    std::thread::sleep(Duration::from_millis(10));
    slow.cancel();
    assert!(slow.wait().unwrap_err().is_cancelled());

    let mut pending = engine.speak(WORDS, SpeakOptions::new());
    assert!(pending.wait_timeout(Duration::from_millis(1)).is_none() || pending.is_finished());
    // The engine is still usable.
    assert!(engine.speak("Stop.", SpeakOptions::new()).wait().is_ok());
}

#[cfg(epichord_onnx)]
#[test]
#[ignore = "requires ONNX Nano including the alignment tokenizer and Kokoro"]
fn onnx_word_times() {
    let engine = engine();
    let audio = engine.speak(WORDS, SpeakOptions::new()).wait().unwrap();
    let duration = audio.values.len() as f64 / f64::from(audio.rate);
    let heard = engine.transcribe(audio, TranscribeOptions::new().clean().timestamps()).wait().unwrap();
    assert!(heard.text.to_lowercase().contains("open my notes"), "{heard:?}");
    assert!(heard.words.len() >= 4, "{heard:?}");
    for word in heard.words {
        assert!(word.start >= 0. && word.end > word.start && word.end <= duration + 0.1, "{word:?}");
    }
}
