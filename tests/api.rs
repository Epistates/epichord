//! The public API without models or a GPU: construction, configuration,
//! errors and thread-safety guarantees.

use epichord::prelude::*;
use epichord::{Architecture, EngineConfig, SpeechToTextInfo, Task, hub};

fn assert_send<T: Send>() {}
fn assert_send_sync_clone<T: Send + Sync + Clone>() {}

#[test]
fn handles_can_cross_threads() {
    assert_send_sync_clone::<Engine>();
    assert_send::<Pending<Transcript>>();
    assert_send::<Pending<Samples>>();
    assert_send::<Transcription>();
    assert_send::<SpeechStream>();
    assert_send::<EngineBuilder>();
}

#[test]
fn pending_is_a_future() {
    fn is_future<F: std::future::Future<Output = Result<Transcript>>>() {}
    is_future::<Pending<Transcript>>();
}

#[test]
fn an_empty_search_reports_what_is_missing() {
    let empty = tempfile::tempdir().unwrap();
    let hermetic = || Engine::builder().search_defaults(false).search_path(empty.path());

    assert!(matches!(hermetic().build(), Err(Error::NoModel(_))));
    assert!(matches!(hermetic().no_text_to_speech().build(), Err(Error::NoModel("speech-to-text"))));
    match hermetic().text_to_speech("hexgrad/Kokoro-82M").build() {
        Err(Error::ModelNotFound { model, searched }) => {
            assert_eq!(model, "hexgrad/Kokoro-82M");
            assert_eq!(searched, [empty.path().to_path_buf()]);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn folders_that_are_not_models_are_rejected() {
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("config.json"), r#"{"model_type": "something_else"}"#).unwrap();
    let result = Engine::builder().search_defaults(false).speech_to_text(folder.path().to_str().unwrap()).build();
    assert!(result.is_err());
    assert!(epichord::detect(folder.path()).is_err());
}

#[test]
fn settings_are_validated_when_building() {
    let no_models = || Engine::builder().search_defaults(false);
    assert!(matches!(no_models().queue_limit(0).build(), Err(Error::Invalid(_))));
    assert!(matches!(no_models().quantize(3).build(), Err(Error::Invalid(_))));
}

#[test]
fn configuration_is_plain_data() {
    let config =
        EngineConfig::from_json(r#"{"search_paths": ["/models"], "quantize": 8, "no_text_to_speech": true}"#).unwrap();
    assert_eq!(config.quantize, Some(8));
    assert!(EngineConfig::from_json(r#"{"unknown": 1}"#).is_err());
    let empty = tempfile::tempdir().unwrap();
    let config = EngineConfig::from_json(&format!(
        r#"{{"search_paths": [{:?}], "no_default_search": true}}"#,
        empty.path().display().to_string()
    ))
    .unwrap();
    assert!(matches!(config.build(), Err(Error::NoModel(_))));
}

#[test]
fn option_builders_compose_and_serialize() {
    let options = TranscribeOptions::new().language("de").clean().timestamps();
    let json = serde_json::to_string(&options).unwrap();
    assert_eq!(serde_json::from_str::<TranscribeOptions>(&json).unwrap(), options);
    let partial: SpeakOptions = serde_json::from_str(r#"{"voice": "af_heart"}"#).unwrap();
    assert_eq!((partial.voice.as_deref(), partial.speed), (Some("af_heart"), 1.0));
    assert!(serde_json::from_str::<SpeakOptions>(r#"{"volume": 3}"#).is_err());
}

#[test]
fn errors_describe_themselves() {
    let missing = Error::ModelNotFound { model: "a/b".into(), searched: vec!["/x".into()] };
    assert_eq!(missing.to_string(), "model a/b not found (searched /x)");
    assert!(Error::Cancelled.is_cancelled() && !Error::Busy.is_cancelled());
    let unknown = Error::UnknownVoice { voice: "zz".into(), available: vec![] };
    assert!(unknown.to_string().contains("zz"));
}

#[test]
fn architectures_know_their_task() {
    assert_eq!(Architecture::CohereAsr.task(), Task::SpeechToText);
    assert_eq!(Architecture::Kokoro.task(), Task::TextToSpeech);
    assert_eq!(Task::TextToSpeech.name(), "text-to-speech");
    let _: Option<SpeechToTextInfo> = None;
    assert!(!hub::PREFERRED.is_empty());
}

#[test]
fn samples_convert_and_resample() {
    let clip = Samples::new(vec![0.25; 1600], 16_000);
    assert!((clip.duration() - 0.1).abs() < 1e-9);
    let back = Samples::from_wav_bytes(&clip.to_wav().unwrap()).unwrap();
    assert_eq!((back.rate, back.values.len()), (16_000, 1600));
    assert_eq!(clip.resample(8_000).rate, 8_000);
}
