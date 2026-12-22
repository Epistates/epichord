//! Checks that run on the caller's thread, before a request is queued.

use crate::audio::{MAX_SAMPLE_RATE, Samples};
use crate::error::{Error, Result};
use crate::types::{SpeakOptions, SpeechToTextInfo, TextToSpeechInfo, TranscribeOptions};

/// Check `options` against what the model can do. The returned options carry
/// the language normalized to the model's code (`"EN"` and `"en-US"` become `"en"`).
pub(crate) fn transcribe_options(info: &SpeechToTextInfo, options: &TranscribeOptions) -> Result<TranscribeOptions> {
    if let Some(window) = options.window_seconds
        && !(1.0..=info.max_seconds).contains(&window)
    {
        return Err(Error::invalid(format!("window_seconds must be between 1 and {}", info.max_seconds)));
    }
    let mut checked = options.clone();
    let requested = options
        .language
        .as_deref()
        .map(str::trim)
        .filter(|code| !code.is_empty() && !code.eq_ignore_ascii_case("auto"));
    checked.language = match requested {
        Some(code) => {
            let primary = code.split(['-', '_']).next().unwrap_or(code).to_ascii_lowercase();
            if !info.languages.iter().any(|known| known.eq_ignore_ascii_case(&primary)) {
                return Err(Error::UnsupportedLanguage { language: code.to_string(), model: info.model.clone() });
            }
            Some(primary)
        }
        None if info.detects_language => None,
        None => {
            return Err(Error::invalid(format!(
                "{} cannot identify the language: choose one of {}",
                info.model,
                info.languages.join(", ")
            )));
        }
    };
    if options.timestamps && !info.timestamps {
        return Err(Error::invalid(format!("{} does not provide word timestamps", info.model)));
    }
    Ok(checked)
}

/// Reject sample rates that are zero or absurdly high.
pub(crate) fn sample_rate(rate: u32) -> Result<()> {
    if rate == 0 {
        return Err(Error::UnsupportedAudio("the sample rate is zero".into()));
    }
    if rate > MAX_SAMPLE_RATE {
        return Err(Error::UnsupportedAudio(format!(
            "the sample rate {rate} Hz is above the {MAX_SAMPLE_RATE} Hz limit"
        )));
    }
    Ok(())
}

/// Reject audio no model can use.
pub(crate) fn audio(samples: &Samples) -> Result<()> {
    sample_rate(samples.rate)?;
    if samples.values.is_empty() {
        return Err(Error::UnsupportedAudio("the audio is empty".into()));
    }
    if samples.values.iter().any(|value| !value.is_finite()) {
        return Err(Error::UnsupportedAudio("the audio contains NaN or infinite samples".into()));
    }
    Ok(())
}

/// Check `text` and `options` against the model and fill in the default voice.
pub(crate) fn speak_options(info: &TextToSpeechInfo, text: &str, options: &SpeakOptions) -> Result<SpeakOptions> {
    if text.trim().is_empty() {
        return Err(Error::UnsupportedText("there is nothing to say".into()));
    }
    super::pauses::validate(text, options)?;
    let voice = match &options.voice {
        Some(voice) if info.voice(voice).is_some() => voice.clone(),
        Some(voice) => {
            return Err(Error::UnknownVoice {
                voice: voice.clone(),
                available: info.voices.iter().map(|voice| voice.id.clone()).collect(),
            });
        }
        None => info.default_voice.clone(),
    };
    if options.max_buffered_phrases == Some(0) {
        return Err(Error::invalid("max_buffered_phrases must be positive"));
    }
    let (slowest, fastest) = info.speed;
    if !options.speed.is_finite() || options.speed < slowest || options.speed > fastest {
        return Err(Error::invalid(format!(
            "speed {} is outside the range {slowest}..={fastest} supported by {}",
            options.speed, info.model
        )));
    }
    let mut checked = options.clone();
    checked.voice = Some(voice);
    Ok(checked)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::testing;

    #[test]
    fn a_requested_window_must_fit_the_model() {
        let info = testing::stt_info();
        for seconds in [f64::NAN, f64::INFINITY, -1.0, 0.0, 0.9, 2.01] {
            let options = TranscribeOptions::new().window_seconds(seconds);
            assert!(matches!(transcribe_options(&info, &options), Err(Error::Invalid(_))));
        }
        for seconds in [1.0, 1.5, 2.0] {
            let options = TranscribeOptions::new().window_seconds(seconds);
            assert_eq!(transcribe_options(&info, &options).unwrap(), options);
        }
    }

    #[test]
    fn languages_are_normalized_and_checked() {
        let info = testing::stt_info();
        let check = |options: TranscribeOptions| transcribe_options(&info, &options);
        assert_eq!(check(TranscribeOptions::new().language("EN-us")).unwrap().language.as_deref(), Some("en"));
        assert_eq!(check(TranscribeOptions::new().language(" de ")).unwrap().language.as_deref(), Some("de"));
        assert_eq!(check(TranscribeOptions::new().language("")).unwrap().language, None);
        assert_eq!(check(TranscribeOptions::new().language(" Auto ")).unwrap().language, None);
        assert!(matches!(
            check(TranscribeOptions::new().language("xx")),
            Err(Error::UnsupportedLanguage { language, .. }) if language == "xx"
        ));
    }

    #[test]
    fn models_that_cannot_detect_need_a_language() {
        let info = SpeechToTextInfo { detects_language: false, ..testing::stt_info() };
        assert!(matches!(transcribe_options(&info, &TranscribeOptions::new()), Err(Error::Invalid(_))));
        assert!(transcribe_options(&info, &TranscribeOptions::new().language("en")).is_ok());
    }

    #[test]
    fn timestamps_require_model_support() {
        let info = SpeechToTextInfo { timestamps: false, ..testing::stt_info() };
        assert!(matches!(transcribe_options(&info, &TranscribeOptions::new().timestamps()), Err(Error::Invalid(_))));
    }

    #[test]
    fn unusable_audio_is_rejected() {
        assert!(audio(&Samples::new(vec![0.0; 10], 16_000)).is_ok());
        assert!(audio(&Samples::new(vec![0.0; 10], 768_000)).is_ok());
        for bad in [Samples::new(vec![], 16_000), Samples::new(vec![0.0], 0), Samples::new(vec![0.0, f32::NAN], 16_000)]
        {
            assert!(matches!(audio(&bad), Err(Error::UnsupportedAudio(_))));
        }
    }

    #[test]
    fn voices_and_speeds_are_checked() {
        let info = testing::tts_info();
        let default = speak_options(&info, "hi", &SpeakOptions::new()).unwrap();
        assert_eq!(default.voice.as_deref(), Some("af_heart"));
        let emma = speak_options(&info, "hi", &SpeakOptions::new().voice("bf_emma").speed(1.5)).unwrap();
        assert_eq!((emma.voice.as_deref(), emma.speed), (Some("bf_emma"), 1.5));
        match speak_options(&info, "hi", &SpeakOptions::new().voice("nobody")) {
            Err(Error::UnknownVoice { voice, available }) => {
                assert_eq!(voice, "nobody");
                assert_eq!(available, ["af_heart", "bf_emma"]);
            }
            other => panic!("{other:?}"),
        }
        for speed in [0.0, 0.4, 3.0, f32::NAN] {
            assert!(matches!(speak_options(&info, "hi", &SpeakOptions::new().speed(speed)), Err(Error::Invalid(_))));
        }
        assert!(matches!(speak_options(&info, "  \n", &SpeakOptions::new()), Err(Error::UnsupportedText(_))));
    }
}
