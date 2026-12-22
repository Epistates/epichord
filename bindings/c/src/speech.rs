//! Streaming synthesis for C callers.

use std::task::Poll;

use super::*;
use epichord::SpeechStream;

/// An independently owned stream of speech. Serialize calls on each handle.
pub struct EpichordSpeech {
    stream: SpeechStream,
    timeout: Option<Duration>,
}

/// Start synthesis. The optional timeout applies to each read.
///
/// # Safety
/// As for [`epichord_speak`]. Input strings are borrowed only during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_speak_stream(
    handle: *const EpichordEngine,
    text: *const c_char,
    json_options: *const c_char,
    error: *mut *mut c_char,
) -> *mut EpichordSpeech {
    unsafe { clear(error) };
    let result = guarded(|| {
        let engine = unsafe { engine(handle) }?;
        let text = unsafe { optional(text, "text") }?.ok_or("text is null")?;
        let (options, timeout) = speak_options(unsafe { optional(json_options, "options") }?)?;
        let stream = engine.try_speak_stream(text, options).map_err(|e| e.to_string())?;
        Ok(EpichordSpeech { stream, timeout })
    });
    match result {
        Ok(speech) => Box::into_raw(Box::new(speech)),
        Err((_, message)) => {
            unsafe { report(error, &message) };
            ptr::null_mut()
        }
    }
}

/// Return the next phrase or OK with null PCM at end. A timeout leaves
/// synthesis running. Any terminal synthesis error is returned once.
///
/// # Safety
/// The handle is null or exclusively borrowed. All outputs are distinct
/// writable slots as for [`epichord_speak`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_speech_read(
    handle: *mut EpichordSpeech,
    pcm: *mut *mut f32,
    len: *mut usize,
    rate: *mut u32,
    error: *mut *mut c_char,
) -> c_int {
    // SAFETY: the caller lends a live handle and separate writable slots.
    unsafe {
        pcm_output(pcm, len, rate, error, || {
            let speech = handle.as_mut().ok_or("speech stream is null")?;
            if let Some(timeout) = speech.timeout {
                match speech.stream.next_timeout(timeout).map_err(|e| e.to_string())? {
                    Poll::Ready(clip) => Ok(clip),
                    Poll::Pending => Err(Failure::Timeout(format!("no phrase ready after {} ms", timeout.as_millis()))),
                }
            } else {
                Ok(speech.stream.next().transpose().map_err(|e| e.to_string())?)
            }
        })
    }
}

/// Cancel unfinished work and release unread audio. Already returned
/// phrases remain owned by the caller.
///
/// # Safety
/// The handle is null or exclusively owned and released exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_speech_free(handle: *mut EpichordSpeech) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(handle) })));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epichord::backend::TextToSpeech;
    use epichord::{CancelToken, Samples, TextToSpeechInfo, VoiceInfo};
    use std::sync::mpsc;

    struct Phrases(mpsc::Receiver<()>);

    impl TextToSpeech for Phrases {
        fn synthesize(
            &mut self,
            text: &str,
            _: &SpeakOptions,
            _: &CancelToken,
            sink: &mut dyn FnMut(Samples) -> epichord::Result<()>,
        ) -> epichord::Result<()> {
            self.0.recv_timeout(Duration::from_secs(5)).unwrap();
            sink(Samples::new(vec![0.25; 10], 8000))?;
            if text == "error" {
                return Err(epichord::Error::Backend("late failure".into()));
            }
            sink(Samples::new(vec![0.5; 20], 8000))
        }
    }

    fn build() -> (mpsc::Sender<()>, *mut EpichordEngine) {
        let (release, wait) = mpsc::channel();
        let voice = VoiceInfo { id: "test".into(), language: "en".into(), gender: None };
        let info = TextToSpeechInfo::custom("phrases", 8000, voice);
        let engine = Engine::custom().text_to_speech(info, move || Phrases(wait)).build().unwrap();
        (release, Box::into_raw(Box::new(EpichordEngine { engine })))
    }

    #[test]
    fn timed_out_read_can_retry_and_pcm_outlives_stream() {
        let (release, engine) = build();
        let mut error = ptr::null_mut();
        let (mut pcm, mut len, mut rate) = (ptr::null_mut(), 9, 8);
        // SAFETY: serialized calls with distinct outputs and one free per returned object.
        unsafe {
            let stream = epichord_speak_stream(
                engine,
                c"text".as_ptr(),
                cr#"{"timeout_ms":1,"max_buffered_phrases":1}"#.as_ptr(),
                &mut error,
            );
            assert!(!stream.is_null() && error.is_null());
            epichord_engine_free(engine);
            assert_eq!(epichord_speech_read(stream, &mut pcm, &mut len, &mut rate, &mut error), EPICHORD_TIMEOUT);
            assert_eq!((pcm.is_null(), len, rate), (true, 0, 0));
            assert!(!error.is_null());
            epichord_string_free(error);
            release.send(()).unwrap();
            // Increase the timeout so retries do not depend on thread scheduling.
            (*stream).timeout = Some(Duration::from_secs(5));
            assert_eq!(epichord_speech_read(stream, &mut pcm, &mut len, &mut rate, &mut error), EPICHORD_OK);
            assert!(error.is_null());
            assert_eq!((len, rate), (10, 8000));
            assert!(!pcm.is_null());
            let first = pcm;
            assert_eq!(epichord_speech_read(stream, &mut pcm, &mut len, &mut rate, &mut error), EPICHORD_OK);
            assert_eq!((len, rate), (20, 8000));
            assert!(!pcm.is_null());
            assert_eq!(slice::from_raw_parts(pcm, len), [0.5; 20]);
            epichord_pcm_free(pcm, len);
            assert_eq!(epichord_speech_read(stream, &mut pcm, &mut len, &mut rate, &mut error), EPICHORD_OK);
            assert_eq!((pcm.is_null(), len, rate), (true, 0, 0));
            epichord_speech_free(stream);
            assert_eq!(slice::from_raw_parts(first, 10), [0.25; 10]);
            epichord_pcm_free(first, 10);
        }
    }

    #[test]
    fn validates_before_read_and_reports_terminal_error_once() {
        let (release, engine) = build();
        let mut error = ptr::null_mut();
        let (mut pcm, mut len, mut rate) = (ptr::null_mut(), 0, 0);
        // SAFETY: as above. Null handles and output slots exercise argument validation.
        unsafe {
            assert!(
                epichord_speak_stream(engine, c"x".as_ptr(), c"{\"voice\":\"absent\"}".as_ptr(), &mut error).is_null()
            );
            assert!(!error.is_null());
            assert!(CStr::from_ptr(error).to_str().unwrap().contains("absent"));
            epichord_string_free(error);
            let stream = epichord_speak_stream(engine, c"error".as_ptr(), ptr::null(), &mut error);
            assert!(!stream.is_null());
            release.send(()).unwrap();
            assert_eq!(epichord_speech_read(stream, ptr::null_mut(), &mut len, &mut rate, &mut error), EPICHORD_ERROR);
            epichord_string_free(error);
            assert_eq!(epichord_speech_read(stream, &mut pcm, &mut len, &mut rate, &mut error), EPICHORD_OK);
            assert_eq!(len, 10);
            epichord_pcm_free(pcm, len);
            assert_eq!(epichord_speech_read(stream, &mut pcm, &mut len, &mut rate, &mut error), EPICHORD_ERROR);
            assert!(!error.is_null());
            assert!(CStr::from_ptr(error).to_str().unwrap().contains("late failure"));
            epichord_string_free(error);
            assert_eq!(epichord_speech_read(stream, &mut pcm, &mut len, &mut rate, &mut error), EPICHORD_OK);
            assert!(pcm.is_null() && error.is_null());
            epichord_speech_free(stream);
            epichord_speech_free(ptr::null_mut());
            assert_eq!(
                epichord_speech_read(ptr::null_mut(), &mut pcm, &mut len, &mut rate, &mut error),
                EPICHORD_ERROR
            );
            epichord_string_free(error);
            epichord_engine_free(engine);
        }
    }

    #[test]
    #[ignore = "needs Epi model files and MLX"]
    fn epi_speech_stream_through_c() {
        let mut config = EngineConfig::from_json(epichord::EPI_CONFIG_JSON).unwrap();
        if let Some(paths) = std::env::var_os("EPICHORD_HF_HUB") {
            config.search_paths = std::env::split_paths(&paths).collect();
        }
        let engine = Box::into_raw(Box::new(EpichordEngine { engine: config.build().unwrap() }));
        let mut error = ptr::null_mut();
        let words = c"Please open my notes and find the summary of the meeting we had last Friday about the schedule for next week. Then close the folder.";
        // SAFETY: the stream owns the worker and each returned phrase is freed once.
        unsafe {
            let stream = epichord_speak_stream(
                engine,
                words.as_ptr(),
                cr#"{"voice":"af_heart","max_buffered_phrases":1}"#.as_ptr(),
                &mut error,
            );
            assert!(!stream.is_null() && error.is_null());
            epichord_engine_free(engine);
            let (mut pcm, mut len, mut rate) = (ptr::null_mut(), 0, 0);
            // The first sentence exceeds the 86-character startup limit and spans two phrases.
            for min_samples in [4 * 24000, 0, 0] {
                assert_eq!(epichord_speech_read(stream, &mut pcm, &mut len, &mut rate, &mut error), EPICHORD_OK);
                assert!(!pcm.is_null() && error.is_null() && len > min_samples && rate == 24000);
                assert!(slice::from_raw_parts(pcm, len).iter().all(|v| v.is_finite()));
                epichord_pcm_free(pcm, len);
            }
            assert_eq!(epichord_speech_read(stream, &mut pcm, &mut len, &mut rate, &mut error), EPICHORD_OK);
            assert!(pcm.is_null() && error.is_null());
            epichord_speech_free(stream);
        }
    }
}
