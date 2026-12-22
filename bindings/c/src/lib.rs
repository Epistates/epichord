//! C ABI for epichord.
//!
//! A Rust panic inside a call is caught at the boundary and reported as an error
//! (`EPICHORD_PANIC`); it never unwinds into the caller. The engine stays usable
//! after contained model failures, but a panic in the engine's own bookkeeping
//! leaves its state unknown, so treat `EPICHORD_PANIC` as a bug to report.
//! Null arguments are errors, not crashes. Strings
//! are NUL-terminated UTF-8. Anything returned through a pointer is owned by
//! the caller and must be released with the matching `epichord_*_free`.
//!
//! The header is `include/epichord.h`; keep it in sync by hand.

use std::ffi::{CStr, CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::slice;
use std::time::Duration;

use epichord::{Engine, EngineConfig, SpeakOptions, TranscribeOptions};

mod live;
pub use live::*;
mod session;
mod speech;
pub use session::*;
pub use speech::*;

/// Success.
pub const EPICHORD_OK: c_int = 0;
/// The call failed; `*error` describes why.
pub const EPICHORD_ERROR: c_int = 1;
/// The call panicked internally and was contained.
pub const EPICHORD_PANIC: c_int = 2;
/// The call did not finish within `timeout_ms`. Speech stream reads can be retried.
pub const EPICHORD_TIMEOUT: c_int = 3;

/// An engine. Opaque to C.
pub struct EpichordEngine {
    engine: Engine,
}

/// Why a call failed, before it is mapped to a status code.
enum Failure {
    Error(String),
    Timeout(String),
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Self::Error(message)
    }
}

impl From<&str> for Failure {
    fn from(message: &str) -> Self {
        Self::Error(message.to_string())
    }
}

/// Run `body`, containing panics. `Err` carries the status and the message for `*error`.
fn guarded<T>(body: impl FnOnce() -> Result<T, Failure>) -> Result<T, (c_int, String)> {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(Failure::Error(message))) => Err((EPICHORD_ERROR, message)),
        Ok(Err(Failure::Timeout(message))) => Err((EPICHORD_TIMEOUT, message)),
        Err(payload) => {
            let detail = payload
                .downcast_ref::<&str>()
                .map(ToString::to_string)
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            Err((EPICHORD_PANIC, format!("internal error: {detail}")))
        }
    }
}

/// An owned C string; interior NULs (which cannot be represented) are dropped.
fn c_string(text: &str) -> *mut c_char {
    let clean: Vec<u8> = text.bytes().filter(|&byte| byte != 0).collect();
    CString::new(clean).map_or(ptr::null_mut(), CString::into_raw)
}

/// Store `message` in `*error` if the caller asked for it.
unsafe fn report(error: *mut *mut c_char, message: &str) {
    if !error.is_null() {
        // SAFETY: the caller passed a valid, writable `char**`.
        unsafe { *error = c_string(message) };
    }
}

unsafe fn clear(error: *mut *mut c_char) {
    if !error.is_null() {
        // SAFETY: as in `report`.
        unsafe { *error = ptr::null_mut() };
    }
}

/// Begin cancellable model warm-up in the background.
///
/// # Safety
/// Handle must be null or live. Error must be null or a writable slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_engine_warm_up(handle: *const EpichordEngine, error: *mut *mut c_char) -> c_int {
    unsafe { clear(error) };
    match guarded(|| {
        unsafe { engine(handle) }?.warm_up();
        Ok(())
    }) {
        Ok(()) => EPICHORD_OK,
        Err((code, message)) => {
            unsafe { report(error, &message) };
            code
        }
    }
}

/// A borrowed, optional C string as `&str`; null is `None`.
unsafe fn optional<'a>(text: *const c_char, what: &str) -> Result<Option<&'a str>, String> {
    if text.is_null() {
        return Ok(None);
    }
    // SAFETY: the caller passed a NUL-terminated string.
    unsafe { CStr::from_ptr(text) }.to_str().map(Some).map_err(|_| format!("{what} is not valid UTF-8"))
}

unsafe fn engine<'a>(engine: *const EpichordEngine) -> Result<&'a Engine, String> {
    // SAFETY: the caller passed null or a pointer from `epichord_engine_new`.
    unsafe { engine.as_ref() }.map(|handle| &handle.engine).ok_or_else(|| "engine is null".to_string())
}

/// Options from optional JSON, with the C-only `timeout_ms` taken out first.
/// Absent or empty means the defaults and no timeout.
fn options<T: Default>(
    json: Option<&str>,
    what: &str,
    parse: impl FnOnce(serde_json::Value) -> serde_json::Result<T>,
) -> Result<(T, Option<Duration>), String> {
    let Some(json) = json.map(str::trim).filter(|json| !json.is_empty()) else {
        return Ok((T::default(), None));
    };
    let invalid = |error: &dyn std::fmt::Display| format!("invalid {what} options: {error}");
    let mut value: serde_json::Value = serde_json::from_str(json).map_err(|error| invalid(&error))?;
    let object = value.as_object_mut().ok_or_else(|| invalid(&"expected a JSON object"))?;
    let timeout = match object.remove("timeout_ms") {
        None | Some(serde_json::Value::Null) => None,
        Some(millis) => match millis.as_u64().filter(|&millis| millis > 0) {
            Some(millis) => Some(Duration::from_millis(millis)),
            None => return Err(invalid(&"timeout_ms must be a positive integer")),
        },
    };
    Ok((parse(value).map_err(|error| invalid(&error))?, timeout))
}

fn transcribe_options(json: Option<&str>) -> Result<(TranscribeOptions, Option<Duration>), String> {
    options(json, "transcribe", serde_json::from_value)
}

fn speak_options(json: Option<&str>) -> Result<(SpeakOptions, Option<Duration>), String> {
    options(json, "speak", serde_json::from_value)
}

/// Wait for a request, cancelling it if `timeout` passes first.
fn wait<T>(mut pending: epichord::Pending<T>, timeout: Option<Duration>) -> Result<T, Failure> {
    let finished = match timeout {
        None => return pending.wait().map_err(|error| Failure::Error(error.to_string())),
        Some(limit) => pending.wait_timeout(limit),
    };
    match finished {
        Some(result) => result.map_err(|error| Failure::Error(error.to_string())),
        None => {
            pending.cancel();
            Err(Failure::Timeout(format!("timed out after {} ms", timeout.map_or(0, |limit| limit.as_millis()))))
        }
    }
}

/// Create an engine.
///
/// `json_config` is a JSON object (or null/empty for the defaults) with the
/// fields of `EngineConfig`: `search_paths`, `no_default_search`, `speech_to_text`, `text_to_speech`,
/// `no_speech_to_text`, `no_text_to_speech`, `quantize`, `cpu_unpack_encoder`, `cpu_unpack_decoder`, `download`,
/// `idle_timeout_seconds`, `queue_limit`, `memory_cache_limit`.
///
/// Returns null on failure and, if `error` is non-null, stores a message there
/// (free it with `epichord_string_free`).
///
/// # Safety
///
/// `json_config` is null or a NUL-terminated string; `error` is null or points
/// to a writable `char*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_engine_new(
    json_config: *const c_char,
    error: *mut *mut c_char,
) -> *mut EpichordEngine {
    // SAFETY: forwarded from this function's contract.
    unsafe { clear(error) };
    let built = guarded(|| {
        // SAFETY: forwarded from this function's contract.
        let json = unsafe { optional(json_config, "config") }?.unwrap_or("");
        let config = EngineConfig::from_json(json).map_err(|e| e.to_string())?;
        Ok(config.build().map_err(|e| e.to_string())?)
    });
    match built {
        Ok(engine) => Box::into_raw(Box::new(EpichordEngine { engine })),
        Err((_, message)) => {
            // SAFETY: forwarded from this function's contract.
            unsafe { report(error, &message) };
            ptr::null_mut()
        }
    }
}

/// Destroy an engine. Null is ignored. In-flight calls on other threads must
/// have returned.
///
/// # Safety
///
/// `engine` is null or came from `epichord_engine_new` and is not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_engine_free(engine: *mut EpichordEngine) {
    if !engine.is_null() {
        // A panic while dropping must not cross the boundary.
        // SAFETY: the pointer came from `Box::into_raw` and is released once.
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(engine) })));
    }
}

/// Transcribe `len` mono float samples (`-1..1`) recorded at `rate` Hz.
///
/// `json_options` (or null) may hold `language` ("en"), `mode` ("Verbatim" or
/// "Clean"), `window_seconds` and `timestamps` (bool). Returns a JSON object
/// `{"text": "...", "words": [{"text","start","end"}], "preview": false}`, or
/// null on failure with the message in `*error`. Blocks until done.
///
/// # Safety
///
/// `pcm` points to `len` readable floats (it may be null only when `len` is
/// 0); the other pointers are as in `epichord_engine_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_transcribe_pcm(
    engine: *const EpichordEngine,
    pcm: *const f32,
    len: usize,
    rate: u32,
    json_options: *const c_char,
    error: *mut *mut c_char,
) -> *mut c_char {
    // SAFETY: forwarded from this function's contract.
    unsafe { clear(error) };
    let result = guarded(|| {
        // SAFETY: forwarded from this function's contract.
        let engine = unsafe { self::engine(engine) }?;
        let json = unsafe { optional(json_options, "options") }?;
        let (options, timeout) = transcribe_options(json)?;
        let samples: &[f32] = if len == 0 {
            &[]
        } else if pcm.is_null() {
            return Err("pcm is null".into());
        } else {
            // SAFETY: `pcm` is non-null and the caller guarantees `len` floats.
            unsafe { slice::from_raw_parts(pcm, len) }
        };
        let transcript = wait(engine.transcribe_pcm(samples, rate, options), timeout)?;
        Ok(serde_json::to_string(&transcript).map_err(|e| e.to_string())?)
    });
    match result {
        Ok(json) => c_string(&json),
        Err((_, message)) => {
            // SAFETY: forwarded from this function's contract.
            unsafe { report(error, &message) };
            ptr::null_mut()
        }
    }
}

/// Speak `text`. `json_options` (or null) may hold `voice` ("af_heart") and
/// `speed` (1.0 is natural).
///
/// On success returns `EPICHORD_OK` and stores a newly allocated array of
/// `*len` mono float samples at `*rate` Hz in `*pcm`; release it with
/// `epichord_pcm_free(*pcm, *len)`. On failure returns non-zero, sets
/// `*pcm = NULL`, `*len = 0` and stores a message in `*error`.
///
/// # Safety
///
/// `text` is a NUL-terminated string; `pcm`, `len` and `rate` point to
/// writable storage; the other pointers are as in `epichord_engine_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_speak(
    engine: *const EpichordEngine,
    text: *const c_char,
    json_options: *const c_char,
    pcm: *mut *mut f32,
    len: *mut usize,
    rate: *mut u32,
    error: *mut *mut c_char,
) -> c_int {
    // SAFETY: pointers are valid for this call.
    unsafe {
        pcm_output(pcm, len, rate, error, || {
            let engine = self::engine(engine)?;
            let text = optional(text, "text")?.ok_or("text is null")?;
            let (options, timeout) = speak_options(optional(json_options, "options")?)?;
            wait(engine.speak(text, options), timeout).map(Some)
        })
    }
}

// Both synthesis APIs transfer ownership of the same boxed slice to C.
// Validate all output slots before consuming a phrase or queuing work.
unsafe fn pcm_output(
    pcm: *mut *mut f32,
    len: *mut usize,
    rate: *mut u32,
    error: *mut *mut c_char,
    read: impl FnOnce() -> Result<Option<epichord::Samples>, Failure>,
) -> c_int {
    // SAFETY: forwarded from this function's contract.
    unsafe { clear(error) };
    if pcm.is_null() || len.is_null() || rate.is_null() {
        // SAFETY: forwarded from this function's contract.
        unsafe { report(error, "pcm, len and rate must not be null") };
        return EPICHORD_ERROR;
    }
    // SAFETY: just checked non-null; the caller guarantees they are writable.
    unsafe {
        *pcm = ptr::null_mut();
        *len = 0;
        *rate = 0;
    }
    match guarded(read) {
        Ok(None) => EPICHORD_OK,
        Ok(Some(clip)) => {
            let samples = clip.values.into_boxed_slice();
            // SAFETY: the pointers were checked above.
            unsafe {
                *len = samples.len();
                *rate = clip.rate;
                *pcm = Box::into_raw(samples).cast::<f32>();
            }
            EPICHORD_OK
        }
        Err((code, message)) => {
            // SAFETY: forwarded from this function's contract.
            unsafe { report(error, &message) };
            code
        }
    }
}

/// Describe the engine's models as JSON: `{"speech_to_text": {...}|null,
/// "text_to_speech": {...}|null}` with languages, limits, voices and rates.
/// Free the result with `epichord_string_free`. Returns null for a null engine.
///
/// # Safety
///
/// `engine` is null or from `epichord_engine_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_info(engine: *const EpichordEngine) -> *mut c_char {
    let result = guarded(|| {
        // SAFETY: forwarded from this function's contract.
        let engine = unsafe { self::engine(engine) }?;
        let info = serde_json::json!({
            "speech_to_text": engine.speech_to_text_info(),
            "text_to_speech": engine.text_to_speech_info(),
        });
        Ok(info.to_string())
    });
    result.map_or(ptr::null_mut(), |json| c_string(&json))
}

/// List compatible repositories without opening an engine. Release with epichord_string_free.
#[unsafe(no_mangle)]
pub extern "C" fn epichord_supported_models() -> *mut c_char {
    guarded(|| Ok(c_string(&serde_json::to_string(&epichord::hub::supported_models()).map_err(|e| e.to_string())?)))
        .unwrap_or(ptr::null_mut())
}

/// The library version, as a static string that must not be freed.
#[unsafe(no_mangle)]
pub extern "C" fn epichord_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// Release a string returned by this library. Null is ignored.
///
/// # Safety
///
/// `string` is null or was returned by this library and is not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_string_free(string: *mut c_char) {
    if !string.is_null() {
        // SAFETY: strings are created with `CString::into_raw` in `c_string`.
        drop(unsafe { CString::from_raw(string) });
    }
}

/// Release a clip or phrase with its reported length. Null is ignored.
///
/// # Safety
///
/// `pcm` is null or came from `epichord_speak` or `epichord_speech_read` with this `len` and is never reused.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_pcm_free(pcm: *mut f32, len: usize) {
    if !pcm.is_null() {
        // SAFETY: the array was created by `Box::<[f32]>::into_raw` with exactly `len` elements.
        drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(pcm, len)) });
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::path::PathBuf;

    use super::*;

    fn text(pointer: *mut c_char) -> String {
        assert!(!pointer.is_null());
        // SAFETY: test pointers come from this library.
        let owned = unsafe { CStr::from_ptr(pointer) }.to_string_lossy().into_owned();
        unsafe { epichord_string_free(pointer) };
        owned
    }

    fn failing_engine_message(config: &str) -> String {
        let config = CString::new(config).unwrap();
        let mut error = ptr::null_mut();
        let engine = unsafe { epichord_engine_new(config.as_ptr(), &mut error) };
        assert!(engine.is_null());
        text(error)
    }

    #[test]
    fn creating_an_engine_reports_errors() {
        let message = failing_engine_message(r#"{"no_speech_to_text": true, "no_text_to_speech": true}"#);
        assert!(message.contains("no"), "{message}");
        assert!(failing_engine_message("{not json").contains("line 1"));
        assert!(failing_engine_message(r#"{"quantise": 8}"#).contains("quantise"));
        assert!(failing_engine_message(r#"{"queue_limit": 0, "search_paths": []}"#).contains("queue_limit"));
        // A missing error pointer is fine.
        let config = CString::new("{bad").unwrap();
        assert!(unsafe { epichord_engine_new(config.as_ptr(), ptr::null_mut()) }.is_null());
    }

    #[test]
    fn sessions_retain_their_engine_and_distinguish_empty_reads_from_errors() {
        use epichord::backend::{SpeechToText, SttRequest};
        use epichord::{CancelToken, SpeechToTextInfo, Transcript};

        struct Counter;
        impl SpeechToText for Counter {
            fn transcribe(&mut self, request: &SttRequest, _: &CancelToken) -> epichord::Result<Transcript> {
                Ok(Transcript::new(request.audio.len().to_string()))
            }
        }
        let info = SpeechToTextInfo::custom("counter", 1.0);
        let engine = Engine::custom().speech_to_text(info, || Counter).build().unwrap();
        let handle = Box::into_raw(Box::new(EpichordEngine { engine }));
        let mut error = ptr::null_mut();
        let mut output = ptr::null_mut::<c_char>();
        let block = [0.1; 100];
        // SAFETY: calls are serialized, with valid input and distinct output storage.
        unsafe {
            let dictation =
                epichord_live_new(handle, 1000, cr#"{"timing":{"dictation":true}}"#.as_ptr(), 0.0, &mut error);
            assert!(!dictation.is_null());
            assert_eq!(epichord_live_push(dictation, block.as_ptr(), 40, 0, &mut error), EPICHORD_OK);
            for _ in 0..7 {
                assert_eq!(epichord_live_push(dictation, [0.; 100].as_ptr(), 100, 0, &mut error), EPICHORD_OK);
            }
            assert_eq!(epichord_live_state(dictation).pending_finals, 0);
            assert_eq!(epichord_live_push(dictation, [0.; 50].as_ptr(), 50, 0, &mut error), EPICHORD_OK);
            assert_eq!(epichord_live_state(dictation).pending_finals, 1);
            epichord_live_free(dictation);
            let custom = epichord_live_new(
                handle,
                1000,
                cr#"{"timing":{"speech_onset_ms":30,"prepare_after_ms":0,"endpoint_ms":70}}"#.as_ptr(),
                0.0,
                &mut error,
            );
            assert!(!custom.is_null());
            assert_eq!(epichord_live_push(custom, block.as_ptr(), 30, 0, &mut error), EPICHORD_OK);
            assert_eq!(epichord_live_state(custom).active, 1);
            assert_eq!(epichord_live_push(custom, [0.; 70].as_ptr(), 70, 0, &mut error), EPICHORD_OK);
            assert_eq!(epichord_live_state(custom).pending_finals, 1);
            epichord_live_free(custom);
            let live = epichord_live_new(handle, 1000, ptr::null(), 0.0, &mut error);
            assert!(!live.is_null());
            assert_eq!(epichord_live_state(live).block_samples, 100);
            assert_eq!(epichord_live_push(live, block.as_ptr(), 100, 1, &mut error), EPICHORD_OK);
            assert_eq!(epichord_live_state(live).active, 1);
            assert_eq!(epichord_live_flush(live, &mut error), EPICHORD_OK);
            assert_eq!(epichord_live_state(live).pending_finals, 1);
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while output.is_null() {
                assert!(std::time::Instant::now() < deadline);
                assert_eq!(epichord_live_poll(live, &mut output, &mut error), EPICHORD_OK);
                std::thread::yield_now();
            }
            assert!(text(output).contains("100"));
            assert_eq!(epichord_live_reset(live, &mut error), EPICHORD_OK);
            epichord_live_free(live);
            let session = epichord_session_new(handle, 100, ptr::null(), &mut error);
            epichord_engine_free(handle);
            assert!(!session.is_null());
            assert_eq!(epichord_session_window_samples(session), 100);
            assert_eq!(epichord_session_push(session, ptr::null(), 2, &mut error), EPICHORD_ERROR);
            assert_eq!(text(error), "pcm is null");
            assert_eq!(epichord_session_push(session, block.as_ptr(), 100, &mut error), EPICHORD_OK);
            assert_eq!(epichord_session_read(session, EPICHORD_NEXT, &mut output, &mut error), EPICHORD_OK);
            assert!(output.is_null() && error.is_null());
            assert_eq!(epichord_session_read(session, EPICHORD_PREVIEW, &mut output, &mut error), EPICHORD_OK);
            assert!(text(output).contains("\"preview\":true"));
            assert_eq!(epichord_session_push(session, block.as_ptr(), 1, &mut error), EPICHORD_OK);
            let mut total = 0;
            for action in [EPICHORD_NEXT, EPICHORD_FINISH] {
                assert_eq!(epichord_session_read(session, action, &mut output, &mut error), EPICHORD_OK);
                let json: serde_json::Value = serde_json::from_str(&text(output)).unwrap();
                total += json["text"].as_str().unwrap().parse::<usize>().unwrap();
            }
            assert_eq!(total, 101);
            assert_eq!(epichord_session_read(session, -1, &mut output, &mut error), EPICHORD_ERROR);
            assert!(output.is_null());
            assert!(text(error).contains("action"));
            epichord_session_free(session);
            epichord_session_free(ptr::null_mut());
        }
    }

    #[test]
    fn invalid_utf8_config_is_an_error() {
        let config = CString::new(vec![b'{', 0xff, b'}']).unwrap();
        let mut error = ptr::null_mut();
        assert!(unsafe { epichord_engine_new(config.as_ptr(), &mut error) }.is_null());
        assert!(text(error).contains("UTF-8"));
    }

    #[test]
    fn null_engines_are_rejected_not_dereferenced() {
        let mut error = ptr::null_mut();
        let json =
            unsafe { epichord_transcribe_pcm(ptr::null(), [0.0f32; 4].as_ptr(), 4, 16_000, ptr::null(), &mut error) };
        assert!(json.is_null());
        assert_eq!(text(error), "engine is null");

        let (mut pcm, mut len, mut rate) = (ptr::null_mut(), 7usize, 9u32);
        let hello = CString::new("hello").unwrap();
        let mut error = ptr::null_mut();
        let status = unsafe {
            epichord_speak(ptr::null(), hello.as_ptr(), ptr::null(), &mut pcm, &mut len, &mut rate, &mut error)
        };
        assert_eq!(status, EPICHORD_ERROR);
        assert_eq!((pcm.is_null(), len, rate), (true, 0, 0));
        assert_eq!(text(error), "engine is null");

        assert!(unsafe { epichord_info(ptr::null()) }.is_null());
        // Freeing nothing is fine.
        unsafe {
            epichord_engine_free(ptr::null_mut());
            epichord_string_free(ptr::null_mut());
            epichord_pcm_free(ptr::null_mut(), 0);
        }
    }

    #[test]
    fn speak_requires_its_output_pointers() {
        let hello = CString::new("hello").unwrap();
        let mut error = ptr::null_mut();
        let status = unsafe {
            epichord_speak(
                ptr::null(),
                hello.as_ptr(),
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut error,
            )
        };
        assert_eq!(status, EPICHORD_ERROR);
        assert!(text(error).contains("must not be null"));
    }

    #[test]
    fn panics_are_contained() {
        let caught = guarded::<()>(|| panic!("boom"));
        assert!(matches!(caught, Err((EPICHORD_PANIC, message)) if message.contains("boom")));
        assert!(matches!(guarded(|| Ok::<_, Failure>(1)), Ok(1)));
    }

    #[test]
    fn catalog_and_pause_options_are_available_without_models() {
        let catalog: serde_json::Value = serde_json::from_str(&text(epichord_supported_models())).unwrap();
        assert_eq!(catalog.as_array().unwrap().iter().filter(|m| m["download_default"] == true).count(), 2);
        let (options, _) =
            speak_options(Some(r#"{"sentence_pause_ms":0,"paragraph_pause_ms":400,"ssml_breaks":true}"#)).unwrap();
        assert_eq!(
            (options.sentence_pause_ms, options.paragraph_pause_ms, options.ssml_breaks),
            (Some(0), Some(400), true)
        );
    }

    #[test]
    fn options_parse_partially_and_reject_typos() {
        let (parsed, timeout) = speak_options(Some(r#"{"voice": "bf_emma"}"#)).unwrap();
        assert_eq!((parsed.voice.as_deref(), parsed.speed, timeout), (Some("bf_emma"), 1.0, None));
        let (parsed, _) =
            transcribe_options(Some(r#"{"language": "de", "timestamps": true, "window_seconds": 15.5}"#)).unwrap();
        assert_eq!(parsed.window_seconds, Some(15.5));
        assert_eq!((parsed.language.as_deref(), parsed.timestamps), (Some("de"), true));
        assert_eq!(speak_options(None).unwrap(), (SpeakOptions::default(), None));
        assert_eq!(speak_options(Some("  ")).unwrap(), (SpeakOptions::default(), None));
        assert!(speak_options(Some(r#"{"voise": "x"}"#)).unwrap_err().contains("voise"));
        assert!(speak_options(Some("[1]")).unwrap_err().contains("JSON object"));
    }

    #[test]
    fn timeouts_are_split_off_the_options() {
        let (parsed, timeout) = transcribe_options(Some(r#"{"language": "en", "timeout_ms": 1500}"#)).unwrap();
        assert_eq!((parsed.language.as_deref(), timeout), (Some("en"), Some(Duration::from_millis(1500))));
        let (_, timeout) = speak_options(Some(r#"{"timeout_ms": null}"#)).unwrap();
        assert_eq!(timeout, None);
        for bad in
            [r#"{"timeout_ms": 0}"#, r#"{"timeout_ms": -5}"#, r#"{"timeout_ms": "soon"}"#, r#"{"timeout_ms": 1.5}"#]
        {
            assert!(speak_options(Some(bad)).unwrap_err().contains("timeout_ms"), "{bad}");
        }
    }

    #[test]
    fn failures_map_to_status_codes() {
        // The wait itself is `Pending::wait_timeout` (tested in epichord) plus `cancel`;
        // a request that never finishes needs a real model, so only the mapping is checked here.
        let result = guarded(|| Err::<(), _>(Failure::Timeout("timed out after 5 ms".into())));
        assert!(matches!(result, Err((EPICHORD_TIMEOUT, message)) if message.contains("5 ms")));
        let result = guarded(|| Err::<(), _>(Failure::from("plain")));
        assert!(matches!(result, Err((EPICHORD_ERROR, _))));
    }

    #[test]
    fn strings_survive_interior_nuls_and_the_version_is_static() {
        assert_eq!(text(c_string("a\0b")), "ab");
        // SAFETY: the version is a static NUL-terminated string.
        let version = unsafe { CStr::from_ptr(epichord_version()) }.to_str().unwrap();
        assert_eq!(version, env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn pcm_round_trips_through_free() {
        let samples = vec![0.25f32; 100].into_boxed_slice();
        let raw = Box::into_raw(samples).cast::<f32>();
        unsafe { epichord_pcm_free(raw, 100) };
    }

    /// Real models on a GPU: `EPICHORD_HF_HUB=<dir>[:<dir>…] cargo test -p epichord-c -- --ignored`.
    #[test]
    #[ignore = "needs model files and a GPU"]
    fn speech_round_trips_through_the_c_api() {
        let paths: Vec<PathBuf> =
            std::env::var("EPICHORD_HF_HUB").map(|value| std::env::split_paths(&value).collect()).unwrap_or_default();
        let config = CString::new(serde_json::json!({ "search_paths": paths }).to_string()).unwrap();
        let mut error = ptr::null_mut();
        let engine = unsafe { epichord_engine_new(config.as_ptr(), &mut error) };
        assert!(!engine.is_null(), "{}", if error.is_null() { String::new() } else { text(error) });

        let info = text(unsafe { epichord_info(engine) });
        assert!(info.contains("af_heart"), "{info}");

        let words = CString::new("Please open my notes and find the summary.").unwrap();
        let options = CString::new(r#"{"voice": "af_heart"}"#).unwrap();
        let (mut pcm, mut len, mut rate) = (ptr::null_mut(), 0usize, 0u32);
        let status = unsafe {
            epichord_speak(engine, words.as_ptr(), options.as_ptr(), &mut pcm, &mut len, &mut rate, &mut error)
        };
        assert_eq!(status, EPICHORD_OK);
        assert!(len > 0 && rate == 24_000);

        let options = CString::new(r#"{"language": "en"}"#).unwrap();
        let json = text(unsafe { epichord_transcribe_pcm(engine, pcm, len, rate, options.as_ptr(), &mut error) });
        assert!(json.to_lowercase().contains("open my notes"), "{json}");

        let nobody = CString::new(r#"{"voice": "nobody"}"#).unwrap();
        let (mut other, mut other_len, mut other_rate) = (ptr::null_mut(), 0usize, 0u32);
        let status = unsafe {
            epichord_speak(
                engine,
                words.as_ptr(),
                nobody.as_ptr(),
                &mut other,
                &mut other_len,
                &mut other_rate,
                &mut error,
            )
        };
        assert_eq!(status, EPICHORD_ERROR);
        assert!(text(error).contains("nobody"));
        unsafe {
            epichord_pcm_free(pcm, len);
            epichord_engine_free(engine);
        }
    }
}
