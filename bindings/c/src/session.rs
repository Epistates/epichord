//! Bounded, single-caller recognition sessions over the C ABI.

use super::*;
use epichord::{ContinuousTranscription, PendingSegment, Transcript};

/// An independently owned continuous session. Calls must be serialized.
pub struct EpichordSession {
    live: ContinuousTranscription,
    timeout: Option<Duration>,
}

/// Drain the next complete segment if available.
pub const EPICHORD_NEXT: c_int = 0;
/// Read a preview without draining.
pub const EPICHORD_PREVIEW: c_int = 1;
/// Drain the rest of the session and restart its timeline.
pub const EPICHORD_FINISH: c_int = 2;

/// Create a bounded session with the same options as epichord_transcribe_pcm.
///
/// # Safety
/// All pointers must be valid as for epichord_transcribe_pcm.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_session_new(
    handle: *const EpichordEngine,
    rate: u32,
    json_options: *const c_char,
    error: *mut *mut c_char,
) -> *mut EpichordSession {
    unsafe { clear(error) };
    let result = guarded(|| {
        let engine = unsafe { engine(handle) }?;
        let (options, timeout) = transcribe_options(unsafe { optional(json_options, "options") }?)?;
        let live = engine.continuous_transcription(rate, options).map_err(|e| e.to_string())?;
        Ok(EpichordSession { live, timeout })
    });
    match result {
        Ok(session) => Box::into_raw(Box::new(session)),
        Err((_, message)) => {
            unsafe { report(error, &message) };
            ptr::null_mut()
        }
    }
}

/// Release a session, discarding any buffered audio.
///
/// # Safety
/// The handle is null or exclusively owned and freed exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_session_free(handle: *mut EpichordSession) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(handle) })));
    }
}

/// Maximum source samples per push. Zero for null.
///
/// # Safety
/// The handle is null or a live session with no concurrent calls.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_session_window_samples(handle: *const EpichordSession) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |s| s.live.window_samples())
}

/// Append a complete block. On failure no audio is accepted.
///
/// # Safety
/// The handle is null or exclusively borrowed, pcm covers len readable
/// floats, and error is null or a writable output slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_session_push(
    handle: *mut EpichordSession,
    pcm: *const f32,
    len: usize,
    error: *mut *mut c_char,
) -> c_int {
    unsafe { clear(error) };
    let result = guarded(|| {
        let session = unsafe { handle.as_mut() }.ok_or("session is null")?;
        if len > session.live.window_samples() {
            return Err("block exceeds the session window".into());
        }
        let audio = if len == 0 {
            &[]
        } else if pcm.is_null() {
            return Err("pcm is null".into());
        } else {
            unsafe { slice::from_raw_parts(pcm, len) }
        };
        session.live.push(audio).map_err(|e| e.to_string().into())
    });
    match result {
        Ok(()) => EPICHORD_OK,
        Err((code, message)) => {
            unsafe { report(error, &message) };
            code
        }
    }
}

fn segment(mut pending: PendingSegment<'_>, timeout: Option<Duration>) -> Result<Transcript, Failure> {
    let result = match timeout {
        Some(limit) => pending
            .wait_timeout(limit)
            .ok_or_else(|| Failure::Timeout(format!("timed out after {} ms", limit.as_millis())))?,
        None => pending.wait(),
    };
    result.map_err(|e| e.to_string().into())
}

/// Get a final segment, preview or tail as JSON. NEXT returns OK and a null
/// output when the session needs more input.
///
/// # Safety
/// The handle is null or exclusively borrowed. Output and error are null
/// or point to distinct writable slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_session_read(
    handle: *mut EpichordSession,
    action: c_int,
    output: *mut *mut c_char,
    error: *mut *mut c_char,
) -> c_int {
    unsafe {
        clear(output);
        clear(error)
    };
    let result = guarded(|| {
        if output.is_null() {
            return Err("output is null".into());
        }
        let session = unsafe { handle.as_mut() }.ok_or("session is null")?;
        let transcript = match action {
            EPICHORD_NEXT => {
                let Some(pending) = session.live.next_segment() else { return Ok(()) };
                segment(pending, session.timeout)?
            }
            EPICHORD_PREVIEW => wait(session.live.preview(), session.timeout)?,
            EPICHORD_FINISH => segment(session.live.finish(), session.timeout)?,
            _ => return Err("invalid session action".into()),
        };
        let json = serde_json::to_string(&transcript).map_err(|e| e.to_string())?;
        unsafe { *output = c_string(&json) };
        Ok(())
    });
    match result {
        Ok(()) => EPICHORD_OK,
        Err((code, message)) => {
            unsafe { report(error, &message) };
            code
        }
    }
}
