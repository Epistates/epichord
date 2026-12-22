//! Nonblocking conversation sessions.
use super::*;
use epichord::LiveTranscription;

/// Opaque automatic turn detector. Serialize all calls per handle.
pub struct EpichordLive(LiveTranscription);

/// Start a live session. Zero threshold selects adaptive detection.
///
/// # Safety
/// Same pointer requirements as epichord_session_new.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_live_new(
    handle: *const EpichordEngine,
    rate: u32,
    json: *const c_char,
    threshold_db: f32,
    error: *mut *mut c_char,
) -> *mut EpichordLive {
    unsafe { clear(error) };
    let result = guarded(|| {
        let engine = unsafe { engine(handle) }?;
        let mut timing = epichord::LiveOptions::default();
        let (options, timeout) = options(unsafe { optional(json, "options") }?, "live", |mut value| {
            if let Some(config) = value.as_object_mut().and_then(|map| map.remove("timing")) {
                timing = serde_json::from_value(config)?;
            }
            serde_json::from_value(value)
        })?;
        if timeout.is_some() {
            return Err("nonblocking live sessions do not accept timeout_ms".into());
        }
        let mut live = engine.live_transcription_with(rate, options, timing).map_err(|e| e.to_string())?;
        live.set_threshold_db((threshold_db != 0.0).then_some(threshold_db)).map_err(|e| e.to_string())?;
        Ok(EpichordLive(live))
    });
    match result {
        Ok(live) => Box::into_raw(Box::new(live)),
        Err((_, msg)) => {
            unsafe { report(error, &msg) };
            ptr::null_mut()
        }
    }
}

/// Cancel and release.
///
/// # Safety
/// The handle is null or exclusively owned and freed exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_live_free(handle: *mut EpichordLive) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(handle) })));
    }
}

unsafe fn access(
    handle: *mut EpichordLive,
    error: *mut *mut c_char,
    action: impl FnOnce(&mut LiveTranscription) -> Result<(), Failure>,
) -> c_int {
    unsafe { clear(error) };
    match guarded(|| action(&mut unsafe { handle.as_mut() }.ok_or("live session is null")?.0)) {
        Ok(()) => EPICHORD_OK,
        Err((code, msg)) => {
            unsafe { report(error, &msg) };
            code
        }
    }
}

/// Set a playback reference, or null to end playback.
///
/// # Safety
/// Handle is null or exclusive. Text is null or a valid C string. Error is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_live_set_playback_text(
    handle: *mut EpichordLive,
    text: *const c_char,
    error: *mut *mut c_char,
) -> c_int {
    unsafe {
        access(handle, error, |live| {
            live.set_playback_text(optional(text, "playback text")?);
            Ok(())
        })
    }
}

/// Take the one-shot playback interruption flag. Null returns zero.
///
/// # Safety
/// Handle is null or exclusive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_live_take_interruption(handle: *mut EpichordLive) -> c_int {
    unsafe { handle.as_mut() }.is_some_and(|live| live.0.take_interruption()).into()
}

/// Append one block.
///
/// # Safety
/// Handle is null or exclusive. Input covers len floats. Error is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_live_push(
    handle: *mut EpichordLive,
    pcm: *const f32,
    len: usize,
    playing: c_int,
    error: *mut *mut c_char,
) -> c_int {
    let append = |live: &mut LiveTranscription| {
        if len > live.block_samples() {
            return Err("block exceeds block_samples".into());
        }
        let samples = if len == 0 {
            &[]
        } else if pcm.is_null() {
            return Err("pcm is null".into());
        } else {
            unsafe { slice::from_raw_parts(pcm, len) }
        };
        live.push(samples, playing != 0).map_err(|e| e.to_string().into())
    };
    unsafe { access(handle, error, append) }
}

/// Read one available transcript.
///
/// # Safety
/// Handle is null or exclusive. Output and error are null or distinct writable slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_live_poll(
    handle: *mut EpichordLive,
    output: *mut *mut c_char,
    error: *mut *mut c_char,
) -> c_int {
    unsafe { clear(output) };
    let read = |live: &mut LiveTranscription| {
        if output.is_null() {
            return Err("output is null".into());
        }
        if let Some(result) = live.poll() {
            let json = serde_json::to_string(&result.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            unsafe { *output = c_string(&json) };
        }
        Ok(())
    };
    unsafe { access(handle, error, read) }
}

/// Queue a final for active speech.
///
/// # Safety
/// Handle is null or exclusive. Error is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_live_flush(handle: *mut EpichordLive, error: *mut *mut c_char) -> c_int {
    unsafe { access(handle, error, |live| live.flush().map_err(|e| e.to_string().into())) }
}

/// Cancel all work and clear results.
///
/// # Safety
/// Handle is null or exclusive. Error is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_live_reset(handle: *mut EpichordLive, error: *mut *mut c_char) -> c_int {
    unsafe {
        access(handle, error, |live| {
            live.reset();
            Ok(())
        })
    }
}

/// Current capture state.
#[repr(C)]
#[derive(Default)]
pub struct EpichordLiveState {
    pub block_samples: usize,
    pub pending_finals: usize,
    pub active: c_int,
    pub preparing: c_int,
}

/// Query capture state. Null returns all zeros.
///
/// # Safety
/// Handle is null or live with no concurrent calls.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn epichord_live_state(handle: *const EpichordLive) -> EpichordLiveState {
    let Some(EpichordLive(live)) = (unsafe { handle.as_ref() }) else { return EpichordLiveState::default() };
    EpichordLiveState {
        block_samples: live.block_samples(),
        pending_finals: live.pending_finals(),
        active: live.active().into(),
        preparing: live.preparing().into(),
    }
}
