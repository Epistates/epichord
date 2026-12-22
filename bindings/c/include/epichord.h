/*
 * epichord C API: local speech-to-text and text-to-speech with MLX or ONNX Runtime.
 *
 * Hand-maintained; keep it in sync with bindings/c/src/lib.rs.
 *
 * Conventions
 *  - Strings are NUL-terminated UTF-8. Options and configuration are JSON.
 *  - Anything returned through a pointer is owned by the caller: release
 *    strings with epichord_string_free and samples with epichord_pcm_free.
 *  - `error` out-parameters may be NULL. On failure they receive a message
 *    (release it with epichord_string_free); on success they are set to NULL.
 *  - Functions accept NULL arguments (reported as errors). A Rust panic inside a
 *    call is caught and reported as EPICHORD_PANIC; it never unwinds into C.
 *  - An engine may be used from several threads at once.
 */
#ifndef EPICHORD_H
#define EPICHORD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Status codes returned by speech and session operations. */
#define EPICHORD_OK 0
#define EPICHORD_ERROR 1 /* the call failed; see `error` */
#define EPICHORD_PANIC 2 /* an internal error was contained; see `error` */
#define EPICHORD_TIMEOUT 3 /* exceeded "timeout_ms". A speech stream read can be retried. */

/** Offline JSON array of task, repo and download_default. Free with epichord_string_free. */
char *epichord_supported_models(void);

/** An engine: loaded speech models and their worker threads. Opaque. */
typedef struct EpichordEngine EpichordEngine;

/**
 * Create an engine.
 *
 * `json_config` is NULL, empty, or a JSON object with any of: "search_paths"
 * (array of folders), "no_default_search" (bool: skip the standard Hugging Face
 * caches), "speech_to_text" and "text_to_speech" (Hugging Face
 * repository id or folder), "no_speech_to_text" and "no_text_to_speech"
 * (bool), "quantize" (4 or 8), "cpu_unpack_encoder" and "cpu_unpack_decoder" (bool, CPU only),
 * "cpu_vocoder_helpers" (0, 1 or 2), "download" (bool), "idle_timeout_seconds",
 * "queue_limit" and "memory_cache_limit" (bytes). Unknown keys are errors.
 * Models are found immediately and their weights load on first use.
 *
 * Returns NULL on failure.
 */
EpichordEngine *epichord_engine_new(const char *json_config, char **error);

/** Release an engine. The last owner waits for its workers. NULL is ignored.
 * Calls on other threads must have returned. */
void epichord_engine_free(EpichordEngine *engine);

/**
 * Transcribe `len` mono float samples in -1..1 recorded at `rate` Hz, of any
 * length and rate. Blocks until done.
 *
 * `json_options` is NULL or an object with "language" (e.g. "en"; omit to
 * detect), "mode" ("Verbatim" or "Clean"), "timestamps" (bool),
 * "window_seconds" (1 through the model limit) and
 * "timeout_ms" (positive integer: cancel and fail if not done by then).
 *
 * Returns a JSON object {"text": "...", "words": [{"text", "start", "end"}],
 * "preview": false}, or NULL on failure. Release with epichord_string_free.
 */
char *epichord_transcribe_pcm(const EpichordEngine *engine, const float *pcm, size_t len, uint32_t rate,
                              const char *json_options, char **error);

/** Start speculative background warm-up. A real final takes priority. */
int epichord_engine_warm_up(const EpichordEngine *engine, char **error);

/** Automatic conversation turns. Serialize calls on each retained handle.
 * Optional "timing" object accepts speech_onset_ms, prepare_after_ms,
 * endpoint_ms, max_utterance_seconds and dictation (boolean).
 * Dictation defaults to 40 ms onset and 750 ms endpoint. Zero prepare_after_ms disables prediction.
 * Use transcription options without timeout_ms. threshold_db is 0 for adaptive
 * or -56 through -20. Push at most block_samples and pass playing=1 during
 * playback. Poll until output is NULL after each push. JSON includes preview.
 * Flush queues the last active turn. Poll until pending_finals reaches zero.
 * Reset cancels work and discards results. Times are relative to the turn. */
typedef struct EpichordLive EpichordLive;
typedef struct {
    size_t block_samples, pending_finals;
    int active, preparing;
} EpichordLiveState;
EpichordLive *epichord_live_new(const EpichordEngine *engine, uint32_t rate,
                                const char *json_options, float threshold_db, char **error);
void epichord_live_free(EpichordLive *live);
EpichordLiveState epichord_live_state(const EpichordLive *live);
/** Optional text echo filter. Set once per phrase, NULL on end.
 * After polling, take_interruption returns 1 once for a detected interruption. */
int epichord_live_set_playback_text(EpichordLive *live, const char *text, char **error);
int epichord_live_take_interruption(EpichordLive *live);
int epichord_live_push(EpichordLive *live, const float *pcm, size_t len, int playing, char **error);
int epichord_live_poll(EpichordLive *live, char **output, char **error);
int epichord_live_flush(EpichordLive *live, char **error);
int epichord_live_reset(EpichordLive *live, char **error);

/** Serialize calls on each session. The session retains the engine and
 * accepts the same options as epichord_transcribe_pcm, including timeout_ms.
 * Word timestamps use the original input timeline. */
typedef struct EpichordSession EpichordSession;
EpichordSession *epichord_session_new(const EpichordEngine *engine, uint32_t rate,
                                      const char *json_options, char **error);
void epichord_session_free(EpichordSession *session);
size_t epichord_session_window_samples(const EpichordSession *session);

/** Push at most one window of samples per call. Errors consume no input.
 * After each push, drain EPICHORD_NEXT until it returns OK with NULL output. */
int epichord_session_push(EpichordSession *session, const float *pcm, size_t len, char **error);

#define EPICHORD_NEXT 0    /* Consume one ready segment, if any. */
#define EPICHORD_PREVIEW 1 /* Show uncommitted speech without consuming it. */
#define EPICHORD_FINISH 2  /* Consume the tail and reset the timeline. */

/** On success, release any non-NULL JSON output with epichord_string_free.
 * A timeout cancels the read and leaves audio available for retry. */
int epichord_session_read(EpichordSession *session, int action, char **output, char **error);

/**
 * Speak `text`. Blocks until done.
 *
 * Optional sentence_pause_ms and paragraph_pause_ms override boundary silence
 * (0 to 60000). Set ssml_breaks to true for <break time="500ms"/> tags.
 * `json_options` is NULL or an object with "voice" (e.g. "af_heart"), "speed"
 * (1.0 is natural) and "timeout_ms" (positive integer: cancel and return
 * EPICHORD_TIMEOUT if not done by then).
 *
 * On success returns EPICHORD_OK and sets `*pcm` to a newly allocated array of
 * `*len` mono float samples at `*rate` Hz; release it with
 * epichord_pcm_free(*pcm, *len). On failure returns a non-zero status and sets
 * `*pcm` to NULL and `*len` and `*rate` to 0.
 */
int epichord_speak(const EpichordEngine *engine, const char *text, const char *json_options, float **pcm,
                   size_t *len, uint32_t *rate, char **error);

/** Queue speech with the options of epichord_speak. Returns NULL on
 * validation failure. The stream retains the engine. Serialize calls on
 * each stream. A positive timeout_ms limits each individual read.
 * Optional max_buffered_phrases (positive integer) pauses the synthesis
 * worker when the unread queue reaches this size. Drain or free the
 * stream before waiting for another synthesis from the same engine. */
typedef struct EpichordSpeech EpichordSpeech;
EpichordSpeech *epichord_speak_stream(const EpichordEngine *engine, const char *text,
                                      const char *json_options, char **error);

/** Read one phrase. EPICHORD_OK with NULL PCM means end of stream.
 * Release each returned phrase with epichord_pcm_free(*pcm, *len).
 * EPICHORD_TIMEOUT leaves the request running and can be retried.
 * Terminal errors are reported once. Without audio, outputs are NULL, 0, 0. */
int epichord_speech_read(EpichordSpeech *stream, float **pcm, size_t *len, uint32_t *rate, char **error);

/** Cancel unfinished synthesis and release unread phrases. NULL is ignored. */
void epichord_speech_free(EpichordSpeech *stream);

/**
 * Describe the loaded models as JSON: {"speech_to_text": {...} | null,
 * "text_to_speech": {...} | null}, with languages, limits, sample rates and
 * voices. Release with epichord_string_free. NULL for a NULL engine.
 */
char *epichord_info(const EpichordEngine *engine);

/** The library version, a static string that must not be freed. */
const char *epichord_version(void);

/** Release a string returned by this library. NULL is ignored. */
void epichord_string_free(char *string);

/** Release a clip or phrase using the length returned with it. NULL is ignored. */
void epichord_pcm_free(float *pcm, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* EPICHORD_H */
