# epichord C API

A C ABI over the [`epichord`](../../README.md) speech engine, for Swift, C,
C++ and anything with a C FFI. On Linux or Windows, follow the
[ONNX Runtime setup](../../README.md#linux-and-windows-with-nvidia) and run
`cargo build -p epichord-c --release --no-default-features --features cuda`
(or use `onnx` for CPU). Link the shared library, `libepichord.so` on Linux or
`epichord.dll` via its import library on Windows.

On Apple silicon use MLX.

```sh
cargo build -p epichord-c --release      # target/release/libepichord.{a,dylib}
```

To run on an Apple silicon Mac without Metal, build with
`cargo build -p epichord-c --release --no-default-features --features mlx`.

The header is [`include/epichord.h`](include/epichord.h) (hand-maintained).
Link `libepichord.a` (add
`-framework Metal -framework IOKit -framework Foundation -framework Accelerate -lc++`) or load
`libepichord.dylib`. When deploying a Metal build made with
`scripts/with-mlx-0.33`, copy the matching `metal/mlx.metallib` from the
build directory next to the executable for static linking or next to
the dynamic library for dynamic linking.

* Options and configuration are JSON strings; results are JSON strings or raw
  `float` samples.
* To reduce CPU and memory use during synthesis, set `"cpu_vocoder_helpers":0`
  for serial Kokoro filters or `1` for one helper. Automatic selection uses up
  to two helpers. This setting leaves MLX and Accelerate threading unchanged.
* On a CPU build, pass `{"cpu_unpack_decoder":true}` to `epichord_engine_new`
  for faster token generation at higher memory use. Add `"cpu_unpack_encoder":true`
  to speed up audio encoding. Both options default to false.
* Release strings and PCM buffers with `epichord_string_free` and `epichord_pcm_free`.
* Engine calls block and are safe from any thread. Serialize session calls.
  Add `"timeout_ms"` to the
  options of `epichord_transcribe_pcm` / `epichord_speak` to cancel a request that
  takes too long (`EPICHORD_TIMEOUT`).
* NULL arguments are reported as errors. A Rust panic inside a call is caught at
  the boundary and returned as `EPICHORD_PANIC` instead of unwinding into your
  code; treat it as a bug to report. (Model failures, including panics on the
  model thread, are ordinary errors.)

## Streaming speech

Call `epichord_speak_stream` with the same voice and speed options as
`epichord_speak`. The stream retains the engine. Serialize calls on each
stream and use a consumer thread for blocking reads.

```c
char *error = NULL;
EpichordSpeech *stream = epichord_speak_stream(
    engine, "Open the folder. Read the notes.", "{\"timeout_ms\":100}", &error);
while (stream) {
    float *pcm;
    size_t len;
    uint32_t rate;
    int status = epichord_speech_read(stream, &pcm, &len, &rate, &error);
    if (status == EPICHORD_TIMEOUT) {
        epichord_string_free(error);
        error = NULL;
        continue;
    }
    if (status != EPICHORD_OK || !pcm) break;
    play(pcm, len, rate);  // Consume or copy the samples before freeing.
    epichord_pcm_free(pcm, len);
}
epichord_speech_free(stream);
if (error) {
    fprintf(stderr, "%s\n", error);
    epichord_string_free(error);
}
```

The optional `timeout_ms` applies to each read. A timeout leaves synthesis
running and keeps the next phrase available. Success with null PCM ends
the stream. A terminal failure is reported once. Freeing a stream cancels
unfinished work and discards unread phrases. Previously returned buffers
remain yours until you release them. Set `"max_buffered_phrases":2` in the stream
options to pause the synthesis worker after two unread phrases. Use a
positive integer. The default is unbounded. Drain or free the stream
before waiting on another synthesis request from the same engine.

## Continuous transcription

Create a session with `epichord_session_new(engine, rate, json_options, &error)`.
It retains the engine and accepts the transcription options including
`timeout_ms`. On a consumer thread, push at most
`epichord_session_window_samples(session)` mono samples per call.

```c
int status = epichord_session_push(session, pcm, len, &error);
while (status == EPICHORD_OK) {
    char *part = NULL;
    status = epichord_session_read(session, EPICHORD_NEXT, &part, &error);
    if (!part) break;
    puts(part);
    epichord_string_free(part);
}
```

Check `status` and free any error string. A failed push accepts no input.
A failed read keeps the segment available for retry. Use `EPICHORD_PREVIEW`
to inspect the uncommitted tail and `EPICHORD_FINISH` to consume the tail
and reset word times. Release each JSON result with `epichord_string_free`.
Call `epichord_session_free(session)` when finished.

## C

```c
#include "epichord.h"

char *error = NULL;
EpichordEngine *engine = epichord_engine_new("{\"search_paths\": [\"/Volumes/Models/hub\"]}", &error);
if (!engine) { fprintf(stderr, "%s\n", error); epichord_string_free(error); return 1; }

float *pcm; size_t len; uint32_t rate;
if (epichord_speak(engine, "Hello there.", "{\"voice\": \"af_heart\"}", &pcm, &len, &rate, &error) == EPICHORD_OK) {
    char *json = epichord_transcribe_pcm(engine, pcm, len, rate, "{\"language\": \"en\"}", &error);
    puts(json);                    // {"text":"Hello there.","words":[],"preview":false}
    epichord_string_free(json);
    epichord_pcm_free(pcm, len);
}
epichord_engine_free(engine);
```

## Swift

Create `module.modulemap` next to `epichord.h`:

```
module Epichord {
    header "epichord.h"
    export *
}
```

Build with `-I bindings/c/include -Xcc -fmodule-map-file=bindings/c/include/module.modulemap`
(SwiftPM: a `.systemLibrary` target pointing at that folder, plus
`linkerSettings: [.unsafeFlags(["-L", "target/release", "-lepichord"])]`).

```swift
import Epichord
import Foundation

final class Speech {
    private let engine: OpaquePointer

    init(config: String = "{}") throws {
        var error: UnsafeMutablePointer<CChar>?
        guard let engine = epichord_engine_new(config, &error) else {
            defer { epichord_string_free(error) }
            throw NSError(domain: "epichord", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: String(cString: error!)])
        }
        self.engine = engine
    }

    deinit { epichord_engine_free(engine) }

    /// Mono samples at 24 kHz.
    func speak(_ text: String, voice: String = "af_heart") throws -> (samples: [Float], rate: UInt32) {
        var pcm: UnsafeMutablePointer<Float>?
        var count = 0
        var rate: UInt32 = 0
        var error: UnsafeMutablePointer<CChar>?
        let options = "{\"voice\": \"\(voice)\"}"
        guard epichord_speak(engine, text, options, &pcm, &count, &rate, &error) == EPICHORD_OK else {
            defer { epichord_string_free(error) }
            throw NSError(domain: "epichord", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: String(cString: error!)])
        }
        defer { epichord_pcm_free(pcm, count) }
        return (Array(UnsafeBufferPointer(start: pcm, count: count)), rate)
    }

    func transcribe(_ samples: [Float], rate: UInt32, language: String? = nil) throws -> String {
        var error: UnsafeMutablePointer<CChar>?
        let options = language.map { "{\"language\": \"\($0)\"}" }
        guard let json = epichord_transcribe_pcm(engine, samples, samples.count, rate, options, &error) else {
            defer { epichord_string_free(error) }
            throw NSError(domain: "epichord", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: String(cString: error!)])
        }
        defer { epichord_string_free(json) }
        let object = try JSONSerialization.jsonObject(with: Data(String(cString: json).utf8)) as? [String: Any]
        return object?["text"] as? String ?? ""
    }
}
```

## Tests

```sh
cargo test -p epichord-c                                            # null safety, errors, panics
EPICHORD_HF_HUB=/path/to/hub cargo test -p epichord-c -- --ignored  # real models on a GPU
```

## Automatic conversation turns

Call `epichord_engine_warm_up` before capture, then `epichord_live_new`
with the input rate, recognition options and 0 for adaptive sensitivity.
Read `epichord_live_state(live).block_samples` for the maximum push size.
After each `epichord_live_push`, call `epichord_live_poll` until its output
is NULL. Release each JSON string with `epichord_string_free`. Only commit
results with `preview` false. On capture end, call `epichord_live_flush`
and keep polling until the state's `pending_finals` is zero. Finally call
`epichord_live_free`. See [turn timing and limits](../../README.md#automatic-conversation-turns)
and the [header](include/epichord.h) for optional playback text filtering.

For dictation, pass `{"timing":{"dictation":true}}` to `epichord_live_new`.
This keeps soft starts and defaults to a 750 ms pause. Timing overrides
in the same object still apply.

## Pauses and model discovery

Pass `{"sentence_pause_ms":250,"paragraph_pause_ms":500,"ssml_breaks":true}`
to either synthesis function. See [pause semantics](../../README.md#sentence-pauses-and-explicit-breaks).
For automatic recognition, include a nested timing object in the options
passed to `epichord_live_new`.

```json
{"language":"en","timing":{"speech_onset_ms":60,"prepare_after_ms":150,"endpoint_ms":350,"max_utterance_seconds":24}}
```

Call `epichord_supported_models()` before creating an engine to get
the offline catalog as JSON. Release the returned string with
`epichord_string_free`. The default build uses local models. For downloads,
build with `cargo build -p epichord-c --release --features download`
and set `"download": true` in the engine configuration.
