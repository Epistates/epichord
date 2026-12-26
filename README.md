# epichord

Local speech on Apple silicon with [MLX](https://github.com/ml-explore/mlx) and on
[Linux and Windows with NVIDIA](#linux-and-windows-with-nvidia) or CPU via ONNX Runtime.
**Speech-to-text** with [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs)
and **text-to-speech** with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M),
behind one small `Engine`. Includes a Rust library, command-line tool, C API and optional Python bindings.

- The default build reads local models from Hugging Face caches or model folders.
  [Built-in downloads](#features) are optional. Model weights are separate.
- Any clip length and sample rate: audio is resampled and long recordings are
  split at pauses, transcribed and stitched back together with word times.
- Automatic conversation turns, live previews and bounded continuous transcription in Rust, C and Python.
- Streaming synthesis in Rust, C and Python. Start playing the first phrase while the rest is generated.
- Requests are `Pending` handles: block, `.await` (any async runtime), poll, time
  out, cancel. Dropping one cancels the work.

The Rust engine also accepts your own speech backends on platforms with
standard library threads. See [build options](#features) and the
[speech parity audit](AUDIT.md).

**[0.2.0 release](CHANGELOG.md)** · [Apple silicon setup](#building) ·
[Linux and Windows setup](#linux-and-windows-with-nvidia) · [CLI](#command-line)

**[Try a first contribution](challenges/README.md)** — optimize English number spelling,
resampling or speech detection with a local score. No model or GPU required.

## Quick start

On Apple silicon, install the [build prerequisites](#building) and the
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).
From the repository root, run a local speech round trip with the Epi snapshots.

```sh
cargo build --release --locked -p epichord-cli
hf download mlx-community/Kokoro-82M-bf16 --revision a71e4d38b236d968966a2002c4c895dbd12b1c3c
hf download mlx-community/cohere-transcribe-2.0-nano-8bit --revision a672c2ff33b580749bd81473b4526a1a0b021e9f
./target/release/epichord speak "Please open my notes." --voice af_heart --tts mlx-community/Kokoro-82M-bf16@a71e4d38b236d968966a2002c4c895dbd12b1c3c -o notes.wav
./target/release/epichord transcribe notes.wav --language en --stt mlx-community/cohere-transcribe-2.0-nano-8bit@a672c2ff33b580749bd81473b4526a1a0b021e9f
```

For Linux or Windows, use the [ONNX Runtime commands and models](#linux-and-windows-with-nvidia).
Add the [Rust library](https://crates.io/crates/epichord) to your project.

```toml
[dependencies]
epichord = "0.2.0" # Apple silicon default
```

```rust
use epichord::prelude::*;

fn main() -> Result<()> {
    // The best installed models, found in the Hugging Face caches.
    let engine = Engine::builder().build()?;

    // Speak…
    let clip = engine.speak("Please open my notes.", SpeakOptions::new().voice("af_heart")).wait()?;
    clip.write_wav("notes.wav")?;

    // Request word times when the alignment tokenizer is available.
    let mut options = TranscribeOptions::new().language("en");
    options.timestamps = engine.speech_to_text_info().is_some_and(|info| info.timestamps);
    let heard = engine.transcribe(clip, options).wait()?;
    println!("{}", heard.text);
    Ok(())
}
```

More in `examples/`: `transcribe.rs`, `speak.rs` and `verify.rs` (an end-to-end check).

### Epi compatibility

[The Epi configuration](assets/epi.json) selects the same Nano and Kokoro
commits as the Swift app, even when a larger model is installed. Pass its
contents (available as `epichord::EPI_CONFIG_JSON`) to `EngineConfig::from_json`, Python's `Engine.from_json` or
`epichord_engine_new`. For a local Epi installation on macOS, add
`~/Library/Application Support/Epi/Models/hub` to `search_paths`.
A cache populated by Epi alone may lack the Hub configuration and tokenizer
files. Use complete snapshots or opt into downloading missing files.

### The engine

```rust
let engine = Engine::builder()
    .search_path("/path/to/huggingface/hub") // repeatable, searched before the defaults
    .speech_to_text("CohereLabs/cohere-transcribe-2.0-nano") // repo id or folder; default: best installed
    .text_to_speech("hexgrad/Kokoro-82M")
    .quantize(8)                         // quantize unquantized checkpoints at load time
    // .download(true)                   // requires the optional `download` feature
    .idle_timeout(Duration::from_secs(30))  // drop audio-derived caches when idle
    .queue_limit(8)                      // waiting requests per model before `Error::Busy`
    .memory_cache_limit(512 << 20)       // MLX buffer cache, bytes
    .build()?;                           // ModelNotFound { model, searched } | NoModel | …

engine.speech_to_text_info();  // Option<&SpeechToTextInfo>: languages, max_seconds, sample rates, …
engine.text_to_speech_info();  // Option<&TextToSpeechInfo>: voices, default voice, rate, speed range
engine.warm_up();              // load + compile in the background
```

`.no_speech_to_text()` / `.no_text_to_speech()` load only one side. An `Engine` is
`Clone + Send + Sync`. Clones share one thread per model. Dropping the last
engine handle waits for warm-up and queued requests, then joins the workers
so MLX can release tensors before process exit. Cancel outstanding requests
first if you need a quick shutdown. `EngineConfig` holds the same settings
as serializable data for Rust, C and Python.

### Requests

| Call | Returns |
| --- | --- |
| `engine.transcribe(samples, options)` | `Pending<Transcript>` (also `transcribe_pcm`, `transcribe_wav`) |
| `engine.transcription(options)` | `Transcription`, a live session |
| `engine.continuous_transcription(rate, options)` | `Result<ContinuousTranscription>`, a session that emits final segments |
| `engine.speak(text, options)` | `Pending<Samples>`, the whole clip |
| `engine.speak_stream(text, options)` | `SpeechStream`, an iterator of per-phrase `Result<Samples>` |
| `engine.try_speak_stream(text, options)` | `Result<SpeechStream>` with immediate validation |

The engine splits long recordings near pauses and joins the transcripts
without overlapping audio. In continuous speech, a cut may fall inside a word.
For recordings longer than one window, Cohere skips runs of at least two
seconds of digital silence, retaining 200 ms of context beside the audio.
Only samples equal to zero qualify. Word times stay on the original timeline.

The released Nano and full Cohere checkpoints accept up to 35 seconds per pass.
Nano defaults to 20 seconds. Override the window per request with
`TranscribeOptions::new().window_seconds(30.0)`, CLI `--window-seconds 30`,
Python `window_seconds=30`, or the C options field `"window_seconds": 30`.
The range is 1 second through `SpeechToTextInfo::max_seconds`. See
[the window comparison](AUDIT.md#recognition-windows) to benchmark your recordings.

On MLX CPU, Kokoro runs the three independent vocoder filters concurrently
when enough cores are available. It uses up to two helper threads per
active synthesis and reduces that count for long phrases to keep their
combined work buffers within 96 MiB. For lower CPU and memory use, set
`Engine::builder().cpu_vocoder_helpers(0)` to run the filters serially
or use `1` to allow one helper. Python and JSON use `cpu_vocoder_helpers`
and the CLI accepts `--cpu-vocoder-helpers 0`, `1` or `2`. The limit
applies only to these filters. Accelerate and MLX manage their own threads.
See the [CPU measurements](AUDIT.md#cpu-vocoder-and-token-generation).

For repeated MLX CPU recognition, you can unpack quantized Cohere matrices
to float32 once at load time. Both options default to off and have no
effect on Metal. The Rust builder methods, Python keywords and JSON
configuration keys use the same names.

| Setting | When to use it | Extra peak MLX memory on Nano |
| --- | --- | ---: |
| `cpu_unpack_decoder` | Speed up token generation on a smaller memory budget | 233 MiB |
| `cpu_unpack_encoder` | Speed up encoding the audio | 863 MiB |
| Both | Minimize latency for repeated calls and live previews | 1,095 MiB |

These are differences in one [short round-trip benchmark](AUDIT.md#cpu-vocoder-and-token-generation).
Memory usage depends on the checkpoint and workload. For example, enable both
with `Engine::builder().cpu_unpack_encoder(true).cpu_unpack_decoder(true)`.

Options are checked up front: an unknown voice fails with
`Error::UnknownVoice { voice, available }`, an unsupported language with
`Error::UnsupportedLanguage`, timestamps on a model without them, empty text or
audio, a sample rate of zero or above 768 kHz, and speeds outside the model's range
fail the same way. Limits that only the model knows are reported by its worker when
the request runs: a phrase that is too long, text with no pronounceable phonemes,
or a model that cannot load. The default build checks for a Metal GPU in `build()`.

```rust
// Wait, poll, time out, cancel…
let mut pending = engine.transcribe(clip, TranscribeOptions::new());
if let Some(result) = pending.wait_timeout(Duration::from_millis(50)) { /* finished */ }
pending.cancel();

// …or await it in any async runtime (std only, no runtime dependency).
let transcript = engine.transcribe(clip, TranscribeOptions::new()).await?;
```

### Automatic conversation turns

Use `live_transcription` with normalized mono microphone PCM. Feed it on a
consumer thread since queuing inference can allocate. Keep capture running
while previews and finals are computed.

```rust
engine.warm_up();
let mut live = engine.live_transcription(48_000, TranscribeOptions::new().language("en"))?;
for input in microphone_blocks {
    for block in input.chunks(live.block_samples()) {
        live.push(block, playing)?;
        while let Some(result) = live.poll() {
            let t = result?;
            if t.preview { show_draft(t.text); } else { accept_turn(t.text); }
        }
        if live.take_interruption() { stop_playback(); }
    }
}
live.flush()?;
while live.pending_finals() > 0 {
    if let Some(result) = live.poll() { accept_turn(result?.text); }
    else { std::thread::sleep(std::time::Duration::from_millis(1)); }
}
```

By default the session keeps 260 ms of lead-in and requires 90 ms above the onset
threshold. Use `set_threshold_db(Some(-45.0))` to override automatic room
level tracking. Preview spacing adapts from 280 ms to 1.35 s. During
playback the first check comes 160 ms after onset. The session predicts a
final at 240 ms of quiet and confirms after 480 ms. Soft endings invalidate
the prediction. Timings use roughly 10 ms frames. Each turn has its own word
timeline. At 24 seconds the session cuts the turn even during speech.

For optional text echo filtering call `live.set_playback_text(Some(phrase))`
once when a phrase starts and `live.set_playback_text(None)` when it ends.
This enables the one-shot interruption flag. A nonmatching “stop” can
interrupt immediately. Other speech normally needs two previews or a
final. Matching words can suppress intentional repetitions. Keep acoustic
echo cancellation in the host. Passing `playing=true` alone accelerates
the first preview and leaves all decisions to the caller.

Poll frequently. Four outstanding finals cause `Error::Busy` on push.
Drain results and retry the same block. A final inference error is
delivered once. Use `reset()` to cancel and discard the session state.
For recordings where every sample matters, use continuous transcription.

#### Live dictation

Use `engine.live_transcription_with(rate, options, LiveOptions::dictation())`
for an explicitly started recording. The session keeps audio from the
first nonzero frame. After 40 ms of voice above 0.002 RMS, a 750 ms pause
ends the phrase. Override the threshold or timings as needed. Always
flush on stop, even if the input was too soft to trigger an endpoint.

At the 24-second cap, the session looks for a pause in the second half,
leaving at least a second for the next phrase. If there is no pause it
cuts at a low-energy frame. The tail continues without another onset.
A cut can still split a word. Use `--live --dictation` in the CLI,
`dictation=True` in Python or `{"timing":{"dictation":true}}` in C.

#### Hands-free capture in Rust

Feed consecutive microphone frames of `scanner.frame_samples()` samples
to `epichord::hands_free::WakeScanner::new(rate)?` via `scanner.push(frame)?`.
Transcribe returned clips locally. Check the opening words with
`WakePhrase::Epi.body(&text)` or `WakePhrase::Custom("take note").body(&text)`.
Check again on the final transcript before acting. A cue can be misheard
and does not authenticate the speaker.

To time a pause across phrases, start `SpeechPause::new(scanner.threshold())?`.
Feed it the candidate's 10 ms frames first, then new frames. Stop when
`pause.push(frame)?` reaches the desired duration in milliseconds. For
a brief follow-up window, `WakeScanner::follow_up(rate, threshold)?`
returns speech after 80 ms of voice within 250 ms. The host controls
microphone access, follow-up expiry and delivery of the transcript.

#### Tuning turn detection

```rust
let timing = LiveOptions::new()
    .speech_onset_ms(60)
    .prepare_after_ms(150)
    .endpoint_ms(350)
    .max_utterance_seconds(24);
let live = engine.live_transcription_with(48_000, TranscribeOptions::new(), timing)?;
```

The defaults are 90, 240 and 480 ms and a 24 s cap. Timing rounds up
to whole 10 ms frames. Onset and endpoint must be positive and shorter
than the cap (1–3,600 seconds). Set preparation to zero to disable it,
or choose a value below the endpoint after rounding. Shorter endpoints
can split a speaker's thought. For dictation, try a longer endpoint
such as 750 ms. A long cap retains more audio in memory. Always use
`live.block_samples()` for the input limit.

### Manual live transcription

```rust
let mut session = engine.transcription(TranscribeOptions::new().language("en"));
for block in microphone_blocks {          // &[f32] at 16 kHz, or .sample_rate(48_000)
    session.push(&block);
    if let Ok(preview) = session.preview().wait() {   // refused while the model is busy
        println!("… {}", preview.text);
    }
}
let transcript = session.finish().wait()?;   // verifies the last preview; starts a new utterance
```

Previews are cheap to skip (they fail with `Error::Cancelled` while the model is
busy) and a final request always preempts a running preview. The session handles
the utterance numbering and passes the latest draft to subsequent previews
and the final. Metal verifies the draft, while CPU finals decode from scratch.
When a Cohere preview fills its window, the next one starts near a quiet
point and keeps half to three quarters of the window. Subsequent updates
reuse the growing prefix. This applies to windows of at least six seconds
at a supported input rate without timestamps. Timestamped previews keep
the latest full window and report times from the start of the utterance.
The full audio stays buffered until `finish()` or `reset()`.
Use `sample_rate` and `push` at the microphone rate for continuous capture.

### Continuous transcription

For a long call or recording, save final segments as they arrive. The session
keeps at most two windows of input PCM. Word times remain relative to the
start of the recording. Run this loop on a consumer thread or async task
so that waiting for the model does not block the microphone callback.

```rust
let mut live = engine.continuous_transcription(16_000, TranscribeOptions::new())?;
for input in microphone_blocks {
    for block in input.chunks(live.window_samples()) {
        live.push(block)?;
        while let Some(segment) = live.next_segment() {
            println!("{}", segment.wait()?.text);  // or segment.await?
        }
    }
}
println!("{}", live.finish().wait()?.text);
```

Drain ready segments after every push. A push that returns `Error::Busy`
accepted no samples. Retry it after draining. Segments become available
once the buffered audio exceeds the window. Use `preview()` between
segments for provisional text. An unsuccessful or dropped segment request
leaves its input available for retry. A successful `finish()` returns only
the remaining text and resets the timeline. For input rates requiring CPU
resampling, the engine converts each segment independently.

See the [continuous benchmark](AUDIT.md#continuous-transcription),
[Python example](bindings/python/README.md#continuous-transcription) and
[C session API](bindings/c/README.md#continuous-transcription).

### Sentence pauses and explicit breaks

```rust
let options = SpeakOptions::new()
    .sentence_pause_ms(250)
    .paragraph_pause_ms(500)
    .ssml_breaks(true);
let text = "One. Two.\n\nThree. <break time=\"0.8s\"/> Four.";
let audio = engine.speak(text, options).wait()?;
```

Both `speak` and `speak_stream` keep natural pacing by default. Setting a
pause replaces quiet padding next to that boundary with the requested
number of milliseconds, rounded to a sample. Zero removes the padding.
A blank line or Unicode paragraph separator uses paragraph timing, falling
back to sentence timing. Sentence boundaries follow Unicode segmentation.
Internal splits of a long sentence do not introduce extra pauses. Commas
and natural pauses inside generated speech remain model-controlled.

Enable `ssml_breaks` to interpret self-closing `<break time="500ms"/>`
or `<break time="0.5s"/>` tags. This is a break-only subset. Other markup
is rejected in this mode. Explicit breaks replace automatic pauses, can
appear at either end and add together when adjacent. Each gap supports
0–60,000 ms with up to three fractional digits in seconds. Pauses are
independent of speech speed. Keep the audio player supplied with PCM
to avoid extra gaps from playback underruns. Streams carry silence at
the end of the preceding phrase. A backend producing multiple chunks
inside a timed sentence may buffer one chunk to identify the final edge.

### Streaming speech

```rust
for phrase in engine.speak_stream("First sentence. Second sentence.", SpeakOptions::new()) {
    play(phrase?.values);                 // dropping the stream cancels the rest
}
```

In async Rust, await each phrase directly. This works with any executor
and needs no extra thread. Dropping a pending read leaves the stream open.

```rust
let options = SpeakOptions::new().max_buffered_phrases(2);
let mut speech = engine.try_speak_stream("First sentence. Second sentence.", options)?;
while let Some(clip) = speech.next_async().await? {
    player.enqueue(clip).await?;
}
```

For a timed read, use `stream.next_timeout(duration)?`. A timeout returns
`Poll::Pending` and keeps synthesis running. A phrase returns
`Poll::Ready(Some(clip))` and the end returns `Poll::Ready(None)`.
Use `Duration::ZERO` to poll. The stream retains the engine.

For slow playback, set `SpeakOptions::new().max_buffered_phrases(2)`.
The worker pauses after two unread phrases and resumes when you read
one. This bounds queued audio by phrase count. Individual lengths vary.
Drain, cancel or drop the stream before waiting for other synthesis on
the same engine. The default queue is unbounded.

See [Python streaming](bindings/python/README.md#streaming-speech)
and [C streaming](bindings/c/README.md#streaming-speech).

## Command line

Install with `cargo install epichord-cli --locked` on Apple silicon.
For Linux or Windows, follow the [runtime setup](#linux-and-windows-with-nvidia)
and add `--no-default-features --features cuda` or `--no-default-features --features onnx`.

```sh
cargo build --release -p epichord-cli          # target/release/epichord

epichord models [--json]                        # discovered models, architecture, task, default
epichord models --supported [--json]            # offline catalog, including download defaults
epichord voices [--json]
epichord transcribe a.wav b.wav --language en --clean --timestamps [--json]
epichord speak "Hello there." -o hello.wav --voice af_heart --speed 1.1
epichord speak 'First. Next. <break time="800ms"/> Last.' -o out.wav --sentence-pause-ms 250 --paragraph-pause-ms 500 --ssml-breaks
epichord transcribe out.wav --live --speech-onset-ms 60 --prepare-after-ms 150 --endpoint-ms 350 --max-utterance-seconds 24
echo "Read me aloud." | epichord speak -o out.wav
```

`transcribe --live` replays a WAV at capture speed and emits one final
per turn, with word times relative to that turn. It also accepts a fixed
`--threshold-db -45`. Use ordinary `transcribe` for offline processing.

Global options include `--model-path <dir>` (repeatable), `--stt <repo|path>`,
`--tts <repo|path>`, `--quantize 8`, `--cpu-unpack-encoder` and `--cpu-unpack-decoder`.
Builds with the `download` feature also accept `--download`.

## Model discovery

Model discovery is offline by default. List the built-in catalog without
creating an engine using `epichord models --supported`, Rust
`epichord::hub::supported_models()`, Python `epichord.supported_models()`
or C `epichord_supported_models()`. Each entry identifies the task, repository
and whether it is the fallback for opt-in downloads.

With automatic selection, one installed task can work on its own. If neither
task is available the builder returns `NoModel`. Naming a specific missing
repository produces an error with the searched folders. When several
MLX models are installed, full Cohere has priority. To use Nano with a default
build, populate the cache once with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)
and select the repository explicitly.

```sh
hf download mlx-community/cohere-transcribe-2.0-nano-8bit
epichord transcribe input.wav --stt mlx-community/cohere-transcribe-2.0-nano-8bit
```

To fetch missing files from Epichord itself, enable the `download` feature
at build time and request downloads at runtime with Rust `.download(true)`,
Python `download=True`, C JSON `"download": true` or CLI `--download`.

```sh
cargo build --release -p epichord-cli --features download
target/release/epichord transcribe input.wav --stt mlx-community/cohere-transcribe-2.0-nano-8bit --download
```

A search looks through, in order: every `--model-path` / `search_path` folder
(in the order given), `HF_HUB_CACHE`, `$HF_HOME/hub`, `$XDG_CACHE_HOME/huggingface/hub`
and `~/.cache/huggingface/hub`. A folder may be a hub cache, an `HF_HOME`, a single
model folder, or a folder of model folders. A model is named by repository id
(`org/name`, optionally `@revision`), bare name (`Kokoro-82M`) or path.

Without an explicit name, the best installed model per task wins: the first
installed of `hub::PREFERRED`, else the first discovered. Incomplete or
unsupported snapshots are skipped, and a named model that is only partially
present fails with `MissingFile` rather than loading half a model.
`EngineBuilder::search_defaults(false)` restricts the search to the given folders.
`hub::verify` checks a snapshot's files; `.download(true)` fetches missing models
into the first search folder (the standard cache by default).

For Epi's pinned Hub revisions, workers check each listed weight or voice
against [the manifest](assets/models.json) on first load. Successful checks
are reused in the same process while size and modification time match.
Use `hub::verify(&model, true)` for an explicit recheck of that snapshot.
An empty result means the manifest had no matching files.

Kokoro can combine speaker packs from other configured Hub caches at the
same repository and commit. Cohere word times require alignment heads and
`alignment_tokenizer/tokenizer.json`. If the MLX conversion omits that file,
the engine also looks for an original Cohere 2.0 snapshot in its Hub cache
and the configured search roots.

## Supported checkpoints

| Task | Checkpoint | Notes |
| --- | --- | --- |
| Speech to text | `mlx-community/cohere-transcribe-2.0-nano-8bit` | Smallest; already 8-bit |
| Speech to text | `CohereLabs/cohere-transcribe-2.0-nano` | Original weights; `.quantize(8)` to shrink |
| Speech to text | `CohereLabs/cohere-transcribe-2.0` | The full model |
| Text to speech | `mlx-community/Kokoro-82M-bf16` | MLX safetensors, English voices |
| Text to speech | `hexgrad/Kokoro-82M` | The original PyTorch `.pth` release, read directly |
| Speech to text | `onnx-community/cohere-transcribe-2.0-nano-ONNX` | FP32 encoder and merged decoder |
| Text to speech | `onnx-community/Kokoro-82M-v1.0-ONNX` | FP32 graph and English `.bin` voices |

`epichord::detect` identifies the architecture. The backend determines which weight formats can run.

## Features

| Build | Cargo features | Use |
| --- | --- | --- |
| Apple silicon macOS with Metal | Default | Cohere and Kokoro with GPU kernels |
| Apple silicon macOS without a GPU | `--no-default-features --features mlx` | CPU inference with Accelerate, useful for headless verification |
| Linux or Windows x64 with NVIDIA | `--no-default-features --features cuda` | ONNX Runtime with CUDA |
| Linux or Windows x64 on CPU | `--no-default-features --features onnx` | ONNX Runtime on CPU |
| Portable Rust | `--no-default-features` | Audio, English text, model discovery and engines with your own backends |

The default build omits the [Hugging Face Rust client](https://github.com/huggingface/hf-hub).
To include it, add `features = ["download"]` to the Rust dependency or
build with `--features download`. For MLX CPU inference with downloads use
`--no-default-features --features mlx,download`. Downloads still require a runtime opt-in.
Cargo combines features. MLX takes precedence on Apple silicon when enabled.
For a CPU-only binary, leave both GPU features disabled across the dependency tree.
Without a built-in backend, use [your own backend](#extending).

### Linux and Windows with NVIDIA

Use Rust 1.92+ and the x64 [ONNX Runtime shared library](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0)
for your OS. Choose the GPU archive matching your installed CUDA major version
and follow Microsoft's [CUDA and cuDNN requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).
Install the NVIDIA driver, CUDA and cuDNN separately. Keep the provider libraries
beside the runtime. Epichord links the runtime from your machine and ships
no NVIDIA software. For CPU inference, use the CPU archive and replace
`cuda` with `onnx` in the commands below.

On Linux, point the build and loader at the extracted library directory.

```sh
export ORT_LIB_PATH=/opt/onnxruntime/lib
export ORT_PREFER_DYNAMIC_LINK=1
export LD_LIBRARY_PATH="$ORT_LIB_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo build --locked --release -p epichord-cli --no-default-features --features cuda
```

On Windows, use the MSVC Rust toolchain and Visual Studio C++ Build Tools.
In PowerShell, set the directory containing `onnxruntime.lib` and `onnxruntime.dll`.

```powershell
$env:ORT_LIB_PATH = 'C:\onnxruntime\lib'
$env:ORT_PREFER_DYNAMIC_LINK = '1'
$env:Path = "$env:ORT_LIB_PATH;$env:Path"
cargo build --locked --release -p epichord-cli --no-default-features --features cuda
```

Keep the runtime on the loader path when running your application.
Rust consumers can use `epichord = { version = "0.2.0", default-features = false, features = ["cuda"] }`.
The C and Python bindings accept the same features. CUDA builds require the
CUDA execution provider to register when weights load. ONNX Runtime may
still place individual operations on the CPU.

Use the [Nano](https://huggingface.co/onnx-community/cohere-transcribe-2.0-nano-ONNX)
and [Kokoro](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX)
FP32 exports. The commands below use the Hugging Face CLI to fetch the
tested snapshots, including word alignment and one English voice.
Keep the external data files alongside the graphs.

```sh
hf download onnx-community/cohere-transcribe-2.0-nano-ONNX --revision 772ddbc4c50b683b944afd58dc48e1bbc9040797 --include config.json tokenizer.json processor_config.json alignment_tokenizer/tokenizer.json "onnx/encoder_model.onnx*" "onnx/decoder_model_merged.onnx*"
hf download onnx-community/Kokoro-82M-v1.0-ONNX --revision 1939ad2a8e416c0acfeecc08a694d14ef25f2231 --include config.json tokenizer.json onnx/model.onnx voices/af_heart.bin
./target/release/epichord speak "Please open my notes." -o notes.wav
./target/release/epichord transcribe notes.wav --language en --timestamps
```

For automatic downloads, use Rust 1.95+, build with `--features cuda,download`
and pass `--download` to each command. This selects the current Hub revisions.
Only load trusted models. The ONNX exports are outside the Epi digest manifest.
The ONNX backend decodes each live preview afresh. MLX quantization, CPU
unpacking, vocoder helpers, memory cache tuning and Epi's MLX pins do not apply.

**Please open a GitHub issue if you encounter runtime problems.** Include the
OS, GPU, driver, CUDA, cuDNN and ONNX Runtime versions, build flags, model
revision, a minimal command and the error. Remove private paths, tokens and
recordings. Linux and Windows CI builds the CUDA path and tests the CPU build
without weights. NVIDIA hardware execution still needs confirmation.

## Bindings

* **C** (`bindings/c`, crate `epichord-c`, library `libepichord`): opaque
  `EpichordEngine*`, JSON options, panic- and null-safe, hand-written header
  `include/epichord.h` and a Swift snippet. See [`bindings/c/README.md`](bindings/c/README.md).
* **Python** is an optional [source build](bindings/python/README.md) with
  PyO3 and maturin. It lives outside the Cargo workspace. The Rust library,
  CLI and C API have no dependency on the Python bindings.

## Extending

Implement `epichord::backend::SpeechToText` or `TextToSpeech` in your own
crate. Pass capabilities and a constructor to `Engine::custom()`. The
constructor runs on first use on the model thread, so the model can hold
thread-local resources. Poll `CancelToken::check()` during long operations.
See the [runnable example](src/backend.rs) and [integration test](tests/backend.rs)
for both tasks, streaming and previews.

```toml
[dependencies]
epichord = { version = "0.2.0", default-features = false }
```

## Building

Use Rust 1.89 or newer for the default and portable builds. With the
`download` feature, use Rust 1.95 or newer for the Hugging Face client
and its Xet transfer dependencies.

The default native build needs Xcode with the Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`),
CMake, and network access for the first build, which fetches and compiles MLX
(`mlx-sys`). If `xcrun metal` cannot find the toolchain, set `TOOLCHAINS` to its
identifier (see `xcodebuild -showComponent metalToolchain`).

```sh
cargo build --release --workspace
```

The locked Rust bindings build MLX 0.32.2 from source. Installing Python's
`mlx` package does not change the native library. To try
[MLX 0.33.0](https://github.com/ml-explore/mlx/releases/tag/v0.33.0)
with the same bindings, run from this checkout:

```sh
scripts/with-mlx-0.33 cargo build --release --locked --workspace
scripts/with-mlx-0.33 cargo test --workspace --release --locked --no-default-features --features mlx
```

The wrapper pins the native source and adapts three changed C++ calls in
mlx-c. It keeps build artifacts in `target/mlx-0.33.0` by default. Set
`EPICHORD_MLX_TARGET_DIR` to relocate them before building. Keep
`metal/mlx.metallib` in that directory or copy it next to the executable.

## Checking GPU access

Run `xcrun swift scripts/check-metal.swift` in the process environment
that will run the engine. It lists devices and checks a GPU command with
shared memory readback. If an automation host sees no devices, try a
terminal in the logged-in macOS session or use the CPU build.

For recorded results, see the [Swift and Rust comparison](AUDIT.md#live-comparison-with-epi)
and [hour-long speech benchmark](AUDIT.md#hour-long-speech-benchmark).

On Metal, Kokoro [selects the convolution by phrase length](AUDIT.md#metal-vocoder-experiments).
Below four seconds, the vocoder groups frames by dilation and writes
padding during Snake activation. At four seconds and above it keeps
fused padding for unit dilation and uses MLX `conv1d` for dilated filters.
The decision uses the predicted length before trimming. This optimization
covers float32 residual filters with 128 or 256 channels, widths of 3, 7
or 11 and dilations of 1, 3 or 5. Other layouts retain MLX `conv1d`.

Starting at the same four-second boundary, both Metal upsampling stages
[combine overlap, bias and noise](AUDIT.md#metal-upsampling-and-scheduling)
in one pass. The CPU prepares the next residual block while Metal runs
the previous one, with at most one block outstanding. Shorter phrases
use separate MLX operations and skip intermediate waits. The cutoff is
a heuristic based on three reference clips on an M4 Max.

[Direction batching](AUDIT.md#batching-lstm-directions) is enabled on
CPU and on Metal for the released Kokoro shapes. Metal also uses a
[fused LSTM cell update](AUDIT.md#fused-metal-cell-update) for batched
float32 layers with 256 hidden units per direction. Other layouts and
precisions keep the MLX update.

## Checks

Run these from the workspace root. The portable suite needs no GPU or models.

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets --no-default-features -- -D warnings
cargo test --locked --workspace --no-default-features
cargo test --locked --workspace  # Apple silicon with the Metal toolchain
```

For the pinned Epi round trip, set `EPICHORD_HF_HUB` to your model cache
paths separated by `:`. The CPU test needs the pinned snapshots and the
alignment tokenizer. The complete GPU suite also exercises other models.

```sh
export EPICHORD_HF_HUB="/path/to/epi/hub:/path/to/originals/hub"
cargo test --locked -p epichord --release --no-default-features --features mlx --test models epi_round_trip -- --ignored --exact
cargo test --locked --workspace --release -- --ignored --test-threads=1
cargo run --locked --release --example verify -- --epi
```

## License

Epichord is available under your choice of the [MIT License](LICENSE-MIT)
or [Apache License 2.0](LICENSE-APACHE). See the [third-party notices](licenses/NOTICE.md)
for bundled resources and separate model and runtime terms.
