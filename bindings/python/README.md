# epichord for Python

Local speech-to-text (Cohere Transcribe) and text-to-speech (Kokoro) through
the [Rust engine](../../README.md). For Linux and Windows, follow the
[ONNX Runtime setup](../../README.md#linux-and-windows-with-nvidia), activate a
virtual environment, install maturin, then run the following in `bindings/python`.

```sh
maturin develop --locked --release --no-default-features --features cuda
```

Use `onnx` for CPU. On Windows, make the runtime DLL directory available
before importing the extension, for example with
`ort_dir = os.add_dll_directory(os.environ["ORT_LIB_PATH"])` after `import os`.

On Apple silicon use macOS 14 or later. Build the optional bindings from source
with Python 3.9 or newer. Start at the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'maturin>=1.9.4,<2'
cd bindings/python
maturin develop --locked --release
```

For a CPU-only build with local models, use
`maturin develop --locked --release --no-default-features --features mlx` instead.
The default build uses local models and needs Xcode's Metal toolchain.
Keep the generated MLX shader cache available for Metal. To enable the
Hugging Face client, run `maturin develop --locked --release --features download`
and pass `download=True` when creating the engine.
Both builds compile MLX from source and need network access on first build.
The extension lives outside the Cargo workspace.

```python
import epichord

engine = epichord.Engine(search_paths=["/Volumes/Models/huggingface/hub"])  # all arguments optional
print(engine.info()["text_to_speech"]["default_voice"])

# Text to speech: float32 bytes (or as_list=True for a list of floats) and the sample rate.
pcm, rate = engine.speak("Please open my notes.", voice="af_heart", speed=1.0)

# Speech to text: float32 bytes as returned by speak(), an array('f'), a float32 memoryview or
# NumPy array (all copied in bulk), or a plain list of floats (slower).
heard = engine.transcribe(pcm, rate, language="en", timestamps=engine.info()["speech_to_text"]["timestamps"])
print(heard["text"])
for word in heard["words"]:
    print(word["start"], word["end"], word["text"])
```

`Engine(search_paths=None, stt=None, tts=None, quantize=None, download=False, cpu_unpack_encoder=False, cpu_unpack_decoder=False, cpu_vocoder_helpers=None)`

| Argument | Meaning |
| --- | --- |
| `search_paths` | Folders searched for models before the Hugging Face caches |
| `stt`, `tts` | Repository id or folder; default: the best installed model |
| `quantize` | `4` or `8` bits, applied at load time |
| `download` | Fetch missing models from the Hugging Face Hub |
| `cpu_vocoder_helpers` | Limit extra CPU threads for Kokoro filters to 0, 1 or 2. The default is automatic. Use 0 for serial branches when sharing CPU capacity. |
| `cpu_unpack_encoder` | On CPU, keep quantized Cohere encoder projections in float32 for faster repeated calls at higher memory use |
| `cpu_unpack_decoder` | On CPU, keep quantized Cohere decoder projections and embeddings in float32 to speed up token generation. Can be used independently of the encoder option. |

Use `Engine.from_json(config)` to share a Rust or C engine configuration.
For example, `epichord.Engine.from_json('{"no_text_to_speech":true,"queue_limit":2}')`
loads only the recognizer. Float32 arrays must contain one dimension of mono samples.

For long recordings, pass `window_seconds=30` to `engine.transcribe` to
change the maximum duration of each chunk. Check
`engine.info()["speech_to_text"]` for `default_window_seconds` and the
checkpoint limit `max_seconds`. Nano defaults to 20 seconds.

## Streaming speech

```python
with engine.speak_stream("Open the folder. Read the notes.", voice="af_heart", max_buffered_phrases=2) as speech:
    for pcm, rate in speech:
        play(pcm, rate)  # Your player accepts mono float32 bytes.
```

Each iteration returns a `(samples, rate)` pair in the same format as
`speak`, including support for `as_list=True` and `speed`. The stream
retains the engine. A long sentence can produce several phrases. Reading
waits for the next phrase with the GIL released. Read from one thread at
a time. Use a worker thread when integrating with an event loop.

Use `speech.read(timeout=0.05)` to wait up to 50 ms or
`speech.read(timeout=0)` to poll once. A timeout raises `TimeoutError`
and leaves the next phrase available. The return value is the usual
`(samples, rate)` pair, or `None` at the end. You can switch between
`read()` and iteration on the same stream.

Invalid voices and speeds raise `ValueError` immediately. Queue and model
errors surface during iteration. Exiting the block or calling `close()`
cancels unfinished work and discards queued audio. A plain `break` outside
a context manager leaves the stream open while you hold a reference.
Set `max_buffered_phrases` to a positive integer to pause synthesis when
that many phrases are unread. The default is unbounded. Drain or close
a paused stream before waiting for more synthesis from the same engine.

## Continuous transcription

```python
session = engine.continuous_transcription(16000, language="en")
for block in microphone_blocks:  # each block has at most session.window_samples mono samples
    session.push(block)
    while (part := session.next_segment()) is not None:
        print(part["text"])
print(session.finish()["text"])
```

Use one caller per session. Read each segment before pushing more audio.
`session.preview()` shows the buffered tail and `session.buffered_samples`
reports its length. Use `timestamps=True` to keep word times relative to
the start of the recording. A failed or interrupted segment read retains
the input for retry. A successful `finish()` returns the remaining text
and starts a new timeline. Use `reset()` to discard the tail.

## Test the local build

From the repository root, run `python bindings/python/test_bindings.py`
in the same virtual environment. Use the pinned Epi snapshots for MLX or the
two ONNX snapshots above, including the word timing tokenizer and `af_heart`.
Set `EPICHORD_HF_HUB` to additional cache paths if needed. Separate them
with `;` on Windows and `:` elsewhere.

## Errors and cancellation

Calls release the GIL while the model works, and Ctrl-C cancels the request.
Bad arguments (unknown voice, unsupported language, empty text) raise
`ValueError`; everything else raises `RuntimeError`.

## Automatic conversation turns

For dictation, use `engine.live_transcription(48000, dictation=True)`.
It retains soft starts, waits for a 750 ms pause after 40 ms of voice,
and carries remaining audio across long turns. Call `flush()` on stop.

```python
import time

engine.warm_up()
live = engine.live_transcription(48000, language="en")
for block in microphone_blocks:  # up to live.block_samples mono samples
    live.push(block, playing=False)
    while (result := live.poll()) is not None:
        print("draft" if result["preview"] else "final", result["text"])
live.flush()
while live.pending_finals:
    result = live.poll()
    if result is None:
        time.sleep(0.001)
    else:
        print("final", result["text"])
```

See [turn timing and limits](../../README.md#automatic-conversation-turns).
Use `threshold_db=-45` for a fixed threshold. During playback, pass
`playing=True` for an earlier preview. For optional echo filtering, set
`live.set_playback_text(phrase)` once per played phrase, check
`live.take_interruption()` after polling, and clear the reference with
`live.set_playback_text(None)` when playback ends. The host controls playback.

## Pauses and model discovery

```python
print(epichord.supported_models())  # available even with an empty cache
engine = epichord.Engine()  # use installed models
pcm, rate = engine.speak(
    'First. Next.\n\nAnother paragraph. <break time="0.8s"/> Done.',
    sentence_pause_ms=250, paragraph_pause_ms=500, ssml_breaks=True,
)
live = engine.live_transcription(
    48000, speech_onset_ms=60, prepare_after_ms=150,
    endpoint_ms=350, max_utterance_seconds=24,
)
```

The same [pause options](../../README.md#sentence-pauses-and-explicit-breaks)
work on `engine.speak_stream`. For [turn detection](../../README.md#tuning-turn-detection),
zero disables preparation.
