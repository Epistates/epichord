# Audio challenges

From the repository root, use stable Rust with edition 2024 support and a POSIX shell. Each check runs the module tests, then prints one JSON score on stdout. No model, microphone, downloads or audio files are needed.

| Run | Change only | Lower is better |
| --- | --- | --- |
| `sh challenges/resample/check.sh` | `src/audio/resample.rs` | Cumulative requested heap bytes across four sample rate conversions |
| `sh challenges/speech/check.sh` | `src/audio/vad.rs` | Total missed and extra samples across four synthetic clips |

For resampling, compare the same compiler, optimization settings and architecture. The counter charges the full requested size of reallocations. It measures allocation traffic, which can differ from peak memory. Preserve the expected length, finite samples, passband fidelity and alias rejection. Check runtime separately before merging.

For speech, the standalone evaluator supplies a minimal sample container and runs the actual detector. It disables padding and uses noise with labeled bursts at 8, 16, 22.05 and 48 kHz. Higher rates contribute more samples. The score is a boundary proxy. Confirm on unseen recordings and check transcription quality before claiming an improvement.

Keep the checks and tests fixed. Run `cargo test --locked --no-default-features -p epichord --lib audio::` before merging. With AptLLM installed, run `aptllm --challenge resample baseline` or `aptllm --challenge speech baseline` from the same root.

## Optional check on real recordings

The [LibriSpeech check](speech-real/README.md) measures speech boundaries against
aligned words. It requires a separate local cache. The standard checks above and
CI run without it.
