# Optimization challenges

From the repository root, use stable Rust with edition 2024 support and a POSIX shell. Each check runs the module tests, then prints one JSON score on stdout. No model, microphone, downloads or audio files are needed.

| Run | Change only | Lower is better |
| --- | --- | --- |
| `sh challenges/numbers/check.sh` | `src/text/numbers.rs` | Requested heap bytes to spell 2,040 English numbers |
| `sh challenges/resample/check.sh` | `src/audio/resample.rs` | Cumulative requested heap bytes across four sample rate conversions |
| `sh challenges/stream-cut/check.sh` | `src/audio/vad.rs` | Requested heap bytes for 30 continuous transcription cut decisions |
| `sh challenges/speech/check.sh` | `src/audio/vad.rs` | Total missed and extra samples across four synthetic clips |

## First contribution

Start with `numbers` if you know Rust strings. The English speech synthesizer
turns numbers like 1234 into “one thousand two hundred thirty-four”. Read
[`spell_out`](../src/text/numbers.rs) and look for temporary strings that are
copied into another string. Keep the returned text identical, including hyphens
and spaces. The evaluator checks every value from 0 through 999, scale boundaries
and a fixed mix of larger numbers up to twelve digits.

1. From a clean checkout, run `sh challenges/numbers/check.sh` and save the score.
2. Change only the implementation in `src/text/numbers.rs`. Keep the tests,
   manifest and evaluator fixed. Avoid special cases for benchmark inputs.
3. Run the check again with the same compiler and machine. A lower score means
   less allocation traffic. It does not establish a speedup or lower peak memory.
4. Run `cargo test --locked --no-default-features -p epichord --lib text::`
   for the surrounding text pipeline. Cargo may download dependencies on first use.

## Compare with AptLLM

For a paired comparison, use Node.js 24+ and the
[AptLLM CLI installation guide](https://github.com/aptllm/aptllm-cli#install).
These commands were tested with 0.6.0. No account or upload is required.
Review the evaluator before running code from a checkout you trust.

```sh
aptllm list
aptllm --challenge numbers guide
aptllm --challenge numbers baseline
# Edit src/text/numbers.rs and leave the change uncommitted.
aptllm --challenge numbers compare --base HEAD --dry-run
aptllm --challenge numbers compare --base HEAD --repeat 3 --progress
```

Replace `numbers` with another challenge name to switch tasks. Both sides use
the current evaluator. If the dry run shows identical solution hashes, check
your file and base revision. For an already committed change, replace `HEAD`
with the commit before your work. Investigate any changed inputs before
comparing scores.

In your pull request, explain the user benefit and tradeoffs. Include the base
commit, command, compiler and platform, before and after scores, and tests run.
For AptLLM runs include the benchmark fingerprint, both solution hashes and any
changed inputs. Keep private recordings and caches out of the PR.

## Audio tasks

For resampling, compare the same compiler, optimization settings and architecture. The counter charges the full requested size of reallocations. It measures allocation traffic, which can differ from peak memory. Preserve the expected length, finite samples, passband fidelity and alias rejection. Check runtime separately before merging.

For `stream-cut`, follow [the continuous transcription call site](../src/api/transcription/continuous.rs)
to `first_cut` in [vad.rs](../src/audio/vad.rs). The session supplies one window
plus a single lookahead sample. Look for intermediate collections built while
choosing a pause. Preserve which pause wins, including ties, and retain enough
context for the next word.

The check uses six synthetic patterns at five sample rates from 8 to 48 kHz.
It pins the exact first cut in source samples and checks that the batch splitter
covers the clip in two adjacent pieces at that cut. Only heap requests inside
`first_cut` count. Input generation, batch verification and model inference are
outside the score. Check runtime separately before claiming a latency improvement.

For speech, the standalone evaluator supplies a minimal sample container and runs the actual detector. It disables padding and uses noise with labeled bursts at 8, 16, 22.05 and 48 kHz. Higher rates contribute more samples. The score is a boundary proxy. Confirm on unseen recordings and check transcription quality before claiming an improvement.

Both `speech` and `stream-cut` use the same file. Run both checks after editing it.

Keep the checks and tests fixed. Run `cargo test --locked --no-default-features -p epichord --lib audio::` before merging.

## Optional check on real recordings

The [LibriSpeech check](speech-real/README.md) measures speech boundaries against
aligned words. It requires a separate local cache. The standard checks above and
CI run without it.
