# Epichord speech audit

Compared Epichord at `3a037bf` and the working tree changes here with Epi at
`0ddb8c1` in the sibling Epi checkout. The reference is the speech engine in
`Epi/Core/{NativeVoice,MetalVoice,KokoroEnglish,VoiceAssets,VoiceWorker}.swift`
and `Native/{Cohere,Kokoro,Checkpoints}.cpp`. The host app owns microphone
capture, playback, permissions, system voice fallback, settings and the
loopback service. Epichord accepts and returns PCM.

## December 21 follow-up

Epi's working tree still matched the pinned manifest, 28 voices, both
lexicons, 30 prompts, 16,384 token byte sequences and 21 Nano tables.
[Live dictation](README.md#live-dictation) now retains soft input and
continues across long turns. [Hands-free helpers](src/hands_free.rs)
cover wake candidates, follow-ups, opening words and pause timing.
The host owns capture, delivery, text editing and activation policy.

The measurements below describe earlier builds. The private benchmark
drivers are excluded from the release. See the [current checks](README.md#checks)
for commands that run from a clean checkout.

## Findings and fixes

| Priority | Finding | Change and regression coverage |
| --- | --- | --- |
| Release blocker | Two verification runs completed inference and then crashed at process exit. The main thread was destroying MLX's allocator while detached workers were still releasing tensors. | The last [engine](src/api/engine.rs) handle waits for warm-up. [Workers](src/runtime/worker.rs) now drain and join before teardown. Tests cover model destruction on the worker thread, release from a callback and dropping the engine during warm-up. |
| Release blocker | Both real Kokoro releases failed the recurrent weight check before producing audio. | [Checkpoint validation](src/models/kokoro/checkpoint.rs) now checks all four LSTM gates in each direction. The reference matrix has 1,024 rows and 256 columns. The repacked PyTorch and MLX tensors compare equal. |
| Release blocker | A host Clippy build could replace the macOS 14 Metal shader in a cached Python wheel build. | Earlier wheel builds used an explicit deployment target and a separate shader directory. Python bindings are now available as a local source build only. |
| High | A queued preview could consume the only queue slot and reject a final transcript. Subsequent previews also lost the previous draft. | [Workers](src/runtime/worker.rs) reclaim the speculative slot before testing capacity. [Session tests](src/api/transcription.rs) cover final priority, draft forwarding, reset, input faults and absolute timestamps. |
| High | The decoder could return truncated text as a successful transcript at the token limit. | [Generation](src/models/cohere/graph.rs) now counts accepted draft tokens once and reports exhaustion as an error, following Epi. |
| High | Cache search could miss speakers or word timing data in another configured cache. Automatic discovery could pick a different model than Epi. | [Hub tests](tests/hub.rs) exercise matching revisions and moved branches. [Epi configuration](assets/epi.json) pins both commits. The alignment tokenizer can come from a compatible original Cohere snapshot. |
| High | Known files were only checked on explicit verification. | [Verification](src/hub/verify.rs) checks listed weights and speaker files on first load. Successful checks are cached by path, size and modification time. Downloads resolve a commit before fetching files. Corrupt listed files are rejected. Unknown revisions and plain folders have no manifest coverage. |
| Medium | MLX and Metal were required even for a caller providing its own inference. | [Backend API](src/backend.rs) supports independent, thread-confined recognizers and synthesizers. Apple silicon builds can also opt into CPU MLX. The default still targets Metal. |
| Medium | Repeated discovery, full-session copies and holding every speech phrase increased latency or temporary memory. | Automatic selection and CLI listing reuse discovery results. Live input is validated as it arrives. The worker trims an owned preview in place. Whole-clip synthesis and stream collection reuse the first phrase buffer. |

## What matched Epi

| Area | Evidence | Limit of the check |
| --- | --- | --- |
| Assets | Asset comparison matched the manifest, all 28 speaker IDs, both English lexicons, 30 prompts, 16,384 token byte sequences and 21 Nano table hashes against Epi. | The GPU test also matched the mel filter and rotary table hashes on the M4 Max. |
| English text | All 84 [Swift cases](tests/english.rs) matched for phonemes, phrase IDs and lengths or expected errors. Phrase length limits count grapheme clusters like Swift. | Rust uses Unicode sentence boundaries. Foundation may split unusual punctuation differently. |
| Synthesis | The CPU graph produced the reference sample counts and finite PCM above the reference level threshold on all three [native clips](tests/fixtures/native.json). The CLI listed the same 28 English speaker IDs. | Counts precede trimming. This checks duration and signal level. Voice quality and all-speaker listening tests remain open. |
| Recognition | A real Kokoro to 8-bit Nano round trip returned “Please open my notes and find the summary.” exactly. Nano matched the native token IDs for all three 24 kHz clips, their 48 kHz versions and the draft cases. Word timing and automatic language fixtures passed. | Nano defaults to 20 seconds and full Cohere to 35. Both accept requests up to 35 seconds per pass. The [multilingual sample](#multilingual-recognition) covers five recordings per language. |
| Live speech | Worker and session tests cover cancellation, busy queues, preview reuse, idle expiry, splitting and stream errors. | Metal verifies final drafts in batches. CPU finals use greedy decoding. The CPU run matched all 26 native preview texts and cursor offsets, then matched the fresh final and isolated a new utterance. |
| Integration | An external Rust crate exercised both custom backends. The portable library passed cargo check for x86-64 Linux and Windows. A C client linked against the header and library. Python 3.13 loaded the extension, found the alignment tokenizer across caches and rejected bad input. | Rust, C and Python each completed a CPU speech round trip. Python returned all eight word times. Linux and Windows were compile checks only. Native MLX inference still requires Apple silicon macOS. Both macOS 14 arm64 wheels built with MLX 0.33.0. The CPU wheel passed a Python 3.13 round trip. The GPU wheel contains the matching shader. A separate-machine GPU install remains untested. |

## Performance and remaining work

### Live comparison with Epi

On December 19 at 20:30, the M4 Max ran the Swift and Rust release
engines against identical pinned snapshots and PCM. All short and long
finals matched the expected text. All 624 paired warm previews agreed.
Both engines returned 55,807–55,809 trimmed speech samples per phrase.

| Milliseconds, median / p95 | Swift Epi | Epichord |
| --- | ---: | ---: |
| Setup through first speech, two starts | 980.6 | 355.2 |
| Setup through first recognition after speech, two starts | 1,111.5 | 650.8 |
| Warm synthesis | 35.4 / 38.6 | 29.2 / 29.8 |
| Short recognition | 16.9 / 17.7 | 16.8 / 17.0 |
| Rolling previews | 11.8 / 13.6 | 12.4 / 14.4 |
| Final with draft | 18.3 / 19.0 | 18.3 / 18.8 |
| Fresh long recognition | 27.7 / 28.6 | 27.2 / 27.7 |

Peak MLX memory was 1,655 MiB in Swift and 1,560 MiB in Rust.
Warm synthesis took 17.6% less time in Rust. Final recognition was
close. Rust’s first six previews took 9.73 ms at the median versus
9.73 ms for Swift. The last six took 12.55 versus 11.79 ms.

The table predates the [preview cache change](src/models/cohere/mod.rs).
Rust used to fingerprint both the prior prefix and the new audio on every
rolling update. At 7.5 seconds of 48 kHz PCM those two scans took 0.72 ms
in an isolated release measurement (101 iterations). Session-owned PCM
now uses the utterance ID and the window's starting sample for constant-time
prefix identification. The worker still checks input growth, rate and prompt.
CPU-resampled requests retain the fingerprint because the filter can change
previous samples. Copying the current window still scales with its length.
The comparison keeps the last successful report in
`target/compare-epi/previous.json`.

At 21:46 on the same M4 Max, all finals and 624 paired previews matched
after the cache change. The last six previews went from 6.5% slower
than Swift to 1.5% slower. The overall preview gap fell from 4.7% to
1.3%, with identical p95 latency to the nearest tenth of a millisecond.
Peak MLX memory was 1,655 MiB for Swift and 1,552 MiB for Rust.

| After the preview change, ms median / p95 | Swift Epi | Epichord |
| --- | ---: | ---: |
| Setup through first speech, two starts | 834.1 | 291.1 |
| Setup through first recognition after speech, two starts | 999.4 | 583.4 |
| Warm synthesis | 38.0 / 39.6 | 32.0 / 32.7 |
| Short recognition | 16.5 / 17.3 | 17.0 / 17.7 |
| Rolling previews | 11.6 / 13.5 | 11.8 / 13.5 |
| First six previews | 9.7 / 11.3 | 9.8 / 11.4 |
| Last six previews | 11.6 / 13.9 | 11.8 / 14.1 |
| Final with draft | 18.1 / 18.4 | 18.3 / 18.5 |
| Fresh long recognition | 27.3 / 27.5 | 27.1 / 27.4 |

The two comparisons disagree on which engine wins short recognition.
The 21:45 synchronized profile recorded 4.35 ms of worker CPU during
5.87 ms of decoder wall time. The subsequent [decoder change](src/models/cohere/graph.rs)
resolves layer projections, normalization weights and the tied embedding
once at load. MLX handles share tensor storage. This removes repeated
key formatting and lookups from token generation. Its Metal impact
remains unmeasured.

The comparison compiled the sibling checkout’s
Swift core against its prepared native runtime (Epi pins MLX 0.32.5)
and built Epichord with MLX 0.33.0. Separate release processes run
in Swift, Rust, Rust, Swift order. Each records first use, discards
one additional warm-up and retains 12 iterations. Startup includes
asset discovery and verification through each indicated call. Swift
scans the full manifest upfront and Rust checks files on demand.
These are process starts with potentially warm disk and shader caches.

Both synthesize the same sentence with af_heart and transcribe the
same [reference PCM](tests/fixtures/README.md) with English selected.
The 24 kHz short clip includes padding. The 7.6 s long clip duplicates
each sample to simulate 48 kHz input. Previews start at 500 ms and
advance every 280 ms of recorded audio, replayed without sleeps.
The report checks short and long finals, compares all provisional
texts and reports latencies including worker scheduling. A p95 needs
at least 20 observations. Audio duration and level checks cannot
establish perceptual equivalence.

**What makes Epi feel live.** In `Epi/Core/Speech.swift`, the Metal
voice gate can start a padded final after 240 ms of quiet and confirm
at 480 ms. It discards the prediction if speech resumes or even a
soft ending exceeds its guard. Epi adapts preview cadence under load
and can check interruptions after 160 ms.

Epichord’s opt-in [live session](src/api/transcription/live.rs) implements
these timings with approximately 10 ms frames. The worker can promote a
running prediction atomically when the turn is confirmed. Another final
can preempt it until then. Tests cover early results, late soft samples,
resumed speech, failed speculation, priority, adaptive preview spacing,
queue limits, controls, matching playback and stale playback references.
The text filter follows Epi’s text-only approach. The app still owns
microphone capture, acoustic echo processing, playback and conversation
planning. Recognition of repeated words and noisy rooms needs field testing.

The [verification example](examples/verify.rs) also replays the first Epi
fixture in real time at 48 kHz using a fixed −52 dBFS threshold. It times
the last input block through delivery of the final. A CPU replay returned
two previews and the expected final 317 ms after the confirmation boundary.
The 20:30 Metal replay returned five previews and the correct final
0.03 ms after confirmation. The 21:45 run returned two previews and
delivered the expected final in 0.01 ms after confirmation. These
are single observations with MLX 0.33.0 and exclude the 480 ms silence
interval. Epi’s
reported 440–683 ms from final transcript to player tap includes a 320 ms
conversation delay and is a separate measure of the host application.

### Earlier measurements on an M4 Max

The [verification example](examples/verify.rs) uses the [pinned Epi models](assets/epi.json).
Each run uses one short synthetic English sentence and 12 warmed iterations.
These numbers include the public engine call. Cold times include first use
of each model. The host also ran builds during testing.

| MLX 0.33.0 release | Cold speech / recognition | Warm speech / recognition on 2.325 s | Peak MLX memory over the suite |
| --- | --- | --- | --- |
| CPU with Accelerate, 20 s window | 1,130 / 1,535 ms | 370.3 / 447.4 ms | 1,415 MiB |
| Metal after the waveform fix, 26 s window | 697 / 1,046 ms | 43.0 / 15.0 ms | 1,926 MiB |

- [Kokoro on CPU](src/models/kokoro/graph.rs) groups dilated convolutions by
  frame offset, projects upsampling blocks with matrix multiplication and
  adds only overlapping windows in the inverse transform. In two instrumented
  MLX 0.32.2 runs the vocoder stage took 23.58 s before and 365 ms after.
  These are individual stage timings. The seeded waveform test and checks
  against MLX convolutions at uneven frame counts passed.
- [Nano on CPU](src/models/cohere/graph.rs) promotes remaining half-precision
  weights to float32. This corrected an extra word in the calendar fixture.
  Large projections temporarily unpack a weight matrix to use Accelerate.
  Small batches and Metal keep packed projections. A three-clip CPU CLI
  run including startup went from 11.00 s to 3.31 s with identical transcripts.
- With 35-second windows, five consecutive copies of a 6.875 s clip
  yielded six mentions of “February” even without splitting. At 26 seconds
  the CPU wheel returned five of five and the longer Rust run returned
  13 of 13. This checks a specific repetition failure on synthetic audio.
- On Metal, Nano tokens, rolling previews, table hashes and Kokoro reference
  lengths passed. The original fused Kokoro graph missed the seeded waveform
  tolerance. A sweep of 16 kernel combinations isolated the scan and harmonic
  source. Peak absolute differences were 0.00884 and 0.00984 individually.
  Fused normalization and overlap-add together differed by 0.0000094.
  The revised graph uses MLX for the pitch-sensitive recurrences and source,
  retaining custom text and duration scans, normalization and overlap-add.
  All five GPU reference tests passed with this change, including the original
  waveform tolerance. The 89-second test transcribed all 13 repetitions in
  394 ms. Median preview latency was 12.9 ms on this run.
- MLX uses Accelerate for CPU matrix operations and Metal for the GPU graph.
  Hardware selection inside Accelerate is system-managed. No specific CPU
  matrix unit was verified. A Core ML backend would require model conversion
  and validation before claiming Neural Engine support. The custom engine
  interface can host such an implementation.

### Recognition windows

The 8-bit Nano checkpoint accepts 35 seconds. The engine defaults to **20
seconds** after testing several caps with the pause-based splitter. This
also bounds live preview context. You can select 26 seconds for Epi's behavior
or try 30 seconds for offline transcription. Changing the cap does not split
recordings already shorter than the cap.

The CPU comparison used the [LibriSpeech validation subset](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/tree/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean)
from [Panayotov et al., LibriSpeech](https://www.openslr.org/12/).
It contains 73 recordings from **one English speaker**. Within each chapter
we concatenated complete utterances until the first clip reached at least
45 seconds, then used the remainder as a second clip. The six clips totaled
481 seconds. All candidates saw identical 16 kHz audio, English selected,
no word timestamps. Word error rate (WER) uses lowercase letters and digits,
removes apostrophes and ignores punctuation. The second set was held back
during the first sweep and used in selecting the default.

| Cap | First 387 words, edits | Remaining 763 words, edits | Combined WER | Remaining audio, elapsed |
| ---: | ---: | ---: | ---: | ---: |
| 12 s | 15 | — | — | — |
| 16 s | 14 | 28 | 3.65% | 27.0 s |
| 20 s | 15 | 25 | 3.48% | 23.6 s |
| 22 s | 15 | — | — | — |
| 26 s | 16 | 26 | 3.65% | 24.7 s |
| 30 s | 14 | 26 | 3.48% | 22.8 s |
| 35 s | 13 | 27 | 3.48% | 21.6 s |

Latency is one observation per candidate with some concurrent builds. A
second run in reverse order took 22.1 s at 30 seconds and 23.5 s at 26,
both with 26 errors. Two edits across 1,150 words do not establish an
accuracy advantage. The comparison does not cover noisy rooms, other
speakers, other languages, live latency or the Metal backend.

We also synthesized one English command at each speed and repeated the same
samples within each test. These stress cases are excluded from the WER table.
The 35-second window added a full 24-word repetition at ordinary speed.
At 1.5× and 1.8× speed, 26- and 30-second windows each added two mentions
of “February”. The 20-second cap preserved all six and seven mentions,
respectively, but still made 6 and 20 word errors. On a second synthesis the
26-second window got the count right at 1.5× and again added two at 1.8×.
At 1.8× the second run gave 18 word errors at 20 seconds and 81 at 26.
Kokoro samples vary between runs. Avoid inferring quality from a single
repeated word. The final 20-second CPU build passed the 89-second
end-to-end example with 13 of 13 mentions.

### Long recordings and live previews

The previous live session started a fresh decode on every update past the
window limit. Cohere now chooses a quiet 100 ms interval when the preview
fills its window, retaining 50–75% of the context. Keeping the same start
on subsequent updates lets the encoder reuse its prefix. Changing the start
discards the old draft. The final still covers the entire recording.
This applies to natively supported input rates and windows of at least
six seconds without word timings. Timestamped previews and inputs requiring
CPU resampling continue to slide by the exact amount of new audio.

The [preview benchmark](examples/bench_previews.rs) used the first 26 s
of the 16 kHz chapter 128104 clip above. Each run started with 18 s of
audio, then added 500 ms per update, waiting for each preview. The table
covers the 12 updates past 20 s, including rollover. At this sample size
the nearest-rank p95 is the slowest observation. Figures measure request
latency on the M4 Max CPU with MLX 0.33.0, excluding capture and warm-up.

| Strategy | Median | p95 | Peak MLX memory |
| --- | ---: | ---: | ---: |
| Previous sliding window | 1,310.8 ms | 1,439.8 ms | Unmeasured |
| Reuse the prefix after rollover | 394.3 ms | 1,135.6 ms | 956 MiB |
| Also unpack the encoder once | 181.4 ms | 873.9 ms | 1,818 MiB |

The two new modes produced identical preview text at each step. The
first pass after rollover can still take longer than the update interval.
The optional `cpu_unpack_encoder` setting keeps quantized encoder projections
in float32 and leaves decoder storage packed. The extra 862 MiB is the
difference in MLX peaks in this benchmark. macOS denied the system counter
needed by `time -l` to report whole-process resident memory.

Long Cohere finals now omit digital mutes lasting at least two seconds
and keep 200 ms of padding beside each signal. A 79.08 s recording with
71 s of inserted silence and three synthesized commands took 8.858 s
before and 2.132 s after on CPU with timestamps. The unpacked encoder
took 1.643 s. All three transcribed all 26 words correctly. Nonzero
background noise prevents this shortcut. Word offsets remain relative to
the original recording. A split now leaves up to a second of context for
the last chunk, avoiding a 121-sample tail that previously failed on
20 seconds plus one sample at 24 kHz.

Both CPU modes matched the earlier 20 s transcripts across the six
LibriSpeech clips (40 edits in 1,150 words) and on four fresh repetition
cases. The fastest synthetic case still had 30 word errors despite the
correct mention count. Loudness and the fraction of active frames alone
did not reliably separate the fastest speech from slower clips. The 20 s
cap remains configurable. The single-speaker sample cannot establish a
universal default.

To measure previews, use a WAV longer than 20 seconds.

```sh
scripts/with-mlx-0.33 cargo run --release --locked --example bench_previews --no-default-features --features mlx -- speech.wav
```

### Continuous transcription

The [bounded session](src/api/transcription/continuous.rs) accepts blocks
of up to one window, with at most two windows of retained input. Each
successful read commits a prefix and moves the next preview to the original
sample offset. Failed and abandoned requests can be retried. Model requests,
capture queues and the caller's transcript storage are additional memory.
The original utterance API still buffers the whole clip.

- A simulated hour at 100 Hz with a custom backend covered every source
  sample once at two input block sizes. Unit tests also cover cancellation,
  timeouts, busy sessions, reset, digital mutes and absolute word times.
- The real 24 kHz Nano test with 250 ms blocks recovered all 13 commands
  in an 89 s recording. The peak buffered length was 486,000 samples
  (1.85 MiB of float32 PCM) with a 20 s window.
- With the CPU encoder unpacked and the same six LibriSpeech recordings
  as above, continuous transcription returned 14 and 26 edits across the two
  sets. Offline decoding returned 15 and 25. Both totaled 3.48% WER.
  Different cut points can change individual words. Reproduce with
  `--continuous --cpu-unpack-encoder --windows 20` in the window benchmark.
- C and Python clients both released the engine handle before draining a
  two-command recording. Both recognized both commands, with the second
  starting at 5.345 s. Calls on an individual session must be serialized.

### Hour-long speech benchmark

The benchmark rotates three English passages and
synthesizes each repetition with Kokoro `af_heart`. One Nano session reads
24 kHz float32 audio in one-second blocks with a 20 s window and flushes
once at the end. A temporary file separates synthesis from recognition
so their elapsed times include file I/O. The largest request needs about
335 MiB of temporary space for an hour. Engine construction and scoring
are outside the timers. The test runs as fast as possible.

Both M4 Max CPU runs used the unpacked Nano encoder and decoder. Each
returned 248 segments with zero samples buffered after the final flush.
Both changed word 63 from “opened” to “open” and had no other word errors
among 12,710 words (0.0079% WER). Load varied between runs, so the timing
difference cannot be attributed to request size alone.

| Kokoro requests | Audio | TTS | STT | Combined speed | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 62 | 3,646.92 s | 262.06 s | 139.69 s | 9.08× | 4,013 MiB |
| 1 | 3,646.98 s | 201.55 s | 112.12 s | 11.63× | 3,388 MiB |

In the repeated run, requests 2–11
averaged 13.3× real time for synthesis and 25.7× for recognition. Requests
53–62 averaged 18.6× and 33.2×. Throughput varied within the run.
Median time to first audio was 228 ms. Peak RSS rose from 3,826 to
4,013 MiB between these intervals. MLX reported a peak of 2,280 MiB
throughout. These peaks do not measure live allocations.

Scoring aligns all words together across boundaries, ignoring case and
punctuation. This checks intelligibility and continuity on repeated clean
speech. It cannot isolate pronunciation errors from recognition errors,
assess naturalness or predict accuracy on conversations.

### MLX stage timings

The profiler sets `EPICHORD_PROFILE=1` in a
child process and evaluates intermediate MLX arrays to measure wall time.
These extra synchronization points can affect scheduling. The numbers are
stage timings including host work and exclude model loading. Individual
Metal kernel durations require a GPU trace. Ordinary builds leave
asynchronous evaluation enabled between stages.

The profiler now records the model worker's thread CPU clock alongside
elapsed time. The difference includes waiting for helper threads,
device work and scheduling delays. A large gap alone cannot identify
which of those caused it. In a CPU run with both Nano caches enabled,
file verification took 378.8 ms elapsed and 378.7 ms of worker CPU.
The vocoder took 126.9 ms elapsed and 104.9 ms of worker CPU at the median.

The first CPU profile and the 20 s Terminal Metal run precede the
[CPU changes below](#cpu-vocoder-and-token-generation) and the change to
Kokoro's recurrent gates. Latencies are medians of 12 warm runs on the same
2.325 s sentence with MLX 0.33.0 on the M4 Max.

| Stage, ms | CPU | CPU with unpacked encoder | Metal |
| --- | ---: | ---: | ---: |
| Kokoro duration | 23.44 | 23.09 | 10.81 |
| Prosody and text | 14.34 | 14.26 | 10.47 |
| Acoustic decoder | 10.03 | 10.01 | 3.19 |
| Vocoder | 319.76 | 319.50 | 22.93 |
| Nano frontend and subsampling | 10.43 | 8.41 | 2.70 |
| Encoder and projection | 254.71 | 49.29 | 8.78 |
| Token generation | 177.80 | 176.33 | 5.97 |

The Terminal run passed all five GPU reference tests, exercised 28 voices
and recovered 13 of 13 mentions in both modes. With stage timers disabled,
warm synthesis took 45.3 ms, recognition 15.7 ms and the 89 s recording
412 ms. Peak MLX allocation was 1,927 MiB. Kokoro now splits its projected
frames once per direction and evaluates the three sigmoid gates together
in the MLX recurrence shared by both devices. The seeded CPU and Metal
tests passed against the plain graph with separate gate evaluations.

### Metal follow-up on the M4 Max

The December 19 Terminal run at 11:18 passed all six GPU tests, including
the seeded waveform comparison and the [paired upsampling test](#kokoro-recurrent-weights-and-upsampling).
It exercised all 28 voices and recovered 13 of 13 mentions in both offline
and continuous recognition. The continuous session peaked at 486,000
buffered samples. Word timestamps, preview rollover and interruption passed.

| MLX 0.33.0, 20 s Nano window, stage timers off | Earlier run | Follow-up |
| --- | ---: | ---: |
| First synthesis | 732.1 ms | 438.3 ms |
| First recognition | 1,073.4 ms | 420.4 ms |
| Warm synthesis median | 45.3 ms | 82.2 ms |
| Warm recognition median | 15.7 ms | 35.9 ms |
| Preview median | 13.4 ms | 81.7 ms |
| Processing time for 89 s | 412 ms | 1,089 ms |
| Peak MLX allocation | 1,927 MiB | 1,644 MiB |

First calls were faster and warm calls were slower. The two runs did
not control for machine load. In the separate synchronized profile, the
vocoder median was nearly unchanged at 22.64 ms. Duration prediction
rose from 10.81 to 29.77 ms and prosody and text from 10.47 to 24.15 ms.
Nano also slowed across all three stages, with medians of 4.43 ms for
the frontend, 14.05 ms for encoding and 15.70 ms for token generation.
These cross-run changes warrant investigation. They cannot isolate
the effect of the recurrent changes.

Epi uses user-initiated scheduling for its voice worker. A macOS probe
showed that Rust's worker started at default priority on this host.
Two CPU experiments alternated default and user-initiated priority
over 24 warmed pairs each, using the same text and a fixed 24 kHz clip
with both Nano weight caches enabled. Median paired synthesis savings
were 2.05 and 0.32 ms. Recognition was slower by 1.14 and 0.75 ms.
The library leaves scheduling unchanged. These CPU results do not
establish how scheduling affected the earlier GPU runs.

### First use

Model loading and file verification now appear separately in the
profiler. Model loading includes checking the
weights, preparing tensors and evaluating the weights. The file total
also includes the speaker pack. Adding these numbers double counts the
weight checks.

On this M4 Max, the earlier `sha2` 0.10.9 build used its software backend.
Version 0.11.3 selects the Arm SHA-2 backend at runtime. The pinned
revisions, SHA-256 digests, rejection of corrupt files and in-process
cache policy are unchanged. In an instrumented MLX 0.33 CPU run, checking
the two weight files and the first voice took 1,606 ms before the update.
The same checks took 363 ms immediately after the dependency update and
399 ms in the final profile. These are individual observations with the
files in the local Hub cache.

I also compared CPU wheels from immediately before and after this pass
in six pairs of fresh Python 3.13 processes, alternating launch order.
Each process opened the Epi configuration, timed the first `speak` call
on “Please open my notes and find the summary.”, then timed the first
`transcribe` call on the resulting audio. The timers exclude interpreter
startup and engine construction. Both caches for unpacked weights were
off. The OS file cache was left in place, and stage timers were off.

| First call under load | Earlier median | Updated median | Updated range | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Synthesis | 2,076 ms | 1,270 ms | 810–3,982 ms | 5 of 6 |
| Recognition | 3,646 ms | 1,750 ms | 1,441–2,022 ms | 6 of 6 |

The host was busy and timings varied substantially. A separate Rust
profile recorded first synthesis at 446 ms and recognition at 773 ms.
Use the paired figures for a comparison within the same workload.

### Kokoro recurrent weights and upsampling

Each bidirectional LSTM now loads only its required weight layout. The
two eligible Metal scans read four adjacent gates per output. The other
layers, including all CPU recurrences, reuse matrices transposed once at
load time. The layout test restores both directions and checks every
element against the original order.

For the released 10× and 6× upsampling stages, the CPU and Metal paths
project each frame onto two adjacent blocks, pad the block sequence once
and sum overlapping pairs. This avoids forming a convolution input with
zeros between frames. Other kernel widths retain transposed convolution.
The CPU comparison against MLX, seeded waveform test, reference lengths
and comparison of the two Kokoro checkpoint formats passed.

The Metal check compares transposed convolution
and projection in a single loaded model. It uses the same seed, warms up
both paths, then alternates their order over 12 pairs. It reports the
median time for synthesizing the whole phrase and the maximum absolute
PCM difference. The numerical comparison enforces the existing waveform
tolerance. On the M4 Max, median synthesis took 118.616 ms with transposed
convolution and 114.128 ms with projection. The difference between medians
was 4.488 ms (3.8%). The maximum absolute sample difference was 0.0000026.
This comparison supports keeping projection for the released shapes.
It covers one seeded phrase.

Subsequent checks also compare the two sigmoid gate implementations
with upsampling held fixed. Both comparisons report the median of the
paired time differences and how often the optimized path was faster.
On CPU the combined sigmoid was faster in 7 of 12 pairs with a median
paired saving of 6.159 ms. The largest sample difference rounded to zero
at seven decimal places. The narrow win count gives little evidence of
a consistent timing advantage.

### Batching LSTM directions

On CPU and on Metal for the released Kokoro shapes, the forward and
reverse LSTM states now share one MLX batch for the MLX recurrences.
The reverse projection runs in reverse frame order, and the output
returns to chronological order before concatenation. Each direction
keeps its own weights, hidden state and cell state. A CPU test compares
both paths at 1, 2, 63, 64, 65 and 129 frames, spanning the periodic
evaluation boundary at 64 frames.

With the pinned Kokoro model, 12 alternating pairs on the M4 Max CPU
measured median synthesis of 169.593 ms serial and 164.228 ms batched
(3.2% lower). The median paired saving was 5.611 ms. All 12 pairs
favored batching. The maximum sample difference on this seeded phrase
rounded to zero at seven decimal places. The seeded plain graph
comparison and all three reference lengths passed. To repeat the
comparison, set the checkpoint paths as in [Release checks](#release-checks)
and run the following command.

```sh
scripts/with-mlx-0.33 cargo test --release --locked -p epichord --lib \
  --no-default-features --features mlx batched_directions_match_serial \
  -- --ignored --show-output
```

The December 19 Terminal run at 11:43 passed all eight GPU tests on the
M4 Max. These comparisons used a single seeded phrase, 12 pairs and
alternating order. Each row held the other settings fixed. The baselines
varied substantially between tests, so compare times within each row.

| Metal change | Baseline median | Candidate median | Median paired saving | Faster pairs | Peak PCM difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Batch both directions | 181.555 ms | 167.304 ms | 14.168 ms | 10/12 | 0.0000000 |
| Projected upsampling | 182.992 ms | 178.748 ms | 4.990 ms | 9/12 | 0.0000026 |
| Combined sigmoid gates | 79.317 ms | 79.612 ms | −0.302 ms | 6/12 | 0.0000000 |

Batching reduced median synthesis time by 7.8% on that phrase. It now
runs on Metal for the released shapes, alongside the two unchanged
custom scans. The sigmoid result was inconclusive. Peak differences
are rounded to seven decimal places.

The same run's end-to-end example still used serial directions. Cold
synthesis and recognition took 378.2 and 382.6 ms. Warm medians were
95.0 and 31.7 ms with ranges of 67.4–182.2 and 29.3–106.8 ms. All 28
voices passed, and the 89 s clip retained 13 of 13 mentions in both
modes. Offline recognition took 1,574 ms. Peak MLX allocation was
1,591 MiB. The wide ranges leave the source of the earlier variability
unresolved.

The end-to-end CPU run used MLX 0.33.0 with both Nano caches unpacked
and stage timers off. Across 12 warmed round trips the 2.325 s sentence
took 169.4 ms to synthesize (168.8–175.9 ms) and 99.6 ms to recognize
(99.0–101.0 ms) at the median. All 28 voices passed. Recognition took
10.221 s for the 89 s clip. Both offline and continuous modes found
all 13 mentions. Peak MLX allocation for the run was 2,298 MiB.

### Fused Metal cell update

The December 19 Terminal run completed at 11:51 with all nine GPU
tests passing. The [fused update](kernels/kokoro/cell.metal) keeps MLX's
matrix product and combines the projection addition, gates, hidden state
and cell state in one dispatch per step. Metal now uses it for the
released batched float32 layout with 256 hidden units per direction.
Other layouts and precisions retain the MLX update.

On the M4 Max the median time to synthesize the shortest reference
phrase fell from 117.490 to 97.183 ms (17.3%). The fused update won 11
of 12 alternating pairs with a median paired saving of 16.455 ms. The
maximum absolute PCM difference across all three seeded clips rounded
to zero at seven decimal places. All three lengths matched. The direction
and sigmoid comparisons keep fusion disabled to isolate each change.

The end-to-end test on that run used batching with the MLX cell update.
All 28 voices passed. Offline recognition processed 89 seconds in 842 ms
and both modes recovered all 13 mentions. Warm synthesis ranged from
61.7 to 167.7 ms and recognition from 34.3 to 118.0 ms. The paired
measurement above concerns synthesis of one phrase.

### Metal verification with fusion enabled

The December 19 Terminal run at 12:47 passed all ten GPU checks and
exercised all 28 voices on the M4 Max with MLX 0.33.0. With stage timers
off, the 2.325 s sentence gave these results across 12 warm requests.

| Task | First call | Warm median | Warm range |
| --- | ---: | ---: | ---: |
| Synthesis | 232.3 ms | 30.3 ms | 29.8–30.6 ms |
| Recognition | 270.4 ms | 16.2 ms | 15.1–16.9 ms |

The first streamed phrase arrived after 24.5 ms. Previews took 12.4 ms
at the median and the final took 15.8 ms against 26.8 ms from scratch.
Offline recognition took 382 ms for 89 s of audio. Both modes recovered
all 13 mentions. Peak MLX allocation was 1,644 MiB. These timings cover
the example's workloads. Only the functional check covers every voice.

Each comparison alternated 12 pairs on the shortest reference clip.
The waveform column gives the largest absolute sample difference across
all three seeded clips. The production graph differed from plain MLX
by at most 0.0000098.

| Metal change | Baseline → candidate, median ms | Median paired saving | Faster pairs | Waveform difference |
| --- | ---: | ---: | ---: | ---: |
| Batch LSTM directions | 39.441 → 34.745 | 4.831 ms | 12/12 | 0.0000000 |
| Fuse LSTM cell update | 34.674 → 30.619 | 4.045 ms | 12/12 | 0.0000000 |
| Project upsampling | 33.654 → 31.395 | 2.530 ms | 12/12 | 0.0000026 |
| Use overlapping windows for convolution | 31.318 → 30.865 | 0.513 ms | 7/12 | 0.0000047 |

In the synchronized profile, the vocoder took 18.300 ms out of 32.0 ms
for synthesis. The last trial replaced unit-dilation residual convolutions
with a matrix product and bias over overlapping rows of a padded signal.
The CPU layout test materializes the rows for BLAS. Metal passes the
strided view directly to MLX. Given the inconsistent timing benefit,
the production Metal graph kept `conv1d` until the fused padding trials below.

### Metal vocoder experiments

The quieter December 19 Terminal run at 13:03 passed all ten GPU tests and
exercised all 28 voices. Across 12 warm calls, synthesis took 30.1 ms
(29.9–31.8 ms) and recognition took 15.5 ms (14.7–16.6 ms) at the median.
The first streamed phrase arrived in 25.1 ms. Both recognition modes
recovered all 13 mentions in 89 seconds of audio. Offline recognition
took 400 ms. Peak MLX allocation was 1,645 MiB. The synchronized profile
attributed 18.418 ms of 31.8 ms to the vocoder, about 58%.

The earlier window implementation won 6 of 12 pairs with a median paired
slowdown of 0.163 ms. Its largest absolute waveform difference was
0.0000047. Batching won 11 of 12 pairs, while fusion and projected
upsampling each won 12 of 12. The preceding 13:01 run overlapped
background work and is excluded from this baseline.

The [grouped implementation](src/models/kokoro/windows.rs) writes padding
directly in the [Snake kernel](kernels/kokoro/snake.metal). For dilations
of three and five, the kernel groups every third or fifth frame so one
matrix product covers all groups. A strided view skips windows crossing
group boundaries and restores the original frame order. The layout
matched MLX on CPU and Metal in 72 combinations of channel count, filter
width, dilation and sequence length.

Both Terminal runs ending at 13:14 and 13:15 passed all twelve GPU tests.
Each row compares a candidate with `conv1d` in 12 alternating pairs on
the 70,200-sample phrase. The waveform column shows the largest absolute
sample difference over three seeded clips. All lengths matched.

| Run | Candidate | Median synthesis, ms | Median paired saving | Faster pairs | Waveform difference |
| --- | --- | ---: | ---: | ---: | ---: |
| 13:14 | Padding at unit dilation | 48.921 → 48.154 | 1.488 ms | 10/12 | 0.0000047 |
| 13:14 | Padding and grouping | 45.026 → 43.525 | 1.590 ms | 12/12 | 0.0000110 |
| 13:15 | Padding at unit dilation | 31.908 → 30.929 | 0.879 ms | 10/12 | 0.0000047 |
| 13:15 | Padding and grouping | 31.379 → 30.300 | 1.053 ms | 9/12 | 0.0000110 |

Grouping won 21 of 24 pairs against `conv1d` on the shortest clip. The
end-to-end examples in those two reports still used `conv1d`. The 13:15
run measured 30.2 ms for warm synthesis and 16.3 ms for recognition.

The 13:20 Terminal run used grouped windows for all three lengths and
passed all twelve GPU tests. Each comparison below used 12 alternating
pairs. A positive saving favors grouping. The unit-dilation baseline
uses fused padding at dilation one and `conv1d` for the other filters.

| Untrimmed audio | Paired saving vs `conv1d` | Faster pairs | Paired saving vs unit-dilation baseline | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| 70,200 samples (2.925 s) | 1.703 ms | 12/12 | 0.337 ms | 10/12 |
| 109,200 samples (4.55 s) | 0.054 ms | 6/12 | −1.750 ms | 3/12 |
| 182,400 samples (7.60 s) | 1.361 ms | 10/12 | −1.880 ms | 2/12 |

The [vocoder](src/models/kokoro/graph.rs) now limits grouping to short
phrases. It keeps the unit-dilation baseline for longer phrases. The
existing long-form boundary of 320 input frames corresponds to 96,000
samples before trimming. Four seconds is a heuristic between the two
shorter test clips. These measurements do not locate the exact crossover.
Unsupported layouts and filters without bias keep the previous path.

The 13:20 run exercised 28 voices and matched all three sample counts.
Peak absolute error against plain MLX was 0.0000093. Warm synthesis
and recognition took 28.7 and 15.9 ms at the median. The first streamed
phrase arrived in 25.0 ms. Offline recognition processed 89 s in 393 ms
and both modes recovered all 13 mentions. Peak MLX allocation was
1,736 MiB, up from 1,644 MiB in the preceding run.

The 13:42 M4 Max run passed all 14 GPU checks. The adaptive policy
won 30 of 36 alternating pairs against `conv1d`. The last two columns
compare always grouping with grouping only at unit dilation. The faster
choice on each clip agreed with the four-second heuristic.

| Untrimmed audio | Median synthesis, `conv1d` → adaptive | Paired saving | Faster pairs | Paired saving from always grouping | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.925 s | 32.071 → 30.326 ms | 1.892 ms | 12/12 | 0.798 ms | 11/12 |
| 4.55 s | 49.981 → 47.907 ms | 1.231 ms | 9/12 | −1.253 ms | 3/12 |
| 7.60 s | 86.001 → 83.652 ms | 2.667 ms | 9/12 | −1.412 ms | 3/12 |

The largest absolute sample difference was 0.0000060 against the
`conv1d` baseline and 0.0000053 against the complete plain MLX graph.
The public engine exercised 28 voices. Cold synthesis and recognition
took 249.0 and 289.7 ms. Warm medians were 28.8 and 16.4 ms on 2.325 s
of speech. The first streamed phrase arrived in 25.7 ms. Offline and
continuous recognition recovered all 13 mentions in the 89 s clip.
Peak MLX allocation stayed at 1,736 MiB.

A shader that derived the window shape from the dispatch grid won only
15 of 36 pairs. Its first and repeat sweeps over 18 activations took
106.622 and 4.008 ms, versus 13.073 and 4.117 ms with specialization.
Driver caches may persist across processes. The test suite keeps the
specialized shader and its isolated first-use measurement.

### Metal upsampling and scheduling

Both December 19 Terminal runs ending at 14:13 and 14:29 passed all 16
GPU checks. The earlier run showed a wider range of warm recognition
times (27.3–58.4 ms versus 14.7–17.2 ms). The table uses the later run
on the M4 Max. Each comparison alternated 12 pairs on the same phrase.

| Untrimmed audio | Median synthesis, projected → fused | Paired saving | Faster pairs | Paired saving from pipelining alone | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.925 s | 29.651 → 29.703 ms | −0.325 ms | 3/12 | −0.119 ms | 5/12 |
| 4.55 s | 48.941 → 47.816 ms | 0.937 ms | 9/12 | 0.327 ms | 7/12 |
| 7.60 s | 87.018 → 82.951 ms | 5.148 ms | 12/12 | 1.287 ms | 10/12 |

The [mix kernel](kernels/kokoro/mix.metal) combines upsampling overlap,
cropping, bias, final-stage padding and noise in one pass. The maximum
sample difference rounded to zero at seven decimal places on all three
seeded clips. Across both runs it won 23 of 24 pairs at 7.60 s, 15 of 24
at 4.55 s and 6 of 24 at 2.925 s. The [Metal graph](src/models/kokoro/graph.rs)
now uses this kernel for both stages starting at the existing four-second
boundary. The middle clip was inconclusive in the earlier run. The cutoff
is provisional. Short phrases, unsupported layouts and other precisions
retain the MLX implementation. The kernel checks the two released float32
layouts and bounds flattened indices before dispatch.

The scheduling experiment constructs the next residual block while the
previous one runs, waiting before submitting more work. The short clip
is a control because it skips intermediate waits. All three waveforms
matched exactly. These two runs used ordinary projected upsampling.

The 14:29 end-to-end example still used ordinary projected upsampling.
Warm synthesis and recognition took 28.8 and 15.5 ms at the median on
2.325 s of speech. All 28 voices passed. The first streamed phrase arrived
in 26.2 ms. Recognition took 395 ms for 89 s of audio and recovered all
13 mentions in both modes. Peak MLX allocation was 1,736 MiB. The separate
synchronized profile attributed 16.851 ms of 30.6 ms to the vocoder.

The 14:56 run enabled adaptive mixing and passed 19 GPU checks plus
the three Python wheel tests then available. The table shows the median
paired saving for each independent change and its win count. Each pair
measures the whole seeded phrase. The short scheduling control uses
the same code on both sides.

| Untrimmed audio | Pipelined blocks | Early LSTM submission | Fused branch mean and activation |
| --- | ---: | ---: | ---: |
| 2.925 s | −0.118 ms (6/12) | 0.021 ms (6/12) | 0.504 ms (8/12) |
| 4.55 s | 0.406 ms (7/12) | 0.680 ms (8/12) | 0.213 ms (7/12) |
| 7.60 s | 2.749 ms (11/12) | 0.270 ms (6/12) | −0.548 ms (4/12) |

Pipelining preserved every sample and won 30 of 36 pairs on the longest
clip across the three runs. The evidence is weaker at 4.55 s, where
the latest standalone medians were 52.160 ms synchronous and 53.677 ms
pipelined despite the positive median paired saving. The library uses
the existing four-second threshold for supported Metal graphs. It waits
before each new submission, checks cancellation and drains outstanding
work on exit. Above 48,000 rows, each residual layer gets its own wait.
The [branch kernel](kernels/kokoro/merge.metal) and early LSTM submission
remain test-only after winning 19 and 20 of 36 pairs respectively.

The 14:56 end-to-end example used synchronous blocks. Warm medians were
28.6 ms for synthesis and 16.3 ms for recognition on 2.325 s of speech.
All 28 voices passed. The first streamed phrase arrived in 26.8 ms.
Both recognition modes found 13 of 13 mentions in the 89 s clip. Offline
recognition took 389 ms. Peak MLX allocation was 1,736 MiB. The largest
absolute difference against plain MLX was 0.0000053.

The 17:42 M4 Max run passed 20 GPU checks and five Python tests, including
streaming through C and Python. The 7.60 s clip favored pipelining in 9/12
pairs (2.279 ms median paired saving) and fused mixing in 12/12 (5.383 ms).
The 4.55 s clip was inconclusive for both. The short scheduling control
showed a 2.942 ms apparent saving despite identical execution paths.
Early LSTM submission won 16/36 pairs and the branch kernel won 22/36.
Both remain experimental. Future comparisons also report median absolute
deviation and split the paired savings by execution order.

The engine measured 29.4 ms warm synthesis and 17.0 ms warm recognition.
The first streamed phrase arrived in 27.3 ms. Offline recognition took
429 ms for 89 s, with 13/13 mentions in both modes. Peak MLX allocation
was 1,732 MiB. The maximum absolute difference from plain MLX was 0.0000053.

The 19:01 run passed 20 GPU checks and five Python tests including bounded
speech streams. Warm synthesis and recognition took 28.9 and 15.9 ms.
Streaming delivered the first phrase after 24.7 ms. Offline recognition
took 401 ms for 89 s. Both modes recovered 13 of 13 mentions. Peak MLX
allocation was 1,736 MiB.

On the 7.60 s clip, fused mixing saved 3.658 ms in paired comparisons
(12/12 wins). Pipelining saved 0.857 ms (8/12). Fusing the branch mean
and activation saved 2.411 ms (10/12), with positive median savings in
both execution orders. The two preceding runs on that length favored it
in only 4 and 7 pairs. Early LSTM submission won 21/36 pairs across all
lengths. The defaults remain unchanged.

### Final recognition after previews

The live final in the 13:03 run took 41.9 ms after rolling previews and
27.0 ms from scratch. The 12:47 run favored previews. Each measured only
one final. The [verification example](examples/verify.rs) now also replays
the last preview boundary using a single preview over that prefix, then
compares the final with fresh recognition in eight alternating pairs.
Preview computation is outside the final timer. The CPU check returned
the same text each time and a median of 216.9 ms for each path. Only
Metal verifies the draft during final decoding. On Metal, the 13:14 and 13:15
runs both measured 14.8 ms after one preview, compared with 26.8 and
26.9 ms from scratch. The final after a preview won all 16 pairs, saving
a median of 12.0 ms in each run. The 13:20 run repeated the result with
14.9 ms after one preview and 26.7 ms from scratch, winning 8 of 8 pairs.
The 13:42 run matched those medians and won all eight pairs again.
The 14:29 run measured 14.8 versus 26.6 ms, winning eight of eight.
All final transcripts matched.

### CPU vocoder and token generation

The [CPU residual blocks](src/models/kokoro/cpu.rs) use Accelerate SGEMM
to accumulate each convolution tap directly into its output. Only the
overlapping frames participate, so wider kernels no longer need a full
matrix of copied input windows. Both generator widths reuse scratch
buffers for the block. Instance normalization and the speaker transform
feed tiles of 2,048 values to vForce sine. Tests compare the stages against
MLX for 128 and 256 channels, including one frame, uneven tiles, dilation
and nonzero residuals. The seeded waveform and three reference lengths passed.

The CPU Snake activation now reuses one reciprocal per channel across
frames. It keeps division when a reciprocal is nonfinite. Against plain
MLX, peak absolute sample differences on the three seeded clips were
0.0001678, 0.0004406 and 0.0002735. These differences include all
accelerated CPU stages. All three lengths matched the native fixtures.

The synthesis benchmark alternated which interpreter ran first and
timed only the blocking `speak` call. Both models stayed loaded.

Across three 32-pair CPU runs on the M4 Max, the reciprocal version
won 22, 24 and 24 pairs. Median paired savings were 6.45, 1.72 and
4.25 ms respectively. In the last run the median fell from 226.21 to
221.33 ms. The small gain varies with host load. Two other trials were
discarded. Packing the convolution weights by tap with a partial buffer
clear won 9 of 32 pairs. The partial clear alone won 14 of 32.

The CPU generator now runs its independent 3-, 7- and 11-tap branches
concurrently for the released 128- and 256-channel blocks. The model
worker resolves MLX arrays to immutable slices before starting up to two
scoped helpers. The helpers use Accelerate. Their three buffers per branch
share a 96 MiB limit per active synthesis. At most one helper runs above
4,194,304 input elements, taking the 11-tap branch. Above 8,388,608 elements
all branches run serially. Available CPU parallelism also limits the
helper count. A failed thread start leaves the work on the caller.
The per-engine `cpu_vocoder_helpers` option can lower the limit to one
or zero. It leaves Accelerate and MLX threading unchanged.

In separate 12-pair trials, adding one helper saved a median 19.73 ms,
and adding the second saved another 5.37 ms. The final implementation
also adds the three outputs in model order before returning a single array
to MLX. It reduced median synthesis from 168.27 to 139.85 ms on the first
reference clip, winning 12 of 12 pairs. A repeat won 11 of 12. The
`--mlx-cpu` check requires exact sample equality with the serial path
on all three seeded clips. Timing is diagnostic.

The following comparisons used the serial and concurrent CPU wheels on
the M4 Max. Wall and process CPU times are medians per warm Python call.
CPU time sums work across threads. Peak resident memory includes the entire
interpreter, model and allocator caches. The 96 MiB limit applies only
to the helpers' three large buffers each.

| Speech duration | Wall ms, serial → concurrent | CPU ms, serial → concurrent | Peak MiB, serial → concurrent | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| 0.72 s | 87.9 → 72.4 | 112.6 → 133.3 | 648.7 → 672.4 | 16/16 |
| 2.33 s | 164.2 → 140.0 | 234.4 → 288.2 | 780.0 → 838.5 | 32/32 |
| 8.01 s | 504.5 → 427.6 | 726.0 → 924.3 | 1,113.9 → 1,137.1 | 8/8 |

For a service running several engines, measure throughput under the
expected concurrency. These timings cover one request at a time.
With the final wheel on a busier host, one helper beat serial execution
in 13 of 16 pairs and two beat it in 16 of 16. The serial medians varied
from 902 to 272 ms between trials. A separate repeat against the earlier
wheel with automatic selection won 30 of 32 pairs (250.2 → 210.9 ms).
The C API produced 24 kHz audio with one helper and rejected a limit of
three. The CLI produced a 24 kHz WAV with zero helpers.

The CPU end-to-end example with both Nano caches enabled exercised all
28 voices, produced eight word times and recovered all 13 mentions in
both modes on the 89 s test. The first streamed phrase arrived in 106 ms.
In a separate synchronized profile, the vocoder took 95.95 ms out of
140.3 ms for synthesis. Recognition took 98.4 ms.

In an earlier profile, warm synthesis with default options went
from 367.9 to 179.0 ms. The vocoder went from 319.76 to 121.94 ms.
For Nano, the CPU checks for end of sequence before submitting another
decoder step. The optional decoder cache unpacks the quantized projections
and token embeddings to float32 once. Both caches default to off. The Metal
path retains packed weights and overlaps GPU dispatch with token readback.

| CPU weights unpacked | Encoder, ms | Token generation, ms | Recognition, ms | Peak MLX memory |
| --- | ---: | ---: | ---: | ---: |
| Neither | 236.11 | 164.80 | 410.3 | 1,046 MiB |
| Decoder | 238.67 | 42.70 | 291.1 | 1,279 MiB |
| Encoder | 48.76 | 166.69 | 223.8 | 1,909 MiB |
| Both | 48.52 | 42.33 | 99.1 | 2,141 MiB |

Peaks span the short round trips including both models and loading. They
exclude Rust scratch buffers and other allocations outside MLX. In the
recognition-only preview benchmark, adding the decoder cache to the encoder
cache raised the peak from 1,818 to 1,949 MiB. The median after rollover
fell from 166.8 to 93.0 ms and the slowest update from 854.6 to 397.3 ms.
All 16 preview texts matched. These are individual runs on one host.

All four weight configurations matched the reference tokens, including
48 kHz and draft cases. With both caches enabled, the six English recordings
still had 40 edits in 1,150 words for each of offline and continuous
recognition. The [multilingual sample](#multilingual-recognition) retained
the same edit counts in each language and prompt mode on both clean and
noisy speech. These checks do not establish bitwise equivalence on other
inputs.

### Multilingual recognition

The benchmark uses the first five labeled
recordings in archive order from each of 14 test archives of
[Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The sample spans 771.08 seconds. Nano ran on MLX 0.33 CPU with its encoder
unpacked. Each clip was transcribed twice, once with the language supplied
and once with automatic detection. Character error rate (CER) uses the raw
transcript, Unicode case folding and NFKC normalization, retaining letters,
numbers and combining marks. This also scores languages without word spaces.
The noisy run added deterministic Gaussian noise at 10 dB signal-to-noise
ratio based on whole-clip power. It does not simulate a real room.

| Language | Reference characters | Original CER, both modes | Noisy CER, explicit | Noisy CER, automatic |
| --- | ---: | ---: | ---: | ---: |
| Arabic | 497 | 3.62% | 4.02% | 4.02% |
| German | 604 | 0.83% | 1.82% | 1.82% |
| Greek | 689 | 2.32% | 3.92% | 3.92% |
| English | 469 | 1.71% | 4.05% | 4.05% |
| Spanish | 639 | 0.47% | 1.56% | 1.56% |
| French | 741 | 2.70% | 10.39% | 10.26% |
| Italian | 596 | 0.00% | 0.17% | 0.17% |
| Japanese | 250 | 8.00% | 8.80% | 8.80% |
| Korean | 229 | 2.62% | 2.18% | 2.18% |
| Dutch | 537 | 0.37% | 0.37% | 0.37% |
| Polish | 512 | 2.54% | 2.73% | 3.32% |
| Portuguese | 640 | 2.19% | 2.81% | 2.81% |
| Vietnamese | 430 | 0.93% | 5.12% | 4.65% |
| Mandarin | 195 | 5.13% | 6.15% | 6.15% |
| **Pooled** | **7,028** | **1.98%** | **3.70%** | **3.70%** |

Both prompt modes had 139 errors on original speech and 260 with added
noise. The noisy totals conceal differences in French, Polish and Vietnamese.
Five clips per language are a smoke test. Archive order and script-specific
normalization limit comparisons across languages. The sample does not
establish accuracy on conversational speech or code switching.

### Remaining work

- At exactly one hour of mono 16 kHz float32 input, a preview with a 35-second model window
  previously copied 57,600,000 samples. It now copies 576,000 including one
  second of filter context. That is 219.7 MiB down to 2.2 MiB for the
  request copy, calculated from sample counts. The full utterance is still
  retained for the final. End sessions at natural boundaries for long capture.
- For a continuous microphone use `sample_rate` and `push` at the source rate.
  `push_samples` converts mismatched clips independently. A stateful streaming
  resampler would help always-on applications with mixed sample rates.
- The Swift installer can leave only weights and styles in a cache. Rust
  needs Hub metadata as well. Use complete snapshots or opt into downloads.
  No live network transfer or automatic repair was tested. Explicit
  `hub::verify` with hashing rechecks files in a single snapshot.
- Rust, C and Python support streaming synthesis and bounded recognition
  sessions. Rust speech streams support executor-independent async reads.
  C and Python support timed reads and Python also supports zero-time polling. The optional `max_buffered_phrases` setting pauses synthesis
  when playback falls behind. It bounds phrase count, so memory use still
  depends on individual phrase lengths. The default remains unbounded.

## Release checks

The default workspace passed 252 tests, the portable library passed 183
and the release CPU workspace passed 255 before running the ignored
model tests. The counts overlap. Formatting, strict Clippy and rustdoc
checks passed. Use complete Hub snapshots for the following model checks.
Word timings require an original Cohere alignment tokenizer in a searched
cache.

All 29 normally ignored CPU checks in the Rust library and its integration
tests passed across five checkpoints on MLX 0.33.0. These ran in several
groups, some concurrently. The 18 library checks covered original Nano
with and without 8-bit quantization, full Cohere with and without 4-bit
quantization, the pinned 8-bit Nano and both Kokoro releases. The other
11 covered cache discovery and verification and real speech through the
public API. The largest absolute sample difference between accelerated
CPU synthesis and plain MLX was 0.0004406 on the three reference phrases.

After adding [streaming synthesis](src/api/speech.rs), both Python wheels
were rebuilt and the installed Metal shader matched the release build.
The CPU wheel passed all six checks in an isolated Python 3.13 environment.
An interrupted read closed the stream and the engine handled a subsequent
request. A standalone C client linked the CPU library, retried timed reads
and recognized two phrases in order after releasing the stream. The
[ABI tests](bindings/c/src/speech.rs) cover output ownership, a late model
error and streaming after releasing the original engine.

The debug PyTorch reader test `memo_and_dup_amplification_is_bounded`
exceeded its five-second wall clock limit during concurrent builds. The
workspace rerun with `RUST_TEST_THREADS=2` after the builds finished passed
with the original limit.

After the shutdown fix, the CPU verification process exited with status
zero after exercising all 28 voices, a preview rollover, timestamps across
a digital mute and the 89 s clip (13 of 13 mentions in 15.478 s).
Three independent Python CPU speech processes also exited successfully.
The serial, batched and fused Metal paths passed the reference tests
and end-to-end example in Terminal on the M4 Max.

**Open release checks.** The automation session saw no Metal device, even
outside its filesystem sandbox. Terminal on the same machine passed a
Metal command and readback and Python MLX 0.33.0 selected the GPU.
Run the [GPU suite](README.md#checks) with all five checkpoints for Metal coverage of
the full and original Cohere models.
Measure latency distributions, time to first phrase and word error rates
by language and noise level on held-out recordings before making accuracy
or state-of-the-art claims.
