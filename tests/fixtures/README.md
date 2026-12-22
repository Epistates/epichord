# Fixtures

Everything here was recorded from the original Epi engine, not from this crate.

- `english.json`: phonemes, token ids and errors from `Epi/Core/KokoroEnglish.swift`
  for the sentences in `tests/english.rs`, with the US and British tables.
- `native.json`, `clip*.f32`: Kokoro sample counts, Nano token ids and rolling
  preview transcripts produced by `libEpiVoice` (`Native/*.cpp`) on the pinned
  model snapshots. The clips are the raw 24 kHz Kokoro output of three phrases,
  little-endian `f32`, so that Nano sees identical input on both sides.

Kokoro's harmonic source is random, so the samples of a clip are not
reproducible, but their number and the transcripts are.
