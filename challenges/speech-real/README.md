# Check speech boundaries on LibriSpeech

Use this optional check after a change to `src/audio/vad.rs`. The synthetic
benchmark gave the same score to two detectors that differed on quiet speech.
This check counts missed and extra samples against the union of word intervals
in 2,620 test-clean recordings from 40 speakers at 16 kHz. It disables padding.
Word timestamps are approximate. Check transcription quality separately.

## Prepare once

Use a separate checkout for this experiment. The manifest is a template so
ordinary checkouts can run `aptllm check --all` without the dataset. Enabling it
adds a local challenge to that checkout, including to `--all` commands.

Use a Python 3.12 virtual environment for the pinned dependencies below.
Newer interpreters may try to build NumPy 2.0.2 from source and fail.
Run the commands from the repository root.
Obtain [the pinned test-clean Parquet file](https://huggingface.co/datasets/gilkeyio/librispeech-alignments/blob/0daa1eb43dda38ee6ce752e785555380e5628f5c/data/test_clean-00000-of-00001.parquet)
from the LibriSpeech alignments dataset. See [LibriSpeech](https://www.openslr.org/12/)
for the source corpus and license. Keep audio outside Git. Allow at least 4 GB
free for the source, cache and evaluation copy.

```sh
python3 -m pip install duckdb==1.4.5 numpy==2.0.2 soundfile==0.13.1
export APTLLM_DATA_DIR="$HOME/.cache/epichord"
python3 challenges/speech-real/prepare.py /path/to/test_clean-00000-of-00001.parquet
cp challenges/speech-real/aptllm.json.in challenges/speech-real/aptllm.json
```

The script reads the local file in row order and checks the size and SHA-256
before installing the cache entry. Each clip stores a little-endian 32-bit
sample count, that many little-endian float32 samples, then one byte per
sample marking word coverage. Word times round to the nearest sample.

## Compare offline

Use [AptLLM CLI 0.8.0](https://github.com/aptllm/aptllm-cli/releases/tag/v0.8.0)
with Node 24+, stable Rust with edition 2024 support and a POSIX shell. Keep
`APTLLM_DATA_DIR` exported. Review both solutions and the evaluator before running.

```sh
aptllm --challenge speech-real check
aptllm --challenge speech-real baseline
# After editing src/audio/vad.rs
aptllm --challenge speech-real compare --base HEAD --repeat 3
```

For a historical comparison, use the solution from `da755c4` and
`--base cc47ead`. Both sides use this checkout's evaluator. Expect the
new profile files to appear in `changedInputs` for that older base.
Keep the template, evaluator and data fixed for comparable results.
To disable this local check, remove only the generated
`challenges/speech-real/aptllm.json`. Keep the template in Git.
