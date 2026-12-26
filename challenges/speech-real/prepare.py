"""Build the pinned test-clean cache from a local Parquet file, offline."""

import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

import duckdb
import soundfile


def encode(source, output):
    with duckdb.connect(config={"threads": 1}) as db:
        rows = db.execute("SELECT audio.bytes, words FROM read_parquet(?)", [str(source)])
        while batch := rows.fetchmany(32):
            for blob, words in batch:
                samples, rate = soundfile.read(io.BytesIO(blob), dtype="float32")
                if rate != 16000 or samples.ndim != 1 or not words:
                    raise ValueError("Expected mono 16 kHz speech with word alignments")
                labels = bytearray(len(samples))
                for word in words:
                    start = round(rate * word["start"])
                    end = min(len(samples), round(rate * word["end"]))
                    if 0 <= start < end:
                        labels[start:end] = b"\x01" * (end - start)
                output.write(struct.pack("<I", len(samples)))
                output.write(samples.astype("<f4", copy=False).tobytes())
                output.write(labels)


def main():
    if len(sys.argv) != 2 or not os.getenv("APTLLM_DATA_DIR"):
        sys.exit("Set APTLLM_DATA_DIR and run prepare.py PATH_TO_PARQUET")
    cache = Path(os.environ["APTLLM_DATA_DIR"])
    root = Path(__file__).resolve().parents[2]
    if not cache.is_absolute() or cache.resolve().is_relative_to(root):
        sys.exit("Use an absolute cache directory outside the checkout")
    manifest = json.loads(Path(__file__).with_name("aptllm.json.in").read_text())
    spec = manifest["evaluate"]["datasets"][0]
    target = cache / spec["sha256"]
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as work:
        staged = Path(work) / "clean.bin"
        with staged.open("wb") as output:
            encode(Path(sys.argv[1]).resolve(strict=True), output)
        digest = hashlib.sha256()
        with staged.open("rb") as data:
            while chunk := data.read(1024 * 1024):
                digest.update(chunk)
        if staged.stat().st_size != spec["bytes"] or digest.hexdigest() != spec["sha256"]:
            sys.exit("Cache mismatch. Check the source revision and decoder versions.")
        staged.replace(target)
    print(target)


if __name__ == "__main__":
    main()
