#!/bin/sh
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
rustc --edition=2024 -O --test challenges/resample/evaluate.rs -o "$work/tests"
"$work/tests" --test-threads=1 >&2
rustc --edition=2024 -O challenges/resample/evaluate.rs -o "$work/measure"
"$work/measure"
