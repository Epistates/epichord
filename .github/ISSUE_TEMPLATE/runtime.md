---
name: Runtime problem
about: Report a crash, model loading error, or unexpected speech output
---

Please remove private paths, access tokens, recordings and sensitive transcripts.
Use a synthetic phrase or a public sample if audio is needed.

## Reproduction

- Epichord version or commit and interface (CLI, Rust, C or Python)
- Build command and feature flags
- Model repository, revision and voice or language
- Smallest command or code sample that reproduces the problem

## Expected and actual results

Include the error message or relevant log lines.

## Environment

- OS, architecture and CPU
- GPU and driver version, if used
- ONNX Runtime, CUDA and cuDNN versions, if used
- Xcode version and output of `xcrun swift scripts/check-metal.swift`, if using Metal
