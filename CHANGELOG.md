# Release notes

## 0.2.0

Epichord runs local speech recognition and synthesis from Rust, the CLI,
C and optional Python bindings. The Rust library, CLI and C ABI are available
as `epichord`, `epichord-cli` and `epichord-c` on crates.io.
Download model weights and install ONNX Runtime separately if needed.
Build the optional Python bindings locally with maturin.

- Transcribe recordings with Cohere Transcribe 2.0, including word times
  when the alignment tokenizer is installed.
- Capture dictation with live previews or process long sessions in bounded
  windows. Rust also provides wake phrase and pause detection helpers.
- Synthesize English speech with Kokoro-82M and stream phrases with
  configurable pauses and buffering.
- Use local Hugging Face snapshots or explicitly enable model downloads.

### Platform coverage

Apple silicon uses MLX with Metal by default and offers CPU inference.
Linux and Windows x64 builds use ONNX Runtime with the FP32 Nano and Kokoro
exports. The ONNX speech round trip and word timing tests passed on macOS
CPU. Native Linux and Windows runtime validation and NVIDIA GPU testing
are still pending. Please open an issue with [reproduction details](.github/ISSUE_TEMPLATE/runtime.md)
if you encounter problems.

See the [build options](README.md#features), [model setup](README.md#model-discovery)
and [third-party notices](licenses/NOTICE.md).
