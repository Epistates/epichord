# epichord-cli

Run local speech recognition and synthesis with Cohere Transcribe and Kokoro.

On Apple silicon with the Metal toolchain and CMake, run
`cargo install epichord-cli --locked`. On Linux and Windows, install
[ONNX Runtime](https://github.com/Epistates/epichord#linux-and-windows-with-nvidia)
and add `--no-default-features --features cuda` for NVIDIA or
`--no-default-features --features onnx` for CPU.

Run `epichord models --supported` to list compatible models. Download
[model snapshots](https://github.com/Epistates/epichord#model-discovery)
before running the following commands.

```sh
epichord speak "Please open my notes." -o notes.wav
epichord transcribe notes.wav --language en
```
