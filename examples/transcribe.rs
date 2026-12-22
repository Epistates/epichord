//! Transcribe a WAV file.
//!
//! ```sh
//! cargo run --release --example transcribe -- clip.wav [language]
//! ```
//!
//! Models are found in the Hugging Face caches and in the folders listed in
//! `EPICHORD_HF_HUB` (separated by `:`).

use epichord::prelude::*;

fn main() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let Some(file) = arguments.next() else {
        eprintln!("usage: transcribe <file.wav> [language]");
        std::process::exit(2);
    };

    let mut builder = Engine::builder().no_text_to_speech();
    for folder in std::env::var_os("EPICHORD_HF_HUB").iter().flat_map(std::env::split_paths) {
        builder = builder.search_path(folder);
    }
    let engine = builder.build()?;
    let info = engine.speech_to_text_info().expect("a speech-to-text model");
    eprintln!("{} ({}, up to {} s per pass)", info.model, info.architecture, info.max_seconds);

    let mut options = TranscribeOptions::new();
    if info.timestamps {
        options = options.timestamps();
    }
    if let Some(language) = arguments.next() {
        options = options.language(language);
    }
    let transcript = engine.transcribe_wav(&file, options).wait()?;
    println!("{}", transcript.text);
    for word in &transcript.words {
        println!("  {:7.2} {:7.2}  {}", word.start, word.end, word.text);
    }
    eprintln!("peak MLX memory {} MiB", epichord::peak_memory() / 1_048_576);
    Ok(())
}
