//! Speak text into a WAV file, reporting when the first phrase was ready.
//!
//! ```sh
//! cargo run --release --example speak -- "Hello there. How are you?" hello.wav [voice]
//! ```
//!
//! Models are found in the Hugging Face caches and in the folders listed in
//! `EPICHORD_HF_HUB` (separated by `:`).

use std::time::Instant;

use epichord::prelude::*;

fn main() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let (Some(text), Some(output)) = (arguments.next(), arguments.next()) else {
        eprintln!("usage: speak <text> <out.wav> [voice]");
        std::process::exit(2);
    };

    let mut builder = Engine::builder().no_speech_to_text();
    for folder in std::env::var_os("EPICHORD_HF_HUB").iter().flat_map(std::env::split_paths) {
        builder = builder.search_path(folder);
    }
    let engine = builder.build()?;
    let info = engine.text_to_speech_info().expect("a text-to-speech model");
    eprintln!("{} ({} voices, default {})", info.model, info.voices.len(), info.default_voice);

    let mut options = SpeakOptions::new();
    if let Some(voice) = arguments.next() {
        options = options.voice(voice);
    }

    let start = Instant::now();
    let mut clip = Samples::new(Vec::new(), info.sample_rate);
    for (index, phrase) in engine.speak_stream(&text, options).enumerate() {
        let phrase = phrase?;
        eprintln!(
            "phrase {} ready after {:.0} ms ({:.2} s of audio)",
            index + 1,
            start.elapsed().as_secs_f64() * 1e3,
            phrase.duration()
        );
        clip.values.extend_from_slice(&phrase.values);
    }
    clip.write_wav(&output)?;
    eprintln!("wrote {:.1} s to {output} in {:.2} s", clip.duration(), start.elapsed().as_secs_f64());
    Ok(())
}
