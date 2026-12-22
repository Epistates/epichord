//! Measure live preview latency across a window rollover on a local WAV.
//! Run in release mode with EPICHORD_HF_HUB pointing to the pinned Nano model.

use std::time::Instant;

use epichord::prelude::*;

fn main() -> Result<()> {
    let path = std::env::args_os().nth(1).ok_or_else(|| Error::Invalid("expected a WAV file".into()))?;
    let clip = Samples::read_wav(path)?;
    let mut config = epichord::EngineConfig::from_json(include_str!("../assets/epi.json"))?;
    config.cpu_unpack_encoder = std::env::args_os().skip(2).any(|arg| arg == "--cpu-unpack-encoder");
    config.cpu_unpack_decoder = std::env::args_os().skip(2).any(|arg| arg == "--cpu-unpack-decoder");
    let mut builder = EngineBuilder::from_config(&config)?.no_text_to_speech();
    if let Some(paths) = std::env::var_os("EPICHORD_HF_HUB") {
        for path in std::env::split_paths(&paths) {
            builder = builder.search_path(path);
        }
    }
    let engine = builder.build()?;
    let options = TranscribeOptions::new();
    let window = engine.speech_to_text_info().unwrap().window_seconds(&options);
    let mut session = engine.transcription(options).sample_rate(clip.rate);
    let rate = clip.rate as usize;
    let warm = ((window - 2.0) * rate as f64) as usize;
    if clip.duration() <= window {
        return Err(Error::Invalid(format!("expected more than {window} seconds of audio")));
    }
    session.push(&clip.values[..warm]);
    session.preview().wait()?;
    let mut timings = Vec::new();
    for block in clip.values[warm..].chunks((rate / 2).max(1)) {
        session.push(block);
        let start = Instant::now();
        let result = session.preview().wait()?;
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        if session.duration() > window {
            timings.push(ms);
        }
        println!("{:.2} s   {ms:.1} ms   {}", session.duration(), result.text);
    }
    timings.sort_by(f64::total_cmp);
    let n = timings.len();
    println!(
        "{n} previews past {window} s, median {:.1} ms, p95 {:.1} ms",
        (timings[(n - 1) / 2] + timings[n / 2]) / 2.0,
        timings[(95 * n).div_ceil(100) - 1]
    );
    println!("Peak MLX memory {} MiB", epichord::peak_memory() / 1_048_576);
    Ok(())
}
