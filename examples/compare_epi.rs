//! Replay the pinned Epi speech workload and report per-pass timings.
use std::path::PathBuf;
use std::time::Instant;

use epichord::prelude::*;
use serde_json::json;

fn clip(index: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(format!("tests/fixtures/clip{index}.f32"))?;
    let (frames, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    Ok(frames.iter().copied().map(f32::from_le_bytes).collect())
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let root = PathBuf::from(args.next().expect("expected Epi voice directory"));
    let count: usize = args.next().expect("expected iteration count").to_str().unwrap().parse().unwrap();
    let short = Samples::new(clip(0)?, 24000);
    let long: Vec<_> = clip(2)?.into_iter().flat_map(|v| [v, v]).collect();
    let start = Instant::now();
    let config = epichord::EngineConfig::from_json(include_str!("../assets/epi.json"))?;
    let engine = EngineBuilder::from_config(&config)?
        .search_defaults(false)
        .search_path(root.join("huggingface/hub"))
        .build()?;
    let setup = ms(start);
    let options = TranscribeOptions::new().language("en");
    let mut rows = Vec::new();
    for _ in 0..count + 2 {
        let t = Instant::now();
        let audio =
            engine.speak("Please open my notes and find the summary.", SpeakOptions::new().voice("af_heart")).wait()?;
        let speak = ms(t);
        assert!(audio.rate == 24000 && audio.level() > 0.001 && audio.values.iter().all(|v| v.is_finite()));
        let input = short.clone();
        let t = Instant::now();
        let answer = engine.transcribe(input, options.clone()).wait()?.text;
        let recognize = ms(t);
        let mut previews = Vec::new();
        let mut drafts = Vec::new();
        let mut session = engine.transcription(options.clone()).sample_rate(48000);
        let mut offset = 0;
        for end in (24000..long.len()).step_by(13440) {
            session.push(&long[offset..end]);
            offset = end;
            let t = Instant::now();
            let draft = session.preview().wait()?.text;
            previews.push(ms(t));
            drafts.push(draft);
        }
        session.push(&long[offset..]);
        let t = Instant::now();
        let final_text = session.finish().wait()?.text;
        let finish = ms(t);
        let input = Samples::new(long.clone(), 48000);
        let t = Instant::now();
        let fresh_text = engine.transcribe(input, options.clone()).wait()?.text;
        let fresh = ms(t);
        rows.push(json!({
            "speak": speak, "recognize": recognize, "samples": audio.values.len(), "answer": answer,
            "previews": previews, "drafts": drafts, "finish": finish, "finalText": final_text,
            "fresh": fresh, "freshText": fresh_text
        }));
    }
    println!("{}", json!({"setup": setup, "peak": epichord::peak_memory(), "rows": rows}));
    Ok(())
}
