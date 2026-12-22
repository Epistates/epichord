//! End-to-end check of the engine on real models, with synthetic audio: no
//! microphone, playback or network.
//!
//! ```sh
//! cargo run --release --example verify -- [--epi] [model folder or hub cache…]
//! ```
//!
//! Pass --epi to select Epi’s two pinned checkpoint revisions.
//! Models are found in the Hugging Face caches, in the folders given as
//! arguments and in those listed in `EPICHORD_HF_HUB` (separated by `:`).
//! Covers: round trips, every voice, clean mode, word timestamps, streaming
//! synthesis, live previews, long-form audio beyond the model's limit,
//! concurrency, cancellation and preemption, and validation errors.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use epichord::prelude::*;

const WORDS: &str = "Please open my notes and find the summary.";
const LONG_TEXT: &str = "Please open the blue folder. No, I meant the red one. Rename it to February and tell me what you see. And then stop.";

fn require(success: bool, message: &str) -> Result<()> {
    if success { Ok(()) } else { Err(Error::Invalid(format!("check failed: {message}"))) }
}

fn measure<T>(work: impl FnOnce() -> Result<T>) -> Result<(T, f64)> {
    let start = Instant::now();
    let value = work()?;
    Ok((value, start.elapsed().as_secs_f64() * 1000.0))
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
}

fn heard(engine: &Engine, clip: &Samples) -> Result<String> {
    Ok(engine.transcribe(clip.clone(), TranscribeOptions::new()).wait()?.text)
}

// Replay the last preview boundary independently of the rolling test.
// A fresh transcription clears the cached draft, so alternate whole
// requests and keep the preview immediately before its own final.
fn compare_finals(engine: &Engine, clip: &Samples, split: usize, expected: &str) -> Result<()> {
    const PAIRS: usize = 8;
    let mut live = [0.0; PAIRS];
    let mut fresh = [0.0; PAIRS];
    for i in 0..PAIRS {
        for use_preview in [i % 2 == 0, i % 2 != 0] {
            let (text, ms) = if use_preview {
                let mut session = engine.transcription(TranscribeOptions::new()).sample_rate(clip.rate);
                session.push(&clip.values[..split]);
                let preview = session.preview().wait()?;
                require(!preview.text.is_empty(), "nonempty draft before final")?;
                session.push(&clip.values[split..]);
                measure(|| session.finish().wait().map(|t| t.text))?
            } else {
                measure(|| heard(engine, clip))?
            };
            require(text == expected, "paired finals agree")?;
            if use_preview {
                live[i] = ms;
            } else {
                fresh[i] = ms;
            }
        }
    }
    let mut saved: [f64; PAIRS] = std::array::from_fn(|i| fresh[i] - live[i]);
    let wins = saved.iter().filter(|&&ms| ms > 0.0).count();
    println!(
        "Finals after one preview vs fresh, median {:.1} vs {:.1} ms, paired saving {:.1} ms, faster in {wins}/{PAIRS} pairs",
        median(&mut live),
        median(&mut fresh),
        median(&mut saved)
    );
    Ok(())
}

// Feed a fixed utterance at microphone cadence. Measure the delay after
// endpoint confirmation separately from the intentional silence interval.
fn conversation(engine: &Engine) -> Result<()> {
    let pcm = include_bytes!("../tests/fixtures/clip0.f32");
    let mut input: Vec<f32> = pcm.as_chunks::<4>().0.iter().flat_map(|v| [f32::from_le_bytes(*v); 2]).collect();
    input.extend(std::iter::repeat_n(0.0, 48_000));
    let mut live = engine.live_transcription(48_000, TranscribeOptions::new().language("en"))?;
    live.set_threshold_db(Some(-52.0))?;
    let start = Instant::now();
    let mut previews = 0;
    let mut prepared = false;
    for (i, block) in input.chunks(480).enumerate() {
        std::thread::sleep(Duration::from_millis(10 * (i as u64 + 1)).saturating_sub(start.elapsed()));
        let previous = live.active();
        let tick = Instant::now();
        live.push(block, true)?;
        prepared |= live.preparing();
        if previous && !live.active() {
            require(live.pending_finals() == 1, "automatic endpoint")?;
            loop {
                if let Some(result) = live.poll() {
                    let transcript = result?;
                    let ms = tick.elapsed().as_secs_f64() * 1000.0;
                    require(!transcript.preview && transcript.text == WORDS, "automatic final transcript")?;
                    println!(
                        "Live turn at 48 kHz, {previews} previews, preparation attempted {prepared}, final {ms:.2} ms after confirmation"
                    );
                    return Ok(());
                }
                require(tick.elapsed() < Duration::from_secs(30), "live final deadline")?;
                std::thread::sleep(Duration::from_micros(200));
            }
        }
        if let Some(result) = live.poll() {
            require(result?.preview, "no early final")?;
            previews += 1;
        }
    }
    Err(Error::Invalid("no live endpoint".into()))
}

fn main() -> Result<()> {
    let from_environment =
        std::env::var_os("EPICHORD_HF_HUB").into_iter().flat_map(|v| std::env::split_paths(&v).collect::<Vec<_>>());
    let mut args = std::env::args_os().skip(1).peekable();
    let epi = args.next_if(|arg| arg == "--epi").is_some();
    let profile = args.next_if(|arg| arg == "--profile").is_some();
    let mut encoder = false;
    let mut decoder = false;
    let mut builder = if epi {
        let config = epichord::EngineConfig::from_json(include_str!("../assets/epi.json"))?;
        EngineBuilder::from_config(&config)?
    } else {
        Engine::builder()
    };
    let folders = args.filter_map(|arg| {
        if arg == "--cpu-unpack-encoder" {
            encoder = true;
        } else if arg == "--cpu-unpack-decoder" {
            decoder = true;
        } else {
            return Some(PathBuf::from(arg));
        }
        None
    });
    for folder in folders.chain(from_environment) {
        builder = builder.search_path(folder);
    }
    let engine = builder.cpu_unpack_encoder(encoder).cpu_unpack_decoder(decoder).build()?;
    let (Some(stt), Some(tts)) = (engine.speech_to_text_info(), engine.text_to_speech_info()) else {
        return Err(Error::Invalid("verify needs both a speech-to-text and a text-to-speech model".into()));
    };
    println!(
        "speech-to-text {} [{}], {} s default window, {} s limit, timestamps {}",
        stt.model,
        stt.architecture,
        stt.window_seconds(&TranscribeOptions::new()),
        stt.max_seconds,
        stt.timestamps
    );
    println!(
        "text-to-speech {} [{}], {} voices at {} Hz",
        tts.model,
        tts.architecture,
        tts.voices.len(),
        tts.sample_rate
    );
    let voice = tts.default_voice.clone();
    let speak = |text: &str| engine.speak(text, SpeakOptions::new().voice(voice.clone()));

    // Round trips, cold and warm.
    let (clip, first_voice) = measure(|| speak(WORDS).wait())?;
    let (answer, first_text) = measure(|| heard(&engine, &clip))?;
    println!("Cold: speak {first_voice:.1} ms, transcribe {first_text:.1} ms, “{answer}”");
    require(answer.to_lowercase().contains("open my notes"), "initial round trip")?;

    let (mut speaking, mut hearing) = (Vec::new(), Vec::new());
    for _ in 0..12 {
        let (audio, tts_ms) = measure(|| speak(WORDS).wait())?;
        let (result, stt_ms) = measure(|| heard(&engine, &audio))?;
        require(result.to_lowercase().contains("find the summary"), "warmed round trip")?;
        speaking.push(tts_ms);
        hearing.push(stt_ms);
    }
    let speak_ms = median(&mut speaking);
    let asr = median(&mut hearing);
    let audio_ms = clip.duration() * 1000.0;
    println!("Warm median over 12 runs on {audio_ms:.0} ms of speech");
    println!(
        "  Speak {speak_ms:.1} ms (RTF {:.3}), transcribe {asr:.1} ms (RTF {:.3})",
        speak_ms / audio_ms,
        asr / audio_ms
    );
    // The median calculation sorts the samples, so the endpoints show
    // how much the individual calls varied during this run.
    println!(
        "  Warm range in ms, speak {:.1}–{:.1}, transcribe {:.1}–{:.1}",
        speaking[0],
        speaking[speaking.len() - 1],
        hearing[0],
        hearing[hearing.len() - 1]
    );

    if profile {
        println!("Peak MLX memory {} MiB", epichord::peak_memory() / 1_048_576);
        return Ok(());
    }

    if epi {
        conversation(&engine)?;
    }

    // Every voice.
    for voice in &tts.voices {
        let audio = engine.speak(WORDS, SpeakOptions::new().voice(&voice.id)).wait()?;
        let text = heard(&engine, &audio)?;
        require(audio.level() > 0.001 && !text.is_empty(), &format!("output for {}", voice.id))?;
        if !text.to_lowercase().contains("open my notes") {
            println!("  {} → {text}", voice.id);
        }
    }
    println!("Exercised {} voices", tts.voices.len());

    for text in [
        "Ready when you are.",
        "Stop.",
        "Change the title to September. Oh, I mean October.",
        "Every weekday at 9:05 AM, remind me to check the calendar.",
        "Cancel the action and read the next two items.",
    ] {
        let result = heard(&engine, &speak(text).wait()?)?;
        println!("  {text} → {result}");
        require(!result.is_empty(), "missing transcript")?;
    }

    // Clean mode, language, timestamps.
    let clean = engine.transcribe(clip.clone(), TranscribeOptions::new().clean().language("en")).wait()?;
    require(clean.text.to_lowercase().contains("open my notes"), "clean transcription")?;
    println!("Clean: {}", clean.text);
    if stt.timestamps {
        let timed = engine.transcribe(clip.clone(), TranscribeOptions::new().timestamps()).wait()?;
        let ordered = timed.words.windows(2).all(|pair| pair[0].start <= pair[1].start);
        let inside = timed.words.iter().all(|w| w.start >= 0.0 && w.end >= w.start && w.end <= clip.duration() + 0.5);
        require(!timed.words.is_empty() && ordered && inside, "word timestamps")?;
        println!(
            "Timestamps: {} words, last ends at {:.2} s of {:.2} s",
            timed.words.len(),
            timed.words.last().map_or(0.0, |w| w.end),
            clip.duration()
        );
    }

    // Streaming synthesis: the first phrase must arrive before the last.
    let started = Instant::now();
    let mut stream = engine.speak_stream(LONG_TEXT, SpeakOptions::new().voice(voice.clone()));
    let first = stream.next().ok_or(Error::Invalid("empty stream".into()))??;
    let first_after = started.elapsed();
    let mut phrases = vec![first];
    for phrase in stream {
        phrases.push(phrase?);
    }
    let total = started.elapsed();
    let whole = speak(LONG_TEXT).wait()?;
    let streamed: usize = phrases.iter().map(|phrase| phrase.values.len()).sum();
    println!("Stream: {} phrases, first after {first_after:?} of {total:?}", phrases.len());
    require(phrases.len() > 1 && first_after < total, "first phrase before the last")?;
    require(streamed.abs_diff(whole.values.len()) * 100 <= whole.values.len(), "stream matches the whole clip")?;
    let long = whole;

    // Live previews through a session, then the verified final.
    let mut session = engine.transcription(TranscribeOptions::new()).sample_rate(long.rate);
    let (mut latencies, mut preview_text, mut pushed) = (Vec::new(), String::new(), 0);
    for end in (12_000..long.values.len()).step_by(6_720) {
        session.push(&long.values[pushed..end]);
        pushed = end;
        let begun = Instant::now();
        match session.preview().wait() {
            Ok(preview) => {
                require(preview.preview, "previews are marked")?;
                if end > 96_000 {
                    latencies.push(begun.elapsed().as_secs_f64() * 1000.0);
                }
                preview_text = preview.text;
            }
            Err(error) if error.is_cancelled() => {}
            Err(error) => return Err(error),
        }
    }
    session.push(&long.values[pushed..]);
    require(!latencies.is_empty() && !preview_text.is_empty(), "previews advanced")?;
    let (final_text, verified) = measure(|| session.finish().wait().map(|t| t.text))?;
    let (fresh, serial) = measure(|| heard(&engine, &long))?;
    println!(
        "Previews: median {:.1} ms; final {verified:.1} ms vs {serial:.1} ms from scratch: {final_text}",
        median(&mut latencies)
    );
    require(final_text == fresh && fresh.to_lowercase().contains("red"), "final unchanged by previews")?;
    require(session.is_empty(), "finish starts a new utterance")?;
    if epi {
        compare_finals(&engine, &long, pushed, &fresh)?;
    }

    // Audio longer than the model accepts is split, transcribed and joined.
    let copies = ((stt.max_seconds * 2.2 / long.duration()).ceil() as usize + 1).max(13);
    let mut marathon = Samples::new(Vec::new(), long.rate);
    for _ in 0..copies {
        marathon.values.extend_from_slice(&long.values);
    }
    require(marathon.duration() > stt.max_seconds * 2.0, "long clip is long enough")?;
    // Start on the first window boundary and exercise both a rollover and
    // the next incremental update. The full final is checked separately.
    let mut live = engine.transcription(TranscribeOptions::new()).sample_rate(long.rate);
    let window = (stt.window_seconds(&TranscribeOptions::new()) * f64::from(long.rate)) as usize;
    let step = long.rate as usize / 2;
    live.push(&marathon.values[..window]);
    live.preview().wait()?;
    let mut rollover = Vec::new();
    for block in marathon.values[window..window + step * 2].chunks(step) {
        live.push(block);
        let (update, elapsed) = measure(|| live.preview().wait())?;
        require(update.preview && !update.text.is_empty(), "preview across window boundary")?;
        rollover.push(elapsed);
    }
    println!("Window rollover {:.1} ms, next preview {:.1} ms", rollover[0], rollover[1]);
    live.reset();

    let options = if stt.timestamps { TranscribeOptions::new().timestamps() } else { TranscribeOptions::new() };
    let (long_form, took) = measure(|| engine.transcribe(marathon.clone(), options).wait())?;
    let mentions = long_form.text.to_lowercase().matches("february").count();
    println!(
        "Long-form: {:.0} s of audio in {took:.0} ms, “february” heard {mentions} of {copies} times",
        marathon.duration()
    );
    require(mentions * 2 >= copies, "long-form transcript covers the whole clip")?;
    if epi {
        require(mentions <= copies, "Nano inserted extra repetitions in long-form audio")?;
    }
    let mut continuous = engine.continuous_transcription(marathon.rate, TranscribeOptions::new().language("en"))?;
    let mut streamed_mentions = 0;
    let mut buffered = 0;
    for block in marathon.values.chunks((marathon.rate as usize / 4).min(continuous.window_samples())) {
        continuous.push(block)?;
        buffered = buffered.max(continuous.buffered_samples());
        while let Some(segment) = continuous.next_segment() {
            streamed_mentions += segment.wait()?.text.to_lowercase().matches("february").count();
        }
    }
    streamed_mentions += continuous.finish().wait()?.text.to_lowercase().matches("february").count();
    println!("Continuous: {streamed_mentions} of {copies} mentions, peak {buffered} buffered source samples");
    require(streamed_mentions * 2 >= copies && (!epi || streamed_mentions <= copies), "continuous coverage")?;
    if stt.timestamps {
        let last = long_form.words.last().ok_or(Error::Invalid("no timestamps".into()))?;
        require(
            last.end > marathon.duration() * 0.8 && last.end < marathon.duration() + 1.0,
            "long-form timestamps span the clip",
        )?;
        let mut sparse = clip.clone();
        sparse.values.resize(sparse.len() + window, 0.0);
        let next = sparse.duration();
        sparse.values.extend_from_slice(&clip.values);
        let timed = engine.transcribe(sparse, TranscribeOptions::new().timestamps()).wait()?;
        require(timed.text.to_lowercase().matches("open my notes").count() == 2, "commands around silence")?;
        require(timed.words.last().is_some_and(|word| word.start >= next), "timestamps after a long mute")?;
    }

    // The same clip at another sample rate.
    let low = marathon.range(0..long.values.len()).resample(16_000);
    require(heard(&engine, &low)?.to_lowercase().contains("red"), "resampled input")?;

    // Different models run concurrently.
    let speech = speak(WORDS);
    let simultaneous = heard(&engine, &long)?;
    require(simultaneous == fresh && !speech.wait()?.values.is_empty(), "concurrent requests")?;

    // Cancellation, preemption, timeouts.
    let slow = speak(&format!("{LONG_TEXT} {LONG_TEXT}"));
    std::thread::sleep(Duration::from_millis(12));
    let cancelled = Instant::now();
    slow.cancel();
    require(matches!(slow.wait(), Err(Error::Cancelled)), "cancelled speech is not returned")?;
    println!("Interrupted after {:?}", cancelled.elapsed());

    let mut live = engine.transcription(TranscribeOptions::new()).sample_rate(long.rate);
    live.push(&long.values);
    let preview = live.preview();
    std::thread::sleep(Duration::from_millis(1));
    let resumed = heard(&engine, &clip)?;
    require(matches!(preview.wait(), Err(Error::Cancelled)), "a final preempts a preview")?;
    require(resumed == answer && !speak("Stop.").wait()?.values.is_empty(), "resumed after interruption")?;

    let mut pending = speak(LONG_TEXT);
    require(pending.wait_timeout(Duration::from_millis(1)).is_none(), "wait_timeout does not consume")?;
    require(pending.wait()?.values.len() > 1000, "speech after a timeout")?;

    // Validation happens before anything is queued.
    require(
        matches!(engine.speak("Hi.", SpeakOptions::new().voice("xx_nobody")).wait(), Err(Error::UnknownVoice { .. })),
        "unknown voice",
    )?;
    require(matches!(engine.speak("  ", SpeakOptions::new()).wait(), Err(Error::UnsupportedText(_))), "empty text")?;
    let bad_language = engine.transcribe(clip.clone(), TranscribeOptions::new().language("xx")).wait();
    require(matches!(bad_language, Err(Error::UnsupportedLanguage { .. })), "unknown language")?;

    println!("Passed. Peak MLX memory {} MiB", epichord::peak_memory() / 1_048_576);
    Ok(())
}
