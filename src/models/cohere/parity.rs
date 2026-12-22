//! MLX tests of every checkpoint flavor.
//!
//! The MLX 8-bit Nano must reproduce the token ids and rolling previews the original C++ engine
//! (`libEpiVoice`) recorded in `tests/fixtures/native.json`. The originals are compared with the
//! CPU outputs of the Transformers reference in `tests/fixtures/cohere/reference.json` (see
//! `tests/fixtures/cohere/generate.py`). They need the snapshots, found through
//! `EPICHORD_HF_HUB` (`:`-separated hub folders) or `~/.cache/huggingface/hub`, and MLX:
//!
//! ```sh
//! EPICHORD_HF_HUB=~/.cache/huggingface/hub cargo test --offline cohere::parity -- --ignored
//! ```

use std::path::PathBuf;

use serde::Deserialize;
use serde_json::Value;

use super::graph::{Model, Request};
use super::testing::{FULL, MLX_NANO, NANO, snapshot};
use super::{Cohere, checkpoint};
use crate::audio::Samples;
use crate::models::{LoadOptions, SpeechToText, SttKind, SttRequest};
use crate::runtime::CancelToken;
use crate::runtime::mlx::{on_device, setup};
use crate::types::{TranscribeOptions, Transcript};

#[derive(Deserialize)]
struct Golden {
    prompt: Vec<i32>,
    clips: Vec<Clip>,
    rolling: Rolling,
}

#[derive(Deserialize)]
struct Clip {
    text: String,
    file: String,
    samples: usize,
    tokens_24k: Vec<i32>,
    text_24k: String,
    tokens_48k: Vec<i32>,
    tokens_draft: Vec<i32>,
}

#[derive(Deserialize)]
struct Rolling {
    clip: usize,
    steps: Vec<Step>,
}

#[derive(Deserialize)]
struct Step {
    samples: usize,
    text: String,
    cursor_offset: Option<usize>,
}

fn golden() -> Golden {
    serde_json::from_str(include_str!("../../../tests/fixtures/native.json")).expect("native.json")
}

fn reference() -> Value {
    serde_json::from_str(include_str!("../../../tests/fixtures/cohere/reference.json")).expect("reference.json")
}

fn pcm(file: &str) -> Vec<f32> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(file);
    let bytes = std::fs::read(path).expect("clip");
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// Run `test` on this thread with a private device stream, like a worker does.
fn on_worker(test: impl FnOnce()) {
    let mut test = Some(test);
    on_device(&mut || {
        if let Some(test) = test.take() {
            test();
        }
    });
}

fn open(repo: &str, quantize: Option<u8>) -> Cohere {
    let dir = snapshot(repo).unwrap_or_else(|| panic!("missing {repo}; set EPICHORD_HF_HUB"));
    Cohere::inspect(&dir, &LoadOptions { quantize, roots: super::testing::hubs(), ..Default::default() }).unwrap().1
}

fn request(audio: Vec<f32>, options: TranscribeOptions, kind: SttKind, draft: Option<String>) -> SttRequest {
    SttRequest {
        audio: Samples { values: audio, rate: 24_000 },
        options,
        kind,
        preview_start: matches!(kind, SttKind::Preview { .. }).then_some(0),
        draft,
    }
}

fn final_of(cohere: &mut Cohere, file: &str, options: TranscribeOptions) -> Transcript {
    cohere.transcribe(&request(pcm(file), options, SttKind::Final, None), &CancelToken::default()).unwrap()
}

/// Transcripts compared without case and punctuation.
fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| w.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_lowercase())
        .filter(|w| !w.is_empty())
        .collect()
}

/// Compare word timings with the reference's, within `tolerance` seconds.
fn check_words(got: &Transcript, clip: &Value, tolerance: f64) {
    let want = clip["words"].as_array().unwrap();
    assert_eq!(got.words.len(), want.len(), "{}", got.text);
    for (word, expected) in got.words.iter().zip(want) {
        assert_eq!(word.text, expected[0].as_str().unwrap());
        let (start, end) = (expected[1].as_f64().unwrap(), expected[2].as_f64().unwrap());
        assert!(
            (word.start - start).abs() <= tolerance && (word.end - end).abs() <= tolerance,
            "{word:?} vs {start}..{end}"
        );
        assert!(word.start < word.end);
    }
}

#[test]
#[ignore = "needs model files and MLX"]
fn nano_produces_the_reference_tokens() {
    check_nano_tokens(false, false);
}

#[cfg(not(feature = "metal"))]
#[test]
#[ignore = "needs model files and MLX"]
fn unpacked_nano_produces_the_reference_tokens() {
    check_nano_tokens(true, false);
    check_nano_tokens(false, true);
    check_nano_tokens(true, true);
}

fn check_nano_tokens(cpu_unpack_encoder: bool, cpu_unpack_decoder: bool) {
    on_worker(|| {
        let golden = golden();
        let cohere = open(MLX_NANO, None);
        setup().unwrap();
        let files = checkpoint::files(&snapshot(MLX_NANO).unwrap().path).unwrap();
        let mut model = Model::load(&files, &cohere.config, None, cpu_unpack_encoder, cpu_unpack_decoder).unwrap();
        let job = CancelToken::default();
        let mut run = |pcm: &[f32], rate: u32, proposal: &[i32]| {
            let ids = [golden.prompt.as_slice(), proposal].concat();
            let request =
                Request { pcm, rate, ids: &ids, prompt: 6, partial: false, previous: 0, keep: 0, align: false };
            model.recognize(&job, &request).unwrap().tokens
        };
        for clip in &golden.clips {
            let audio = pcm(&clip.file);
            assert_eq!(audio.len(), clip.samples);
            assert_eq!(run(&audio, 24_000, &[]), clip.tokens_24k, "24 kHz {}", clip.text);
            let doubled: Vec<f32> = audio.iter().flat_map(|&v| [v, v]).collect();
            assert_eq!(run(&doubled, 48_000, &[]), clip.tokens_48k, "48 kHz {}", clip.text);
            assert_eq!(run(&audio, 24_000, &clip.tokens_24k), clip.tokens_draft, "draft {}", clip.text);
        }
    });
}

#[test]
#[ignore = "needs model files and MLX"]
fn rolling_previews_follow_the_reference() {
    on_worker(|| {
        let golden = golden();
        let mut cohere = open(MLX_NANO, None);
        let job = CancelToken::default();
        let english = || TranscribeOptions::new().language("en");
        let long = pcm(&golden.clips[golden.rolling.clip].file);
        let mut draft = None;
        for step in &golden.rolling.steps {
            let kind = SttKind::Preview { utterance: 1 };
            let preview = cohere
                .transcribe(&request(long[..step.samples].to_vec(), english(), kind, draft.clone()), &job)
                .unwrap();
            assert_eq!(preview.text, step.text, "at {} samples", step.samples);
            let offset = cohere.history.as_ref().map(|h| h.offset);
            assert_eq!(offset, step.cursor_offset, "cursor at {}", step.samples);
            assert!(preview.preview);
            draft = Some(preview.text);
        }
        // A final with the last preview as draft equals a fresh final.
        let verified = cohere.transcribe(&request(long.clone(), english(), SttKind::Final, draft.clone()), &job);
        let fresh = cohere.transcribe(&request(long, english(), SttKind::Final, None), &job);
        assert_eq!(verified.unwrap().text, fresh.unwrap().text);
        // Another utterance must not reuse the cache.
        let first = &golden.clips[0];
        let stale = request(pcm(&first.file), english(), SttKind::Preview { utterance: 2 }, draft);
        assert_eq!(cohere.transcribe(&stale, &job).unwrap().text, first.text_24k);
    });
}

#[test]
#[ignore = "needs model files and MLX"]
fn quantized_nano_times_words_and_detects_language() {
    on_worker(|| {
        let reference = reference();
        let mut cohere = open(MLX_NANO, None);
        for clip in reference["clips"].as_array().unwrap() {
            let mut options = TranscribeOptions::new().timestamps();
            if let Some(language) = clip["language"].as_str() {
                options = options.language(language);
            }
            if clip["mode"] == "clean" {
                options = options.clean();
            }
            let got = final_of(&mut cohere, clip["file"].as_str().unwrap(), options);
            assert_eq!(words(&got.text), words(clip["text"].as_str().unwrap()));
            if got.text == clip["text"].as_str().unwrap() {
                check_words(&got, clip, 0.1);
            }
        }
    });
}

#[test]
#[ignore = "needs model files and MLX"]
fn original_nano_matches_the_transformers_reference() {
    on_worker(|| {
        let reference = reference();
        for quantize in [None, Some(8)] {
            let mut cohere = open(NANO, quantize);
            for clip in reference["clips"].as_array().unwrap() {
                let mut options = TranscribeOptions::new().timestamps();
                if let Some(language) = clip["language"].as_str() {
                    options = options.language(language);
                }
                if clip["mode"] == "clean" {
                    options = options.clean();
                }
                let got = final_of(&mut cohere, clip["file"].as_str().unwrap(), options);
                let text = clip["text"].as_str().unwrap();
                if quantize.is_none() {
                    // BF16 against the float32 reference: same words, timings within a frame or two.
                    assert_eq!(got.text, text, "{quantize:?}");
                    check_words(&got, clip, 0.03);
                } else {
                    assert_eq!(words(&got.text), words(text), "{quantize:?}");
                }
            }
        }
    });
}

#[test]
#[ignore = "needs model files and MLX"]
fn full_model_runs_with_the_plain_rotary_path() {
    on_worker(|| {
        let golden = golden();
        for quantize in [None, Some(4)] {
            let mut cohere = open(FULL, quantize);
            for clip in &golden.clips {
                let got = final_of(&mut cohere, &clip.file, TranscribeOptions::new().language("en").timestamps());
                assert_eq!(words(&got.text), words(&clip.text_24k), "{quantize:?}");
                assert_eq!(got.words.len(), words(&got.text).len());
            }
            // Previews of the full model reuse the cache too.
            let job = CancelToken::default();
            let long = pcm(&golden.clips[2].file);
            let mut last = String::new();
            for end in [48_000, 96_000, 144_000, long.len()] {
                let kind = SttKind::Preview { utterance: 7 };
                let draft = Some(last.clone());
                last = cohere
                    .transcribe(&request(long[..end].to_vec(), TranscribeOptions::new(), kind, draft), &job)
                    .unwrap()
                    .text;
            }
            assert_eq!(words(&last), words(&golden.clips[2].text_24k));
        }
    });
}
