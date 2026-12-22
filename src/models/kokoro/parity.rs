//! Tests against the real checkpoints.
//!
//! They look for Hugging Face snapshots (`models--{org}--{name}/snapshots/*`)
//! in the hub folders listed in `EPICHORD_HF_HUB` (separated by `:`), then in
//! the usual caches:
//!
//! ```sh
//! EPICHORD_HF_HUB=~/.cache/huggingface/hub cargo test --offline --lib kokoro -- --ignored
//! ```
//!
//! Use the mlx feature alone to run without Metal. The default build also
//! exercises the custom Metal kernels.
//! `tests/fixtures/native.json` holds the sample counts that the original C++
//! engine (`libEpiVoice`) produced for the same phonemes.

use std::path::PathBuf;

use mlx_rs::ops::array_eq;
use mlx_rs::transforms::eval;
use mlx_rs::{Array, Stream, with_stream};
use serde::Deserialize;

use super::checkpoint::{self, Format};
use super::config::Config;
use super::graph::{Backend, Kokoro};
use super::{load_model, open, torch, voices};
use crate::audio::Samples;
use crate::hub;
use crate::models::{LoadOptions, TextToSpeech};
use crate::runtime::CancelToken;
use crate::runtime::mlx::on_device;
use crate::text::english::English;
use crate::types::{Architecture, ModelDir, SpeakOptions};

const MLX: &str = "mlx-community/Kokoro-82M-bf16";
const TORCH: &str = "hexgrad/Kokoro-82M";

/// The snapshot of `repo`, searching `EPICHORD_HF_HUB` first.
fn model_dir(repo: &str) -> ModelDir {
    let extra = std::env::var("EPICHORD_HF_HUB").unwrap_or_default();
    let search = extra.split(':').filter(|s| !s.is_empty()).fold(hub::Search::new(), |search, root| search.path(root));
    let dir = search.resolve(repo).unwrap_or_else(|e| panic!("{e}; set EPICHORD_HF_HUB to its hub folder"));
    assert_eq!(dir.architecture, Architecture::Kokoro);
    dir
}

fn snapshot(repo: &str) -> PathBuf {
    model_dir(repo).path
}

#[derive(Deserialize)]
struct Golden {
    clips: Vec<Clip>,
}

#[derive(Deserialize)]
struct Clip {
    text: String,
    samples: usize,
}

#[derive(Deserialize)]
struct Entry {
    text: String,
    region: String,
    phrases: Option<Vec<Phrase>>,
}

#[derive(Deserialize)]
struct Phrase {
    ids: Vec<i32>,
    length: usize,
}

/// The reference phrases: phoneme ids from the Swift phonemizer and the
/// number of samples the C++ engine produced for each.
fn references() -> Vec<(Phrase, usize, String)> {
    let golden: Golden = serde_json::from_str(include_str!("../../../tests/fixtures/native.json")).unwrap();
    let mut english: Vec<Entry> = serde_json::from_str(include_str!("../../../tests/fixtures/english.json")).unwrap();
    golden
        .clips
        .iter()
        .map(|clip| {
            let entry = english.iter_mut().find(|e| e.region == "us" && e.text == clip.text).expect("phrase");
            let phrase = entry.phrases.take().expect("phrases").swap_remove(0);
            (phrase, clip.samples, clip.text.clone())
        })
        .collect()
}

/// Load the MLX release for `backend`.
fn mlx_model(backend: Backend) -> (Kokoro, Array) {
    let dir = snapshot(MLX);
    let config = Config::read(&dir).unwrap();
    let model = load_model(&dir.join("kokoro-v1_0.safetensors"), Format::Safetensors, config, backend).unwrap();
    let pack = voices::load(&dir.join("voices/af_heart.safetensors"), 128).unwrap();
    (model, pack)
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

fn check_reference_lengths(model: &Kokoro, pack: &Array) {
    for (phrase, samples, text) in references() {
        let audio = model.synthesize(&CancelToken::default(), &phrase.ids, phrase.length, pack, 1.0).unwrap();
        assert_eq!(audio.len(), samples, "{text}");
        let clip = Samples { values: audio, rate: 24_000 };
        assert!(clip.values.iter().all(|v| v.is_finite()));
        assert!(clip.level() > 0.01, "{text}");
    }
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "needs model files and a GPU"]
fn kokoro_produces_the_reference_number_of_samples() {
    on_worker(|| {
        let (model, pack) = mlx_model(Backend::Metal);
        assert!(model.uses_kernels());
        check_reference_lengths(&model, &pack);
    });
}

#[test]
#[ignore = "needs model files and MLX"]
fn plain_graph_produces_the_reference_number_of_samples_on_the_cpu() {
    with_stream(&Stream::cpu(), || {
        let (model, pack) = mlx_model(Backend::Cpu);
        assert!(!model.uses_kernels());
        check_reference_lengths(&model, &pack);
    });
}

fn compare_with_plain(backend: Backend) {
    let (fast, pack) = mlx_model(backend);
    let (plain, _) = mlx_model(Backend::Plain);
    let job = CancelToken::default();
    for (phrase, samples, text) in references() {
        mlx_rs::random::seed(7).unwrap();
        let a = fast.synthesize(&job, &phrase.ids, phrase.length, &pack, 1.0).unwrap();
        mlx_rs::random::seed(7).unwrap();
        let b = plain.synthesize(&job, &phrase.ids, phrase.length, &pack, 1.0).unwrap();
        assert_eq!(a.len(), samples, "{text}");
        assert_eq!(b.len(), samples, "{text}");
        assert!(a.iter().chain(&b).all(|v| v.is_finite()));
        let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let level = Samples { values: a, rate: 24_000 }.level();
        println!("{backend:?} vs plain MLX, {samples} samples, max PCM difference {worst:.7}");
        assert!(
            level > 0.01 && worst < 0.05 * level,
            "{text}: kernels differ from plain MLX by {worst} (level {level})"
        );
    }
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "needs model files and a GPU"]
fn kernels_match_the_plain_graph() {
    on_worker(|| compare_with_plain(Backend::Metal));
}

/// Alternate the order within pairs to limit drift. Keep every other
/// model setting fixed. Timing is diagnostic and never a pass condition.
fn compare_synthesis(label: &str, select: fn(&mut Kokoro, bool)) -> f32 {
    compare_clips(label, select, false)
}

fn compare_clips(label: &str, select: fn(&mut Kokoro, bool), time_all: bool) -> f32 {
    let mut worst = 0f32;
    on_worker(|| {
        let backend = super::current_backend();
        let (mut model, pack) = mlx_model(backend);
        #[cfg(feature = "metal")]
        assert!(model.uses_kernels(), "expected the Metal graph for this comparison");
        let clips = references();
        let job = CancelToken::default();
        let mut run = |phrase: &Phrase, optimized: bool| {
            select(&mut model, optimized);
            mlx_rs::random::seed(7).unwrap();
            let start = std::time::Instant::now();
            let pcm = model.synthesize(&job, &phrase.ids, phrase.length, &pack, 1.0).unwrap();
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            assert!(pcm.iter().all(|x| x.is_finite()));
            (pcm, elapsed)
        };
        // Long clips exercise more recurrent steps and can magnify pitch
        // differences. Check all of them before timing either path.
        for (phrase, samples, text) in clips.iter().rev() {
            let (baseline, _) = run(phrase, false);
            let (candidate, _) = run(phrase, true);
            assert_eq!(baseline.len(), *samples, "{label} baseline, {text}");
            assert_eq!(candidate.len(), *samples, "{label} candidate, {text}");
            let error = baseline.iter().zip(&candidate).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let level = Samples { values: baseline, rate: 24_000 }.level();
            assert!(level > 0.01 && error < 0.05 * level, "{label} error {error}, level {level}, {text}");
            worst = worst.max(error);
        }

        for (phrase, samples, _) in &clips {
            const PAIRS: usize = 12;
            let mut time = |optimized| run(phrase, optimized).1;
            let mut baseline = [0.0; PAIRS];
            let mut candidate = [0.0; PAIRS];
            for (i, (a, b)) in baseline.iter_mut().zip(&mut candidate).enumerate() {
                if i % 2 == 0 {
                    *a = time(false);
                    *b = time(true);
                } else {
                    *b = time(true);
                    *a = time(false);
                }
            }
            let saved: [f64; PAIRS] = std::array::from_fn(|i| baseline[i] - candidate[i]);
            let wins = saved.iter().filter(|&&delta| delta > 0.0).count();
            fn median<const N: usize>(mut samples: [f64; N]) -> f64 {
                samples.sort_by(f64::total_cmp);
                (samples[(N - 1) / 2] + samples[N / 2]) / 2.0
            }
            // Keep delta signs fixed even when the candidate ran first.
            let by_order = |offset: usize| {
                let group: [f64; PAIRS / 2] = std::array::from_fn(|i| saved[2 * i + offset]);
                median(group)
            };
            let center = median(saved);
            let mad = median(saved.map(|delta| (delta - center).abs()));
            println!(
                "{backend:?} {label}, {samples} samples, median synthesis {:.3} → {:.3} ms, median paired saving {:.3} ms, faster in {wins}/{PAIRS} pairs, max PCM difference {worst:.7} across {} clips",
                median(baseline),
                median(candidate),
                center,
                clips.len(),
            );
            println!(
                "  Paired savings in ms, median absolute deviation {mad:.3}, median baseline-first {:.3}, candidate-first {:.3}",
                by_order(0),
                by_order(1),
            );
            if !time_all {
                break;
            }
        }
    });
    worst
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "needs model files and a GPU"]
fn metal_upsampling_matches_transposed_convolution() {
    compare_synthesis("transposed → projected upsampling", |model, enabled| {
        model.set_fused_mix(false);
        model.set_projected_upsampling(enabled);
    });
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "needs model files and a GPU"]
fn metal_grouped_windows_match_unit_dilation_windows() {
    compare_clips(
        "unit dilation windows → grouped windows",
        |model, enabled| {
            model.set_window_dilation(Some(if enabled { 5 } else { 1 }));
        },
        true,
    );
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "needs model files and a GPU"]
fn metal_adaptive_windows_match_residual_convolutions() {
    compare_clips(
        "conv1d → adaptive windows",
        |model, enabled| {
            model.set_window_dilation((!enabled).then_some(0));
        },
        true,
    );
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "needs model files and a GPU"]
fn metal_fused_mix_matches_projected_upsampling() {
    compare_clips("projected → fused overlap, bias and noise", Kokoro::set_fused_mix, true);
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "needs model files and a GPU"]
fn metal_pipelined_blocks_match_synchronous() {
    let error =
        compare_clips("synchronous → pipelined long blocks with adaptive mixing", Kokoro::set_pipeline_blocks, true);
    assert_eq!(error, 0.0, "scheduling changed the waveform");
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "needs model files and a GPU"]
fn metal_merged_branches_match_mlx() {
    compare_clips("MLX → fused branch mean and activation", Kokoro::set_fused_merge, true);
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "needs model files and a GPU"]
fn metal_early_scan_matches_synchronous() {
    let error = compare_clips("64-step waits → early LSTM submission", Kokoro::set_early_scan, true);
    assert_eq!(error, 0.0, "scheduling changed the waveform");
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "needs model files and a GPU"]
fn metal_cell_matches_mlx_update() {
    compare_synthesis("MLX → fused LSTM cell update", Kokoro::set_fused_cell);
}

#[test]
#[ignore = "needs model files and MLX"]
fn batched_directions_match_serial() {
    compare_synthesis("serial → batched LSTM directions", |model, enabled| {
        // Compare the direction layouts with the same MLX update on both.
        #[cfg(feature = "metal")]
        model.set_fused_cell(false);
        model.set_batched_directions(enabled);
    });
}

#[test]
#[ignore = "needs model files and MLX"]
fn recurrent_gates_match_separate_sigmoids() {
    compare_synthesis("separate → combined sigmoid gates", |model, enabled| {
        // The fused kernel bypasses both MLX sigmoid implementations.
        #[cfg(feature = "metal")]
        model.set_fused_cell(false);
        model.set_combined_gates(enabled);
    });
}

#[cfg(not(feature = "metal"))]
#[test]
#[ignore = "needs model files and MLX"]
fn cpu_parallel_blocks_match_serial() {
    let error = compare_synthesis("serial → concurrent CPU residual blocks", Kokoro::set_parallel_blocks);
    assert_eq!(error, 0.0);
}

#[test]
#[ignore = "needs model files and MLX"]
fn accelerated_cpu_matches_the_plain_graph() {
    with_stream(&Stream::cpu(), || compare_with_plain(Backend::Cpu));
}

#[derive(Deserialize)]
struct Fixture {
    count: usize,
    tensors: Vec<Summary>,
    voice: Summary,
}

#[derive(Deserialize)]
struct Summary {
    name: String,
    shape: Vec<i32>,
    sum: f64,
    abs_sum: f64,
    first: Vec<f32>,
}

fn fixture() -> Fixture {
    serde_json::from_str(include_str!("../../../tests/fixtures/kokoro/hexgrad.json")).unwrap()
}

fn check_summary(summary: &Summary, value: &Array) {
    let shape: Vec<usize> = value.shape().iter().map(|&n| n as usize).collect();
    check_values(summary, &shape, value.as_slice::<f32>());
}

/// Compare tensor values with numbers PyTorch computed (`tests/fixtures/kokoro/hexgrad.json`).
fn check_values(summary: &Summary, shape: &[usize], values: &[f32]) {
    let expected: Vec<usize> = summary.shape.iter().map(|&n| n as usize).collect();
    assert_eq!(shape, expected.as_slice(), "{}", summary.name);
    let sum: f64 = values.iter().map(|&v| f64::from(v)).sum();
    let abs_sum: f64 = values.iter().map(|&v| f64::from(v).abs()).sum();
    assert!((sum - summary.sum).abs() <= 1e-6 * summary.abs_sum.max(1.0), "{} sum {sum}", summary.name);
    assert!((abs_sum - summary.abs_sum).abs() <= 1e-6 * summary.abs_sum.max(1.0), "{} |sum| {abs_sum}", summary.name);
    assert_eq!(&values[..summary.first.len()], summary.first.as_slice(), "{}", summary.name);
}

/// The PyTorch reader alone, without MLX: it runs on any machine.
#[test]
#[ignore = "needs model files"]
fn pytorch_reader_matches_torch_and_the_mlx_release() {
    let fixture = fixture();
    let (torch_dir, mlx_dir) = (snapshot(TORCH), snapshot(MLX));
    let torch: std::collections::HashMap<String, torch::Tensor> = torch::read(&torch_dir.join("kokoro-v1_0.pth"))
        .unwrap()
        .into_iter()
        .map(|(name, tensor)| (checkpoint::torch_name(&name), tensor))
        .collect();
    assert_eq!(torch.len(), fixture.count);
    for summary in &fixture.tensors {
        let tensor = &torch[&summary.name];
        check_values(summary, &tensor.shape, &tensor.to_f32().unwrap());
    }
    let bytes = std::fs::read(mlx_dir.join("kokoro-v1_0.safetensors")).unwrap();
    let mlx = checkpoint::raw::safetensors(&bytes);
    assert_eq!(mlx.len(), torch.len());
    for (name, (shape, values)) in &mlx {
        let tensor = &torch[name];
        assert_eq!(&tensor.shape, shape, "{name}");
        assert!(tensor.to_f32().unwrap() == *values, "{name} differs");
    }
    let mut voice = torch::read(&torch_dir.join("voices/af_heart.pt")).unwrap();
    assert_eq!(voice.len(), 1);
    let (name, voice) = voice.remove(0);
    assert_eq!(name, "");
    check_values(&fixture.voice, &voice.shape, &voice.to_f32().unwrap());
    let bytes = std::fs::read(mlx_dir.join("voices/af_heart.safetensors")).unwrap();
    assert!(checkpoint::raw::safetensors(&bytes)["voice"].1 == voice.to_f32().unwrap());
}

#[test]
#[ignore = "needs model files and MLX"]
fn pytorch_release_matches_torch_and_the_mlx_release() {
    with_stream(&Stream::cpu(), || {
        let fixture = fixture();
        let torch_dir = snapshot(TORCH);
        let (path, format) = checkpoint::weights_file(&torch_dir).unwrap().unwrap();
        assert_eq!(format, Format::Torch);
        let torch = checkpoint::source(&path, format).unwrap();
        assert_eq!(torch.len(), fixture.count);
        for summary in &fixture.tensors {
            check_summary(summary, &torch[&summary.name]);
        }
        let voice = voices::load(&torch_dir.join("voices/af_heart.pt"), 128).unwrap();
        check_summary(&fixture.voice, &voice);

        // The two releases hold identical tensors under identical names, so
        // the repacked weights are identical too.
        let mlx_dir = snapshot(MLX);
        let mlx = checkpoint::source(&mlx_dir.join("kokoro-v1_0.safetensors"), Format::Safetensors).unwrap();
        assert_eq!(mlx.len(), torch.len());
        for (name, value) in &mlx {
            assert!(array_eq(value, &torch[name], None).unwrap().item_exact::<bool>(), "{name}");
        }
        let config = Config::read(&torch_dir).unwrap();
        let (a, b) =
            (checkpoint::kokoro(&torch, &config, false).unwrap(), checkpoint::kokoro(&mlx, &config, false).unwrap());
        assert_eq!(a.len(), b.len());
        for (name, value) in &a {
            eval([value, &b[name]]).unwrap();
            assert!(array_eq(value, &b[name], None).unwrap().item_exact::<bool>(), "repacked {name}");
        }
        let mlx_voice = voices::load(&mlx_dir.join("voices/af_heart.safetensors"), 128).unwrap();
        assert!(array_eq(&voice, &mlx_voice, None).unwrap().item_exact::<bool>());
    });
}

#[test]
#[ignore = "needs model files"]
fn snapshots_describe_their_voices() {
    let us = English::american().unwrap();
    for (repo, at_least) in [(MLX, 28), (TORCH, 1)] {
        let dir = model_dir(repo);
        let (info, _make) = open(&dir, &LoadOptions::default()).unwrap();
        assert_eq!(info.architecture, Architecture::Kokoro);
        assert_eq!((info.sample_rate, info.speed), (24_000, (0.5, 2.0)));
        assert_eq!(info.default_voice, "af_heart", "{repo}");
        assert!(info.voices.len() >= at_least, "{repo}: {} voices", info.voices.len());
        assert!(info.voices.iter().all(|v| v.language == "en-US" || v.language == "en-GB"));
        assert_eq!(&Config::read(&dir.path).unwrap().vocab, us.vocabulary(), "{repo}");
    }
}

/// Speak through the [`TextToSpeech`] contract and collect the phrases.
fn speak(model: &mut dyn TextToSpeech, text: &str, options: &SpeakOptions) -> Vec<Samples> {
    let mut clips = Vec::new();
    model
        .synthesize(text, options, &CancelToken::default(), &mut |clip| {
            clips.push(clip);
            Ok(())
        })
        .unwrap();
    clips
}

fn stream_phrases_at_any_speed(repo: &str) {
    let (_, make) = open(&model_dir(repo), &LoadOptions::default()).unwrap();
    let mut model = make();
    model.load().unwrap();
    let text = "Good morning. The meeting moved to three thirty, so there is time for coffee first.";
    let options = SpeakOptions::new().voice("af_heart");
    let natural = speak(model.as_mut(), text, &options);
    assert_eq!(natural.len(), 2, "{repo}: one clip per phrase");
    assert!(natural.iter().all(|clip| clip.rate == 24_000 && clip.level() > 0.005));
    let length = |clips: &[Samples]| clips.iter().map(|c| c.values.len()).sum::<usize>() as f64;
    let fast = speak(model.as_mut(), text, &options.clone().speed(2.0));
    let slow = speak(model.as_mut(), text, &options.clone().speed(0.5));
    let ratio = (length(&fast) / length(&natural), length(&slow) / length(&natural));
    assert!((0.35..0.75).contains(&ratio.0) && (1.5..2.6).contains(&ratio.1), "{repo}: {ratio:?}");
    let job = CancelToken::default();
    assert!(model.synthesize(text, &options.clone().speed(3.0), &job, &mut |_| Ok(())).is_err());
    assert!(model.synthesize(" ... ", &options, &job, &mut |_| Ok(())).is_err());
}

#[test]
#[ignore = "needs model files and MLX"]
fn mlx_release_streams_phrases_at_any_speed() {
    on_worker(|| stream_phrases_at_any_speed(MLX));
}

#[test]
#[ignore = "needs model files and MLX"]
fn pytorch_release_streams_phrases_at_any_speed() {
    on_worker(|| stream_phrases_at_any_speed(TORCH));
}

#[test]
#[ignore = "needs model files and MLX"]
fn pytorch_release_speaks_on_the_cpu() {
    with_stream(&Stream::cpu(), || {
        let (_, make) = open(&model_dir(TORCH), &LoadOptions::default()).unwrap();
        let mut model = make();
        let clips = speak(model.as_mut(), "Hello there.", &SpeakOptions::new().voice("af_heart"));
        assert_eq!(clips.len(), 1);
        assert!(clips[0].level() > 0.005 && clips[0].duration() > 0.3);
    });
}
