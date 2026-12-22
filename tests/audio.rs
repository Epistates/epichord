//! Audio utilities through the public API: files, resampling and long-form splitting.

use std::f64::consts::PI;

use epichord::audio::Samples;
use epichord::audio::vad::{self, EnergyVad, VadParams, VoiceActivity};

/// A tone burst standing in for a spoken sentence.
fn sentence(seconds: f64, rate: u32) -> Vec<f32> {
    let n = (seconds * f64::from(rate)) as usize;
    (0..n).map(|i| (0.3 * (2.0 * PI * 220.0 * i as f64 / f64::from(rate)).sin()) as f32).collect()
}

#[test]
fn a_recording_survives_a_file_round_trip_and_resampling() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("speech.wav");
    let original = Samples::new(sentence(1.0, 44_100), 44_100);
    original.write_wav(&path).unwrap();
    let loaded = Samples::read_wav(&path).unwrap();
    assert_eq!((loaded.rate, loaded.len()), (44_100, 44_100));
    let model_input = loaded.resample(16_000);
    assert_eq!((model_input.rate, model_input.len()), (16_000, 16_000));
    assert!((model_input.level() - original.level()).abs() < 0.01);
    let back = model_input.resample(24_000);
    assert_eq!(back.len(), 24_000);
}

#[test]
fn long_form_audio_is_split_at_pauses() {
    let rate = 16_000;
    let mut audio = Samples::new(Vec::new(), rate);
    for _ in 0..10 {
        audio.append(&Samples::new(sentence(5.0, rate), rate));
        audio.append(&Samples::new(vec![0.0; rate as usize / 2], rate));
    }
    let regions = EnergyVad::default().regions(&audio).unwrap();
    assert_eq!(regions.len(), 10);
    let pieces = vad::split_for_model(&audio, 30.0, 1.0);
    assert_eq!(pieces.first().unwrap().start, 0);
    assert_eq!(pieces.last().unwrap().end, audio.len());
    for pair in pieces.windows(2) {
        assert_eq!(pair[0].end, pair[1].start, "cuts in pauses do not overlap");
        // Each cut lies outside every padded speech region.
        let silent = VadParams { padding_seconds: 0.0, ..VadParams::default() };
        assert!(vad::speech_regions(&audio, &silent).iter().all(|r| !r.contains(&pair[0].end)));
    }
    for piece in &pieces {
        assert!(piece.len() <= 30 * rate as usize);
        let clip = audio.range(piece.clone());
        assert!(clip.duration() > 10.0);
    }
}
