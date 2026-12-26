//! Turns any clip into requests a recognizer accepts: resampling, long-form
//! splitting and joining.

use crate::audio::{Samples, vad};
use crate::error::Result;
use crate::models::{SpeechToText, SttKind, SttRequest};
use crate::runtime::CancelToken;
use crate::types::{Architecture, SpeechToTextInfo, TranscribeOptions, Transcript};

/// The session owns append-only PCM. Carry the origin of the copied
/// window separately from the public utterance identifier.
#[derive(Clone, Copy)]
pub(crate) enum Pass {
    Final,
    Preview {
        utterance: u64,
        start: usize,
    },
    /// Already cropped to the latest window. Decode from scratch at preview priority.
    TailPreview,
}

impl Pass {
    pub(super) fn is_preview(self) -> bool {
        !matches!(self, Self::Final)
    }
}

/// The accepted sample rate closest to `rate`, on a logarithmic scale.
fn nearest_rate(accepted: &[u32], rate: u32) -> Option<u32> {
    let distance = |candidate: &u32| (f64::from(*candidate) / f64::from(rate)).ln().abs();
    accepted.iter().copied().min_by(|a, b| distance(a).total_cmp(&distance(b)).then(b.cmp(a)))
}

/// Resample on the CPU unless the model takes this rate as it is.
pub(crate) fn conform(info: &SpeechToTextInfo, audio: Samples) -> Samples {
    if info.sample_rates.is_empty() || info.sample_rates.contains(&audio.rate) {
        return audio;
    }
    match nearest_rate(&info.sample_rates, audio.rate) {
        Some(rate) => audio.resample(rate),
        None => audio,
    }
}

/// Characters of scripts that are written without spaces between words.
fn unspaced(c: char) -> bool {
    matches!(c, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}' | '\u{f900}'..='\u{faff}' | '\u{ff66}'..='\u{ff9f}')
}

/// Append `piece` to `text`, separated by a space where the script uses spaces.
fn append(text: &mut String, piece: &str) {
    let piece = piece.trim();
    if piece.is_empty() {
        return;
    }
    if let (Some(last), Some(first)) = (text.chars().next_back(), piece.chars().next())
        && !(unspaced(last) || unspaced(first))
    {
        text.push(' ');
    }
    text.push_str(piece);
}

fn ask(
    model: &mut dyn SpeechToText,
    audio: Samples,
    options: &TranscribeOptions,
    kind: SttKind,
    preview_start: Option<usize>,
    draft: Option<String>,
    job: &CancelToken,
) -> Result<Transcript> {
    job.check()?;
    model.transcribe(&SttRequest { audio, options: options.clone(), kind, preview_start, draft }, job)
}

/// Transcribe `audio` of any length and rate.
///
/// * Clips within the selected window go to the model as one request of `kind`.
/// * A longer final is split at pauses ([`vad::split_for_model`]). Cohere
///   also skips long stretches of digital silence. The chunks
///   are transcribed in order, their texts joined and their word times shifted
///   to the clip's timeline. A draft cannot apply to chunks and is dropped.
/// * A longer preview shows only the most recent window, as a request
///   from scratch.
///
/// Cut points fall in pauses whenever a window has one. Only when a stretch of
/// a full window holds no pause at all is a word cut, and it may then be
/// misheard at the seam. The splitter can overlap neighbouring pieces so that
/// such a word is heard whole, but the pieces' texts are joined as they are:
/// the overlapped words would appear twice. This function passes an overlap of
/// zero, trading a rare split word for never repeating text.
pub(crate) fn transcribe(
    model: &mut dyn SpeechToText,
    info: &SpeechToTextInfo,
    audio: Samples,
    options: &TranscribeOptions,
    pass: Pass,
    draft: Option<String>,
    job: &CancelToken,
) -> Result<Transcript> {
    job.check()?;
    let source_rate = audio.rate;
    let audio = conform(info, audio);
    let window = info.window_seconds(options);
    let max = ((window * f64::from(audio.rate)).floor() as usize).max(1);
    if audio.values.len() <= max {
        // A CPU resampler can revise the last filter taps as new input
        // arrives. Only the original samples carry a stable window origin.
        let (kind, start) = match pass {
            Pass::Final | Pass::TailPreview => (SttKind::Final, None),
            Pass::Preview { utterance, start } => {
                (SttKind::Preview { utterance }, (audio.rate == source_rate).then_some(start))
            }
        };
        let mut transcript = ask(model, audio, options, kind, start, draft, job)?;
        transcript.preview = pass.is_preview();
        return Ok(transcript);
    }
    let rate = f64::from(audio.rate);
    if pass.is_preview() {
        let start = audio.values.len() - max;
        let mut tail = audio;
        tail.values.copy_within(start.., 0);
        tail.values.truncate(max);
        let mut transcript = ask(model, tail, options, SttKind::Final, None, None, job)?;
        transcript.preview = true;
        shift(&mut transcript, start as f64 / rate);
        return Ok(transcript);
    }
    let mut joined = Transcript::default();
    let pieces = if info.architecture == Architecture::CohereAsr {
        vad::split_recording(&audio, window)
    } else {
        vad::split_for_model(&audio, window, 0.0)
    };
    for range in pieces {
        job.check()?;
        let offset = range.start as f64 / rate;
        let chunk = Samples::new(audio.values[range].to_vec(), audio.rate);
        let mut piece = ask(model, chunk, options, SttKind::Final, None, None, job)?;
        shift(&mut piece, offset);
        append(&mut joined.text, &piece.text);
        joined.words.extend(piece.words);
    }
    Ok(joined)
}

pub(super) fn shift(transcript: &mut Transcript, seconds: f64) {
    for word in &mut transcript.words {
        word.start += seconds;
        word.end += seconds;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::testing::{self, FakeStt};
    use crate::types::Word;

    fn run(model: &mut FakeStt, audio: Samples, options: &TranscribeOptions, pass: Pass) -> Result<Transcript> {
        transcribe(model, &testing::stt_info(), audio, options, pass, None, &CancelToken::default())
    }

    #[test]
    fn the_nearest_rate_is_found_on_a_log_scale() {
        assert_eq!(nearest_rate(&[16_000, 48_000], 44_100), Some(48_000));
        assert_eq!(nearest_rate(&[16_000, 48_000], 22_050), Some(16_000));
        assert_eq!(nearest_rate(&[16_000], 8_000), Some(16_000));
        assert_eq!(nearest_rate(&[], 8_000), None);
    }

    #[test]
    fn unsupported_rates_are_resampled() {
        let (mut model, log) = testing::counting_stt();
        let clip = testing::tone(1.0, 8_000);
        run(&mut model, clip, &TranscribeOptions::new(), Pass::Final).unwrap();
        let seen = log.lock().unwrap();
        assert_eq!(seen[0].rate, 16_000);
        assert!(seen[0].samples.abs_diff(16_000) <= 2, "{}", seen[0].samples);
    }

    #[test]
    fn short_clips_are_one_request_with_their_draft() {
        let (mut model, log) = testing::counting_stt();
        let clip = testing::tone(1.0, 16_000);
        let info = testing::stt_info();
        let draft = Some("hello".to_string());
        let transcript =
            transcribe(&mut model, &info, clip, &TranscribeOptions::new(), Pass::Final, draft, &CancelToken::default())
                .unwrap();
        assert_eq!(transcript.text, "16000");
        let seen = log.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].draft.as_deref(), Some("hello"));
    }

    #[test]
    fn requests_can_shorten_or_extend_the_default_window() {
        let clip = testing::tone(1.8, 16_000);
        let info = SpeechToTextInfo { default_window_seconds: Some(1.5), ..testing::stt_info() };
        for (window, limit) in [(None, 24_000), (Some(1.0), 16_000), (Some(2.0), 32_000)] {
            let options = TranscribeOptions { window_seconds: window, ..TranscribeOptions::new() };
            let (mut model, log) = testing::counting_stt();
            transcribe(&mut model, &info, clip.clone(), &options, Pass::Final, None, &CancelToken::default()).unwrap();
            let seen = log.lock().unwrap();
            assert_eq!(seen.len() == 1, clip.len() <= limit);
            assert!(seen.iter().all(|piece| piece.samples <= limit));
            assert_eq!(seen.iter().map(|piece| piece.samples).sum::<usize>(), clip.len());
        }
    }

    #[test]
    fn long_finals_are_split_joined_and_shifted() {
        let (mut model, log) = testing::counting_stt();
        let clip = testing::tone(5.5, 16_000);
        let transcript = run(&mut model, clip, &TranscribeOptions::new().timestamps(), Pass::Final).unwrap();
        let seen = log.lock().unwrap();
        assert!(seen.len() >= 3, "{} chunks", seen.len());
        assert!(seen.iter().all(|s| s.samples <= 32_000 && s.draft.is_none() && s.kind == SttKind::Final));
        // Each chunk answers with its own length, so the text is the lengths in order.
        let lengths: Vec<String> = seen.iter().map(|s| s.samples.to_string()).collect();
        assert_eq!(transcript.text, lengths.join(" "));
        assert_eq!(transcript.words.len(), seen.len());
        let starts: Vec<f64> = transcript.words.iter().map(|w| w.start).collect();
        assert_eq!(starts[0], 0.0);
        assert!(starts.windows(2).all(|pair| pair[0] < pair[1]), "{starts:?}");
        assert!(transcript.words.iter().all(|w| w.end <= 5.5 + 1e-9 && w.start < w.end));
        assert!(!transcript.preview);
    }

    #[test]
    fn long_mutes_keep_word_offsets_and_custom_backends_receive_every_sample() {
        let mut clip = Samples::new(vec![0.0; 16_000 * 12], 16_000);
        clip.values[3 * 16_000..4 * 16_000].fill(0.1);
        clip.values[8 * 16_000..9 * 16_000].fill(0.1);
        let options = TranscribeOptions::new().timestamps();
        let (mut model, log) = testing::counting_stt();
        let result = run(&mut model, clip.clone(), &options, Pass::Final).unwrap();
        assert_eq!(result.words.len(), 2);
        assert_eq!(result.words[0].start, 2.8);
        assert_eq!(result.words[1].start, 7.8);
        assert_eq!(log.lock().unwrap().len(), 2);

        let (mut model, log) = testing::counting_stt();
        let info = SpeechToTextInfo::custom("counter", 2.0);
        let len = clip.len();
        transcribe(&mut model, &info, clip, &options, Pass::Final, None, &CancelToken::default()).unwrap();
        assert_eq!(log.lock().unwrap().iter().map(|request| request.samples).sum::<usize>(), len);
    }

    #[test]
    fn long_previews_show_the_recent_window() {
        let (mut model, log) = testing::counting_stt();
        let clip = testing::tone(5.0, 16_000);
        let options = TranscribeOptions::new().timestamps();
        let transcript = run(&mut model, clip, &options, Pass::Preview { utterance: 7, start: 0 }).unwrap();
        let seen = log.lock().unwrap();
        assert_eq!((seen.len(), seen[0].samples, seen[0].kind), (1, 32_000, SttKind::Final));
        assert!(transcript.preview);
        assert_eq!(transcript.words[0].start, 3.0);
    }

    #[test]
    fn cancellation_stops_between_chunks() {
        let token = CancelToken::default();
        let inner = token.clone();
        let mut model = FakeStt(Box::new(move |_, _| {
            inner.cancel();
            Ok(Transcript::default())
        }));
        let result = transcribe(
            &mut model,
            &testing::stt_info(),
            testing::tone(6.0, 16_000),
            &TranscribeOptions::new(),
            Pass::Final,
            None,
            &token,
        );
        assert!(result.unwrap_err().is_cancelled());
    }

    #[test]
    fn texts_join_with_spaces_except_in_unspaced_scripts() {
        let mut text = String::new();
        for piece in ["hello", " world ", "", "again"] {
            append(&mut text, piece);
        }
        assert_eq!(text, "hello world again");
        let mut text = String::new();
        for piece in ["今日は", "いい天気", "ですね"] {
            append(&mut text, piece);
        }
        assert_eq!(text, "今日はいい天気ですね");
        let mut shifted =
            Transcript { words: vec![Word { text: "a".into(), start: 1.0, end: 2.0 }], ..Default::default() };
        shift(&mut shifted, 0.5);
        assert_eq!((shifted.words[0].start, shifted.words[0].end), (1.5, 2.5));
    }
}
