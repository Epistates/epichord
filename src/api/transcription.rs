//! Live transcription of audio that arrives piece by piece.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::api::recognize::Pass;
use crate::api::{Engine, validate};
use crate::audio::Samples;
use crate::error::Error;
use crate::runtime::Pending;
use crate::types::{Architecture, TranscribeOptions, Transcript};

mod continuous;
mod live;
pub use continuous::{ContinuousTranscription, PendingSegment};
pub use live::LiveTranscription;

/// Sample rate of a session unless [`Transcription::sample_rate`] says otherwise.
const DEFAULT_RATE: u32 = 16_000;

static NEXT_UTTERANCE: AtomicU64 = AtomicU64::new(1);

/// Whole seconds before the resampling context and the latest model window.
/// A whole-second offset preserves the phase at every integer sample rate.
fn preview_offset(samples: usize, rate: usize, max_seconds: f64) -> usize {
    (samples / rate).saturating_sub((max_seconds.ceil() as usize).saturating_add(1))
}

/// Keep an append-only prefix until it fills the window. On rollover, leave
/// room for another quarter to half a window of updates. Prefer the middle
/// of a quiet 100 ms interval so the new preview starts between words.
fn rolling_start(audio: &[f32], rate: usize, max: usize, previous: usize) -> usize {
    if audio.len() - previous <= max {
        return previous;
    }
    let first = audio.len() - max * 3 / 4;
    let last = audio.len() - max / 2;
    let frame = (rate / 10).max(1);
    audio[first..last]
        .chunks_exact(frame)
        .enumerate()
        .map(|(i, block)| (first + i * frame + frame / 2, block.iter().map(|v| v * v).sum::<f32>()))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(first, |(start, _)| start)
}

/// The latest preview text of an utterance, kept for the final pass.
#[derive(Default)]
struct Draft {
    utterance: u64,
    /// Start in the session's sample coordinates.
    start: usize,
    text: Option<String>,
}

fn locked(draft: &Mutex<Draft>) -> MutexGuard<'_, Draft> {
    draft.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A live transcription session: push audio as it is captured, ask for
/// [`preview`](Self::preview)s while the speaker talks and for the
/// [`finish`](Self::finish)ed transcript when they stop.
///
/// The session buffers the utterance, numbers it for the model (which may reuse
/// work between previews of the same utterance) and hands the last preview to
/// the next pass as a draft to verify. None of that bookkeeping is visible.
///
/// * Previews are cheap to skip: while the model is busy, `preview()` resolves
///   at once with [`Error::Cancelled`](crate::Error::Cancelled), so call it on
///   a timer and ignore cancellations.
/// * A final request always takes priority over a running preview.
/// * Utterances longer than the model's limit still work: the final transcript
///   covers everything, and previews show the most recent seconds.
///
/// ```no_run
/// # fn demo(engine: epichord::Engine, microphone: impl Iterator<Item = Vec<f32>>) -> epichord::Result<()> {
/// use epichord::TranscribeOptions;
/// let mut session = engine.transcription(TranscribeOptions::new().language("en"));
/// for block in microphone {
///     session.push(&block);
///     if let Ok(preview) = session.preview().wait() {
///         println!("… {}", preview.text);
///     }
/// }
/// println!("{}", session.finish().wait()?.text);
/// # Ok(()) }
/// ```
pub struct Transcription {
    engine: Engine,
    options: TranscribeOptions,
    rate: u32,
    audio: Vec<f32>,
    utterance: u64,
    draft: Arc<Mutex<Draft>>,
    /// Why audio was refused on input, reported by the next
    /// `preview()` and `finish()`, cleared by `reset()` and `finish()`.
    fault: Option<String>,
}

impl Transcription {
    pub(crate) fn new(engine: Engine, options: TranscribeOptions) -> Self {
        let mut session = Self {
            engine,
            options,
            rate: DEFAULT_RATE,
            audio: Vec::new(),
            utterance: 0,
            draft: Arc::default(),
            fault: None,
        };
        session.reset();
        session
    }

    /// The rate of the audio given to [`push`](Self::push), 16 kHz by default.
    /// Call this before pushing anything; audio already pushed is discarded.
    /// A rate of zero or above 768 kHz is reported by the next
    /// [`preview`](Self::preview) or [`finish`](Self::finish).
    #[must_use]
    pub fn sample_rate(mut self, rate: u32) -> Self {
        self.rate = rate;
        self.reset();
        self
    }

    /// Append mono samples at the session's rate.
    pub fn push(&mut self, samples: &[f32]) {
        if samples.iter().any(|sample| !sample.is_finite()) {
            self.fault = Some("the audio contains NaN or infinite samples".into());
            return;
        }
        self.audio.extend_from_slice(samples);
    }

    /// Append a clip at any rate; it is resampled to the session's rate if needed.
    /// A clip with an unusable rate (zero, above 768 kHz) is not added; the
    /// next [`preview`](Self::preview) and [`finish`](Self::finish) fail with
    /// [`Error::UnsupportedAudio`].
    pub fn push_samples(&mut self, samples: &Samples) {
        if validate::sample_rate(self.rate).is_err() {
            return;
        }
        if let Err(Error::UnsupportedAudio(reason)) = validate::sample_rate(samples.rate) {
            self.fault = Some(reason);
        } else if samples.rate == self.rate {
            self.push(&samples.values);
        } else if samples.values.iter().any(|value| !value.is_finite()) {
            self.fault = Some("the audio contains NaN or infinite samples".into());
        } else {
            self.push(&samples.resample(self.rate).values);
        }
    }

    /// Seconds of audio in the current utterance.
    pub fn duration(&self) -> f64 {
        self.audio.len() as f64 / f64::from(self.rate.max(1))
    }

    /// Whether nothing has been pushed since the last [`finish`](Self::finish) or [`reset`](Self::reset).
    pub fn is_empty(&self) -> bool {
        self.audio.is_empty()
    }

    fn previous_text(&self, start: usize) -> Option<String> {
        let draft = locked(&self.draft);
        draft.text.as_ref().filter(|text| draft.start == start && !text.is_empty()).cloned()
    }

    /// A provisional transcript of recent audio. When a rolling Cohere
    /// preview fills the window, it restarts near a pause with at least
    /// half a window of context. Timestamped previews use the full window.
    ///
    /// Refused ([`Error::Cancelled`](crate::Error::Cancelled)) while the model
    /// is busy, and cancelled by a final request. Resolves at once with empty
    /// text when no audio was pushed.
    pub fn preview(&self) -> Pending<Transcript> {
        self.preview_at(0)
    }

    fn preview_at(&self, offset: u64) -> Pending<Transcript> {
        if let Some(error) = self.problem() {
            return Pending::failed(error);
        }
        if self.audio.is_empty() {
            return Pending::ready(Ok(Transcript { preview: true, ..Transcript::default() }));
        }
        let rate = self.rate as usize;
        let info = match self.engine.preview_info(&self.options) {
            Ok(info) => info,
            Err(error) => return Pending::failed(error),
        };
        let (draft, utterance) = (Arc::clone(&self.draft), self.utterance);
        let seconds = info.window_seconds(&self.options);
        let window = ((seconds * rate as f64) as usize).max(1);
        let listed_rate = info.sample_rates.contains(&self.rate);
        let native = info.sample_rates.is_empty() || listed_rate;
        // Timestamp alignment requires a fresh encoder pass.
        let rolling = info.architecture == Architecture::CohereAsr
            && info.incremental_previews
            && !self.options.timestamps
            && listed_rate
            && seconds >= 6.0;
        let start = if rolling {
            let previous = locked(&draft).start;
            rolling_start(&self.audio, rate, window, previous)
        } else if native {
            // The backend can consume this exact tail. Avoid copying extra PCM
            // only to shift and truncate it on the worker.
            self.audio.len().saturating_sub(window)
        } else {
            // The CPU resampler needs filter context and a phase-aligned origin.
            preview_offset(self.audio.len(), rate, seconds) * rate
        };
        let (pass, previous) = if native && !rolling && start > 0 {
            (Pass::TailPreview, None)
        } else {
            (Pass::Preview { utterance, start }, self.previous_text(start))
        };
        let observer = Box::new(move |transcript: &mut Transcript| {
            super::recognize::shift(transcript, (offset as f64 + start as f64) / rate as f64);
            let mut draft = locked(&draft);
            if draft.utterance == utterance {
                draft.start = start;
                draft.text = Some(transcript.text.clone());
            }
        });
        self.engine.recognize_live(
            Samples::new(self.audio[start..].to_vec(), self.rate),
            &self.options,
            pass,
            previous,
            Some(observer),
        )
    }

    /// Transcribe the whole utterance for good and start a new, empty one.
    ///
    /// A preview starting at the beginning of the clip can supply a draft
    /// to verify when the whole clip fits in one request.
    /// With no audio pushed the transcript is empty.
    pub fn finish(&mut self) -> Pending<Transcript> {
        if let Some(error) = self.problem() {
            self.reset();
            return Pending::failed(error);
        }
        let draft = self.previous_text(0);
        let samples = Samples::new(std::mem::take(&mut self.audio), self.rate);
        self.reset();
        if samples.values.is_empty() {
            return Pending::ready(Ok(Transcript::default()));
        }
        self.engine.recognize_live(samples, &self.options, Pass::Final, draft, None)
    }

    /// Discard the buffered audio and start a new utterance.
    pub fn reset(&mut self) {
        self.audio.clear();
        self.fault = None;
        self.reset_draft();
    }

    fn reset_draft(&mut self) {
        self.utterance = NEXT_UTTERANCE.fetch_add(1, Ordering::Relaxed);
        *locked(&self.draft) = Draft { utterance: self.utterance, ..Draft::default() };
    }
}

impl Transcription {
    /// What is wrong with the session, if anything.
    fn problem(&self) -> Option<Error> {
        if let Err(error) = validate::sample_rate(self.rate) {
            return Some(error);
        }
        self.fault.clone().map(Error::UnsupportedAudio)
    }
}

impl fmt::Debug for Transcription {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Transcription")
            .field("rate", &self.rate)
            .field("seconds", &self.duration())
            .field("utterance", &self.utterance)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use crate::models::SttKind;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    use super::*;
    use crate::api::testing::{self, FakeStt};

    #[test]
    fn previews_cover_the_buffer_and_share_an_utterance_id() {
        let (model, log) = testing::counting_stt();
        let engine = testing::engine(Some(model), None);
        let mut session = engine.transcription(TranscribeOptions::new());
        assert!(session.is_empty());
        session.push(&[0.1; 1600]);
        let first = session.preview().wait().unwrap();
        session.push(&[0.1; 1600]);
        let second = session.preview().wait().unwrap();
        assert_eq!((first.text.as_str(), second.text.as_str()), ("1600", "3200"));
        assert!(first.preview && second.preview);
        assert_eq!(session.duration(), 0.2);
        let seen = log.lock().unwrap();
        assert_eq!(seen[0].kind, seen[1].kind);
        assert!(matches!(seen[0].kind, SttKind::Preview { .. }));
        assert_eq!(seen[0].draft, None);
        assert_eq!(seen[1].draft.as_deref(), Some("1600"));
    }

    #[test]
    fn resampling_does_not_promise_a_stable_prefix() {
        let (model, log) = testing::counting_stt();
        let engine = testing::engine(Some(model), None);
        let mut session = engine.transcription(TranscribeOptions::new()).sample_rate(8000);
        for _ in 0..2 {
            session.push(&[0.1; 800]);
            session.preview().wait().unwrap();
        }
        let seen = log.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert!(seen.iter().all(|request| request.rate == 16000 && request.preview_start.is_none()));
    }

    #[test]
    fn the_final_pass_receives_the_last_preview_as_its_draft() {
        let (model, log) = testing::counting_stt();
        let engine = testing::engine(Some(model), None);
        let mut session = engine.transcription(TranscribeOptions::new());
        session.push(&[0.1; 800]);
        session.preview().wait().unwrap();
        session.push(&[0.1; 800]);
        let done = session.finish().wait().unwrap();
        assert_eq!(done.text, "1600");
        assert!(!done.preview);
        let seen = log.lock().unwrap();
        assert_eq!(seen[1].kind, SttKind::Final);
        assert_eq!(seen[1].draft.as_deref(), Some("800"));
    }

    #[test]
    fn finishing_starts_a_new_utterance_without_the_old_draft() {
        let (model, log) = testing::counting_stt();
        let engine = testing::engine(Some(model), None);
        let mut session = engine.transcription(TranscribeOptions::new());
        session.push(&[0.1; 800]);
        session.preview().wait().unwrap();
        session.finish().wait().unwrap();
        assert!(session.is_empty());
        session.push(&[0.1; 400]);
        session.finish().wait().unwrap();
        let seen = log.lock().unwrap();
        assert_eq!(seen[2].draft, None);
        assert_eq!(seen[2].samples, 400);
        let ids: Vec<_> = seen.iter().map(|s| s.kind).collect();
        assert!(matches!(ids[0], SttKind::Preview { .. }));
    }

    #[test]
    fn reset_discards_audio_and_the_stale_draft() {
        let (model, log) = testing::counting_stt();
        let engine = testing::engine(Some(model), None);
        let mut session = engine.transcription(TranscribeOptions::new());
        session.push(&[0.1; 800]);
        session.preview().wait().unwrap();
        let before = log.lock().unwrap()[0].kind;
        session.reset();
        assert!(session.is_empty());
        session.push(&[0.1; 800]);
        session.preview().wait().unwrap();
        session.finish().wait().unwrap();
        let seen = log.lock().unwrap();
        assert_ne!(seen[1].kind, before, "a reset starts a new utterance");
        assert_eq!(seen[2].draft.as_deref(), Some("800"));
    }

    #[test]
    fn empty_sessions_resolve_without_the_model() {
        let (model, log) = testing::counting_stt();
        let engine = testing::engine(Some(model), None);
        let mut session = engine.transcription(TranscribeOptions::new());
        assert_eq!(session.preview().wait().unwrap().text, "");
        assert_eq!(session.finish().wait().unwrap().text, "");
        assert!(log.lock().unwrap().is_empty());
    }

    #[test]
    fn audio_at_other_rates_is_resampled_on_push() {
        let (model, log) = testing::counting_stt();
        let engine = testing::engine(Some(model), None);
        let mut session = engine.transcription(TranscribeOptions::new());
        session.push_samples(&testing::tone(0.5, 8_000));
        session.push_samples(&testing::tone(0.5, 16_000));
        assert!((session.duration() - 1.0).abs() < 0.01);
        session.finish().wait().unwrap();
        assert_eq!(log.lock().unwrap()[0].rate, 16_000);

        let mut session = engine.transcription(TranscribeOptions::new()).sample_rate(8_000);
        session.push(&[0.1; 4_000]);
        assert_eq!(session.duration(), 0.5);
        session.finish().wait().unwrap();
        // The engine resampled to what the model accepts.
        let seen = log.lock().unwrap();
        assert_eq!(seen[1].rate, 16_000);
    }

    #[test]
    fn previews_are_refused_while_the_model_is_busy_and_finals_preempt_them() {
        let (started, running) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let stt = FakeStt(Box::new(move |request, job| {
            if request.kind == SttKind::Final {
                return Ok(Transcript::new("final".into()));
            }
            started.send(()).ok();
            while !job.is_cancelled() && released.try_recv().is_err() {
                thread::sleep(Duration::from_millis(1));
            }
            Ok(Transcript::new("slow preview".into()))
        }));
        let engine = testing::engine(Some(stt), None);
        let mut session = engine.transcription(TranscribeOptions::new());
        session.push(&[0.1; 1600]);
        let slow = session.preview();
        running.recv().unwrap();
        assert!(matches!(session.preview().wait(), Err(Error::Cancelled)), "busy previews are refused");
        let mut invalid = engine.transcription(TranscribeOptions::new().language("xx"));
        invalid.push(&[0.1; 1600]);
        assert!(matches!(invalid.preview().wait(), Err(Error::UnsupportedLanguage { .. })));
        let finished = session.finish();
        assert!(slow.wait().unwrap_err().is_cancelled(), "the final preempts the preview");
        assert_eq!(finished.wait().unwrap().text, "final");
        drop(release);
    }

    #[test]
    fn invalid_options_surface_on_the_first_request() {
        let engine = testing::engine(Some(testing::counting_stt().0), None);
        let mut session = engine.transcription(TranscribeOptions::new().language("xx"));
        session.push(&[0.1; 100]);
        assert!(matches!(session.preview().wait(), Err(Error::UnsupportedLanguage { .. })));
        let mut session = testing::engine(None, Some(testing::sentence_tts())).transcription(TranscribeOptions::new());
        session.push(&[0.1; 100]);
        assert!(matches!(session.finish().wait(), Err(Error::NoModel(_))));
    }

    #[test]
    fn long_utterances_are_split_at_the_end_and_windowed_in_previews() {
        let (model, log) = testing::counting_stt();
        let engine = testing::engine(Some(model), None);
        let mut session = engine.transcription(TranscribeOptions::new());
        session.push(&vec![0.1; 16_000 * 5]);
        let preview = session.preview().wait().unwrap();
        assert_eq!(preview.text, "32000");
        let done = session.finish().wait().unwrap();
        assert!(done.text.split(' ').count() >= 3, "{}", done.text);
        assert!(log.lock().unwrap().len() >= 4);
    }

    #[test]
    fn rollover_keeps_a_stable_prefix_and_only_reuses_matching_drafts() {
        let (model, log) = testing::counting_stt();
        let engine = testing::engine_with(Some(model), None, |parts| {
            parts.stt.as_mut().unwrap().0.max_seconds = 20.0;
        });
        let mut session = engine.transcription(TranscribeOptions::new());
        let mut samples = vec![0.1; 20 * 16_000];
        samples[8 * 16_000..8 * 16_000 + 1600].fill(0.0);
        session.push(&samples);
        session.preview().wait().unwrap();
        session.push(&[0.1; 8000]);
        let after = session.preview().wait().unwrap();
        session.push(&[0.1; 8000]);
        session.preview().wait().unwrap();
        session.push(&vec![0.1; 10 * 16_000]);
        session.preview().wait().unwrap();
        session.finish().wait().unwrap();
        let seen = log.lock().unwrap();
        assert_eq!(seen[1].samples, 20 * 16_000 + 8000 - (8 * 16_000 + 800));
        assert_eq!(seen[0].preview_start, Some(0));
        assert_eq!(seen[1].preview_start, Some(8 * 16_000 + 800));
        assert_eq!(seen[2].preview_start, seen[1].preview_start);
        assert_ne!(seen[3].preview_start, seen[2].preview_start);
        assert!(seen[4..].iter().all(|request| request.preview_start.is_none()));
        assert!(seen[1].draft.is_none());
        assert_eq!(seen[2].samples, seen[1].samples + 8000);
        assert_eq!(seen[2].draft.as_deref(), Some(after.text.as_str()));
        assert!(seen[3].draft.is_none());
        assert!(seen[..4].iter().all(|request| request.kind == seen[0].kind));
        assert!(seen[4..].iter().all(|request| request.kind == SttKind::Final && request.draft.is_none()));
        assert_eq!(seen[4..].iter().map(|request| request.samples).sum::<usize>(), 31 * 16_000);
    }

    #[test]
    fn preview_copies_only_a_window_and_filter_context_even_after_an_hour() {
        let rate = 16_000;
        for extra in [0, 1, rate - 1] {
            let samples = 3600 * rate + extra;
            let copied = samples - preview_offset(samples, rate, 35.0) * rate;
            assert_eq!(copied, 36 * rate + extra);
        }
        assert_eq!(preview_offset(34 * rate, rate, 35.0), 0);
    }

    #[test]
    fn sliding_preview_remains_preemptible_during_a_fresh_decode() {
        let (started, running) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        let mut first = true;
        let model = FakeStt(Box::new(move |request, job| {
            assert_eq!(request.kind, SttKind::Final);
            if first {
                first = false;
                started.send(()).unwrap();
                blocked.recv_timeout(Duration::from_secs(5)).unwrap();
                job.check()?;
            }
            Ok(Transcript::new("done".into()))
        }));
        let engine = testing::engine(Some(model), None);
        let mut session = engine.transcription(TranscribeOptions::new());
        session.push(&vec![0.1; 32001]);
        let preview = session.preview();
        running.recv_timeout(Duration::from_secs(5)).unwrap();
        let final_request = engine.transcribe_pcm(&[0.1; 1600], 16000, TranscribeOptions::new());
        release.send(()).unwrap();
        assert!(matches!(preview.wait(), Err(Error::Cancelled)));
        assert_eq!(final_request.wait().unwrap().text, "done");
    }

    #[test]
    fn sliding_previews_decode_the_exact_tail_without_reusing_a_draft() {
        for rates in [vec![], vec![100]] {
            let model = FakeStt(Box::new(|request, _| {
                assert_eq!(request.kind, SttKind::Final);
                assert!(request.preview_start.is_none() && request.draft.is_none());
                let pcm = &request.audio.values;
                assert_eq!(pcm.len(), 125);
                assert_eq!((pcm[0], pcm[124]), (376., 500.));
                let mut out = Transcript::new("tail".into());
                out.words.push(crate::Word { text: "tail".into(), start: 0., end: 1.25 });
                Ok(out)
            }));
            let engine = testing::engine_with(Some(model), None, |parts| {
                parts.stt.as_mut().unwrap().0.sample_rates = rates;
            });
            let mut session =
                engine.transcription(TranscribeOptions::new().timestamps().window_seconds(1.25)).sample_rate(100);
            session.push(&(0..501).map(|i| i as f32).collect::<Vec<_>>());
            for _ in 0..2 {
                let result = session.preview_at(200).wait().unwrap();
                assert!(result.preview);
                assert!((result.words[0].start - 5.76).abs() < 1e-9);
                assert!((result.words[0].end - 7.01).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn preview_honors_a_fractional_window_on_the_original_timeline() {
        let (model, _) = testing::counting_stt();
        let engine = testing::engine(Some(model), None);
        let mut session = engine.transcription(TranscribeOptions::new().timestamps().window_seconds(1.25));
        session.push(&vec![0.1; 10 * 16_000]);
        let preview = session.preview().wait().unwrap();
        assert_eq!(preview.text, "20000");
        assert_eq!(preview.words[0].start, 8.75);
        assert_eq!(preview.words[0].end, 10.0);
    }

    #[test]
    fn windowed_previews_preserve_absolute_word_times_and_input_errors() {
        for rate in [8_000, 16_000] {
            let (model, _) = testing::counting_stt();
            let engine = testing::engine(Some(model), None);
            let mut session = engine.transcription(TranscribeOptions::new().timestamps()).sample_rate(rate);
            session.push(&vec![0.1; 10 * rate as usize + 1]);
            let preview = session.preview().wait().unwrap();
            assert_eq!(preview.text, "32000");
            assert!((preview.words[0].end - session.duration()).abs() < 1e-8);
            session.reset();
            session.push(&[f32::NAN]);
            session.push(&vec![0.1; 10 * rate as usize]);
            assert!(matches!(session.preview().wait(), Err(Error::UnsupportedAudio(_))));
            assert!(matches!(session.finish().wait(), Err(Error::UnsupportedAudio(_))));
        }
    }

    #[test]
    fn invalid_session_rate_is_checked_before_resampling() {
        let engine = testing::engine(None, None);
        let mut session = engine.transcription(TranscribeOptions::new()).sample_rate(u32::MAX);
        session.push_samples(&Samples::new(vec![0.1], 16_000));
        assert!(session.is_empty());
        assert!(matches!(session.finish().wait(), Err(Error::UnsupportedAudio(_))));
    }

    #[test]
    fn nonfinite_audio_is_rejected_before_resampling() {
        let engine = testing::engine(None, None);
        let mut session = engine.transcription(TranscribeOptions::new());
        session.push_samples(&Samples::new(vec![f32::INFINITY; 48], 48_000));
        assert!(session.is_empty());
        assert!(matches!(session.finish().wait(), Err(Error::UnsupportedAudio(_))));
    }

    #[test]
    fn unusable_rates_are_reported_instead_of_swallowed() {
        let (model, log) = testing::counting_stt();
        let engine = testing::engine(Some(model), None);

        for rate in [0, 768_001] {
            let mut session = engine.transcription(TranscribeOptions::new()).sample_rate(rate);
            session.push(&[0.1; 100]);
            assert!(matches!(session.preview().wait(), Err(Error::UnsupportedAudio(_))), "rate {rate}");
            assert!(matches!(session.finish().wait(), Err(Error::UnsupportedAudio(_))), "rate {rate}");
        }

        // A refused clip makes the session fail until it is reset or finished.
        let mut session = engine.transcription(TranscribeOptions::new());
        session.push(&[0.1; 800]);
        session.push_samples(&Samples::new(vec![0.1; 10], 0));
        assert!(matches!(session.preview().wait(), Err(Error::UnsupportedAudio(_))));
        assert!(matches!(session.preview().wait(), Err(Error::UnsupportedAudio(_))), "the error is sticky");
        assert!(matches!(session.finish().wait(), Err(Error::UnsupportedAudio(_))));
        assert!(session.is_empty(), "finishing ends the damaged utterance");
        session.push(&[0.1; 400]);
        assert_eq!(session.finish().wait().unwrap().text, "400");

        session.push_samples(&Samples::new(vec![0.1; 10], 1_000_000));
        assert!(matches!(session.preview().wait(), Err(Error::UnsupportedAudio(_))));
        session.reset();
        session.push(&[0.1; 200]);
        assert_eq!(session.preview().wait().unwrap().text, "200");
        assert_eq!(log.lock().unwrap().len(), 2, "failures never reach the model");
    }
}
