//! Conversation endpoints, rolling previews and speculative final recognition.
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;
mod dictation;
mod playback;
use playback::{Overlap, Reference};

use super::Transcription;
use crate::api::validate;
use crate::{Engine, Error, LiveOptions, Pending, Result, Samples, TranscribeOptions, Transcript};

const MAX_FINALS: usize = 4;
struct Frames {
    dictation: bool,
    onset: usize,
    prepare: usize,
    end: usize,
    cap: usize,
}

impl Frames {
    fn new(options: LiveOptions) -> Result<Self> {
        let frames = |ms: u32| ms.div_ceil(10) as usize;
        let onset = frames(options.speech_onset_ms);
        let prepare = frames(options.prepare_after_ms);
        let end = frames(options.endpoint_ms);
        if !(1..=3600).contains(&options.max_utterance_seconds) {
            return Err(Error::invalid("max_utterance_seconds must be 1–3600"));
        }
        let cap = options.max_utterance_seconds as usize * 100;
        if onset == 0 || onset >= cap || end == 0 || end >= cap {
            return Err(Error::invalid(
                "speech_onset_ms and endpoint_ms must be positive and shorter than the turn cap",
            ));
        }
        if prepare >= end {
            return Err(Error::invalid(
                "prepare_after_ms must precede endpoint_ms after rounding up to 10 ms, or be zero",
            ));
        }
        Ok(Self { dictation: options.dictation, onset, prepare, end, cap })
    }
}

impl Engine {
    /// Start automatic turn detection for mono microphone audio. See [LiveTranscription].
    pub fn live_transcription(&self, rate: u32, options: TranscribeOptions) -> Result<LiveTranscription> {
        self.live_transcription_with(rate, options, LiveOptions::default())
    }

    /// Start a live session with custom turn timings. The cap is 1–3600 seconds.
    /// Onset and endpoint must be positive and below the cap. Preparation must
    /// precede confirmation after rounding, or be disabled with zero.
    pub fn live_transcription_with(
        &self,
        rate: u32,
        options: TranscribeOptions,
        timing: LiveOptions,
    ) -> Result<LiveTranscription> {
        let frames = Frames::new(timing)?;
        validate::sample_rate(rate)?;
        if rate < 1000 {
            return Err(Error::UnsupportedAudio("live input requires at least 1000 Hz".into()));
        }
        let info = self.speech_to_text_info().ok_or(Error::NoModel("speech-to-text"))?;
        let options = validate::transcribe_options(info, &options)?;
        let frame = ((rate + 50) / 100) as usize;
        if frames.cap > isize::MAX as usize / size_of::<f32>() / frame {
            return Err(Error::invalid("turn cap exceeds addressable PCM size"));
        }
        Ok(LiveTranscription {
            frames,
            session: self.transcription(options).sample_rate(rate),
            frame,
            partial: Vec::with_capacity(frame),
            lead: VecDeque::with_capacity(frame * 26),
            floor: 0.002,
            threshold: None,
            voiced: 0,
            quiet: 0,
            since: 0,
            first: true,
            interval: 28.0,
            preview: None,
            latest: None,
            prediction: None,
            finals: VecDeque::new(),
            playback: None,
            overlap: Overlap::default(),
            interrupted: false,
        })
    }
}

/// Automatic conversation turns. Feed up to 100 ms per [push](Self::push)
/// and drain [poll](Self::poll) after each block. Neither waits for inference.
/// Each final and its word times are relative to one turn, including pre-roll.
/// The session keeps up to four unread finals and the latest preview.
/// Use a capture consumer thread since queuing inference can allocate.
///
/// Frames are approximately 10 ms. By default speech begins after nine voiced frames.
/// A possible final is computed after 240 ms of quiet and only released
/// after 480 ms if the predicted tail remained quiet. Turns longer than
/// 24 seconds are split. [Flush](Self::flush) ends an active turn immediately.
pub struct LiveTranscription {
    frames: Frames,
    session: Transcription,
    frame: usize,
    partial: Vec<f32>,
    lead: VecDeque<f32>,
    floor: f32,
    threshold: Option<f32>,
    voiced: usize,
    quiet: usize,
    since: usize,
    first: bool,
    interval: f64,
    preview: Option<(Instant, Pending<Transcript>)>,
    latest: Option<Transcript>,
    prediction: Option<Pending<Transcript>>,
    finals: VecDeque<(Pending<Transcript>, Overlap)>,
    playback: Option<Arc<Reference>>,
    overlap: Overlap,
    interrupted: bool,
}

impl LiveTranscription {
    /// Optional words currently playing. Each turn snapshots the reference
    /// at speech onset, so late results cannot interrupt an unrelated reply.
    /// Pass None when playback ends. Matching transcripts are suppressed,
    /// including intentional repetitions. Supply only the current phrase.
    pub fn set_playback_text(&mut self, text: Option<&str>) {
        self.interrupted = false;
        self.playback = text.filter(|s| !s.trim().is_empty()).map(|s| Arc::new(Reference::new(s)));
    }

    /// After polling, take a one-shot interruption signal for the current
    /// playback. Requires [Self::set_playback_text]. The host stops playback.
    pub fn take_interruption(&mut self) -> bool {
        std::mem::take(&mut self.interrupted)
    }

    /// Override adaptive onset detection with a fixed RMS threshold in dBFS.
    /// Pass None to restore adaptation.
    pub fn set_threshold_db(&mut self, db: Option<f32>) -> Result<()> {
        if db.is_some_and(|x| !(-56.0..=-20.0).contains(&x)) {
            return Err(Error::invalid("threshold must be between -56 and -20 dBFS"));
        }
        self.threshold = db.map(|x| 10f32.powf(x / 20.0));
        Ok(())
    }

    /// True from speech onset through the quiet confirmation interval.
    pub fn active(&self) -> bool {
        !self.session.is_empty()
    }

    /// True while holding a speculative final for confirmation.
    pub fn preparing(&self) -> bool {
        self.prediction.is_some()
    }

    /// Maximum accepted block length, in mono samples.
    pub fn block_samples(&self) -> usize {
        // A carried tail can already have enough voice to end on quiet.
        let minimum = if self.frames.dictation { self.frames.end } else { self.frames.onset + self.frames.end };
        self.frame * 10.min(minimum)
    }

    /// Append one block. During playback request the first preview after
    /// 160 ms of active speech to check for an interruption. Returns
    /// [Error::Busy] without consuming input when four finals need draining.
    pub fn push(&mut self, pcm: &[f32], playing: bool) -> Result<()> {
        if pcm.len() > self.block_samples() {
            return Err(Error::invalid("live block exceeds block_samples"));
        }
        if pcm.iter().any(|v| !v.is_finite()) {
            return Err(Error::UnsupportedAudio("non-finite microphone input".into()));
        }
        if self.finals.len() == MAX_FINALS {
            return Err(Error::Busy);
        }
        self.collect_preview();
        let mut input = pcm;
        while !input.is_empty() {
            let n = input.len().min(self.frame - self.partial.len());
            self.partial.extend_from_slice(&input[..n]);
            input = &input[n..];
            if self.partial.len() == self.frame {
                self.process_frame(playing);
                self.partial.clear();
            }
        }
        Ok(())
    }

    fn process_frame(&mut self, playing: bool) {
        let power = self.partial.iter().map(|x| x * x).sum::<f32>();
        let rms = (power / self.frame as f32).sqrt();
        let auto = (self.floor * 3.5).max(0.009);
        let dictation = self.frames.dictation;
        let loud = rms > self.threshold.unwrap_or(if dictation { 0.002 } else { auto });
        if dictation {
            if !self.active() {
                if self.partial.iter().all(|&v| v == 0.0) {
                    return;
                }
                self.overlap.reference = self.playback.clone();
            }
            if self.voiced < self.frames.onset {
                if loud {
                    self.voiced += 1;
                } else if self.quiet >= 12 {
                    self.voiced = 0;
                }
            }
        } else if !self.active() {
            if rms <= auto {
                self.floor = self.floor * 0.97 + rms * 0.03;
            }
            if self.lead.len() >= 26.max(self.frames.onset) * self.frame {
                self.lead.drain(..self.frame);
            }
            self.lead.extend(&self.partial);
            self.voiced = if loud { self.voiced + 1 } else { 0 };
            if self.voiced >= self.frames.onset {
                self.overlap.reference = self.playback.clone();
                self.session.audio.extend(self.lead.drain(..));
                self.voiced = 0;
            }
            return;
        }
        self.session.audio.extend_from_slice(&self.partial);
        self.since += 1;
        self.quiet = if loud { 0 } else { self.quiet + 1 };
        let silent = !loud && self.partial.iter().all(|x| x.abs() <= 0.001);
        if !silent {
            self.prediction = None;
        }
        let cap = self.session.audio.len() >= self.frames.cap * self.frame;
        let eligible = !dictation || self.voiced >= self.frames.onset;
        if cap && dictation {
            self.cut_dictation();
        } else if (eligible && self.quiet == self.frames.end) || cap {
            self.commit(!cap);
        } else if eligible
            && self.frames.prepare != 0
            && self.quiet == self.frames.prepare
            && silent
            && self.session.audio.len() + self.frame * (self.frames.end - self.quiet) < self.frames.cap * self.frame
        {
            let mut values = self.session.audio.clone();
            values.resize(values.len() + self.frame * (self.frames.end - self.quiet), 0.0);
            self.prediction = Some(self.session.engine.prepare_final(
                Samples::new(values, self.session.rate),
                self.session.options.clone(),
                self.session.previous_text(0),
            ));
        } else {
            let interrupt = (playing || self.overlap.reference.is_some()) && self.first;
            let interval = if interrupt { 16 } else { self.interval.round() as usize };
            if self.since >= interval
                && (loud || interrupt || (dictation && rms > 0.0))
                && self.prediction.is_none()
                && self.preview.is_none()
            {
                self.first = false;
                self.since = 0;
                self.preview = Some((Instant::now(), self.session.preview()));
            }
        }
    }

    fn collect_preview(&mut self) {
        if let Some((start, request)) = &mut self.preview
            && let Some(result) = request.try_take()
        {
            let elapsed = start.elapsed().as_secs_f64();
            self.preview = None;
            if let Ok(transcript) = result {
                self.interval = (elapsed * 600.0).clamp(28.0, 135.0).max(self.interval * 0.6);
                self.latest = Some(transcript);
            }
        }
    }

    fn commit(&mut self, confirm: bool) {
        self.preview = None;
        self.latest = None;
        let prediction = self.prediction.take().filter(|_| confirm);
        // Keep the same decode when it is still running. A real request
        // may already have preempted it, so retry refused or failed jobs.
        let prepared = prediction.and_then(|mut job| {
            if self.session.engine.confirm_prediction(&job) {
                Some(job)
            } else {
                job.try_take()?.ok().map(|text| Pending::ready(Ok(text)))
            }
        });
        let pending = if let Some(job) = prepared {
            self.session.reset();
            job
        } else {
            self.session.finish()
        };
        self.finals.push_back((pending, std::mem::take(&mut self.overlap)));
        self.voiced = 0;
        self.since = 0;
        self.quiet = 0;
        self.first = true;
    }

    /// Take the oldest final or latest preview, if ready. Errors from
    /// final recognition are returned once. Preview failures are skipped.
    pub fn poll(&mut self) -> Option<Result<Transcript>> {
        self.collect_preview();
        while let Some((p, overlap)) = self.finals.front_mut() {
            let result = p.try_take()?;
            let accept = result.as_ref().is_err()
                || result.as_ref().is_ok_and(|t| Self::accept(&self.playback, overlap, t, &mut self.interrupted));
            self.finals.pop_front();
            if accept {
                return Some(result);
            }
        }
        let preview = self.latest.take()?;
        Self::accept(&self.playback, &mut self.overlap, &preview, &mut self.interrupted).then_some(Ok(preview))
    }

    fn accept(
        current: &Option<Arc<Reference>>,
        overlap: &mut Overlap,
        text: &Transcript,
        interrupted: &mut bool,
    ) -> bool {
        let mut stop = false;
        let accepted = overlap.accept(&text.text, text.preview, &mut stop);
        if stop
            && let (Some(original), Some(active)) = (&overlap.reference, current)
            && Arc::ptr_eq(original, active)
        {
            *interrupted = true;
        }
        accepted
    }

    /// Number of submitted or ready finals still to drain with [Self::poll].
    pub fn pending_finals(&self) -> usize {
        self.finals.len()
    }

    /// End capture, retaining all active audio including a partial frame.
    /// Discards idle lead-in. Poll until [Self::pending_finals] is zero.
    pub fn flush(&mut self) -> Result<()> {
        if self.active() || (self.frames.dictation && self.partial.iter().any(|&v| v != 0.0)) {
            if self.finals.len() == MAX_FINALS {
                return Err(Error::Busy);
            }
            self.session.audio.append(&mut self.partial);
            self.commit(false);
        }
        self.partial.clear();
        self.lead.clear();
        self.voiced = 0;
        Ok(())
    }

    /// Cancel all work and discard audio, results and learned room levels.
    pub fn reset(&mut self) {
        self.preview = None;
        self.prediction = None;
        self.latest = None;
        self.finals.clear();
        self.overlap = Overlap::default();
        self.set_playback_text(None);
        self.session.reset();
        self.partial.clear();
        self.lead.clear();
        self.voiced = 0;
        self.since = 0;
        self.quiet = 0;
        self.first = true;
        self.floor = 0.002;
        self.interval = 28.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::testing::{self, FakeStt, Log};
    use std::time::Duration;

    fn setup() -> (LiveTranscription, Log) {
        let (counter, log) = testing::counting_stt();
        let engine = testing::engine(Some(counter), None);
        (engine.live_transcription(16000, Default::default()).unwrap(), log)
    }

    fn feed(live: &mut LiveTranscription, level: f32, frames: usize) {
        for _ in 0..frames {
            live.push(&[level; 160], false).unwrap();
        }
    }

    fn until(mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !done() {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
    }

    fn final_text(live: &mut LiveTranscription) -> String {
        until(|| live.finals.front().is_some_and(|(job, _)| job.is_finished()));
        let result = live.poll().unwrap().unwrap();
        assert!(!result.preview);
        result.text
    }

    #[test]
    fn dictation_keeps_soft_input_and_partial_frames_until_flush() {
        let (counter, _) = testing::counting_stt();
        let engine = testing::engine(Some(counter), None);
        let mut live = engine.live_transcription_with(16000, Default::default(), LiveOptions::dictation()).unwrap();
        feed(&mut live, 0., 100);
        assert!(!live.active());
        feed(&mut live, 0.0001, 100);
        feed(&mut live, 0., 80);
        assert_eq!(live.pending_finals(), 0);
        live.flush().unwrap();
        assert_eq!(final_text(&mut live), (180 * 160).to_string());
        live.push(&[0.0001; 33], false).unwrap();
        live.flush().unwrap();
        assert_eq!(final_text(&mut live), "33");
    }

    #[test]
    fn dictation_carries_the_tail_from_the_latest_pause_without_requiring_new_onset() {
        let (counter, _) = testing::counting_stt();
        let engine = testing::engine_with(Some(counter), None, |parts| {
            parts.stt.as_mut().unwrap().0.max_seconds = 6.0;
        });
        let timing = LiveOptions::dictation().max_utterance_seconds(6);
        let mut live = engine.live_transcription_with(16000, Default::default(), timing).unwrap();
        feed(&mut live, 0.1, 310);
        feed(&mut live, 0., 55);
        feed(&mut live, 0.1, 55);
        feed(&mut live, 0., 30);
        feed(&mut live, 0.1, 150);
        assert_eq!(final_text(&mut live), (435 * 160).to_string());
        feed(&mut live, 0., 74);
        assert!(live.active());
        feed(&mut live, 0., 1);
        assert_eq!(final_text(&mut live), (240 * 160).to_string());
    }

    #[test]
    fn asymmetric_timing_predicts_only_the_remaining_frames() {
        let (counter, log) = testing::counting_stt();
        let engine = testing::engine(Some(counter), None);
        let timing = LiveOptions::new().speech_onset_ms(41).prepare_after_ms(70).endpoint_ms(210);
        let mut live = engine.live_transcription_with(16000, Default::default(), timing).unwrap();
        feed(&mut live, 0.1, 4);
        assert!(!live.active());
        feed(&mut live, 0.1, 1);
        assert!(live.active());
        feed(&mut live, 0., 6);
        assert!(!live.preparing());
        feed(&mut live, 0., 1);
        until(|| live.prediction.as_ref().unwrap().is_finished());
        feed(&mut live, 0., 13);
        assert!(live.active());
        feed(&mut live, 0., 1);
        assert_eq!(final_text(&mut live), (26 * 160).to_string());
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn preparation_can_be_disabled_and_timings_survive_reset() {
        let (counter, _) = testing::counting_stt();
        let engine = testing::engine(Some(counter), None);
        let timing = LiveOptions::new().prepare_after_ms(0).endpoint_ms(100).max_utterance_seconds(1);
        let mut live = engine.live_transcription_with(16000, Default::default(), timing).unwrap();
        feed(&mut live, 0.1, 9);
        feed(&mut live, 0., 5);
        assert!(!live.preparing());
        feed(&mut live, 0., 5);
        assert_eq!(final_text(&mut live), (19 * 160).to_string());
        live.reset();
        feed(&mut live, 0.1, 100);
        assert_eq!(final_text(&mut live), "16000");
        for invalid in [
            timing.speech_onset_ms(0),
            timing.prepare_after_ms(99),
            timing.endpoint_ms(0),
            timing.max_utterance_seconds(0),
        ] {
            assert!(engine.live_transcription_with(16000, Default::default(), invalid).is_err());
        }
    }

    #[test]
    fn quiet_confirmation_reuses_one_decode_and_preserves_preroll() {
        let (mut live, log) = setup();
        feed(&mut live, 0.0, 100);
        feed(&mut live, 0.1, 8);
        assert!(!live.active());
        feed(&mut live, 0.1, 1);
        assert_eq!(live.session.audio.len(), 26 * 160);
        feed(&mut live, 0., 23);
        assert!(!live.preparing());
        feed(&mut live, 0., 1);
        until(|| live.prediction.as_ref().unwrap().is_finished());
        feed(&mut live, 0., 23);
        assert!(live.poll().is_none());
        feed(&mut live, 0., 1);
        assert_eq!(live.poll().unwrap().unwrap().text, (74 * 160).to_string());
        assert_eq!(log.lock().unwrap().len(), 1);
        assert!(!live.active());
    }

    #[test]
    fn one_soft_sample_in_last_frame_forces_real_audio() {
        let model =
            FakeStt(Box::new(|request, _| Ok(Transcript::new(request.audio.values.last().unwrap().to_string()))));
        let engine = testing::engine(Some(model), None);
        let mut live = engine.live_transcription(16000, Default::default()).unwrap();
        feed(&mut live, 0.1, 9);
        feed(&mut live, 0., 47);
        until(|| live.prediction.as_ref().unwrap().is_finished());
        live.push(&[0.; 159], false).unwrap();
        live.push(&[0.002], false).unwrap();
        assert_eq!(final_text(&mut live), "0.002");
    }

    #[test]
    fn speech_resumes_and_flush_keeps_partial_frame() {
        let (mut live, _) = setup();
        feed(&mut live, 0.1, 9);
        feed(&mut live, 0., 24);
        assert!(live.preparing());
        feed(&mut live, 0.1, 1);
        assert!(!live.preparing());
        assert_eq!(live.pending_finals(), 0);
        live.push(&[0.1; 17], false).unwrap();
        live.flush().unwrap();
        assert_eq!(final_text(&mut live), (34 * 160 + 17).to_string());
    }

    #[test]
    fn interrupt_preview_is_early_and_cadence_recovers_from_slow_work() {
        let (mut live, _) = setup();
        feed(&mut live, 0.1, 24);
        assert!(live.preview.is_none());
        live.push(&[0.; 160], true).unwrap();
        let (start, request) = live.preview.as_mut().unwrap();
        *start -= Duration::from_secs(1);
        until(|| request.is_finished());
        assert!(live.poll().unwrap().unwrap().preview);
        assert_eq!(live.interval, 135.);
        feed(&mut live, 0.1, 134);
        assert!(live.preview.is_none());
        feed(&mut live, 0.1, 1);
        until(|| live.preview.as_ref().unwrap().1.is_finished());
        live.preview.as_mut().unwrap().0 = Instant::now();
        assert!(live.poll().unwrap().unwrap().preview);
        assert_eq!(live.interval, 81.);
    }

    #[test]
    fn rejected_or_failed_preparation_retries_at_confirmation() {
        let mut first = true;
        let model = FakeStt(Box::new(move |_, _| {
            if std::mem::take(&mut first) {
                return Err(Error::Cancelled);
            }
            Ok(Transcript::new("confirmed".into()))
        }));
        let engine = testing::engine(Some(model), None);
        let mut live = engine.live_transcription(16000, Default::default()).unwrap();
        feed(&mut live, 0.1, 9);
        feed(&mut live, 0., 24);
        until(|| live.prediction.as_ref().unwrap().is_finished());
        feed(&mut live, 0., 24);
        assert_eq!(final_text(&mut live), "confirmed");
    }

    #[test]
    fn slow_prediction_is_promoted_without_restarting_or_losing_priority() {
        use std::sync::mpsc;
        let (started, entered) = mpsc::channel();
        let (release, hold) = mpsc::channel();
        let mut first = true;
        let model = FakeStt(Box::new(move |_, job| {
            if std::mem::take(&mut first) {
                started.send(()).unwrap();
                hold.recv_timeout(Duration::from_secs(5)).unwrap();
                job.check()?;
                return Ok(Transcript::new("original".into()));
            }
            Ok(Transcript::new("later".into()))
        }));
        let engine = testing::engine(Some(model), None);
        let mut live = engine.live_transcription(16000, Default::default()).unwrap();
        feed(&mut live, 0.1, 9);
        feed(&mut live, 0., 24);
        entered.recv_timeout(Duration::from_secs(5)).unwrap();
        feed(&mut live, 0., 24);
        let later = engine.transcribe_pcm(&[0.1; 1600], 16000, Default::default());
        release.send(()).unwrap();
        assert_eq!(final_text(&mut live), "original");
        assert_eq!(later.wait().unwrap().text, "later");
    }

    #[test]
    fn controls_interrupt_only_the_original_playback_and_echo_finals_are_filtered() {
        let (mut live, _) = setup();
        live.set_playback_text(Some("Your notes"));
        feed(&mut live, 0.1, 9);
        let mut control = Transcript::new("No!".into());
        control.preview = true;
        live.latest = Some(control);
        assert!(live.poll().unwrap().unwrap().preview);
        assert!(live.take_interruption());
        assert!(!live.take_interruption());
        live.reset();
        live.set_playback_text(Some("1440"));
        feed(&mut live, 0.1, 9);
        live.flush().unwrap();
        live.set_playback_text(Some("New phrase"));
        until(|| live.finals.front().unwrap().0.is_finished());
        assert!(live.poll().is_none());
        assert_eq!(live.pending_finals(), 0);
        feed(&mut live, 0.1, 9);
        live.flush().unwrap();
        live.set_playback_text(Some("Another phrase"));
        assert_eq!(final_text(&mut live), "1440");
        assert!(!live.take_interruption());
    }

    #[test]
    fn bounded_finals_invalid_input_and_reset() {
        let (mut live, _) = setup();
        assert!(live.set_threshold_db(Some(f32::NAN)).is_err());
        assert!(live.push(&[0.; 1601], false).is_err());
        assert!(live.push(&[f32::INFINITY], false).is_err());
        for _ in 0..MAX_FINALS {
            feed(&mut live, 0.1, 9);
            live.flush().unwrap();
        }
        assert!(matches!(live.push(&[0.1; 160], false), Err(Error::Busy)));
        assert!(live.partial.is_empty());
        live.reset();
        assert_eq!(live.pending_finals(), 0);
        assert!(live.poll().is_none());
        assert!(!live.active());
    }
}
