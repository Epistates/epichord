//! Continuous recognition with explicit backpressure at pause boundaries.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use super::Transcription;
use crate::api::recognize::Pass;
use crate::api::{Engine, recognize, validate};
use crate::audio::{Samples, vad};
use crate::{Architecture, CancelToken, Error, Pending, Result, TranscribeOptions, Transcript};

impl Engine {
    /// Start a bounded session for continuous mono PCM at `rate` Hz.
    /// See [`ContinuousTranscription`] for the capture loop.
    pub fn continuous_transcription(&self, rate: u32, options: TranscribeOptions) -> Result<ContinuousTranscription> {
        validate::sample_rate(rate)?;
        let info = self.speech_to_text_info().ok_or(Error::NoModel("speech-to-text"))?;
        let options = validate::transcribe_options(info, &options)?;
        let seconds = info.window_seconds(&options);
        let window = (seconds * f64::from(rate)).floor() as usize;
        if window == 0 || window > isize::MAX as usize / (2 * size_of::<f32>()) {
            return Err(Error::invalid("the model window cannot be buffered at this sample rate"));
        }
        Ok(ContinuousTranscription {
            session: self.transcription(options).sample_rate(rate),
            seconds,
            window,
            offset: 0,
            skip_mutes: info.architecture == Architecture::CohereAsr,
        })
    }
}

/// A bounded transcription session. Keep the returned final segments in
/// your application. The session retains at most two windows of source PCM
/// and no history of committed text. Times are relative to the first push.
///
/// Push at most [`Self::window_samples`] at once, then drain ready segments
/// before pushing again. Each request borrows the session until it resolves.
/// On failure or cancellation, the same audio is available for retry.
/// A cut may split a word in continuous speech.
///
/// ```no_run
/// # fn demo(engine: epichord::Engine, blocks: impl Iterator<Item = Vec<f32>>) -> epichord::Result<()> {
/// let mut live = engine.continuous_transcription(16_000, Default::default())?;
/// for input in blocks {
///     for block in input.chunks(live.window_samples()) {
///         live.push(block)?;
///         while let Some(segment) = live.next_segment() {
///             println!("{}", segment.wait()?.text);
///         }
///     }
/// }
/// println!("{}", live.finish().wait()?.text);
/// # Ok(()) }
/// ```
#[derive(Debug)]
pub struct ContinuousTranscription {
    session: Transcription,
    seconds: f64,
    window: usize,
    offset: u64,
    skip_mutes: bool,
}

impl ContinuousTranscription {
    /// Maximum input block size, in samples at the source rate.
    pub fn window_samples(&self) -> usize {
        self.window
    }

    /// Number of uncommitted source samples.
    pub fn buffered_samples(&self) -> usize {
        self.session.audio.len()
    }

    /// Seconds of input accepted since the last successful finish or reset.
    pub fn duration(&self) -> f64 {
        (self.offset as f64 + self.buffered_samples() as f64) / f64::from(self.session.rate)
    }

    /// Append one complete block. Returns [`Error::Busy`] if a segment needs
    /// draining. On any error no input is consumed.
    pub fn push(&mut self, samples: &[f32]) -> Result<()> {
        if samples.len() > self.window {
            return Err(Error::UnsupportedAudio(format!("push at most {} samples per block", self.window)));
        }
        if self.buffered_samples() > self.window {
            return Err(Error::Busy);
        }
        if samples.iter().any(|v| !v.is_finite()) {
            return Err(Error::UnsupportedAudio("the audio contains NaN or infinite samples".into()));
        }
        let audio = &mut self.session.audio;
        if audio.len() + samples.len() > audio.capacity() && audio.capacity() > self.window {
            audio.reserve_exact(2 * self.window - audio.len());
        }
        audio.extend_from_slice(samples);
        Ok(())
    }

    /// Preview only the uncommitted audio, keeping absolute word times.
    pub fn preview(&self) -> Pending<Transcript> {
        self.session.preview_at(self.offset)
    }

    /// Finalize the next pause-delimited segment once more than a window
    /// has arrived. A successful result consumes only that segment.
    pub fn next_segment(&mut self) -> Option<PendingSegment<'_>> {
        if self.buffered_samples() <= self.window {
            return None;
        }
        let count = vad::first_cut(&self.session.audio[..=self.window], self.session.rate, self.seconds);
        Some(self.submit(count, false))
    }

    /// Transcribe all remaining audio and start a new timeline on success.
    pub fn finish(&mut self) -> PendingSegment<'_> {
        self.submit(self.buffered_samples(), true)
    }

    /// Discard pending audio and restart the timeline at zero.
    pub fn reset(&mut self) {
        self.session.reset();
        self.offset = 0;
    }

    fn submit(&mut self, count: usize, finish: bool) -> PendingSegment<'_> {
        let session = &self.session;
        let pcm = &session.audio[..count];
        let pending = if pcm.is_empty() || (self.skip_mutes && pcm.iter().all(|&v| v == 0.0)) {
            Pending::ready(Ok(Transcript::default()))
        } else {
            let draft = if finish { session.previous_text(0) } else { None };
            session.engine.recognize_live(
                Samples::new(pcm.to_vec(), session.rate),
                &session.options,
                Pass::Final,
                draft,
                None,
            )
        };
        PendingSegment { stream: self, pending, count, finish }
    }

    fn accept(&mut self, mut transcript: Transcript, count: usize, finish: bool) -> Transcript {
        recognize::shift(&mut transcript, self.offset as f64 / f64::from(self.session.rate));
        if finish {
            self.reset();
        } else {
            self.session.audio.drain(..count);
            self.session.reset_draft();
            self.offset += count as u64;
        }
        transcript
    }
}

/// A request for a final segment. Wait or await to receive
/// the transcript and release its source audio. Drop to cancel and retry.
#[must_use = "dropping the request retains the audio for retry"]
pub struct PendingSegment<'a> {
    stream: &'a mut ContinuousTranscription,
    pending: Pending<Transcript>,
    count: usize,
    finish: bool,
}

impl PendingSegment<'_> {
    /// Wait for this segment. Failed requests retain the original audio.
    pub fn wait(self) -> Result<Transcript> {
        let transcript = self.pending.wait()?;
        Ok(self.stream.accept(transcript, self.count, self.finish))
    }

    /// Wait up to `timeout`. On timeout the request remains active. A
    /// successful result consumes the audio exactly once.
    pub fn wait_timeout(&mut self, timeout: std::time::Duration) -> Option<Result<Transcript>> {
        let result = self.pending.wait_timeout(timeout)?;
        Some(result.map(|transcript| self.stream.accept(transcript, self.count, self.finish)))
    }

    /// Cancellation token that can be shared with another thread.
    pub fn token(&self) -> &CancelToken {
        self.pending.token()
    }
}

impl Future for PendingSegment<'_> {
    type Output = Result<Transcript>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let transcript = std::task::ready!(Pin::new(&mut this.pending).poll(cx))?;
        Poll::Ready(Ok(this.stream.accept(transcript, this.count, this.finish)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::testing::{self, FakeStt};
    use crate::models::SttKind;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn an_hour_of_input_stays_bounded_and_commits_every_sample_once() {
        // A low-rate custom recognizer makes every source sample easy to check.
        let (model, log) = testing::counting_stt();
        let engine = testing::engine_with(Some(model), None, |parts| {
            let info = &mut parts.stt.as_mut().unwrap().0;
            info.architecture = Architecture::CustomSpeechToText;
            info.max_seconds = 20.0;
            info.sample_rates.clear();
        });
        for block_len in [137, 2000] {
            let mut live = engine.continuous_transcription(100, TranscribeOptions::new().timestamps()).unwrap();
            let input = vec![0.0; 360_000];
            let mut end = 0.0;
            for block in input.chunks(block_len) {
                live.push(block).unwrap();
                assert!(live.buffered_samples() <= 2 * live.window_samples());
                while let Some(segment) = live.next_segment() {
                    let result = testing::block_on(segment).unwrap();
                    assert!(!result.preview);
                    assert!((result.words[0].start - end).abs() < 1e-8);
                    end = result.words[0].end;
                }
                assert!(live.buffered_samples() <= live.window_samples());
            }
            assert_eq!(live.duration(), 3600.0);
            let preview = live.preview().wait().unwrap();
            assert!(preview.preview);
            assert!((preview.words[0].start - end).abs() < 1e-8);
            let tail = live.finish().wait().unwrap();
            assert_eq!(preview.words, tail.words);
            assert!((tail.words[0].end - 3600.0).abs() < 1e-8);
            assert_eq!(live.duration(), 0.0);
            assert_eq!(live.finish().wait().unwrap(), Transcript::default());
            let mut seen = log.lock().unwrap();
            let total = seen.iter().filter(|r| r.kind == SttKind::Final).map(|r| r.samples).sum::<usize>();
            assert_eq!(total, input.len());
            seen.clear();
        }
    }

    #[test]
    fn validates_blocks_and_applies_backpressure_without_losing_the_tail() {
        let engine = testing::engine(Some(testing::counting_stt().0), None);
        assert!(engine.continuous_transcription(0, Default::default()).is_err());
        assert!(engine.continuous_transcription(16_000, TranscribeOptions::new().language("xx")).is_err());
        let mut live = engine.continuous_transcription(16_000, TranscribeOptions::new().window_seconds(1.25)).unwrap();
        assert_eq!(live.window_samples(), 20_000);
        assert!(live.push(&vec![0.1; 20_001]).is_err());
        assert!(live.push(&[0.2, f32::INFINITY]).is_err());
        assert_eq!(live.buffered_samples(), 0);
        live.push(&vec![0.1; 20_000]).unwrap();
        assert!(live.next_segment().is_none());
        live.push(&[0.2]).unwrap();
        assert!(matches!(live.push(&[0.3]), Err(Error::Busy)));
        assert_eq!(live.buffered_samples(), 20_001);
        drop(live.next_segment().unwrap());
        assert_eq!(live.buffered_samples(), 20_001);
        live.next_segment().unwrap().wait().unwrap();
        assert!(live.buffered_samples() <= live.window_samples());
        assert!(live.buffered_samples() >= 160);
        live.reset();
        assert_eq!(live.duration(), 0.0);
    }

    #[test]
    fn failed_and_cancelled_requests_are_retryable() {
        let (started, running) = mpsc::channel();
        let mut calls = 0;
        let model = FakeStt(Box::new(move |request, job| {
            calls += 1;
            match calls {
                1 => {
                    started.send(()).unwrap();
                    while !job.is_cancelled() {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(Error::Cancelled)
                }
                2 | 4 => Err(Error::Backend("test failure".into())),
                _ => Ok(Transcript::new(request.audio.len().to_string())),
            }
        }));
        let engine = testing::engine(Some(model), None);
        let mut live = engine.continuous_transcription(16_000, Default::default()).unwrap();
        live.push(&vec![0.1; 32_000]).unwrap();
        live.push(&[0.1; 900]).unwrap();
        let mut request = live.next_segment().unwrap();
        running.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(request.wait_timeout(Duration::ZERO).is_none());
        request.token().cancel();
        assert!(request.wait().unwrap_err().is_cancelled());
        assert!(live.next_segment().unwrap().wait().is_err());
        assert_eq!(live.buffered_samples(), 32_900);
        let first = live.next_segment().unwrap().wait().unwrap();
        assert!(live.finish().wait().is_err());
        let tail = testing::block_on(live.finish()).unwrap();
        assert_eq!(first.text.parse::<usize>().unwrap() + tail.text.parse::<usize>().unwrap(), 32_900);
    }

    #[test]
    fn a_mute_advances_the_timeline_without_an_inference_request() {
        let (model, log) = testing::counting_stt();
        let engine = testing::engine(Some(model), None);
        let mut live = engine.continuous_transcription(16_000, TranscribeOptions::new().timestamps()).unwrap();
        live.push(&[0.0; 32_000]).unwrap();
        live.push(&[0.1; 1600]).unwrap();
        assert_eq!(live.next_segment().unwrap().wait().unwrap(), Transcript::default());
        assert!(log.lock().unwrap().is_empty());
        let tail = live.finish().wait().unwrap();
        assert!(tail.words[0].start > 1.0);
        assert!((tail.words[0].end - 2.1).abs() < 1e-8);
    }
}
