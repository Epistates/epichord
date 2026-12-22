//! Streaming synthesis: audio per phrase, as soon as it is ready.

use std::fmt;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::task::{Poll, Waker};
use std::time::{Duration, Instant};

use super::Engine;

use crate::audio::Samples;
use crate::error::{Error, Result};
use crate::runtime::{CancelToken, Pending};

// There is one producer and one reader. Notify after publishing a phrase
// and after disconnecting, including when the worker refuses a queued job.
#[derive(Default, Clone)]
struct Reader(Arc<Mutex<Option<Waker>>>);

impl Reader {
    fn replace(&self, next: Option<Waker>) -> Option<Waker> {
        std::mem::replace(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()), next)
    }

    fn wake(&self) {
        if let Some(waker) = self.replace(None) {
            waker.wake();
        }
    }
}

pub(super) struct PhraseSender {
    sender: Option<Sender<Samples>>,
    reader: Reader,
}

impl PhraseSender {
    pub(super) fn send(&self, phrase: Samples) -> Result<()> {
        self.sender.as_ref().expect("live sender").send(phrase).map_err(|_| Error::Cancelled)?;
        self.reader.wake();
        Ok(())
    }
}

impl Drop for PhraseSender {
    fn drop(&mut self) {
        drop(self.sender.take());
        self.reader.wake();
    }
}

/// The phrases of one synthesis, in order, as they are produced.
///
/// An iterator of `Result<Samples>`: each item is one phrase of audio at
/// [`sample_rate`](Self::sample_rate). Iteration blocks until the next phrase
/// is ready and ends after the last. A failure is yielded once, as the final
/// item. **Dropping the stream cancels the synthesis**, so a player can simply
/// stop reading. The stream retains the engine until the stream is dropped.
///
/// ```no_run
/// # fn demo(engine: epichord::Engine) -> epichord::Result<()> {
/// use epichord::SpeakOptions;
/// for phrase in engine.speak_stream("First sentence. Second sentence.", SpeakOptions::new()) {
///     let phrase = phrase?; // hand `phrase.values` to the audio device here
///     println!("{} samples at {} Hz", phrase.values.len(), phrase.rate);
/// }
/// # Ok(()) }
/// ```
pub struct SpeechStream {
    phrases: Receiver<Samples>,
    reader: Reader,
    /// The synthesis job; its result is the stream's final status.
    job: Option<Pending<()>>,
    rate: u32,
    // Dropping this sender wakes a blocked producer before engine shutdown.
    read: Option<Sender<()>>,
    // Drop the receiver and cancel the job before releasing the last worker owner.
    _engine: Option<Engine>,
}

impl SpeechStream {
    /// A stream and the sender the synthesis job writes phrases to.
    pub(super) fn channel(rate: u32, engine: Option<Engine>) -> (PhraseSender, Self) {
        let (sender, phrases) = mpsc::channel();
        let reader = Reader::default();
        let producer = PhraseSender { sender: Some(sender), reader: reader.clone() };
        (producer, Self { phrases, reader, job: None, rate, read: None, _engine: engine })
    }

    /// Return one credit per phrase read. The producer spends the initial
    /// credits before waiting, so even a huge limit needs no preallocation.
    pub(crate) fn limit(&mut self, capacity: usize) -> impl FnMut(&CancelToken) -> Result<()> + use<> {
        let (read, receipts) = mpsc::channel();
        self.read = Some(read);
        let mut remaining = capacity;
        move |job| {
            remaining -= 1;
            if remaining == 0 {
                receipts.recv().map_err(|_| Error::Cancelled)?;
                job.check()?;
                remaining = 1;
            }
            Ok(())
        }
    }

    fn wake_producer(&self) {
        if let Some(read) = &self.read {
            let _ = read.send(());
        }
    }

    /// Attach the queued job.
    pub(crate) fn started(mut self, job: Pending<()>) -> Self {
        self.job = Some(job);
        self
    }

    /// A stream that yields `error` and ends.
    pub(crate) fn failed(error: Error) -> Self {
        let (_, stream) = Self::channel(0, None);
        stream.started(Pending::failed(error))
    }

    /// The sample rate of every phrase (zero when the request was rejected).
    pub fn sample_rate(&self) -> u32 {
        self.rate
    }

    /// Stop the synthesis. Phrases already produced can still be read.
    pub fn cancel(&self) {
        if let Some(job) = &self.job
            && !job.token().is_cancelled()
        {
            job.cancel();
            self.wake_producer();
        }
    }

    /// Await one phrase without blocking the executor or starting another thread.
    /// Returns `Ok(None)` at the end. A terminal error is returned once.
    /// Dropping a pending read leaves the next phrase available. Drop the
    /// stream itself to cancel synthesis.
    ///
    /// ```no_run
    /// # async fn read(mut speech: epichord::SpeechStream) -> epichord::Result<()> {
    /// while let Some(clip) = speech.next_async().await? {
    ///     println!("{} samples", clip.values.len());
    /// }
    /// # Ok(()) }
    /// ```
    pub async fn next_async(&mut self) -> Result<Option<Samples>> {
        let Some(job) = &mut self.job else { return Ok(None) };
        // A cancelled read must not keep the waiting task alive.
        struct Registration<'a>(&'a Reader);
        impl Drop for Registration<'_> {
            fn drop(&mut self) {
                self.0.replace(None);
            }
        }
        let registration = Registration(&self.reader);
        let reader = &self.reader;
        let phrases = &mut self.phrases;
        let phrase = std::future::poll_fn(move |cx| {
            // Register before checking the queue so a concurrent send cannot
            // fall between observing an empty queue and installing the waker.
            reader.replace(Some(cx.waker().clone()));
            match phrases.try_recv() {
                Ok(phrase) => Poll::Ready(Some(phrase)),
                Err(TryRecvError::Empty) => Poll::Pending,
                Err(TryRecvError::Disconnected) => Poll::Ready(None),
            }
        })
        .await;
        drop(registration);
        if let Some(phrase) = phrase {
            self.wake_producer();
            return Ok(Some(phrase));
        }
        // Keep the job in the stream until completion in case this await is cancelled.
        let result = job.await;
        self.job = None;
        result.map(|()| None)
    }

    /// Wait up to `timeout` for a phrase or the final status.
    ///
    /// A timeout returns [`Poll::Pending`] and keeps the request running.
    /// Pass [`Duration::ZERO`] for a nonblocking read. A phrase is
    /// `Ready(Some(clip))`, end of stream is `Ready(None)`, and a terminal
    /// error is returned once. Calls can alternate with [`Iterator::next`].
    pub fn next_timeout(&mut self, timeout: Duration) -> Result<Poll<Option<Samples>>> {
        let Some(job) = &mut self.job else { return Ok(Poll::Ready(None)) };
        let start = Instant::now();
        match self.phrases.recv_timeout(timeout) {
            Ok(phrase) => {
                self.wake_producer();
                return Ok(Poll::Ready(Some(phrase)));
            }
            Err(RecvTimeoutError::Timeout) => return Ok(Poll::Pending),
            Err(RecvTimeoutError::Disconnected) => {}
        }
        // The sender can be dropped before the worker posts its result.
        // Spend only the remaining timeout waiting for that reply.
        let Some(result) = job.wait_timeout(timeout.saturating_sub(start.elapsed())) else {
            return Ok(Poll::Pending);
        };
        self.job = None;
        result.map(|()| Poll::Ready(None))
    }

    /// Read the remaining phrases into one clip.
    pub fn into_samples(self) -> Result<Samples> {
        let rate = self.rate;
        let mut values = Vec::new();
        for phrase in self {
            let phrase = phrase?;
            if values.is_empty() {
                values = phrase.values;
            } else {
                values.extend(phrase.values);
            }
        }
        if values.is_empty() {
            return Err(Error::UnsupportedText("the text produced no speech".into()));
        }
        Ok(Samples::new(values, rate))
    }
}

impl Iterator for SpeechStream {
    type Item = Result<Samples>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Ok(phrase) = self.phrases.recv() {
            self.wake_producer();
            return Some(Ok(phrase));
        }
        // The job finished (or never ran): its result says how it ended.
        match self.job.take()?.wait() {
            Ok(()) => None,
            Err(error) => Some(Err(error)),
        }
    }
}

impl fmt::Debug for SpeechStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpeechStream").field("sample_rate", &self.rate).finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::api::testing::{self, FakeTts};
    use crate::types::SpeakOptions;

    #[test]
    fn phrases_arrive_in_order_and_the_stream_ends() {
        let engine = testing::engine(None, Some(testing::sentence_tts()));
        let stream = engine.speak_stream("One. Two. Three.", SpeakOptions::new());
        assert_eq!(stream.sample_rate(), 24_000);
        let lengths: Vec<usize> = stream.map(|phrase| phrase.unwrap().values.len()).collect();
        assert_eq!(lengths, [1000, 2000, 3000]);
    }

    #[test]
    fn the_first_phrase_is_available_before_synthesis_ends() {
        let (release, released) = mpsc::channel::<()>();
        let tts = FakeTts(Box::new(move |_, _, _, sink| {
            sink(Samples::new(vec![0.0; 10], 24_000))?;
            released.recv().ok();
            sink(Samples::new(vec![0.0; 20], 24_000))
        }));
        let engine = testing::engine(None, Some(tts));
        let mut stream = engine.speak_stream("a b", SpeakOptions::new());
        assert_eq!(stream.next().unwrap().unwrap().values.len(), 10);
        release.send(()).unwrap();
        assert_eq!(stream.next().unwrap().unwrap().values.len(), 20);
        assert!(stream.next().is_none());
    }

    #[test]
    fn bounded_synthesis_resumes_on_each_read_and_cancel_releases_the_worker() {
        let (started, progress) = mpsc::channel();
        let tts = FakeTts(Box::new(move |text, _, _, sink| {
            if text == "next" {
                return sink(Samples::new(vec![0.0], 24000));
            }
            for n in 1..=8 {
                started.send(n).unwrap();
                sink(Samples::new(vec![0.5; n], 24000))?;
            }
            Ok(())
        }));
        let engine = testing::engine(None, Some(tts));
        let mut stream = engine.speak_stream("slow", SpeakOptions::new().max_buffered_phrases(2));
        let timeout = Duration::from_secs(5);
        assert_eq!(progress.recv_timeout(timeout).unwrap(), 1);
        assert_eq!(progress.recv_timeout(timeout).unwrap(), 2);
        assert!(matches!(progress.recv_timeout(Duration::from_millis(20)), Err(mpsc::RecvTimeoutError::Timeout)));
        let Poll::Ready(Some(first)) = stream.next_timeout(timeout).unwrap() else { panic!() };
        assert_eq!(first.values.len(), 1);
        assert_eq!(progress.recv_timeout(timeout).unwrap(), 3);
        assert_eq!(stream.next().unwrap().unwrap().values.len(), 2);
        assert_eq!(progress.recv_timeout(timeout).unwrap(), 4);
        assert!(matches!(progress.recv_timeout(Duration::from_millis(20)), Err(mpsc::RecvTimeoutError::Timeout)));
        stream.cancel();
        let mut next = engine.speak("next", SpeakOptions::new());
        assert!(next.wait_timeout(timeout).unwrap().is_ok());
        assert_eq!(stream.next().unwrap().unwrap().values.len(), 3);
        assert_eq!(stream.next().unwrap().unwrap().values.len(), 4);
        assert!(matches!(stream.next(), Some(Err(Error::Cancelled))));
        assert!(stream.next().is_none());
    }

    #[test]
    fn bounded_stream_validates_and_drops_without_a_reader() {
        let engine = testing::engine(None, Some(testing::sentence_tts()));
        let options = |limit| SpeakOptions::new().max_buffered_phrases(limit);
        assert!(matches!(engine.try_speak_stream("Hi", options(0)), Err(Error::Invalid(_))));
        let mut stalled = engine.try_speak_stream("One. Two. Three.", options(1)).unwrap();
        assert_eq!(stalled.next().unwrap().unwrap().values.len(), 1000);
        drop(stalled);
        for limit in [1, 2, usize::MAX] {
            let mut stream = engine.speak_stream("One. Two. Three.", options(limit));
            for len in [1000, 2000, 3000] {
                let Poll::Ready(Some(phrase)) = stream.next_timeout(Duration::from_secs(5)).unwrap() else { panic!() };
                assert_eq!(phrase.values.len(), len);
            }
            assert!(stream.next().is_none());
        }
    }

    struct Notify(mpsc::Sender<()>);

    impl std::task::Wake for Notify {
        fn wake(self: Arc<Self>) {
            let _ = self.0.send(());
        }
    }

    #[test]
    fn async_reads_wake_for_audio_disconnect_and_late_failure() {
        let (tx, mut stream) = SpeechStream::channel(24000, None);
        let (reply, job) = Pending::channel(Default::default());
        stream = stream.started(job);
        let (send, wakes) = mpsc::channel();
        let waker = Waker::from(Arc::new(Notify(send)));
        let mut cx = std::task::Context::from_waker(&waker);
        let mut read = Box::pin(stream.next_async());
        fn assert_send(_: &impl Send) {}
        assert_send(&read);
        assert!(read.as_mut().poll(&mut cx).is_pending());
        tx.send(Samples::new(vec![0.25], 24000)).unwrap();
        wakes.try_recv().unwrap();
        let Poll::Ready(Ok(Some(clip))) = read.as_mut().poll(&mut cx) else { panic!() };
        assert_eq!(clip.values, [0.25]);
        drop(read);
        let mut read = Box::pin(stream.next_async());
        assert!(read.as_mut().poll(&mut cx).is_pending());
        drop(tx);
        wakes.try_recv().unwrap();
        assert!(read.as_mut().poll(&mut cx).is_pending());
        reply.send(Err(Error::Cancelled));
        wakes.try_recv().unwrap();
        assert!(matches!(read.as_mut().poll(&mut cx), Poll::Ready(Err(Error::Cancelled))));
        drop(read);
        assert!(stream.next().is_none());
    }

    #[test]
    fn abandoned_async_read_preserves_bounded_stream() {
        let (release, wait) = mpsc::channel();
        let tts = FakeTts(Box::new(move |_, _, _, sink| {
            wait.recv_timeout(Duration::from_secs(5)).unwrap();
            sink(Samples::new(vec![0.5], 24000))?;
            sink(Samples::new(vec![0.25], 24000))
        }));
        let engine = testing::engine(None, Some(tts));
        let mut stream = engine.speak_stream("Hi", SpeakOptions::new().max_buffered_phrases(1));
        let (send, wakes) = mpsc::channel();
        let waker = Waker::from(Arc::new(Notify(send)));
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(Box::pin(stream.next_async()).as_mut().poll(&mut cx).is_pending());
        release.send(()).unwrap();
        assert_eq!(stream.next().unwrap().unwrap().values, [0.5]);
        assert!(wakes.try_recv().is_err());
        let mut read = Box::pin(stream.next_async());
        let clip = loop {
            if let Poll::Ready(result) = read.as_mut().poll(&mut cx) {
                break result.unwrap().unwrap();
            }
            wakes.recv_timeout(Duration::from_secs(5)).unwrap();
        };
        assert_eq!(clip.values, [0.25]);
        drop(read);
        assert!(matches!(stream.next_timeout(Duration::from_secs(5)), Ok(Poll::Ready(None))));
    }

    #[test]
    fn timed_reads_preserve_phrases_and_terminal_errors() {
        let (tx, mut stream) = SpeechStream::channel(24000, None);
        let (reply, job) = Pending::channel(Default::default());
        stream = stream.started(job);
        assert!(stream.next_timeout(Duration::ZERO).unwrap().is_pending());
        tx.send(Samples::new(vec![0.5], 24000)).unwrap();
        let Poll::Ready(Some(clip)) = stream.next_timeout(Duration::ZERO).unwrap() else { panic!() };
        assert_eq!(clip.values, [0.5]);
        tx.send(Samples::new(vec![0.75], 24000)).unwrap();
        drop(tx);
        assert_eq!(stream.next().unwrap().unwrap().values, [0.75]);
        assert!(stream.next_timeout(Duration::from_millis(1)).unwrap().is_pending());
        reply.send(Err(Error::Cancelled));
        assert!(matches!(stream.next_timeout(Duration::ZERO), Err(Error::Cancelled)));
        assert!(matches!(stream.next_timeout(Duration::ZERO), Ok(Poll::Ready(None))));
        assert!(stream.next().is_none());
    }

    #[test]
    fn checked_stream_validates_immediately_and_keeps_the_worker_alive() {
        let (release, released) = mpsc::channel();
        let tts = FakeTts(Box::new(move |_, _, _, sink| {
            released.recv_timeout(Duration::from_secs(5)).unwrap();
            sink(Samples::new(vec![0.5], 24000))
        }));
        let engine = testing::engine(None, Some(tts));
        assert!(matches!(
            engine.try_speak_stream("Hi", SpeakOptions::new().voice("absent")),
            Err(Error::UnknownVoice { .. })
        ));
        let mut stream = engine.try_speak_stream("Hi", SpeakOptions::new()).unwrap();
        drop(engine);
        assert!(stream.next_timeout(Duration::ZERO).unwrap().is_pending());
        release.send(()).unwrap();
        let timeout = Duration::from_secs(5);
        assert!(matches!(stream.next_timeout(timeout), Ok(Poll::Ready(Some(_)))));
        assert!(matches!(stream.next_timeout(timeout), Ok(Poll::Ready(None))));
    }

    #[test]
    fn dropping_the_stream_cancels_the_synthesis() {
        let stopped = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stopped);
        let tts = FakeTts(Box::new(move |text, _, job, sink| {
            if text != "endless" {
                return sink(Samples::new(vec![0.0; 10], 24_000));
            }
            let deadline = Instant::now() + Duration::from_secs(10);
            while Instant::now() < deadline {
                if let Err(error) = job.check().and_then(|()| sink(Samples::new(vec![0.0; 10], 24_000))) {
                    flag.store(true, Ordering::SeqCst);
                    return Err(error);
                }
                thread::sleep(Duration::from_millis(1));
            }
            Ok(())
        }));
        let engine = testing::engine(None, Some(tts));
        let mut stream = engine.speak_stream("endless", SpeakOptions::new());
        assert!(stream.next().unwrap().is_ok());
        drop(stream);
        let deadline = Instant::now() + Duration::from_secs(10);
        while !stopped.load(Ordering::SeqCst) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(stopped.load(Ordering::SeqCst));
        // The model thread is free again.
        let engine_ok = engine.speak_stream("x", SpeakOptions::new());
        assert!(engine_ok.into_samples().is_ok());
    }

    #[test]
    fn rejected_requests_yield_their_error_once() {
        let engine = testing::engine(None, Some(testing::sentence_tts()));
        let mut stream = engine.speak_stream("Hi.", SpeakOptions::new().voice("nobody"));
        assert!(matches!(stream.next(), Some(Err(Error::UnknownVoice { .. }))));
        assert!(stream.next().is_none());
        let mut none = testing::engine(Some(testing::counting_stt().0), None).speak_stream("Hi.", SpeakOptions::new());
        assert!(matches!(none.next(), Some(Err(Error::NoModel(_)))));
    }

    #[test]
    fn a_failure_after_some_phrases_is_the_last_item() {
        let tts = FakeTts(Box::new(|_, _, _, sink| {
            sink(Samples::new(vec![0.0; 5], 24_000))?;
            Err(Error::Mlx("boom".into()))
        }));
        let engine = testing::engine(None, Some(tts));
        let mut stream = engine.speak_stream("Hi.", SpeakOptions::new());
        assert!(stream.next().unwrap().is_ok());
        assert!(matches!(stream.next(), Some(Err(Error::Mlx(_)))));
        assert!(stream.next().is_none());
    }

    #[test]
    fn into_samples_joins_the_phrases() {
        let engine = testing::engine(None, Some(testing::sentence_tts()));
        let clip = engine.speak_stream("One. Two.", SpeakOptions::new()).into_samples().unwrap();
        assert_eq!((clip.values.len(), clip.rate), (3000, 24_000));
    }
}
