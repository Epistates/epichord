//! The handle to a request that is queued or running.

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use crate::error::{Error, Result};
use crate::runtime::CancelToken;

enum Slot<T> {
    /// Not finished; holds the waker of a task polling the handle, if any.
    Waiting(Option<Waker>),
    Done(Result<T>),
    /// The result was handed to the caller.
    Taken,
}

struct Shared<T> {
    slot: Mutex<Slot<T>>,
    ready: Condvar,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl<T> Slot<T> {
    fn take(&mut self) -> Option<Result<T>> {
        match std::mem::replace(self, Self::Taken) {
            Self::Done(result) => Some(result),
            other => {
                *self = other;
                None
            }
        }
    }
}

/// A request that is queued or running. Dropping it cancels the request.
///
/// Block on it with [`wait`](Self::wait) or [`wait_timeout`](Self::wait_timeout),
/// poll it with [`try_take`](Self::try_take), or `.await` it: `Pending`
/// implements [`Future`] without depending on any async runtime.
///
/// ```no_run
/// # fn demo(engine: epichord::Engine, clip: epichord::Samples) -> epichord::Result<()> {
/// use std::time::Duration;
/// let mut pending = engine.transcribe(clip, Default::default());
/// let transcript = loop {
///     if let Some(result) = pending.wait_timeout(Duration::from_millis(100)) {
///         break result?;
///     }
///     println!("still working…");
/// };
/// println!("{}", transcript.text);
/// # Ok(()) }
/// ```
pub struct Pending<T> {
    shared: Arc<Shared<T>>,
    token: CancelToken,
}

/// The worker's end of a [`Pending`]. Dropping it unanswered reports [`Error::Closed`].
pub(crate) struct Reply<T> {
    shared: Arc<Shared<T>>,
    sent: bool,
}

impl<T> Reply<T> {
    pub(crate) fn send(mut self, result: Result<T>) {
        self.sent = true;
        self.fill(result);
    }

    fn fill(&self, result: Result<T>) {
        let waker = {
            let mut slot = lock(&self.shared.slot);
            let waker = match &mut *slot {
                Slot::Waiting(waker) => waker.take(),
                _ => return,
            };
            *slot = Slot::Done(result);
            waker
        };
        self.shared.ready.notify_all();
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

impl<T> Drop for Reply<T> {
    fn drop(&mut self) {
        if !self.sent {
            self.fill(Err(Error::Closed));
        }
    }
}

impl<T> Pending<T> {
    /// A connected pair: the worker answers through the [`Reply`], the caller
    /// holds the `Pending`, and `token` cancels the request.
    pub(crate) fn channel(token: CancelToken) -> (Reply<T>, Self) {
        let shared = Arc::new(Shared { slot: Mutex::new(Slot::Waiting(None)), ready: Condvar::new() });
        (Reply { shared: Arc::clone(&shared), sent: false }, Self { shared, token })
    }

    /// A request that already has its result.
    pub(crate) fn ready(result: Result<T>) -> Self {
        let (reply, pending) = Self::channel(CancelToken::default());
        reply.send(result);
        pending
    }

    /// A request that failed before it could be queued.
    pub(crate) fn failed(error: Error) -> Self {
        Self::ready(Err(error))
    }

    /// Block until the request finishes.
    pub fn wait(self) -> Result<T> {
        let mut slot = self
            .shared
            .ready
            .wait_while(lock(&self.shared.slot), |slot| matches!(slot, Slot::Waiting(_)))
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        slot.take().unwrap_or_else(|| Err(Error::invalid("the result was already taken")))
    }

    /// Block for at most `timeout`. Returns the result if the request finished
    /// in time, and `None` otherwise, leaving the request running so that you
    /// can wait again. After a result was returned, always `None`.
    pub fn wait_timeout(&mut self, timeout: Duration) -> Option<Result<T>> {
        let (mut slot, _) = self
            .shared
            .ready
            .wait_timeout_while(lock(&self.shared.slot), timeout, |slot| matches!(slot, Slot::Waiting(_)))
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        slot.take()
    }

    /// The result if the request has finished, without blocking. After a
    /// result was returned, always `None`.
    pub fn try_take(&mut self) -> Option<Result<T>> {
        lock(&self.shared.slot).take()
    }

    /// Whether the request has finished (successfully or not), including when
    /// its result was already taken.
    pub fn is_finished(&self) -> bool {
        !matches!(*lock(&self.shared.slot), Slot::Waiting(_))
    }

    /// Ask the worker to stop this request as soon as it can.
    pub fn cancel(&self) {
        self.token.cancel();
    }

    /// The request's cancellation flag, to share with other threads.
    pub fn token(&self) -> &CancelToken {
        &self.token
    }
}

impl<T> Future for Pending<T> {
    type Output = Result<T>;

    /// Resolves when the request finishes. Dropping the future cancels the request.
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut slot = lock(&self.shared.slot);
        match &mut *slot {
            Slot::Waiting(waker) => {
                if !waker.as_ref().is_some_and(|known| known.will_wake(cx.waker())) {
                    *waker = Some(cx.waker().clone());
                }
                Poll::Pending
            }
            Slot::Done(_) => Poll::Ready(slot.take().unwrap_or(Err(Error::Closed))),
            Slot::Taken => Poll::Ready(Err(Error::invalid("the result was already taken"))),
        }
    }
}

impl<T> Drop for Pending<T> {
    fn drop(&mut self) {
        if !self.is_finished() {
            self.token.cancel();
        }
    }
}

impl<T> fmt::Debug for Pending<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pending")
            .field("finished", &self.is_finished())
            .field("cancelled", &self.token.is_cancelled())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Wake;
    use std::thread;
    use std::time::Instant;

    use super::*;

    /// Wakes the thread that is blocked in [`block_on`] and counts wake-ups.
    struct Parker {
        thread: thread::Thread,
        wakes: AtomicUsize,
    }

    impl Wake for Parker {
        fn wake(self: Arc<Self>) {
            self.wakes.fetch_add(1, Ordering::SeqCst);
            self.thread.unpark();
        }
    }

    /// The smallest possible executor: poll, park until woken, repeat.
    fn block_on<F: Future>(future: F) -> (F::Output, usize) {
        let mut future = std::pin::pin!(future);
        let parker = Arc::new(Parker { thread: thread::current(), wakes: AtomicUsize::new(0) });
        let waker = Waker::from(Arc::clone(&parker));
        let mut cx = Context::from_waker(&waker);
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
                return (value, parker.wakes.load(Ordering::SeqCst));
            }
            assert!(Instant::now() < deadline, "future never woke");
            thread::park_timeout(Duration::from_millis(50));
        }
    }

    #[test]
    fn a_ready_request_resolves_without_waking() {
        let (value, wakes) = block_on(Pending::ready(Ok(5)));
        assert_eq!(value.unwrap(), 5);
        assert_eq!(wakes, 0);
    }

    #[test]
    fn the_future_wakes_when_the_worker_answers() {
        let (reply, pending) = Pending::channel(CancelToken::default());
        let sender = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            reply.send(Ok("heard"));
        });
        let (value, wakes) = block_on(pending);
        assert_eq!(value.unwrap(), "heard");
        assert!(wakes >= 1);
        sender.join().unwrap();
    }

    #[test]
    fn errors_travel_through_the_future() {
        let (value, _) = block_on(Pending::<()>::failed(Error::Busy));
        assert!(matches!(value, Err(Error::Busy)));
    }

    #[test]
    fn an_abandoned_reply_closes_the_request() {
        let (reply, pending) = Pending::<()>::channel(CancelToken::default());
        drop(reply);
        assert!(matches!(block_on(pending).0, Err(Error::Closed)));
    }

    #[test]
    fn repolling_with_a_new_waker_replaces_the_old_one() {
        let (reply, mut pending) = Pending::channel(CancelToken::default());
        let first = Arc::new(Parker { thread: thread::current(), wakes: AtomicUsize::new(0) });
        let second = Arc::new(Parker { thread: thread::current(), wakes: AtomicUsize::new(0) });
        for parker in [&first, &second] {
            let waker = Waker::from(Arc::clone(parker));
            assert!(Pin::new(&mut pending).poll(&mut Context::from_waker(&waker)).is_pending());
        }
        reply.send(Ok(1));
        assert_eq!((first.wakes.load(Ordering::SeqCst), second.wakes.load(Ordering::SeqCst)), (0, 1));
        assert_eq!(pending.try_take().unwrap().unwrap(), 1);
    }

    #[test]
    fn timeouts_do_not_consume_the_request() {
        let (reply, mut pending) = Pending::channel(CancelToken::default());
        assert!(pending.wait_timeout(Duration::from_millis(10)).is_none());
        assert!(pending.try_take().is_none());
        assert!(!pending.is_finished());
        reply.send(Ok(3));
        assert!(pending.is_finished());
        assert_eq!(pending.wait_timeout(Duration::from_secs(1)).unwrap().unwrap(), 3);
        assert!(pending.is_finished());
        assert!(pending.try_take().is_none());
        assert!(pending.wait_timeout(Duration::ZERO).is_none());
        assert!(matches!(pending.wait(), Err(Error::Invalid(_))));
    }

    #[test]
    fn waiting_blocks_until_the_answer() {
        let (reply, pending) = Pending::channel(CancelToken::default());
        let sender = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            reply.send(Ok(9));
        });
        assert_eq!(pending.wait().unwrap(), 9);
        sender.join().unwrap();
    }

    #[test]
    fn dropping_an_unfinished_request_cancels_it_but_a_finished_one_is_left_alone() {
        let token = CancelToken::default();
        let (reply, pending) = Pending::<()>::channel(token.clone());
        drop(pending);
        assert!(token.is_cancelled());
        drop(reply);

        let token = CancelToken::default();
        let pending = Pending::channel(token.clone());
        let (reply, pending) = pending;
        reply.send(Ok(()));
        drop(pending);
        assert!(!token.is_cancelled());
    }
}
