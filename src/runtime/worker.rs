//! A persistent thread per engine.
//!
//! MLX streams and cached tensors stay confined to the thread that created
//! them: the model is built, used and dropped on its worker. Only jobs and
//! cancellation flags cross threads.
//!
//! The thread is supervised: panics inside a job become that job's error, and
//! a panic anywhere else (the scope, the model's constructor, `expire`) ends
//! the worker. A dead worker answers every queued request, and every later one,
//! with the reason instead of leaving callers waiting.

use std::any::Any;
use std::collections::VecDeque;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

use crate::error::{Error, Result};
use crate::runtime::CancelToken;
use crate::runtime::pending::{Pending, Reply};

/// Default number of requests that may wait behind the running one.
pub(crate) const QUEUE_LIMIT: usize = 6;
/// Default idle time after which audio-derived state expires.
pub(crate) const IDLE: Duration = Duration::from_secs(5);

/// Runs a thread's whole loop inside some ambient context, such as an MLX stream.
pub(crate) type Scope = fn(&mut dyn FnMut());

/// Starts the worker's thread; replaceable so that spawn failures can be tested.
type Spawner = fn(&str, Box<dyn FnOnce() + Send>) -> io::Result<thread::JoinHandle<()>>;

fn spawn_thread(name: &str, body: Box<dyn FnOnce() + Send>) -> io::Result<thread::JoinHandle<()>> {
    thread::Builder::new().name(name.to_string()).spawn(body)
}

/// A queued request: how to run it and how to refuse it.
struct Job<M> {
    token: CancelToken,
    run: Box<dyn FnOnce(&mut M) + Send>,
    /// Answer the request with an error without running it.
    fail: Box<dyn FnOnce(Error) + Send>,
}

/// Why a worker no longer accepts requests.
#[derive(Clone, Debug)]
enum Dead {
    /// It was shut down.
    Closed,
    /// Its thread panicked outside a job.
    Panicked(String),
    /// Its thread could not be started.
    Spawn(String),
}

impl Dead {
    fn error(&self) -> Error {
        match self {
            Self::Closed => Error::Closed,
            Self::Panicked(message) => Error::Backend(format!("the model thread stopped: {message}")),
            Self::Spawn(message) => Error::Io(io::Error::other(format!("could not start the model thread: {message}"))),
        }
    }
}

struct State<M> {
    queue: VecDeque<Job<M>>,
    /// The most recent preview, which any final request preempts.
    speculative: Option<CancelToken>,
    thread: Option<thread::JoinHandle<()>>,
    closing: bool,
    busy: bool,
    dead: Option<Dead>,
}

struct Shared<M> {
    state: Mutex<State<M>>,
    wake: Condvar,
}

/// How to start the thread, held until the first request arrives.
struct Launch<M> {
    scope: Scope,
    idle: Duration,
    make: Box<dyn FnOnce() -> M + Send>,
    expire: fn(&mut M),
}

enum Next<M> {
    Job(Job<M>),
    Quit,
    /// Nothing arrived within the idle period.
    Idle,
}

/// Owner of one model thread.
pub(crate) struct Worker<M> {
    shared: Arc<Shared<M>>,
    name: String,
    queue_limit: usize,
    spawner: Spawner,
    launch: Mutex<Option<Launch<M>>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_string())
}

/// Turn a panic inside a backend (for instance an operator on mismatched shapes) into an error.
fn guarded<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(work))
        .unwrap_or_else(|payload| Err(Error::Backend(format!("model panicked: {}", panic_message(&*payload)))))
}

impl<M: 'static> Worker<M> {
    /// `make` runs on the new thread. `expire` runs there after `idle` without
    /// work, so audio-derived history is dropped even if no request follows.
    pub(crate) fn new(
        name: &str,
        scope: Scope,
        idle: Duration,
        queue_limit: usize,
        make: impl FnOnce() -> M + Send + 'static,
        expire: fn(&mut M),
    ) -> Self {
        let state =
            State { queue: VecDeque::new(), speculative: None, thread: None, closing: false, busy: false, dead: None };
        Self {
            shared: Arc::new(Shared { state: Mutex::new(state), wake: Condvar::new() }),
            name: name.to_string(),
            queue_limit,
            spawner: spawn_thread,
            launch: Mutex::new(Some(Launch { scope, idle, make: Box::new(make), expire })),
        }
    }

    /// Avoid preparing expensive speculative work that would be refused now.
    /// This does not reserve a slot. Admission still checks under the queue lock.
    pub(crate) fn preview_blocked(&self) -> bool {
        let state = lock(&self.shared.state);
        // Let enqueue handle shutdown errors and deliver replies to cancelled jobs.
        !state.closing
            && state.dead.is_none()
            && (state.busy || !state.queue.is_empty())
            && !state.queue.iter().any(|job| job.token.is_cancelled())
    }

    /// Atomically retain an in-flight prediction as a normal request.
    /// Competes with preemption under the same queue lock.
    pub(crate) fn promote(&self, token: &CancelToken) -> bool {
        let mut state = lock(&self.shared.state);
        if state.speculative.as_ref().is_some_and(|current| current.same(token)) && !token.is_cancelled() {
            state.speculative = None;
            true
        } else {
            false
        }
    }

    /// Queue `work`. A `partial` request is speculative: it is refused while
    /// anything else is pending, and any later non-partial request cancels it.
    pub(crate) fn run<T: Send + 'static>(
        &self,
        partial: bool,
        work: impl FnOnce(&mut M, &CancelToken) -> Result<T> + Send + 'static,
    ) -> Pending<T> {
        let token = CancelToken::default();
        let (reply, pending) = Pending::channel(token.clone());
        let job = self.job(work, token, Arc::new(Mutex::new(Some(reply))));
        if let Err((error, job)) = self.enqueue(job, partial) {
            (job.fail)(error);
        }
        pending
    }

    fn job<T: Send + 'static>(
        &self,
        work: impl FnOnce(&mut M, &CancelToken) -> Result<T> + Send + 'static,
        token: CancelToken,
        reply: Arc<Mutex<Option<Reply<T>>>>,
    ) -> Job<M> {
        let shared = Arc::clone(&self.shared);
        let answer = Arc::clone(&reply);
        let checked = token.clone();
        Job {
            token,
            run: Box::new(move |model| {
                let result = checked
                    .check()
                    .and_then(|()| guarded(|| work(model, &checked)))
                    .and_then(|value| checked.check().map(|()| value));
                shared.finish(&checked);
                if let Some(reply) = lock(&answer).take() {
                    reply.send(result);
                }
            }),
            fail: Box::new(move |error| {
                if let Some(reply) = lock(&reply).take() {
                    reply.send(Err(error));
                }
            }),
        }
    }

    /// Queue `job`, or hand it back with the reason it was refused.
    fn enqueue(&self, job: Job<M>, partial: bool) -> std::result::Result<(), (Error, Job<M>)> {
        let mut state = lock(&self.shared.state);
        // A preview may still be queued while the worker starts. Reclaim its
        // slot before checking the limit, even when the limit is one.
        if !partial && let Some(speculative) = state.speculative.take() {
            speculative.cancel();
        }
        // Abandoned requests must not count against the limit.
        let cancelled = drain_cancelled(&mut state.queue);
        let outcome = self.admit(&mut state, job, partial);
        drop(state);
        for stale in cancelled {
            (stale.fail)(Error::Cancelled);
        }
        if outcome.is_ok() {
            self.shared.wake.notify_one();
        }
        outcome
    }

    fn admit(&self, state: &mut State<M>, job: Job<M>, partial: bool) -> std::result::Result<(), (Error, Job<M>)> {
        if let Some(dead) = &state.dead {
            return Err((dead.error(), job));
        }
        if state.closing {
            return Err((Error::Closed, job));
        }
        if partial && (state.busy || !state.queue.is_empty()) {
            return Err((Error::Cancelled, job));
        }
        if state.queue.len() >= self.queue_limit {
            return Err((Error::Busy, job));
        }
        if partial {
            state.speculative = Some(job.token.clone());
        }
        state.queue.push_back(job);
        if state.thread.is_none() {
            state.thread = Some(self.start().map_err(|failure| {
                let dead = Dead::Spawn(failure.to_string());
                let error = dead.error();
                state.dead = Some(dead);
                let refused = state.queue.pop_back().expect("the job was just queued");
                (error, refused)
            })?);
        }
        Ok(())
    }

    fn start(&self) -> io::Result<thread::JoinHandle<()>> {
        let launch =
            lock(&self.launch).take().ok_or_else(|| io::Error::other("the model thread was already started"))?;
        let shared = Arc::clone(&self.shared);
        (self.spawner)(&self.name, Box::new(move || shared.serve(launch)))
    }
}

/// Remove the jobs whose requests were cancelled before they started.
fn drain_cancelled<M>(queue: &mut VecDeque<Job<M>>) -> Vec<Job<M>> {
    if !queue.iter().any(|job| job.token.is_cancelled()) {
        return Vec::new();
    }
    let (cancelled, kept): (Vec<_>, Vec<_>) = queue.drain(..).partition(|job| job.token.is_cancelled());
    queue.extend(kept);
    cancelled
}

impl<M> Worker<M> {
    pub(crate) fn is_current(&self) -> bool {
        lock(&self.shared.state).thread.as_ref().is_some_and(|h| h.thread().id() == thread::current().id())
    }

    /// Finish queued work, then release the model on its own thread. Later
    /// requests fail with [`Error::Closed`].
    pub(crate) fn close(&self) {
        lock(&self.shared.state).closing = true;
        self.shared.wake.notify_all();
    }
}

impl<M> Drop for Worker<M> {
    fn drop(&mut self) {
        self.close();
        // Finish releasing tensors and thread-local storage before the host
        // can tear down MLX's process-wide allocator. Never hold the queue
        // lock while joining or join ourselves from a backend callback.
        let handle = lock(&self.shared.state).thread.take();
        if let Some(handle) = handle
            && handle.thread().id() != thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

impl<M> Shared<M> {
    fn finish(&self, token: &CancelToken) {
        let mut state = lock(&self.state);
        if state.speculative.as_ref().is_some_and(|speculative| speculative.same(token)) {
            state.speculative = None;
        }
        state.busy = false;
    }

    /// Wait for the next job. With `idle` set, give up after that long.
    fn next(&self, idle: Option<Duration>) -> Next<M> {
        let mut state = lock(&self.state);
        loop {
            if let Some(job) = state.queue.pop_front() {
                state.busy = true;
                return Next::Job(job);
            }
            if state.closing {
                return Next::Quit;
            }
            state = match idle {
                None => self.wake.wait(state).unwrap_or_else(|poisoned| poisoned.into_inner()),
                Some(idle) => {
                    let (state, timeout) =
                        self.wake.wait_timeout(state, idle).unwrap_or_else(|poisoned| poisoned.into_inner());
                    if timeout.timed_out() && state.queue.is_empty() && !state.closing {
                        return Next::Idle;
                    }
                    state
                }
            };
        }
    }

    /// The thread's whole life. However it ends, the worker is marked dead and
    /// every request still queued is answered.
    fn serve(&self, launch: Launch<M>) {
        let Launch { scope, idle, make, expire } = launch;
        let mut make = Some(make);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            scope(&mut || {
                let Some(make) = make.take() else { return };
                let mut model = make();
                let mut expired = false;
                loop {
                    match self.next((!expired).then_some(idle)) {
                        Next::Job(job) => {
                            (job.run)(&mut model);
                            expired = false;
                        }
                        Next::Idle => {
                            expire(&mut model);
                            expired = true;
                        }
                        Next::Quit => return,
                    }
                }
            });
        }));
        self.die(match outcome {
            Ok(()) => Dead::Closed,
            Err(payload) => Dead::Panicked(panic_message(&*payload)),
        });
    }

    fn die(&self, dead: Dead) {
        let orphans: Vec<Job<M>> = {
            let mut state = lock(&self.state);
            state.dead = Some(dead.clone());
            state.busy = false;
            state.speculative = None;
            state.queue.drain(..).collect()
        };
        for job in orphans {
            (job.fail)(dead.error());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{self, Sender};
    use std::thread::ThreadId;

    use super::*;

    struct Model {
        thread: ThreadId,
        expirations: usize,
    }

    fn worker(idle: Duration) -> Worker<Model> {
        Worker::new(
            "test",
            |body| body(),
            idle,
            QUEUE_LIMIT,
            || Model { thread: thread::current().id(), expirations: 0 },
            |model| model.expirations += 1,
        )
    }

    fn until_cancelled(token: &CancelToken) {
        while !token.is_cancelled() {
            thread::sleep(Duration::from_millis(1));
        }
    }

    /// A job that holds the worker until the returned sender fires.
    fn blocker(worker: &Worker<Model>) -> (Sender<()>, Pending<()>) {
        let (release, released) = mpsc::channel::<()>();
        let (started, running) = mpsc::channel::<()>();
        let pending = worker.run(false, move |_, _| {
            started.send(()).ok();
            released.recv().ok();
            Ok(())
        });
        running.recv().unwrap();
        (release, pending)
    }

    #[test]
    fn the_model_lives_on_the_worker_thread() {
        let worker = worker(IDLE);
        let id = worker.run(false, |model, _| Ok(model.thread)).wait().unwrap();
        assert_ne!(id, thread::current().id());
        assert_eq!(worker.run(false, |model, _| Ok(model.thread)).wait().unwrap(), id);
    }

    #[test]
    fn dropping_the_owner_waits_for_model_destruction_on_its_thread() {
        struct Guard(Sender<ThreadId>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.send(thread::current().id()).unwrap();
            }
        }
        let (report, dropped) = mpsc::channel();
        let worker = Worker::new("test", |body| body(), IDLE, 1, move || Guard(report), |_| {});
        let id = worker.run(false, |_, _| Ok(thread::current().id())).wait().unwrap();
        drop(worker);
        assert_eq!(dropped.try_recv().unwrap(), id);
    }

    #[test]
    fn a_callback_can_release_the_last_worker_handle() {
        let owner = Arc::new(worker(IDLE));
        let last = Arc::clone(&owner);
        let (release, blocked) = mpsc::channel();
        let mut answer = owner.run(false, move |_, _| {
            blocked.recv().unwrap();
            drop(last);
            Ok(42)
        });
        drop(owner);
        release.send(()).unwrap();
        assert_eq!(answer.wait_timeout(Duration::from_secs(5)).unwrap().unwrap(), 42);
    }

    #[test]
    fn previews_are_refused_while_busy() {
        let worker = worker(IDLE);
        let (release, running) = blocker(&worker);
        assert!(worker.preview_blocked());
        assert!(matches!(worker.run(true, |_, _| Ok(())).wait(), Err(Error::Cancelled)));
        release.send(()).unwrap();
        running.wait().unwrap();
        assert!(!worker.preview_blocked());
        worker.run(true, |_, _| Ok(())).wait().unwrap();
    }

    #[test]
    fn preview_preflight_defers_to_enqueue_when_cancelled_jobs_need_replies() {
        let worker = worker(IDLE);
        let (release, running) = blocker(&worker);
        let queued = worker.run(false, |_, _| Ok(()));
        assert!(worker.preview_blocked());
        queued.cancel();
        assert!(!worker.preview_blocked());
        assert!(worker.run(true, |_, _| Ok(())).wait().unwrap_err().is_cancelled());
        assert!(queued.wait().unwrap_err().is_cancelled());
        release.send(()).unwrap();
        running.wait().unwrap();
    }

    #[test]
    fn a_final_replaces_a_queued_preview_during_startup() {
        let (release, blocked) = mpsc::channel();
        let worker = Worker::new(
            "starting",
            |body| body(),
            IDLE,
            1,
            move || {
                blocked.recv().unwrap();
                healthy_make()
            },
            |_| {},
        );
        let preview = worker.run(true, |_, _| Ok(()));
        let done = worker.run(false, |_, _| Ok(42));
        release.send(()).unwrap();
        assert!(matches!(preview.wait(), Err(Error::Cancelled)));
        assert_eq!(done.wait().unwrap(), 42);
    }

    #[test]
    fn a_final_preempts_the_preview() {
        let worker = worker(IDLE);
        let (started, running) = mpsc::channel();
        let preview = worker.run(true, move |_, token| {
            started.send(()).unwrap();
            until_cancelled(token);
            Ok(())
        });
        running.recv().unwrap();
        worker.run(false, |_, _| Ok(())).wait().unwrap();
        assert!(matches!(preview.wait(), Err(Error::Cancelled)));
    }

    #[test]
    fn the_queue_is_bounded() {
        let worker = worker(IDLE);
        let (release, running) = blocker(&worker);
        let queued: Vec<_> = (0..QUEUE_LIMIT).map(|_| worker.run(false, |_, _| Ok(()))).collect();
        assert!(matches!(worker.run(false, |_, _| Ok(())).wait(), Err(Error::Busy)));
        release.send(()).unwrap();
        running.wait().unwrap();
        for pending in queued {
            pending.wait().unwrap();
        }
    }

    #[test]
    fn idle_workers_expire_once() {
        let worker = worker(Duration::from_millis(30));
        worker.run(false, |_, _| Ok(())).wait().unwrap();
        thread::sleep(Duration::from_millis(400));
        assert_eq!(worker.run(false, |model, _| Ok(model.expirations)).wait().unwrap(), 1);
    }

    #[test]
    fn dropping_a_request_cancels_it() {
        let worker = worker(IDLE);
        let (started, running) = mpsc::channel();
        let (observed, cancelled) = mpsc::channel();
        let pending = worker.run(false, move |_, token| {
            started.send(()).unwrap();
            until_cancelled(token);
            observed.send(()).unwrap();
            Ok(())
        });
        running.recv().unwrap();
        drop(pending);
        cancelled.recv_timeout(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn panics_become_errors_and_the_worker_survives() {
        let worker = worker(IDLE);
        let error = worker.run(false, |_, _| -> Result<()> { panic!("bad shape") }).wait().unwrap_err();
        assert!(error.to_string().contains("bad shape"));
        assert_eq!(worker.run(false, |_, _| Ok(7)).wait().unwrap(), 7);
    }

    #[test]
    fn the_queue_limit_is_configurable() {
        let worker = Worker::new(
            "test",
            |body| body(),
            IDLE,
            1,
            || Model { thread: thread::current().id(), expirations: 0 },
            |_| {},
        );
        let (release, running) = blocker(&worker);
        let queued = worker.run(false, |_, _| Ok(()));
        assert!(matches!(worker.run(false, |_, _| Ok(())).wait(), Err(Error::Busy)));
        release.send(()).unwrap();
        running.wait().unwrap();
        queued.wait().unwrap();
    }

    #[test]
    fn closing_drains_queued_work() {
        let worker = worker(IDLE);
        let (release, running) = blocker(&worker);
        let queued = worker.run(false, |_, _| Ok("done"));
        worker.close();
        assert!(matches!(worker.run(false, |_, _| Ok(())).wait(), Err(Error::Closed)));
        assert!(matches!(worker.run(true, |_, _| Ok(())).wait(), Err(Error::Closed)));
        release.send(()).unwrap();
        running.wait().unwrap();
        assert_eq!(queued.wait().unwrap(), "done");
    }

    fn broken(
        scope: Scope,
        make: impl FnOnce() -> Model + Send + 'static,
        expire: fn(&mut Model),
        idle: Duration,
    ) -> Worker<Model> {
        Worker::new("broken", scope, idle, QUEUE_LIMIT, make, expire)
    }

    fn healthy_make() -> Model {
        Model { thread: thread::current().id(), expirations: 0 }
    }

    /// A worker that is dead must answer promptly, whatever the request.
    fn assert_dead(worker: &Worker<Model>, needle: &str) {
        for partial in [false, true] {
            let mut pending = worker.run(partial, |_, _| Ok(()));
            let result = pending.wait_timeout(Duration::from_secs(5)).expect("a dead worker must answer, not hang");
            let error = result.unwrap_err();
            assert!(!matches!(error, Error::Busy), "{error}");
            if !partial {
                assert!(error.to_string().contains(needle), "{error}");
            }
        }
    }

    #[test]
    fn a_panicking_scope_fails_every_request_instead_of_hanging() {
        // This is what `on_device` does without a Metal device.
        let worker = broken(|_| panic!("No Metal device available"), healthy_make, |_| {}, IDLE);
        let error = worker.run(false, |_, _| Ok(())).wait().unwrap_err();
        assert!(matches!(&error, Error::Backend(message) if message.contains("No Metal device")), "{error}");
        assert_dead(&worker, "No Metal device");
        // More than the queue limit: never `Busy`.
        for _ in 0..3 * QUEUE_LIMIT {
            let error = worker.run(false, |_, _| Ok(())).wait().unwrap_err();
            assert!(error.to_string().contains("No Metal device"), "{error}");
        }
    }

    #[test]
    fn a_panicking_constructor_answers_the_queued_requests() {
        let (release, released) = mpsc::channel::<()>();
        let worker = broken(
            |body| body(),
            move || {
                released.recv().ok();
                panic!("cannot load weights");
            },
            |_| {},
            IDLE,
        );
        let queued: Vec<_> = (0..4).map(|_| worker.run(false, |_, _| Ok(()))).collect();
        release.send(()).unwrap();
        for mut pending in queued {
            let error = pending.wait_timeout(Duration::from_secs(5)).expect("answered").unwrap_err();
            assert!(error.to_string().contains("cannot load weights"), "{error}");
        }
        assert_dead(&worker, "cannot load weights");
    }

    #[test]
    fn a_panicking_expire_ends_the_worker_visibly() {
        let worker = broken(|body| body(), healthy_make, |_| panic!("expire exploded"), Duration::from_millis(20));
        worker.run(false, |_, _| Ok(())).wait().unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            let error = worker.run(false, |_, _| Ok(())).wait();
            match error {
                Err(error) => {
                    assert!(error.to_string().contains("expire exploded"), "{error}");
                    break;
                }
                Ok(()) => {
                    assert!(std::time::Instant::now() < deadline, "the worker never expired");
                    // Longer than the idle period, or every request would reset it.
                    thread::sleep(Duration::from_millis(80));
                }
            }
        }
        assert_dead(&worker, "expire exploded");
    }

    #[test]
    fn a_thread_that_cannot_start_fails_the_request_and_the_worker() {
        let mut worker = worker(IDLE);
        worker.spawner = |_, _| Err(io::Error::other("no threads left"));
        let error = worker.run(false, |_, _| Ok(())).wait().unwrap_err();
        assert!(error.to_string().contains("no threads left"), "{error}");
        assert!(lock(&worker.shared.state).queue.is_empty(), "the refused job must not stay queued");
        assert_dead(&worker, "no threads left");
    }

    #[test]
    fn cancelled_requests_do_not_count_against_the_queue_limit() {
        let worker = worker(IDLE);
        let (release, running) = blocker(&worker);
        let abandoned: Vec<_> = (0..QUEUE_LIMIT).map(|_| worker.run(false, |_, _| Ok(1))).collect();
        assert!(matches!(worker.run(false, |_, _| Ok(0)).wait(), Err(Error::Busy)));
        for pending in &abandoned {
            pending.cancel();
        }
        let fresh = worker.run(false, |_, _| Ok(2));
        for pending in abandoned {
            assert!(pending.wait().unwrap_err().is_cancelled());
        }
        release.send(()).unwrap();
        running.wait().unwrap();
        assert_eq!(fresh.wait().unwrap(), 2);
    }

    #[test]
    fn dropped_requests_are_purged_too() {
        let worker = worker(IDLE);
        let (release, running) = blocker(&worker);
        for _ in 0..QUEUE_LIMIT {
            drop(worker.run(false, |_, _| Ok(())));
        }
        let fresh = worker.run(false, |_, _| Ok(5));
        release.send(()).unwrap();
        running.wait().unwrap();
        assert_eq!(fresh.wait().unwrap(), 5);
    }
}
