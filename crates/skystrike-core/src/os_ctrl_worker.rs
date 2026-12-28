//! Dedicated background worker for blocking accessibility (AX) control calls.
//!
//! Clean-room Rust port of OpenSky's `app/controls/worker.js`.
//!
//! Accessibility calls can block on an unresponsive application. Running them on
//! a dedicated worker thread keeps the UI thread responsive and retains native
//! accessibility references only for the current observation. Cancellation is
//! communicated lock-free via a shared atomic flag (`AbortFlag` / `AbortSignal`),
//! mirroring OpenSky's `SharedArrayBuffer` + `Int32Array` + `Atomics` protocol.

use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default OS thread name for the background accessibility worker.
pub const WORKER_THREAD_NAME: &str = "skystrike-ax-worker";

/// Errors produced by [`ControlWorker`] and [`WorkerAdapter`] operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WorkerError {
    /// The background worker thread exited or its channel was closed.
    #[error("worker channel closed")]
    ChannelClosed,
    /// Spawning the background worker OS thread failed.
    #[error("worker thread failed to spawn: {0}")]
    SpawnFailed(String),
    /// A worker call exceeded its caller-specified timeout and was aborted.
    #[error("worker request timed out")]
    TimedOut,
    /// The underlying accessibility adapter returned an error.
    #[error("adapter error: {0}")]
    Adapter(String),
    /// An unrecognized method name was dispatched to the worker.
    #[error("unknown worker method: {0}")]
    UnknownMethod(String),
}

/// Shared atomic cancellation flag owned by the caller.
///
/// Mirrors OpenSky's `new Int32Array(new SharedArrayBuffer(4))` passed to the
/// worker, where `0` means active and any non-zero value means aborted.
#[derive(Debug, Clone)]
pub struct AbortFlag {
    inner: Arc<AtomicI32>,
}

impl Default for AbortFlag {
    fn default() -> Self {
        Self::new()
    }
}

impl AbortFlag {
    /// Creates a new non-aborted flag initialized to `0`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(AtomicI32::new(0)),
        }
    }

    /// Marks the operation as aborted (`Atomics.store(aborted, 0, 1)`).
    pub fn abort(&self) {
        self.inner.store(1, Ordering::Release);
    }

    /// Returns `true` if [`AbortFlag::abort`] has been called.
    #[must_use]
    pub fn is_aborted(&self) -> bool {
        self.inner.load(Ordering::Acquire) != 0
    }

    /// Returns the raw atomic word (`0` when active, non-zero when aborted).
    #[must_use]
    pub fn raw_value(&self) -> i32 {
        self.inner.load(Ordering::Acquire)
    }

    /// Creates a read-only [`AbortSignal`] backed by this flag.
    #[must_use]
    pub fn signal(&self) -> AbortSignal {
        AbortSignal {
            inner: Arc::clone(&self.inner),
        }
    }
}

/// Read-only view of an [`AbortFlag`] passed into worker adapter calls.
///
/// Mirrors `{ get aborted() { return Atomics.load(aborted, 0) !== 0; } }` in
/// OpenSky's `worker.js`.
#[derive(Debug, Clone)]
pub struct AbortSignal {
    inner: Arc<AtomicI32>,
}

impl AbortSignal {
    /// Creates a signal backed by the given [`AbortFlag`].
    #[must_use]
    pub fn from_flag(flag: &AbortFlag) -> Self {
        flag.signal()
    }

    /// Creates a signal that is never aborted.
    #[must_use]
    pub fn never() -> Self {
        Self {
            inner: Arc::new(AtomicI32::new(0)),
        }
    }

    /// Creates a signal that is already aborted.
    #[must_use]
    pub fn aborted() -> Self {
        Self {
            inner: Arc::new(AtomicI32::new(1)),
        }
    }

    /// Returns `true` if the associated [`AbortFlag`] has been aborted.
    #[must_use]
    pub fn is_aborted(&self) -> bool {
        self.inner.load(Ordering::Acquire) != 0
    }
}

/// Methods accepted by the accessibility control worker.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerMethod {
    /// Capture an accessibility snapshot of the foreground window's controls.
    Snapshot,
    /// Verify that a previously captured control still matches on screen.
    Matches,
    /// Press / invoke a verified control.
    Press,
    /// Query the currently focused window and control for keyboard input.
    Focus,
    /// Dispose retained native references and close the worker port.
    Close,
    /// Any other method name (for dynamic dispatch or unknown-method handling).
    Custom(String),
}

impl WorkerMethod {
    /// Parses a wire method name into a [`WorkerMethod`].
    #[must_use]
    pub fn parse(name: &str) -> Self {
        match name {
            "snapshot" => Self::Snapshot,
            "matches" => Self::Matches,
            "press" => Self::Press,
            "focus" => Self::Focus,
            "close" => Self::Close,
            other => Self::Custom(other.to_owned()),
        }
    }

    /// Returns the wire method name string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Snapshot => "snapshot",
            Self::Matches => "matches",
            Self::Press => "press",
            Self::Focus => "focus",
            Self::Close => "close",
            Self::Custom(name) => name.as_str(),
        }
    }

    /// Returns `true` if this method is [`WorkerMethod::Close`].
    #[must_use]
    pub const fn is_close(&self) -> bool {
        matches!(self, Self::Close)
    }
}

impl From<&str> for WorkerMethod {
    fn from(value: &str) -> Self {
        Self::parse(value)
    }
}

impl fmt::Display for WorkerMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A single request message delivered to the worker.
///
/// Mirrors `{ method, target, aborted }` posted over `parentPort` in `worker.js`.
#[derive(Debug, Clone)]
pub struct WorkerMessage<T> {
    /// Adapter method to execute (or [`WorkerMethod::Close`]).
    pub method: WorkerMethod,
    /// Target payload forwarded to the adapter method.
    pub target: T,
    /// Shared atomic abort signal checked before and during execution.
    pub aborted: AbortSignal,
}

impl<T> WorkerMessage<T> {
    /// Constructs a new worker message.
    #[must_use]
    pub fn new(method: WorkerMethod, target: T, aborted: AbortSignal) -> Self {
        Self {
            method,
            target,
            aborted,
        }
    }

    /// Constructs a [`WorkerMethod::Close`] message using `T::default()`.
    #[must_use]
    pub fn close() -> Self
    where
        T: Default,
    {
        Self {
            method: WorkerMethod::Close,
            target: T::default(),
            aborted: AbortSignal::never(),
        }
    }
}

/// Result posted back by the worker for a non-`close` message.
///
/// Preserves the exact three-way distinction from OpenSky's `worker.js`:
/// - `Value(R)`: `!signal.aborted` was true and `adapter[method](...)` succeeded.
/// - `Aborted`: `signal.aborted` was already true, so the adapter was not called
///   (`!signal.aborted && ...` evaluated to `false`).
/// - `Null`: the adapter threw/errored/panicked or the method was unknown
///   (`catch { parentPort.postMessage(null); }`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum WorkerResponse<R> {
    /// Successful adapter output.
    Value(R),
    /// Short-circuited because the abort signal was already set before dispatch.
    Aborted,
    /// Adapter failed, panicked, or the method was unrecognized.
    Null,
}

impl<R> WorkerResponse<R> {
    /// Returns `true` when this response carries a [`WorkerResponse::Value`].
    #[must_use]
    pub const fn is_value(&self) -> bool {
        matches!(self, Self::Value(_))
    }

    /// Returns `true` when the request was short-circuited as [`WorkerResponse::Aborted`].
    #[must_use]
    pub const fn is_aborted(&self) -> bool {
        matches!(self, Self::Aborted)
    }

    /// Returns `true` when the request failed with [`WorkerResponse::Null`].
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Extracts the inner value if present, discarding `Aborted` and `Null`.
    #[must_use]
    pub fn into_option(self) -> Option<R> {
        match self {
            Self::Value(value) => Some(value),
            Self::Aborted | Self::Null => None,
        }
    }
}

/// Platform accessibility adapter hosted exclusively on the worker thread.
///
/// Implementations retain native accessibility handles locally and release them
/// inside [`WorkerAdapter::dispose`].
pub trait WorkerAdapter {
    /// Request target payload type passed to adapter methods.
    type Target;
    /// Output payload type returned by adapter methods.
    type Output;

    /// Captures a snapshot of accessible controls.
    fn snapshot(
        &mut self,
        target: Self::Target,
        signal: &AbortSignal,
    ) -> Result<Self::Output, WorkerError>;

    /// Verifies that a target control still matches the retained observation.
    fn matches(
        &mut self,
        target: Self::Target,
        signal: &AbortSignal,
    ) -> Result<Self::Output, WorkerError>;

    /// Presses a verified control.
    fn press(
        &mut self,
        target: Self::Target,
        signal: &AbortSignal,
    ) -> Result<Self::Output, WorkerError>;

    /// Queries the currently focused window and control for keyboard input.
    fn focus(
        &mut self,
        target: Self::Target,
        signal: &AbortSignal,
    ) -> Result<Self::Output, WorkerError>;

    /// Optional handler for [`WorkerMethod::Custom`] names.
    ///
    /// Defaults to returning [`WorkerError::UnknownMethod`], which the
    /// dispatcher maps to [`WorkerResponse::Null`].
    fn call_custom(
        &mut self,
        method: &str,
        _target: Self::Target,
        _signal: &AbortSignal,
    ) -> Result<Self::Output, WorkerError> {
        Err(WorkerError::UnknownMethod(method.to_owned()))
    }

    /// Disposes retained native accessibility references when the worker closes.
    ///
    /// Mirrors `adapter.dispose?.()` in OpenSky's `worker.js`.
    fn dispose(&mut self) {}
}

/// Synchronous message dispatcher implementing `worker.js`'s `parentPort` handler.
///
/// Can be driven directly in deterministic unit tests or hosted inside
/// [`ControlWorker`] on a dedicated background OS thread.
pub struct WorkerDispatcher<A: WorkerAdapter> {
    adapter: Option<A>,
    closed: bool,
    disposed: bool,
}

impl<A: WorkerAdapter> WorkerDispatcher<A> {
    /// Creates a new dispatcher owning `adapter`.
    #[must_use]
    pub fn new(adapter: A) -> Self {
        Self {
            adapter: Some(adapter),
            closed: false,
            disposed: false,
        }
    }

    /// Returns `true` after a [`WorkerMethod::Close`] message has been processed.
    #[must_use]
    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    /// Returns a shared reference to the underlying adapter.
    #[must_use]
    pub fn adapter(&self) -> &A {
        self.adapter
            .as_ref()
            .expect("adapter is always present until into_inner")
    }

    /// Returns a mutable reference to the underlying adapter.
    #[must_use]
    pub fn adapter_mut(&mut self) -> &mut A {
        self.adapter
            .as_mut()
            .expect("adapter is always present until into_inner")
    }

    /// Disposes the adapter (if not already disposed) and marks the dispatcher closed.
    pub fn close(&mut self) {
        self.dispose_once();
        self.closed = true;
    }

    /// Consumes the dispatcher and returns the owned adapter after ensuring
    /// [`WorkerAdapter::dispose`] has been invoked once.
    #[must_use]
    pub fn into_inner(mut self) -> A {
        self.dispose_once();
        self.closed = true;
        self.adapter
            .take()
            .expect("adapter is always present until into_inner")
    }

    /// Processes a single [`WorkerMessage`].
    ///
    /// Returns `None` when the message is [`WorkerMethod::Close`] (or the
    /// dispatcher is already closed), matching `worker.js`'s early `return`
    /// without posting a reply. For all other methods, returns
    /// `Some(WorkerResponse::...)`.
    pub fn handle(
        &mut self,
        message: WorkerMessage<A::Target>,
    ) -> Option<WorkerResponse<A::Output>> {
        if self.closed {
            return None;
        }
        if message.method.is_close() {
            self.close();
            return None;
        }
        if message.aborted.is_aborted() {
            return Some(WorkerResponse::Aborted);
        }

        let WorkerMessage {
            method,
            target,
            aborted,
        } = message;

        let adapter = self
            .adapter
            .as_mut()
            .expect("adapter is always present until into_inner");

        let outcome = catch_unwind(AssertUnwindSafe(|| match method {
            WorkerMethod::Snapshot => adapter.snapshot(target, &aborted),
            WorkerMethod::Matches => adapter.matches(target, &aborted),
            WorkerMethod::Press => adapter.press(target, &aborted),
            WorkerMethod::Focus => adapter.focus(target, &aborted),
            WorkerMethod::Custom(name) => adapter.call_custom(&name, target, &aborted),
            WorkerMethod::Close => unreachable!("close handled before dispatch"),
        }));

        match outcome {
            Ok(Ok(value)) => Some(WorkerResponse::Value(value)),
            Ok(Err(_)) | Err(_) => Some(WorkerResponse::Null),
        }
    }

    fn dispose_once(&mut self) {
        if !self.disposed {
            self.disposed = true;
            if let Some(adapter) = self.adapter.as_mut() {
                let _ = catch_unwind(AssertUnwindSafe(|| adapter.dispose()));
            }
        }
    }
}

impl<A: WorkerAdapter> Drop for WorkerDispatcher<A> {
    fn drop(&mut self) {
        self.dispose_once();
    }
}

/// Internal command sent from [`ControlWorker`] to its background OS thread.
enum ThreadCommand<T, R> {
    Call {
        message: WorkerMessage<T>,
        reply: Sender<WorkerResponse<R>>,
    },
    Close,
}

/// Handle to a dedicated background accessibility worker thread.
///
/// Keeps blocking AX calls off the UI thread, constructs the [`WorkerAdapter`]
/// on the worker thread itself, and guarantees [`WorkerAdapter::dispose`] runs
/// on close or drop.
pub struct ControlWorker<T, R> {
    tx: Option<Sender<ThreadCommand<T, R>>>,
    join: Option<JoinHandle<()>>,
}

impl<T, R> fmt::Debug for ControlWorker<T, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ControlWorker")
            .field("closed", &self.tx.is_none())
            .finish()
    }
}

impl<T, R> ControlWorker<T, R>
where
    T: Send + 'static,
    R: Send + 'static,
{
    /// Spawns a new background worker thread named [`WORKER_THREAD_NAME`] and
    /// initializes the adapter inside that thread via `make_adapter`.
    pub fn spawn<A, F>(make_adapter: F) -> Result<Self, WorkerError>
    where
        A: WorkerAdapter<Target = T, Output = R> + 'static,
        F: FnOnce() -> A + Send + 'static,
    {
        Self::spawn_named(WORKER_THREAD_NAME, make_adapter)
    }

    /// Spawns a new background worker thread with a custom OS thread name.
    pub fn spawn_named<A, F>(
        thread_name: impl Into<String>,
        make_adapter: F,
    ) -> Result<Self, WorkerError>
    where
        A: WorkerAdapter<Target = T, Output = R> + 'static,
        F: FnOnce() -> A + Send + 'static,
    {
        let (tx, rx) = mpsc::channel::<ThreadCommand<T, R>>();
        let join = thread::Builder::new()
            .name(thread_name.into())
            .spawn(move || {
                let mut dispatcher = WorkerDispatcher::new(make_adapter());
                while let Ok(command) = rx.recv() {
                    match command {
                        ThreadCommand::Close => {
                            dispatcher.close();
                            break;
                        }
                        ThreadCommand::Call { message, reply } => {
                            if let Some(response) = dispatcher.handle(message) {
                                let _ = reply.send(response);
                            }
                            if dispatcher.is_closed() {
                                break;
                            }
                        }
                    }
                }
                dispatcher.close();
            })
            .map_err(|err| WorkerError::SpawnFailed(err.to_string()))?;

        Ok(Self {
            tx: Some(tx),
            join: Some(join),
        })
    }

    /// Returns `true` if [`ControlWorker::close`] has already been called.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.tx.is_none()
    }

    /// Sends a request to the background worker and waits for its response.
    ///
    /// If `method` is [`WorkerMethod::Close`], this closes the worker and
    /// returns [`WorkerError::ChannelClosed`] since `close` produces no reply.
    pub fn invoke(
        &self,
        method: WorkerMethod,
        target: T,
        signal: AbortSignal,
    ) -> Result<WorkerResponse<R>, WorkerError> {
        let tx = self.tx.as_ref().ok_or(WorkerError::ChannelClosed)?;
        if method.is_close() {
            let _ = tx.send(ThreadCommand::Close);
            return Err(WorkerError::ChannelClosed);
        }
        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send(ThreadCommand::Call {
            message: WorkerMessage::new(method, target, signal),
            reply: reply_tx,
        })
        .map_err(|_| WorkerError::ChannelClosed)?;

        reply_rx.recv().map_err(|_| WorkerError::ChannelClosed)
    }

    /// Sends a request with a bounded timeout.
    ///
    /// If the worker does not respond within `timeout`, `flag.abort()` is set
    /// atomically so the worker can abandon in-flight AX work, and
    /// [`WorkerError::TimedOut`] is returned.
    pub fn invoke_timeout(
        &self,
        method: WorkerMethod,
        target: T,
        flag: &AbortFlag,
        timeout: Duration,
    ) -> Result<WorkerResponse<R>, WorkerError> {
        let tx = self.tx.as_ref().ok_or(WorkerError::ChannelClosed)?;
        if method.is_close() {
            let _ = tx.send(ThreadCommand::Close);
            return Err(WorkerError::ChannelClosed);
        }
        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send(ThreadCommand::Call {
            message: WorkerMessage::new(method, target, flag.signal()),
            reply: reply_tx,
        })
        .map_err(|_| WorkerError::ChannelClosed)?;

        match reply_rx.recv_timeout(timeout) {
            Ok(response) => Ok(response),
            Err(RecvTimeoutError::Timeout) => {
                flag.abort();
                Err(WorkerError::TimedOut)
            }
            Err(RecvTimeoutError::Disconnected) => Err(WorkerError::ChannelClosed),
        }
    }

    /// Sends the `close` command to the worker thread without blocking on join.
    pub fn close(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(ThreadCommand::Close);
        }
    }

    /// Closes the worker and blocks until the background thread has disposed
    /// its adapter and exited.
    pub fn close_and_join(mut self) -> Result<(), WorkerError> {
        self.close();
        if let Some(handle) = self.join.take() {
            handle.join().map_err(|_| WorkerError::ChannelClosed)?;
        }
        Ok(())
    }
}

impl<T, R> Drop for ControlWorker<T, R> {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(ThreadCommand::Close);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::thread::ThreadId;

    #[derive(Debug, Default)]
    struct MockAdapter {
        calls: Vec<(String, String)>,
        dispose_count: Arc<AtomicUsize>,
        fail_next: bool,
        panic_next: bool,
        block_until_aborted: bool,
        thread_ids: Vec<ThreadId>,
    }

    impl MockAdapter {
        fn with_dispose_counter(counter: Arc<AtomicUsize>) -> Self {
            Self {
                dispose_count: counter,
                ..Self::default()
            }
        }

        fn record_and_run(
            &mut self,
            method: &str,
            target: String,
            signal: &AbortSignal,
        ) -> Result<String, WorkerError> {
            self.thread_ids.push(thread::current().id());
            self.calls.push((method.to_owned(), target.clone()));
            if self.panic_next {
                self.panic_next = false;
                panic!("simulated native AX crash");
            }
            if self.fail_next {
                self.fail_next = false;
                return Err(WorkerError::Adapter("AX error".to_owned()));
            }
            if self.block_until_aborted {
                while !signal.is_aborted() {
                    thread::sleep(Duration::from_millis(5));
                }
                return Ok(format!("{method}:{target}:cancelled"));
            }
            Ok(format!("{method}:{target}"))
        }
    }

    impl WorkerAdapter for MockAdapter {
        type Target = String;
        type Output = String;

        fn snapshot(
            &mut self,
            target: Self::Target,
            signal: &AbortSignal,
        ) -> Result<Self::Output, WorkerError> {
            self.record_and_run("snapshot", target, signal)
        }

        fn matches(
            &mut self,
            target: Self::Target,
            signal: &AbortSignal,
        ) -> Result<Self::Output, WorkerError> {
            self.record_and_run("matches", target, signal)
        }

        fn press(
            &mut self,
            target: Self::Target,
            signal: &AbortSignal,
        ) -> Result<Self::Output, WorkerError> {
            self.record_and_run("press", target, signal)
        }

        fn focus(
            &mut self,
            target: Self::Target,
            signal: &AbortSignal,
        ) -> Result<Self::Output, WorkerError> {
            self.record_and_run("focus", target, signal)
        }

        fn dispose(&mut self) {
            self.dispose_count.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn abort_flag_and_signal_semantics() {
        let flag = AbortFlag::new();
        let signal = flag.signal();
        assert!(!flag.is_aborted());
        assert!(!signal.is_aborted());
        assert_eq!(flag.raw_value(), 0);

        flag.abort();
        assert!(flag.is_aborted());
        assert!(signal.is_aborted());
        assert_eq!(flag.raw_value(), 1);

        assert!(!AbortSignal::never().is_aborted());
        assert!(AbortSignal::aborted().is_aborted());
    }

    #[test]
    fn worker_method_parsing_and_display() {
        assert_eq!(WorkerMethod::parse("snapshot"), WorkerMethod::Snapshot);
        assert_eq!(WorkerMethod::parse("matches"), WorkerMethod::Matches);
        assert_eq!(WorkerMethod::parse("press"), WorkerMethod::Press);
        assert_eq!(WorkerMethod::parse("focus"), WorkerMethod::Focus);
        assert_eq!(WorkerMethod::parse("close"), WorkerMethod::Close);
        assert!(WorkerMethod::Close.is_close());
        assert!(!WorkerMethod::Snapshot.is_close());

        let custom = WorkerMethod::from("inspect");
        assert_eq!(custom, WorkerMethod::Custom("inspect".to_owned()));
        assert_eq!(custom.as_str(), "inspect");
        assert_eq!(custom.to_string(), "inspect");
    }

    #[test]
    fn dispatcher_routes_all_standard_methods() {
        let mut dispatcher = WorkerDispatcher::new(MockAdapter::default());
        let cases = [
            (WorkerMethod::Snapshot, "win1", "snapshot:win1"),
            (WorkerMethod::Matches, "btn1", "matches:btn1"),
            (WorkerMethod::Press, "btn1", "press:btn1"),
            (WorkerMethod::Focus, "cur", "focus:cur"),
        ];
        for (method, target, expected) in cases {
            let reply = dispatcher.handle(WorkerMessage::new(
                method,
                target.to_owned(),
                AbortSignal::never(),
            ));
            assert_eq!(reply, Some(WorkerResponse::Value(expected.to_owned())));
        }
        assert_eq!(dispatcher.adapter().calls.len(), 4);
    }

    #[test]
    fn dispatcher_skips_adapter_when_pre_aborted() {
        let mut dispatcher = WorkerDispatcher::new(MockAdapter::default());
        let reply = dispatcher.handle(WorkerMessage::new(
            WorkerMethod::Snapshot,
            "win1".to_owned(),
            AbortSignal::aborted(),
        ));
        assert_eq!(reply, Some(WorkerResponse::Aborted));
        assert!(dispatcher.adapter().calls.is_empty());
    }

    #[test]
    fn dispatcher_maps_errors_panics_and_unknown_methods_to_null() {
        let mut dispatcher = WorkerDispatcher::new(MockAdapter::default());

        dispatcher.adapter_mut().fail_next = true;
        let err_reply = dispatcher.handle(WorkerMessage::new(
            WorkerMethod::Press,
            "btn".to_owned(),
            AbortSignal::never(),
        ));
        assert_eq!(err_reply, Some(WorkerResponse::Null));

        dispatcher.adapter_mut().panic_next = true;
        let panic_reply = dispatcher.handle(WorkerMessage::new(
            WorkerMethod::Snapshot,
            "win".to_owned(),
            AbortSignal::never(),
        ));
        assert_eq!(panic_reply, Some(WorkerResponse::Null));

        let unknown_reply = dispatcher.handle(WorkerMessage::new(
            WorkerMethod::Custom("nonexistent".to_owned()),
            "x".to_owned(),
            AbortSignal::never(),
        ));
        assert_eq!(unknown_reply, Some(WorkerResponse::Null));

        // Dispatcher remains usable after errors and panics.
        let ok_reply = dispatcher.handle(WorkerMessage::new(
            WorkerMethod::Focus,
            "ok".to_owned(),
            AbortSignal::never(),
        ));
        assert_eq!(ok_reply, Some(WorkerResponse::Value("focus:ok".to_owned())));
    }

    #[test]
    fn dispatcher_close_disposes_once_and_ignores_further_messages() {
        let disposed = Arc::new(AtomicUsize::new(0));
        let mut dispatcher =
            WorkerDispatcher::new(MockAdapter::with_dispose_counter(Arc::clone(&disposed)));

        let close_reply = dispatcher.handle(WorkerMessage::close());
        assert_eq!(close_reply, None);
        assert!(dispatcher.is_closed());
        assert_eq!(disposed.load(Ordering::SeqCst), 1);

        let after_close = dispatcher.handle(WorkerMessage::new(
            WorkerMethod::Snapshot,
            "late".to_owned(),
            AbortSignal::never(),
        ));
        assert_eq!(after_close, None);
        assert_eq!(disposed.load(Ordering::SeqCst), 1);

        drop(dispatcher);
        assert_eq!(disposed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn dispatcher_drop_disposes_when_not_explicitly_closed() {
        let disposed = Arc::new(AtomicUsize::new(0));
        {
            let _dispatcher =
                WorkerDispatcher::new(MockAdapter::with_dispose_counter(Arc::clone(&disposed)));
        }
        assert_eq!(disposed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn control_worker_runs_off_caller_thread_and_disposes_on_close() {
        let caller_tid = thread::current().id();
        let disposed = Arc::new(AtomicUsize::new(0));
        let ran_on_different_thread = Arc::new(AtomicBool::new(false));

        let disposed_worker = Arc::clone(&disposed);
        let ran_flag = Arc::clone(&ran_on_different_thread);

        struct ThreadCheckAdapter {
            caller_tid: ThreadId,
            ran_flag: Arc<AtomicBool>,
            inner: MockAdapter,
        }

        impl WorkerAdapter for ThreadCheckAdapter {
            type Target = String;
            type Output = String;

            fn snapshot(
                &mut self,
                target: Self::Target,
                signal: &AbortSignal,
            ) -> Result<Self::Output, WorkerError> {
                if thread::current().id() != self.caller_tid {
                    self.ran_flag.store(true, Ordering::SeqCst);
                }
                self.inner.snapshot(target, signal)
            }

            fn matches(
                &mut self,
                target: Self::Target,
                signal: &AbortSignal,
            ) -> Result<Self::Output, WorkerError> {
                self.inner.matches(target, signal)
            }

            fn press(
                &mut self,
                target: Self::Target,
                signal: &AbortSignal,
            ) -> Result<Self::Output, WorkerError> {
                self.inner.press(target, signal)
            }

            fn focus(
                &mut self,
                target: Self::Target,
                signal: &AbortSignal,
            ) -> Result<Self::Output, WorkerError> {
                self.inner.focus(target, signal)
            }

            fn dispose(&mut self) {
                self.inner.dispose();
            }
        }

        let worker = ControlWorker::spawn(move || ThreadCheckAdapter {
            caller_tid,
            ran_flag,
            inner: MockAdapter::with_dispose_counter(disposed_worker),
        })
        .expect("worker spawns");

        let resp = worker
            .invoke(
                WorkerMethod::Snapshot,
                "window-42".to_owned(),
                AbortSignal::never(),
            )
            .expect("invoke succeeds");
        assert_eq!(resp, WorkerResponse::Value("snapshot:window-42".to_owned()));
        assert!(ran_on_different_thread.load(Ordering::SeqCst));

        let aborted_resp = worker
            .invoke(
                WorkerMethod::Press,
                "btn-7".to_owned(),
                AbortSignal::aborted(),
            )
            .expect("aborted invoke returns response");
        assert_eq!(aborted_resp, WorkerResponse::Aborted);

        worker.close_and_join().expect("worker joins cleanly");
        assert_eq!(disposed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn control_worker_timeout_sets_abort_flag_for_blocking_adapter() {
        let disposed = Arc::new(AtomicUsize::new(0));
        let disposed_worker = Arc::clone(&disposed);

        let worker = ControlWorker::spawn(move || {
            let mut adapter = MockAdapter::with_dispose_counter(disposed_worker);
            adapter.block_until_aborted = true;
            adapter
        })
        .expect("worker spawns");

        let flag = AbortFlag::new();
        let err = worker
            .invoke_timeout(
                WorkerMethod::Snapshot,
                "hung-app".to_owned(),
                &flag,
                Duration::from_millis(25),
            )
            .expect_err("blocking adapter should time out");

        assert_eq!(err, WorkerError::TimedOut);
        assert!(flag.is_aborted());

        // Because flag.abort() unblocks the adapter, close_and_join completes promptly.
        worker.close_and_join().expect("worker joins cleanly");
        assert_eq!(disposed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn response_helper_methods() {
        let val: WorkerResponse<i32> = WorkerResponse::Value(7);
        assert!(val.is_value());
        assert!(!val.is_aborted());
        assert!(!val.is_null());
        assert_eq!(val.into_option(), Some(7));

        let ab: WorkerResponse<i32> = WorkerResponse::Aborted;
        assert!(ab.is_aborted());
        assert_eq!(ab.into_option(), None);

        let nl: WorkerResponse<i32> = WorkerResponse::Null;
        assert!(nl.is_null());
        assert_eq!(nl.into_option(), None);
    }
}
