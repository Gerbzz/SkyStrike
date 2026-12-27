//! One agent acts on this computer at a time.
//!
//! Pure-Rust rewrite of Freefall's `safety/acting.py`: a run that moves the
//! pointer or types holds an exclusive OS file lock at a fixed path in the
//! user's home directory (`~/.freefall/acting.lock`), regardless of any
//! configured `data_dir`. Another run that would act while the lock is held
//! refuses to start so two agents never fight over the same screen, and a
//! model that types a command into a terminal cannot launch a second agent
//! behind the first one's back.
//!
//! Locking uses `std::fs::File::try_lock` (`flock` on Unix, `LockFileEx` on
//! Windows): the lock belongs to the open file description / handle, so a run
//! that crashes or is killed releases it automatically, and two sessions in one
//! process exclude each other the same way two processes do.
//!
//! On Windows, the kernel releases a dead process's byte-range locks shortly
//! after exit (asynchronous handle-table teardown), so acquisition retries for
//! [`WINDOWS_RETRY_DURATION`] in [`WINDOWS_RETRY_STEP`] increments before
//! refusing.

use std::error::Error;
use std::fmt;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

/// Fixed lock file name inside the per-user directory.
pub const FILE_NAME: &str = "acting.lock";

/// Fixed per-user directory name holding [`FILE_NAME`].
pub const LOCK_DIR_NAME: &str = ".freefall";

/// Default user-facing message when another agent already holds the lock.
pub const MESSAGE: &str = "Another Freefall agent is acting on this computer. Stop it first (Esc twice, or Stop in the app), then try again.";

/// Windows retry window in seconds (matches Freefall's `WINDOWS_RETRY_S`).
pub const WINDOWS_RETRY_S: f64 = 0.2;

/// Windows retry step in seconds (matches Freefall's `WINDOWS_RETRY_STEP_S`).
pub const WINDOWS_RETRY_STEP_S: f64 = 0.01;

/// Windows retry window duration.
pub const WINDOWS_RETRY_DURATION: Duration = Duration::from_millis(200);

/// Windows retry sleep step duration.
pub const WINDOWS_RETRY_STEP: Duration = Duration::from_millis(10);

/// Error code emitted to control / MCP callers when execution is refused.
pub const ERROR_CODE: &str = "agent_acting";

/// Error returned when the acting lock cannot be acquired.
///
/// Mirrors Freefall's `AgentActing` and its subclass `LockUnavailable`:
/// callers that want to handle both refusal reasons identically can check
/// [`ActingError::is_refused`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActingError {
    /// Another run holds the acting lock.
    AgentActing { message: String },
    /// The lock file could not be created, opened, or locked safely.
    /// The run refuses rather than acting without knowing whether another
    /// agent is already running (fail closed).
    LockUnavailable { reason: String },
}

impl ActingError {
    /// Constructs a contention error with the default Freefall message.
    #[must_use]
    pub fn agent_acting() -> Self {
        Self::AgentActing {
            message: MESSAGE.to_owned(),
        }
    }

    /// Constructs a contention error with a custom message.
    #[must_use]
    pub fn agent_acting_with(message: impl Into<String>) -> Self {
        Self::AgentActing {
            message: message.into(),
        }
    }

    /// Constructs a fail-closed unavailability error from an [`io::Error`].
    #[must_use]
    pub fn lock_unavailable(err: &io::Error) -> Self {
        let raw = err.to_string();
        let reason = if raw.trim().is_empty() {
            format!("{:?}", err.kind())
        } else {
            raw
        };
        Self::LockUnavailable { reason }
    }

    /// Constructs a fail-closed unavailability error from a plain reason string.
    #[must_use]
    pub fn lock_unavailable_reason(reason: impl Into<String>) -> Self {
        Self::LockUnavailable {
            reason: reason.into(),
        }
    }

    /// Returns `true` when another run holds the lock.
    #[must_use]
    pub const fn is_contended(&self) -> bool {
        matches!(self, Self::AgentActing { .. })
    }

    /// Returns `true` when the lock file could not be created, opened, or locked.
    #[must_use]
    pub const fn is_unavailable(&self) -> bool {
        matches!(self, Self::LockUnavailable { .. })
    }

    /// Returns `true` for any refusal (`AgentActing` or `LockUnavailable`),
    /// matching Python's `except AgentActing:` inheritance behavior.
    #[must_use]
    pub const fn is_refused(&self) -> bool {
        true
    }

    /// Protocol error code reported to control/MCP clients.
    #[must_use]
    pub const fn error_code(&self) -> &'static str {
        ERROR_CODE
    }
}

impl fmt::Display for ActingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AgentActing { message } => f.write_str(message),
            Self::LockUnavailable { reason } => write!(
                f,
                "Freefall cannot create its acting lock ({reason}), so it will not act. \
                 Check that your home folder is writable, then try again."
            ),
        }
    }
}

impl Error for ActingError {}

/// Retry policy used when attempting to acquire the acting lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryPolicy {
    /// Total duration to keep retrying after contention before refusing.
    pub window: Duration,
    /// Sleep interval between retry attempts.
    pub step: Duration,
    /// Whether non-`WouldBlock` lock errors should also retry until `window`.
    /// Defaults to `false` because `std::fs::File::try_lock` maps lock
    /// contention to `TryLockError::WouldBlock` on both Unix and Windows.
    pub retry_other_errors: bool,
}

impl RetryPolicy {
    /// Creates a custom retry policy that fails immediately on non-contention errors.
    #[must_use]
    pub const fn new(window: Duration, step: Duration) -> Self {
        Self {
            window,
            step,
            retry_other_errors: false,
        }
    }

    /// Single non-blocking attempt (used on Unix and by [`held`] / [`held_at`]).
    #[must_use]
    pub const fn no_retry() -> Self {
        Self::new(Duration::ZERO, Duration::ZERO)
    }

    /// Windows default retry window ([`WINDOWS_RETRY_DURATION`] / [`WINDOWS_RETRY_STEP`]).
    #[must_use]
    pub const fn windows_default() -> Self {
        Self::new(WINDOWS_RETRY_DURATION, WINDOWS_RETRY_STEP)
    }

    /// Platform default: retries on Windows for async dead-process handle teardown,
    /// single non-blocking try elsewhere.
    #[must_use]
    pub const fn platform_default() -> Self {
        if cfg!(windows) {
            Self::windows_default()
        } else {
            Self::no_retry()
        }
    }

    /// Overrides whether non-`WouldBlock` lock errors retry until `window`.
    #[must_use]
    pub const fn with_retry_other_errors(mut self, retry: bool) -> Self {
        self.retry_other_errors = retry;
        self
    }
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self::platform_default()
    }
}

/// RAII guard representing exclusive ownership of the acting lock.
///
/// Releasing or dropping the guard unlocks and closes the underlying file
/// handle. A guard can only be constructed after a lock attempt succeeds, so a
/// refused caller can never unlock another holder's lock.
pub struct ActingGuard {
    path: PathBuf,
    file: Option<File>,
}

impl ActingGuard {
    /// Returns the path of the held lock file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns `true` while this guard holds the lock.
    #[must_use]
    pub fn is_held(&self) -> bool {
        self.file.is_some()
    }

    /// Explicitly unlocks and closes the lock file, returning any unlock I/O error.
    pub fn release(mut self) -> io::Result<()> {
        if let Some(file) = self.file.take() {
            file.unlock()?;
        }
        Ok(())
    }
}

impl Drop for ActingGuard {
    fn drop(&mut self) {
        if let Some(file) = self.file.take() {
            let _ = file.unlock();
        }
    }
}

impl fmt::Debug for ActingGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ActingGuard")
            .field("path", &self.path)
            .field("held", &self.file.is_some())
            .finish()
    }
}

/// Computes the fixed lock path beneath an explicit home directory.
#[must_use]
pub fn lock_path_for_home(home: impl AsRef<Path>) -> PathBuf {
    home.as_ref().join(LOCK_DIR_NAME).join(FILE_NAME)
}

/// Returns the fixed per-user acting lock path (`~/.freefall/acting.lock`).
///
/// Always derived from the user's home directory so a run cannot bypass the
/// lock by choosing another `data_dir`.
pub fn lock_path() -> io::Result<PathBuf> {
    resolve_home_dir().map(lock_path_for_home)
}

/// Acquires the per-user acting lock using [`RetryPolicy::platform_default`].
///
/// Returns [`ActingError::AgentActing`] if another run holds the lock, or
/// [`ActingError::LockUnavailable`] if the home directory or lock file cannot
/// be resolved, created, opened, or safely locked.
pub fn acting() -> Result<ActingGuard, ActingError> {
    let path = lock_path().map_err(|err| ActingError::lock_unavailable(&err))?;
    acting_at_with_policy(path, RetryPolicy::platform_default())
}

/// Acquires the acting lock at `path` using [`RetryPolicy::platform_default`].
pub fn acting_at(path: impl AsRef<Path>) -> Result<ActingGuard, ActingError> {
    acting_at_with_policy(path, RetryPolicy::platform_default())
}

/// Acquires the acting lock at `path` using an explicit [`RetryPolicy`].
pub fn acting_at_with_policy(
    path: impl AsRef<Path>,
    policy: RetryPolicy,
) -> Result<ActingGuard, ActingError> {
    let path = path.as_ref();
    let ops = OsLockOps;
    let file = acquire_with_ops(&ops, path, policy)?;
    Ok(ActingGuard {
        path: path.to_path_buf(),
        file: Some(file),
    })
}

/// Holds the per-user acting lock while executing `f`, releasing it on return
/// or unwind.
pub fn with_acting<T, F>(f: F) -> Result<T, ActingError>
where
    F: FnOnce() -> T,
{
    let _guard = acting()?;
    Ok(f())
}

/// Holds the acting lock at `path` while executing `f`, releasing it on return
/// or unwind.
pub fn with_acting_at<T, F>(path: impl AsRef<Path>, f: F) -> Result<T, ActingError>
where
    F: FnOnce() -> T,
{
    let _guard = acting_at(path)?;
    Ok(f())
}

/// Holds the acting lock at `path` using `policy` while executing `f`,
/// releasing it on return or unwind.
pub fn with_acting_at_with_policy<T, F>(
    path: impl AsRef<Path>,
    policy: RetryPolicy,
    f: F,
) -> Result<T, ActingError>
where
    F: FnOnce() -> T,
{
    let _guard = acting_at_with_policy(path, policy)?;
    Ok(f())
}

/// Reports whether another run holds the per-user acting lock, probing without
/// waiting.
///
/// A run that takes no lock (Dry-run, Guide) uses this to leave an active live
/// run's task alone. Because probing briefly takes the lock, a live run trying
/// to start at that exact instant is refused and can retry. Returns `true` if
/// the lock cannot be opened, since it cannot tell.
#[must_use]
pub fn held() -> bool {
    match lock_path() {
        Ok(path) => held_at(&path),
        Err(_) => true,
    }
}

/// Reports whether another run holds the lock at `path`, probing without
/// waiting. Returns `true` if the lock cannot be opened.
#[must_use]
pub fn held_at(path: impl AsRef<Path>) -> bool {
    held_at_with_policy(path, RetryPolicy::no_retry())
}

/// Reports whether another run holds the lock at `path` using an explicit
/// [`RetryPolicy`]. Returns `true` if the lock cannot be opened.
#[must_use]
pub fn held_at_with_policy(path: impl AsRef<Path>, policy: RetryPolicy) -> bool {
    acting_at_with_policy(path, policy).is_err()
}

// ---------------------------------------------------------------------------
// Internal locking engine & OS adapter
// ---------------------------------------------------------------------------

trait LockFileOps {
    type Handle;
    fn open(&self, path: &Path) -> io::Result<Self::Handle>;
    fn try_lock(&self, handle: &Self::Handle) -> Result<(), TryLockError>;
}

struct OsLockOps;

impl LockFileOps for OsLockOps {
    type Handle = File;

    fn open(&self, path: &Path) -> io::Result<Self::Handle> {
        open_lock_file(path)
    }

    fn try_lock(&self, handle: &Self::Handle) -> Result<(), TryLockError> {
        handle.try_lock()
    }
}

fn acquire_with_ops<O: LockFileOps>(
    ops: &O,
    path: &Path,
    policy: RetryPolicy,
) -> Result<O::Handle, ActingError> {
    let handle = ops
        .open(path)
        .map_err(|err| ActingError::lock_unavailable(&err))?;
    let deadline = Instant::now().checked_add(policy.window);
    loop {
        match ops.try_lock(&handle) {
            Ok(()) => return Ok(handle),
            Err(TryLockError::WouldBlock) => {
                if !sleep_before_retry(deadline, policy) {
                    return Err(ActingError::agent_acting());
                }
            }
            Err(TryLockError::Error(err)) => {
                if policy.retry_other_errors && sleep_before_retry(deadline, policy) {
                    continue;
                }
                return Err(ActingError::lock_unavailable(&err));
            }
        }
    }
}

fn sleep_before_retry(deadline: Option<Instant>, policy: RetryPolicy) -> bool {
    if policy.window.is_zero() {
        return false;
    }
    let Some(deadline) = deadline else {
        return false;
    };
    let now = Instant::now();
    if now >= deadline {
        return false;
    }
    let remaining = deadline.saturating_duration_since(now);
    let sleep_for = if policy.step.is_zero() {
        remaining
    } else {
        policy.step.min(remaining)
    };
    thread::sleep(sleep_for);
    true
}

fn open_lock_file(path: &Path) -> io::Result<File> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        create_lock_dir(parent)?;
    }

    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

fn create_lock_dir(dir: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(dir)
}

fn resolve_home_dir() -> io::Result<PathBuf> {
    #[cfg(windows)]
    {
        if let Some(path) = non_empty_env_path("USERPROFILE") {
            return Ok(path);
        }
        if let (Some(drive), Some(path)) =
            (std::env::var_os("HOMEDRIVE"), std::env::var_os("HOMEPATH"))
            && !drive.is_empty()
            && !path.is_empty()
        {
            let mut combined = PathBuf::from(drive);
            combined.push(path);
            return Ok(combined);
        }
        if let Some(path) = non_empty_env_path("HOME") {
            return Ok(path);
        }
    }
    #[cfg(not(windows))]
    {
        if let Some(path) = non_empty_env_path("HOME") {
            return Ok(path);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        "home directory is not set",
    ))
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    let value = std::env::var_os(key)?;
    if value.is_empty() {
        return None;
    }
    Some(PathBuf::from(value))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Condvar, Mutex};

    const CHILD_LOCK_ENV: &str = "SKYSTRIKE_ACTING_TEST_CHILD_LOCK";

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "skystrike_ff_acting_{label}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }

        fn lock_file(&self) -> PathBuf {
            self.path.join(LOCK_DIR_NAME).join(FILE_NAME)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    // ---- real OS lock tests ------------------------------------------------

    #[test]
    fn second_holder_is_refused_and_lock_is_released() {
        let dir = TempDir::new("reentrant");
        let path = dir.lock_file();

        let guard = acting_at_with_policy(&path, RetryPolicy::no_retry()).expect("first lock");
        assert!(guard.is_held());
        assert_eq!(guard.path(), path.as_path());

        let err = acting_at_with_policy(&path, RetryPolicy::no_retry())
            .expect_err("second lock must be refused");
        assert!(err.is_contended());
        assert!(!err.is_unavailable());
        assert!(err.is_refused());
        assert_eq!(err.error_code(), "agent_acting");
        assert!(err.to_string().contains("Another Freefall agent is acting"));

        drop(guard);

        let guard2 = acting_at_with_policy(&path, RetryPolicy::no_retry())
            .expect("lock must be free after drop");
        assert!(guard2.is_held());
    }

    #[test]
    fn explicit_release_frees_lock_immediately() {
        let dir = TempDir::new("release");
        let path = dir.lock_file();

        let guard = acting_at_with_policy(&path, RetryPolicy::no_retry()).expect("acquire");
        guard.release().expect("explicit release");

        let _reacquired =
            acting_at_with_policy(&path, RetryPolicy::no_retry()).expect("reacquire after release");
    }

    #[test]
    fn held_probes_without_waiting_and_leaves_lock_free() {
        let dir = TempDir::new("held");
        let path = dir.lock_file();

        assert!(!held_at(&path));
        {
            let _guard = acting_at_with_policy(&path, RetryPolicy::no_retry()).expect("acquire");
            let start = Instant::now();
            assert!(held_at(&path));
            assert!(
                start.elapsed() < Duration::from_millis(100),
                "held_at must probe without waiting"
            );
        }
        assert!(!held_at(&path));
        let _guard = acting_at_with_policy(&path, RetryPolicy::no_retry()).expect("still free");
    }

    #[test]
    fn lock_path_is_fixed_per_user_home() {
        let base = PathBuf::from("example_home");
        assert_eq!(
            lock_path_for_home(&base),
            base.join(".freefall").join("acting.lock")
        );
        let real = lock_path().expect("home directory should be available");
        assert_eq!(real.file_name().and_then(|n| n.to_str()), Some(FILE_NAME));
        assert_eq!(
            real.parent()
                .and_then(Path::file_name)
                .and_then(|n| n.to_str()),
            Some(LOCK_DIR_NAME)
        );
    }

    #[test]
    fn stale_lock_file_contents_do_not_block() {
        let dir = TempDir::new("stale");
        let path = dir.lock_file();
        fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        fs::write(&path, "left by a crashed run, pid 1").expect("write stale contents");

        let _guard = acting_at_with_policy(&path, RetryPolicy::no_retry())
            .expect("stale file contents mean nothing");
    }

    #[test]
    fn unwritable_parent_returns_lock_unavailable_and_held_is_true() {
        let dir = TempDir::new("unwritable");
        let blocker = dir.path.join("not-a-folder");
        fs::write(&blocker, "a file where the lock folder would go").expect("write blocker file");
        let path = blocker.join(FILE_NAME);

        let err = acting_at(&path).expect_err("must fail closed");
        assert!(err.is_unavailable());
        assert!(!err.is_contended());
        assert!(err.is_refused());
        assert_eq!(err.error_code(), "agent_acting");
        let msg = err.to_string();
        assert!(msg.contains("cannot create its acting lock"), "{msg}");
        assert!(msg.contains("home folder is writable"), "{msg}");

        assert!(held_at(&path), "held_at must fail closed to true");
    }

    #[test]
    fn with_acting_runs_closure_refuses_contended_and_releases_on_panic() {
        let dir = TempDir::new("with_acting");
        let path = dir.lock_file();

        let out = with_acting_at_with_policy(&path, RetryPolicy::no_retry(), || 42)
            .expect("closure runs");
        assert_eq!(out, 42);

        {
            let _held = acting_at_with_policy(&path, RetryPolicy::no_retry()).expect("hold");
            let mut ran = false;
            let err = with_acting_at_with_policy(&path, RetryPolicy::no_retry(), || {
                ran = true;
            })
            .expect_err("must refuse");
            assert!(err.is_contended());
            assert!(!ran);
        }

        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let _ = with_acting_at_with_policy(&path, RetryPolicy::no_retry(), || {
                panic!("simulated failure");
            });
        }));
        assert!(panicked.is_err());

        let _after = acting_at_with_policy(&path, RetryPolicy::no_retry())
            .expect("panic must unwind and release lock");
    }

    #[test]
    fn concurrent_real_os_threads_never_overlap() {
        let dir = TempDir::new("threads");
        let path = Arc::new(dir.lock_file());
        let barrier = Arc::new(Barrier::new(8));
        let now_inside = Arc::new(AtomicUsize::new(0));
        let max_inside = Arc::new(AtomicUsize::new(0));
        let won = Arc::new(AtomicUsize::new(0));
        let refused = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for _ in 0..8 {
            let path = Arc::clone(&path);
            let barrier = Arc::clone(&barrier);
            let now_inside = Arc::clone(&now_inside);
            let max_inside = Arc::clone(&max_inside);
            let won = Arc::clone(&won);
            let refused = Arc::clone(&refused);
            handles.push(thread::spawn(move || {
                barrier.wait();
                match acting_at_with_policy(path.as_ref(), RetryPolicy::windows_default()) {
                    Ok(_guard) => {
                        let current = now_inside.fetch_add(1, Ordering::SeqCst) + 1;
                        max_inside.fetch_max(current, Ordering::SeqCst);
                        thread::sleep(Duration::from_millis(20));
                        now_inside.fetch_sub(1, Ordering::SeqCst);
                        won.fetch_add(1, Ordering::SeqCst);
                    }
                    Err(err) => {
                        assert!(err.is_contended(), "unexpected error: {err}");
                        refused.fetch_add(1, Ordering::SeqCst);
                    }
                }
            }));
        }

        for handle in handles {
            handle.join().expect("thread join");
        }

        assert_eq!(max_inside.load(Ordering::SeqCst), 1);
        let won_count = won.load(Ordering::SeqCst);
        let refused_count = refused.load(Ordering::SeqCst);
        assert!(won_count >= 1);
        assert_eq!(won_count + refused_count, 8);
        assert!(!held_at(path.as_ref()));
    }

    #[test]
    fn error_messages_and_constants_match_freefall() {
        assert_eq!(FILE_NAME, "acting.lock");
        assert_eq!(LOCK_DIR_NAME, ".freefall");
        assert_eq!(WINDOWS_RETRY_DURATION, Duration::from_millis(200));
        assert_eq!(WINDOWS_RETRY_STEP, Duration::from_millis(10));
        assert!((WINDOWS_RETRY_S - 0.2).abs() < f64::EPSILON);
        assert!((WINDOWS_RETRY_STEP_S - 0.01).abs() < f64::EPSILON);

        let contended = ActingError::agent_acting();
        assert_eq!(contended.to_string(), MESSAGE);
        assert!(contended.is_contended());
        assert!(!contended.is_unavailable());
        assert!(contended.is_refused());

        let custom = ActingError::agent_acting_with("custom busy");
        assert_eq!(custom.to_string(), "custom busy");

        let unavail = ActingError::lock_unavailable_reason("Permission denied");
        assert!(unavail.is_unavailable());
        assert!(!unavail.is_contended());
        assert!(unavail.is_refused());
        assert_eq!(
            unavail.to_string(),
            "Freefall cannot create its acting lock (Permission denied), so it will not act. \
             Check that your home folder is writable, then try again."
        );
    }

    #[test]
    fn another_process_holds_lock_until_killed() {
        let dir = TempDir::new("cross_proc");
        let path = dir.lock_file();
        let exe = std::env::current_exe().expect("current test executable");

        let mut child = Command::new(exe)
            .args([
                "--ignored",
                "--nocapture",
                "__ff_safety_acting_child_holder_internal",
            ])
            .env(CHILD_LOCK_ENV, &path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn child holder");

        let mut stdout = BufReader::new(child.stdout.take().expect("child stdout"));
        let mut saw_held = false;
        let mut line = String::new();
        loop {
            line.clear();
            let n = stdout.read_line(&mut line).expect("read child stdout");
            if n == 0 {
                break;
            }
            if line.trim() == "held" {
                saw_held = true;
                break;
            }
        }
        assert!(saw_held, "child process never signaled held");

        let err = acting_at_with_policy(&path, RetryPolicy::no_retry())
            .expect_err("live child process must block acquisition");
        assert!(err.is_contended());

        let _ = child.kill();
        let _ = child.wait();

        // Allow brief Windows asynchronous handle-table release after forced termination.
        let _recovered = acting_at_with_policy(&path, RetryPolicy::windows_default())
            .expect("killed holder must release OS lock");
    }

    #[test]
    #[ignore = "helper spawned by another_process_holds_lock_until_killed"]
    fn __ff_safety_acting_child_holder_internal() {
        let Some(path) = std::env::var_os(CHILD_LOCK_ENV) else {
            return;
        };
        let _guard = acting_at_with_policy(path, RetryPolicy::no_retry()).expect("child acquire");
        let _ = writeln!(io::stdout(), "held");
        let _ = io::stdout().flush();
        let mut buf = String::new();
        let _ = io::stdin().read_line(&mut buf);
    }

    // ---- deterministic Windows retry-branch tests --------------------------

    struct FakeTimedLock {
        free_after: Option<Duration>,
        first: Mutex<Option<Instant>>,
        tries: AtomicUsize,
        unlocked: AtomicUsize,
    }

    impl FakeTimedLock {
        fn new(free_after: Option<Duration>) -> Self {
            Self {
                free_after,
                first: Mutex::new(None),
                tries: AtomicUsize::new(0),
                unlocked: AtomicUsize::new(0),
            }
        }

        fn unlock(&self) {
            self.unlocked.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl LockFileOps for FakeTimedLock {
        type Handle = usize;

        fn open(&self, _path: &Path) -> io::Result<Self::Handle> {
            Ok(1)
        }

        fn try_lock(&self, _handle: &Self::Handle) -> Result<(), TryLockError> {
            self.tries.fetch_add(1, Ordering::SeqCst);
            let now = Instant::now();
            let mut first = self.first.lock().expect("first mutex");
            let origin = *first.get_or_insert(now);
            drop(first);
            match self.free_after {
                None => Err(TryLockError::WouldBlock),
                Some(after) if now.duration_since(origin) < after => Err(TryLockError::WouldBlock),
                Some(_) => Ok(()),
            }
        }
    }

    #[test]
    fn retry_live_holder_refuses_in_bounded_time_without_unlocking() {
        let fake = FakeTimedLock::new(None);
        let t0 = Instant::now();
        let err = acquire_with_ops(
            &fake,
            Path::new("acting.lock"),
            RetryPolicy::windows_default(),
        )
        .expect_err("live holder must refuse");
        assert!(err.is_contended());
        assert!(t0.elapsed() < Duration::from_secs(1));
        assert_eq!(fake.unlocked.load(Ordering::SeqCst), 0);
        assert!(fake.tries.load(Ordering::SeqCst) > 1);
    }

    #[test]
    fn retry_holder_released_after_window_still_refuses() {
        let fake = FakeTimedLock::new(Some(WINDOWS_RETRY_DURATION + Duration::from_secs(5)));
        let err = acquire_with_ops(
            &fake,
            Path::new("acting.lock"),
            RetryPolicy::windows_default(),
        )
        .expect_err("holder past window must still refuse");
        assert!(err.is_contended());
        assert_eq!(fake.unlocked.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn retry_recovers_just_exited_holder() {
        let fake = FakeTimedLock::new(Some(Duration::from_millis(50)));
        let policy = RetryPolicy::new(Duration::from_secs(5), Duration::from_millis(10));
        let handle = acquire_with_ops(&fake, Path::new("acting.lock"), policy)
            .expect("dying holder should recover");
        assert_eq!(handle, 1);
        fake.unlock();
        assert!(fake.tries.load(Ordering::SeqCst) > 1);
        assert_eq!(fake.unlocked.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn retry_free_lock_takes_one_try() {
        let fake = FakeTimedLock::new(Some(Duration::ZERO));
        let handle = acquire_with_ops(
            &fake,
            Path::new("acting.lock"),
            RetryPolicy::windows_default(),
        )
        .expect("free lock succeeds");
        assert_eq!(handle, 1);
        fake.unlock();
        assert_eq!(fake.tries.load(Ordering::SeqCst), 1);
        assert_eq!(fake.unlocked.load(Ordering::SeqCst), 1);
    }

    #[derive(Default)]
    struct FakeLockTableState {
        next_fd: usize,
        owner: Option<usize>,
        foreign_unlocks: usize,
    }

    struct FakeLockTable {
        state: Mutex<FakeLockTableState>,
    }

    impl FakeLockTable {
        fn new() -> Self {
            Self {
                state: Mutex::new(FakeLockTableState::default()),
            }
        }

        fn unlock(&self, fd: usize) {
            let mut state = self.state.lock().expect("table mutex");
            if state.owner != Some(fd) {
                state.foreign_unlocks += 1;
                return;
            }
            state.owner = None;
        }

        fn owner(&self) -> Option<usize> {
            self.state.lock().expect("table mutex").owner
        }

        fn foreign_unlocks(&self) -> usize {
            self.state.lock().expect("table mutex").foreign_unlocks
        }
    }

    impl LockFileOps for FakeLockTable {
        type Handle = usize;

        fn open(&self, _path: &Path) -> io::Result<Self::Handle> {
            let mut state = self.state.lock().expect("table mutex");
            state.next_fd += 1;
            Ok(state.next_fd)
        }

        fn try_lock(&self, handle: &Self::Handle) -> Result<(), TryLockError> {
            let mut state = self.state.lock().expect("table mutex");
            if state.owner.is_some() {
                return Err(TryLockError::WouldBlock);
            }
            state.owner = Some(*handle);
            Ok(())
        }
    }

    struct Signal {
        flag: Mutex<bool>,
        cv: Condvar,
    }

    impl Signal {
        fn new() -> Self {
            Self {
                flag: Mutex::new(false),
                cv: Condvar::new(),
            }
        }

        fn set(&self) {
            let mut flag = self.flag.lock().expect("signal mutex");
            *flag = true;
            self.cv.notify_all();
        }

        fn wait(&self, timeout: Duration) -> bool {
            let flag = self.flag.lock().expect("signal mutex");
            let (flag, _) = self
                .cv
                .wait_timeout_while(flag, timeout, |set| !*set)
                .expect("condvar wait");
            *flag
        }
    }

    #[derive(Default)]
    struct InsideTracker {
        now: usize,
        most: usize,
        entered: Vec<Instant>,
        left: Vec<Instant>,
    }

    impl InsideTracker {
        fn enter(&mut self) {
            self.now += 1;
            self.most = self.most.max(self.now);
            self.entered.push(Instant::now());
        }

        fn leave(&mut self) {
            self.now -= 1;
            self.left.push(Instant::now());
        }
    }

    #[test]
    fn retry_holder_through_whole_wait_refuses_and_keeps_lock() {
        let table = Arc::new(FakeLockTable::new());
        let inside = Arc::new(Mutex::new(InsideTracker::default()));
        let held = Arc::new(Signal::new());
        let release = Arc::new(Signal::new());

        let t_table = Arc::clone(&table);
        let t_inside = Arc::clone(&inside);
        let t_held = Arc::clone(&held);
        let t_release = Arc::clone(&release);
        let holder = thread::spawn(move || {
            let fd = acquire_with_ops(
                t_table.as_ref(),
                Path::new("acting.lock"),
                RetryPolicy::windows_default(),
            )
            .expect("holder acquires");
            t_inside.lock().expect("inside").enter();
            t_held.set();
            assert!(t_release.wait(Duration::from_secs(10)));
            t_inside.lock().expect("inside").leave();
            t_table.unlock(fd);
        });

        assert!(held.wait(Duration::from_secs(5)));
        let owner = table.owner();
        let t0 = Instant::now();
        let err = acquire_with_ops(
            table.as_ref(),
            Path::new("acting.lock"),
            RetryPolicy::windows_default(),
        )
        .expect_err("waiter must refuse");
        assert!(err.is_contended());
        assert!(t0.elapsed() >= WINDOWS_RETRY_DURATION);
        assert_eq!(table.owner(), owner);
        assert_eq!(table.foreign_unlocks(), 0);

        release.set();
        holder.join().expect("holder join");
        assert_eq!(inside.lock().expect("inside").most, 1);
        assert_eq!(table.owner(), None);
    }

    #[test]
    fn retry_wait_enters_only_after_holder_releases() {
        let table = Arc::new(FakeLockTable::new());
        let inside = Arc::new(Mutex::new(InsideTracker::default()));
        let held = Arc::new(Signal::new());
        let release = Arc::new(Signal::new());

        let t_table = Arc::clone(&table);
        let t_inside = Arc::clone(&inside);
        let t_held = Arc::clone(&held);
        let t_release = Arc::clone(&release);
        let holder = thread::spawn(move || {
            let fd = acquire_with_ops(
                t_table.as_ref(),
                Path::new("acting.lock"),
                RetryPolicy::new(Duration::from_secs(5), Duration::from_millis(10)),
            )
            .expect("holder acquires");
            t_inside.lock().expect("inside").enter();
            t_held.set();
            assert!(t_release.wait(Duration::from_secs(10)));
            t_inside.lock().expect("inside").leave();
            t_table.unlock(fd);
        });

        assert!(held.wait(Duration::from_secs(5)));
        let r_release = Arc::clone(&release);
        let releaser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            r_release.set();
        });

        let fd = acquire_with_ops(
            table.as_ref(),
            Path::new("acting.lock"),
            RetryPolicy::new(Duration::from_secs(5), Duration::from_millis(10)),
        )
        .expect("waiter enters after release");
        inside.lock().expect("inside").enter();
        inside.lock().expect("inside").leave();
        table.unlock(fd);

        releaser.join().expect("releaser join");
        holder.join().expect("holder join");

        let tracker = inside.lock().expect("inside");
        assert_eq!(tracker.most, 1);
        assert_eq!(tracker.entered.len(), 2);
        assert!(tracker.entered[1] >= tracker.left[0]);
        assert_eq!(table.owner(), None);
        assert_eq!(table.foreign_unlocks(), 0);
    }

    #[test]
    fn retry_racing_waiters_never_overlap() {
        let table = Arc::new(FakeLockTable::new());
        let inside = Arc::new(Mutex::new(InsideTracker::default()));
        let barrier = Arc::new(Barrier::new(8));
        let won = Arc::new(AtomicUsize::new(0));
        let refused = Arc::new(AtomicUsize::new(0));

        let mut threads = Vec::new();
        for _ in 0..8 {
            let table = Arc::clone(&table);
            let inside = Arc::clone(&inside);
            let barrier = Arc::clone(&barrier);
            let won = Arc::clone(&won);
            let refused = Arc::clone(&refused);
            threads.push(thread::spawn(move || {
                barrier.wait();
                match acquire_with_ops(
                    table.as_ref(),
                    Path::new("acting.lock"),
                    RetryPolicy::windows_default(),
                ) {
                    Ok(fd) => {
                        inside.lock().expect("inside").enter();
                        thread::sleep(Duration::from_millis(20));
                        inside.lock().expect("inside").leave();
                        table.unlock(fd);
                        won.fetch_add(1, Ordering::SeqCst);
                    }
                    Err(err) => {
                        assert!(err.is_contended());
                        refused.fetch_add(1, Ordering::SeqCst);
                    }
                }
            }));
        }

        for t in threads {
            t.join().expect("thread join");
        }

        assert_eq!(inside.lock().expect("inside").most, 1);
        let won_count = won.load(Ordering::SeqCst);
        let refused_count = refused.load(Ordering::SeqCst);
        assert!(won_count >= 1);
        assert_eq!(won_count + refused_count, 8);
        assert_eq!(table.owner(), None);
        assert_eq!(table.foreign_unlocks(), 0);
    }

    struct AlwaysFailsLock {
        kind: io::ErrorKind,
        message: &'static str,
        tries: AtomicUsize,
        unlocked: AtomicUsize,
    }

    impl AlwaysFailsLock {
        fn new(kind: io::ErrorKind, message: &'static str) -> Self {
            Self {
                kind,
                message,
                tries: AtomicUsize::new(0),
                unlocked: AtomicUsize::new(0),
            }
        }
    }

    impl LockFileOps for AlwaysFailsLock {
        type Handle = usize;

        fn open(&self, _path: &Path) -> io::Result<Self::Handle> {
            Ok(1)
        }

        fn try_lock(&self, _handle: &Self::Handle) -> Result<(), TryLockError> {
            self.tries.fetch_add(1, Ordering::SeqCst);
            Err(TryLockError::Error(io::Error::new(self.kind, self.message)))
        }
    }

    #[test]
    fn unexpected_lock_errors_fail_closed_without_unlocking() {
        let cases = [
            (io::ErrorKind::PermissionDenied, "Permission denied"),
            (io::ErrorKind::Other, "Input/output error"),
            (io::ErrorKind::Deadlock, "Lock violation"),
        ];

        for (kind, msg) in cases {
            let fake = AlwaysFailsLock::new(kind, msg);
            let err = acquire_with_ops(
                &fake,
                Path::new("acting.lock"),
                RetryPolicy::windows_default(),
            )
            .expect_err("non-contention error must refuse");
            assert!(err.is_unavailable());
            assert!(err.is_refused());
            assert!(err.to_string().contains(msg), "{err}");
            assert_eq!(fake.tries.load(Ordering::SeqCst), 1);
            assert_eq!(fake.unlocked.load(Ordering::SeqCst), 0);

            let fake_retry = AlwaysFailsLock::new(kind, msg);
            let retry_policy =
                RetryPolicy::new(Duration::from_millis(30), Duration::from_millis(10))
                    .with_retry_other_errors(true);
            let err = acquire_with_ops(&fake_retry, Path::new("acting.lock"), retry_policy)
                .expect_err("legacy retry mode must still fail closed");
            assert!(err.is_unavailable());
            assert!(err.is_refused());
            assert!(fake_retry.tries.load(Ordering::SeqCst) > 1);
            assert_eq!(fake_retry.unlocked.load(Ordering::SeqCst), 0);
        }
    }
}
