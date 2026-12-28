//! Clean-room pure-Rust port of OpenSky's foreground-app and focus-window tracker
//! (`opensky/app/controls/front.js`).
//!
//! Responsibilities:
//! - [`front_app`] / [`FrontApp`]: identifies the application currently receiving
//!   keyboard and mouse input (`GetForegroundWindow` -> `GetWindowThreadProcessId`
//!   -> `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)` -> `QueryFullProcessImageNameW`
//!   on Windows). Returns `None` when unknown so callers can ask before acting.
//! - [`front_window`] / [`FrontWindowId`] / [`WindowTracker`]: privacy-preserving
//!   window identity token (`"{pid}:{window}"`). Stores only an opaque handle/counter
//!   and **never** captures or retains window titles. A `:0` window suffix indicates
//!   the target app could not name its focused window.
//! - [`settled_window_with`] / [`settled_window_async`] / [`settled_window`]: briefly
//!   retries transient `:0` responses (`6 × 50 ms`) when a busy app momentarily fails
//!   to report its focused window.
//! - [`LastApp`] / [`KeepFront`]: remembers the last non-self application PID and
//!   restores foreground focus after a user clicks our bar or prompt, escalating to
//!   `insist = true` after repeated failed attempts (`asked > 2`) and falling back to
//!   the top Z-order window (`top`) when the previous app is unknown or gone.

use std::fmt;
use std::future::Future;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Maximum retries in `settled_window` when the foreground app reports a `:0` window.
pub const SETTLED_WINDOW_MAX_RETRIES: usize = 6;

/// Delay between `settled_window` retry reads (`50 ms`, matching `front.js`).
pub const SETTLED_WINDOW_RETRY_DELAY: Duration = Duration::from_millis(50);

/// Maximum polling iterations inside [`LastApp::restore`] (`40`, matching `front.js`).
pub const LAST_APP_RESTORE_MAX_ATTEMPTS: usize = 40;

/// Delay between [`LastApp::restore`] poll iterations (`20 ms`, matching `front.js`).
pub const LAST_APP_RESTORE_POLL_DELAY: Duration = Duration::from_millis(20);

/// Number of non-calm activation requests after which `insist` becomes `true`
/// (`asked++ > 2` in `front.js`: asks 1–3 pass `false`, ask 4+ passes `true`).
pub const LAST_APP_INSIST_AFTER_ASKS: u32 = 2;

/// Background polling interval used by [`KeepFront`] (`100 ms`, matching `front.js`).
pub const KEEP_FRONT_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Consecutive non-self foreground observations required by [`KeepFront::restore`].
pub const KEEP_FRONT_QUIET_COUNT: usize = 8;

/// Initial UTF-16 buffer capacity (in code units) for `QueryFullProcessImageNameW`.
/// Mirrors `Buffer.alloc(2048)` / `size = [1024]` in `front.js`.
pub const PROCESS_IMAGE_BUF_CHARS: usize = 1024;

/// Win32 `PROCESS_QUERY_LIMITED_INFORMATION` access mask (`0x1000`).
pub const PROCESS_QUERY_LIMITED_ACCESS: u32 = 0x1000;

/// Cooperative cancellation signal mirroring JavaScript's `AbortSignal`.
#[derive(Debug, Clone, Default)]
pub struct AbortSignal {
    aborted: Arc<AtomicBool>,
}

impl AbortSignal {
    /// Creates a new non-aborted signal.
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks the signal as aborted. Safe to call from any thread and idempotent.
    pub fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
    }

    /// Returns `true` if [`Self::abort`] has been called on any clone.
    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }
}

/// Identifies the foreground application that will receive a keystroke or click.
///
/// Mirrors the object returned by `frontApp()` in `front.js`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FrontApp {
    /// Executable filename on Windows (e.g. `"chrome.exe"`), or bundle ID on macOS.
    pub id: String,
    /// Display name (executable filename without trailing `.exe` on Windows).
    pub name: String,
    /// On-disk basename, locale-independent when available.
    pub file: Option<String>,
    /// Process identifier when known.
    pub pid: Option<u32>,
}

impl FrontApp {
    /// Constructs a [`FrontApp`] explicitly.
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        file: Option<String>,
        pid: Option<u32>,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            file,
            pid,
        }
    }

    /// Parses a Win32 full image path (e.g. `C:\Program Files\App\app.exe`) into a [`FrontApp`].
    ///
    /// Returns `None` when the path has no non-empty trailing filename component.
    pub fn from_windows_image_path(image_path: &str, pid: Option<u32>) -> Option<Self> {
        let trimmed = image_path.trim_end_matches('\0');
        let id = trimmed.rsplit(['\\', '/']).next()?;
        if id.is_empty() {
            return None;
        }
        let name = strip_exe_suffix(id).to_string();
        Some(Self {
            id: id.to_string(),
            name,
            file: Some(id.to_string()),
            pid: pid.filter(|&p| p != 0),
        })
    }

    /// Returns `true` if `exe` matches `id` or `file` ASCII case-insensitively.
    pub fn matches_exe(&self, exe: &str) -> bool {
        self.id.eq_ignore_ascii_case(exe)
            || self
                .file
                .as_deref()
                .is_some_and(|f| f.eq_ignore_ascii_case(exe))
    }
}

/// Strips a single trailing `.exe` extension ASCII case-insensitively.
///
/// Mirrors `id.replace(/\.exe$/i, "")` in `front.js`.
pub fn strip_exe_suffix(filename: &str) -> &str {
    let bytes = filename.as_bytes();
    if bytes.len() >= 4 && bytes[bytes.len() - 4..].eq_ignore_ascii_case(b".exe") {
        // Safe because ASCII `.exe` always starts on a UTF-8 character boundary.
        &filename[..filename.len() - 4]
    } else {
        filename
    }
}

/// Privacy-preserving foreground window identity (`"{pid}:{window}"`).
///
/// Holds **no** window title — only a process ID and an opaque window sequence
/// number where `0` means the application did not report a focused window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FrontWindowId {
    /// Owning process identifier (always non-zero for valid OS readings).
    pub pid: u32,
    /// Opaque per-tracker window number; `0` means unknown / unnamed window.
    pub window: u64,
}

impl FrontWindowId {
    /// Creates a new [`FrontWindowId`].
    pub const fn new(pid: u32, window: u64) -> Self {
        Self { pid, window }
    }

    /// Returns `true` when the app failed to name its focused window (`":0"`).
    pub const fn is_unknown_window(&self) -> bool {
        self.window == 0
    }

    /// Formats the canonical `"{pid}:{window}"` token used in `front.js`.
    pub fn as_token(&self) -> String {
        format!("{}:{}", self.pid, self.window)
    }

    /// Parses a `"{pid}:{window}"` token, rejecting zero PIDs and malformed inputs.
    pub fn parse(token: &str) -> Option<Self> {
        let (pid_str, win_str) = token.split_once(':')?;
        if win_str.contains(':') {
            return None;
        }
        let pid: u32 = pid_str.parse().ok()?;
        if pid == 0 {
            return None;
        }
        let window: u64 = win_str.parse().ok()?;
        Some(Self { pid, window })
    }
}

impl fmt::Display for FrontWindowId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.pid, self.window)
    }
}

impl FromStr for FrontWindowId {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or("invalid FrontWindowId token (expected non-zero '<pid>:<window>')")
    }
}

/// Stateful opaque-key window identity tracker (port of `macWindow()` in `front.js`).
///
/// Compares the current opaque platform window key (such as an `HWND` value) against
/// the last seen key without retaining any title or text. Identical consecutive keys
/// keep the same sequence number; a different key increments the counter. Passing
/// `None` returns `0` without clearing the remembered key or advancing the counter.
#[derive(Debug, Clone)]
pub struct WindowTracker<K> {
    known: Option<K>,
    number: u64,
}

impl<K> Default for WindowTracker<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K> WindowTracker<K> {
    /// Creates an empty tracker with sequence number `0`.
    pub const fn new() -> Self {
        Self {
            known: None,
            number: 0,
        }
    }

    /// Returns the most recently assigned non-zero sequence number (or `0` initially).
    pub const fn current_number(&self) -> u64 {
        self.number
    }

    /// Clears the remembered window key and resets the counter to `0`.
    pub fn reset(&mut self) {
        self.known = None;
        self.number = 0;
    }
}

impl<K: Eq> WindowTracker<K> {
    /// Updates the tracker with the current opaque window key and returns its number.
    ///
    /// Returns `0` when `key` is `None` without modifying internal state.
    pub fn track(&mut self, key: Option<K>) -> u64 {
        let Some(k) = key else {
            return 0;
        };
        if self.known.as_ref() == Some(&k) {
            return self.number;
        }
        self.known = Some(k);
        self.number = self.number.saturating_add(1);
        self.number
    }
}

/// Candidate metadata from a top-level Z-order enumeration pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZOrderCandidate {
    /// Owning process identifier.
    pub pid: u32,
    /// Whether `IsWindowVisible` returned `true`.
    pub visible: bool,
    /// Whether `IsIconic` (minimized) returned `true`.
    pub iconic: bool,
    /// Whether `DWMWA_CLOAKED` reported non-zero (e.g. hidden virtual desktop / UWP suspend).
    pub cloaked: bool,
    /// Whether `WS_EX_TOOLWINDOW` is set.
    pub tool_window: bool,
    /// Whether both `WS_EX_LAYERED` and `WS_EX_TRANSPARENT` are set (click-through overlay).
    pub click_through: bool,
    /// Whether the window rectangle has positive width and height.
    pub has_area: bool,
}

/// Selects the PID of the highest eligible Z-order window excluding `own_pid`.
pub fn pick_top_window_pid(candidates: &[ZOrderCandidate], own_pid: u32) -> Option<u32> {
    candidates.iter().find_map(|c| {
        let eligible = c.pid != 0
            && c.pid != own_pid
            && c.visible
            && !c.iconic
            && !c.cloaked
            && !c.tool_window
            && !c.click_through
            && c.has_area;
        eligible.then_some(c.pid)
    })
}

/// Candidate metadata when picking a process window to restore to the foreground.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActivateCandidate {
    /// Raw opaque window handle (`HWND` cast to `isize`).
    pub hwnd: isize,
    /// Whether `IsWindowVisible` returned `true`.
    pub visible: bool,
    /// Whether the window has a non-null owner (`GetWindow(hwnd, GW_OWNER)`).
    pub owned: bool,
    /// Whether `IsIconic` (minimized) returned `true`.
    pub iconic: bool,
}

/// Chooses the best window handle to activate for a process:
/// prefers visible, unowned, non-minimized windows; then visible unowned; then any visible.
pub fn pick_activate_hwnd(candidates: &[ActivateCandidate]) -> Option<isize> {
    candidates
        .iter()
        .find(|c| c.hwnd != 0 && c.visible && !c.owned && !c.iconic)
        .or_else(|| {
            candidates
                .iter()
                .find(|c| c.hwnd != 0 && c.visible && !c.owned)
        })
        .or_else(|| candidates.iter().find(|c| c.hwnd != 0 && c.visible))
        .map(|c| c.hwnd)
}

/// Synchronous version of `settledWindow(read, expected, delay)` from `front.js`.
///
/// If an app momentarily fails to name its window (`:0`) and the result differs
/// from `expected`, retries up to [`SETTLED_WINDOW_MAX_RETRIES`] times waiting
/// [`SETTLED_WINDOW_RETRY_DELAY`] between reads.
pub fn settled_window_with<R, D>(
    mut read: R,
    expected: Option<&FrontWindowId>,
    mut delay: D,
) -> Option<FrontWindowId>
where
    R: FnMut() -> Option<FrontWindowId>,
    D: FnMut(Duration),
{
    let mut now = read();
    for _ in 0..SETTLED_WINDOW_MAX_RETRIES {
        let should_retry = now
            .as_ref()
            .is_some_and(|id| id.is_unknown_window() && Some(id) != expected);
        if !should_retry {
            break;
        }
        delay(SETTLED_WINDOW_RETRY_DELAY);
        now = read();
    }
    now
}

/// Async version of `settledWindow(read, expected, delay)` from `front.js`.
pub async fn settled_window_async<R, D, Fut>(
    mut read: R,
    expected: Option<&FrontWindowId>,
    mut delay: D,
) -> Option<FrontWindowId>
where
    R: FnMut() -> Option<FrontWindowId>,
    D: FnMut(Duration) -> Fut,
    Fut: Future<Output = ()>,
{
    let mut now = read();
    for _ in 0..SETTLED_WINDOW_MAX_RETRIES {
        let should_retry = now
            .as_ref()
            .is_some_and(|id| id.is_unknown_window() && Some(id) != expected);
        if !should_retry {
            break;
        }
        delay(SETTLED_WINDOW_RETRY_DELAY).await;
        now = read();
    }
    now
}

/// Reads the live foreground window and retries briefly on transient `:0` results.
pub async fn settled_window(expected: Option<&FrontWindowId>) -> Option<FrontWindowId> {
    settled_window_async(front_window, expected, tokio::time::sleep).await
}

/// Callback bundle used to configure [`LastApp`] and [`KeepFront`].
pub struct LastAppCallbacks {
    /// Reads the currently foreground application, or `None` if unknown.
    pub read: Arc<dyn Fn() -> Option<FrontApp> + Send + Sync>,
    /// Finds the PID of the top eligible Z-order window (used when last PID is unknown or dead).
    pub top: Arc<dyn Fn() -> Option<u32> + Send + Sync>,
    /// Attempts to bring `pid` to the foreground; `insist` requests stronger activation.
    pub activate: Arc<dyn Fn(u32, bool) -> bool + Send + Sync>,
    /// Own process PID excluded from `last_pid` tracking and checked by [`LastApp::is_forward`].
    pub own_pid: u32,
}

impl LastAppCallbacks {
    /// Returns live OS-backed callbacks using [`front_app`], [`top_window_pid`], and [`bring_forward`].
    pub fn system() -> Self {
        let own_pid = std::process::id();
        Self {
            read: Arc::new(front_app),
            top: Arc::new(move || top_window_pid(own_pid)),
            activate: Arc::new(bring_forward),
            own_pid,
        }
    }
}

/// Tracks the last non-self application in front and restores focus to it.
///
/// Port of `class LastApp` in `front.js`.
pub struct LastApp {
    read: Arc<dyn Fn() -> Option<FrontApp> + Send + Sync>,
    top: Arc<dyn Fn() -> Option<u32> + Send + Sync>,
    activate: Arc<dyn Fn(u32, bool) -> bool + Send + Sync>,
    own_pid: u32,
    pid: Option<u32>,
}

impl LastApp {
    /// Creates a [`LastApp`] from custom callbacks and immediately calls [`Self::look`].
    pub fn new(callbacks: LastAppCallbacks) -> Self {
        let mut last = Self {
            read: callbacks.read,
            top: callbacks.top,
            activate: callbacks.activate,
            own_pid: callbacks.own_pid,
            pid: None,
        };
        last.look();
        last
    }

    /// Creates a [`LastApp`] wired to live OS foreground queries and activation.
    pub fn system() -> Self {
        Self::new(LastAppCallbacks::system())
    }

    /// Returns `true` when this process currently owns the foreground window.
    pub fn is_forward(&self) -> bool {
        (self.read)().and_then(|app| app.pid) == Some(self.own_pid)
    }

    /// Returns the last observed non-self process ID, if any.
    pub fn last_pid(&self) -> Option<u32> {
        self.pid
    }

    /// Reads the current foreground app and remembers its PID when it is non-zero and not ours.
    pub fn look(&mut self) {
        if let Some(pid) = (self.read)().and_then(|app| app.pid)
            && pid != 0
            && pid != self.own_pid
        {
            self.pid = Some(pid);
        }
    }

    /// Restores foreground focus to the last non-self app using a custom synchronous delay.
    ///
    /// Returns `true` once another app has stayed in front for `quiet` consecutive checks,
    /// or `false` if aborted, no target window exists, or [`LAST_APP_RESTORE_MAX_ATTEMPTS`]
    /// iterations elapse without settling.
    pub fn restore_with_delay<D>(
        &mut self,
        signal: &AbortSignal,
        quiet: usize,
        mut delay: D,
    ) -> bool
    where
        D: FnMut(Duration),
    {
        let mut calm = 0usize;
        let mut asked = 0u32;
        for _ in 0..LAST_APP_RESTORE_MAX_ATTEMPTS {
            if signal.is_aborted() {
                break;
            }
            calm = if self.is_forward() { 0 } else { calm + 1 };
            if calm >= quiet {
                return true;
            }
            if calm == 0 {
                let insist = asked > LAST_APP_INSIST_AFTER_ASKS;
                asked += 1;
                let activated = self
                    .pid
                    .filter(|&pid| pid != 0)
                    .is_some_and(|pid| (self.activate)(pid, insist));
                if !activated {
                    self.pid = (self.top)().filter(|&pid| pid != 0);
                    let Some(pid) = self.pid else {
                        return false;
                    };
                    let _ = (self.activate)(pid, insist);
                }
            }
            delay(LAST_APP_RESTORE_POLL_DELAY);
        }
        false
    }

    /// Async version of [`Self::restore_with_delay`] matching `LastApp.restore(signal, quiet)`.
    pub async fn restore_async<D, Fut>(
        &mut self,
        signal: &AbortSignal,
        quiet: usize,
        mut delay: D,
    ) -> bool
    where
        D: FnMut(Duration) -> Fut,
        Fut: Future<Output = ()>,
    {
        let mut calm = 0usize;
        let mut asked = 0u32;
        for _ in 0..LAST_APP_RESTORE_MAX_ATTEMPTS {
            if signal.is_aborted() {
                break;
            }
            calm = if self.is_forward() { 0 } else { calm + 1 };
            if calm >= quiet {
                return true;
            }
            if calm == 0 {
                let insist = asked > LAST_APP_INSIST_AFTER_ASKS;
                asked += 1;
                let activated = self
                    .pid
                    .filter(|&pid| pid != 0)
                    .is_some_and(|pid| (self.activate)(pid, insist));
                if !activated {
                    self.pid = (self.top)().filter(|&pid| pid != 0);
                    let Some(pid) = self.pid else {
                        return false;
                    };
                    let _ = (self.activate)(pid, insist);
                }
            }
            delay(LAST_APP_RESTORE_POLL_DELAY).await;
        }
        false
    }

    /// Restores foreground focus using `tokio::time::sleep(LAST_APP_RESTORE_POLL_DELAY)`.
    pub async fn restore(&mut self, signal: &AbortSignal, quiet: usize) -> bool {
        self.restore_async(signal, quiet, tokio::time::sleep).await
    }
}

/// Periodically tracks whichever app is in front so focus can be restored when a
/// prompt or floating question closes.
///
/// Port of `keepFront(options)` in `front.js`. Uses a lightweight dedicated thread
/// woken via channel so [`Self::stop`] halts immediately and works identically both
/// inside and outside a Tokio runtime.
pub struct KeepFront {
    last: Arc<Mutex<Option<LastApp>>>,
    stop_tx: Option<mpsc::Sender<()>>,
    worker: Option<JoinHandle<()>>,
}

impl KeepFront {
    /// Starts tracking with live OS callbacks every [`KEEP_FRONT_POLL_INTERVAL`] (`100 ms`).
    pub fn start_system() -> Self {
        Self::start(LastAppCallbacks::system())
    }

    /// Starts tracking with custom callbacks every [`KEEP_FRONT_POLL_INTERVAL`] (`100 ms`).
    pub fn start(callbacks: LastAppCallbacks) -> Self {
        Self::start_with_interval(callbacks, KEEP_FRONT_POLL_INTERVAL)
    }

    /// Starts tracking with a custom polling interval (useful for fast deterministic tests).
    pub fn start_with_interval(callbacks: LastAppCallbacks, interval: Duration) -> Self {
        let last = Arc::new(Mutex::new(Some(LastApp::new(callbacks))));
        let worker_last = Arc::clone(&last);
        let (stop_tx, stop_rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            loop {
                match stop_rx.recv_timeout(interval) {
                    Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        let mut guard = worker_last.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(last) = guard.as_mut() {
                            last.look();
                        }
                    }
                }
            }
        });
        Self {
            last,
            stop_tx: Some(stop_tx),
            worker: Some(worker),
        }
    }

    /// Returns the most recently recorded non-self PID.
    pub fn last_pid(&self) -> Option<u32> {
        self.last
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(LastApp::last_pid)
    }

    /// Stops periodic foreground polling. Idempotent.
    pub fn stop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }

    /// Stops polling and restores focus with a custom synchronous delay and
    /// [`KEEP_FRONT_QUIET_COUNT`] (`8`) consecutive quiet checks.
    pub fn restore_with_delay<D>(&mut self, signal: &AbortSignal, delay: D) -> bool
    where
        D: FnMut(Duration),
    {
        self.stop();
        let mut guard = self.last.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_mut()
            .is_some_and(|last| last.restore_with_delay(signal, KEEP_FRONT_QUIET_COUNT, delay))
    }

    /// Stops polling and restores focus asynchronously using [`KEEP_FRONT_QUIET_COUNT`] (`8`).
    pub async fn restore(&mut self, signal: &AbortSignal) -> bool {
        struct PutBack<'a> {
            slot: &'a Mutex<Option<LastApp>>,
            value: Option<LastApp>,
        }
        impl Drop for PutBack<'_> {
            fn drop(&mut self) {
                if let Some(value) = self.value.take() {
                    *self.slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(value);
                }
            }
        }

        self.stop();
        let last = self.last.lock().unwrap_or_else(|e| e.into_inner()).take();
        let mut guard = PutBack {
            slot: &self.last,
            value: last,
        };
        let Some(last) = guard.value.as_mut() else {
            return false;
        };
        last.restore(signal, KEEP_FRONT_QUIET_COUNT).await
    }
}

impl Drop for KeepFront {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Returns the current foreground application, or `None` when unknown.
pub fn front_app() -> Option<FrontApp> {
    #[cfg(windows)]
    {
        win::front_app()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Returns the privacy-preserving identity token for the current foreground window.
pub fn front_window() -> Option<FrontWindowId> {
    #[cfg(windows)]
    {
        win::front_window()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Returns the PID of the highest eligible Z-order window excluding `own_pid`.
pub fn top_window_pid(own_pid: u32) -> Option<u32> {
    #[cfg(windows)]
    {
        win::top_window_pid(own_pid)
    }
    #[cfg(not(windows))]
    {
        let _ = own_pid;
        None
    }
}

/// Attempts to bring a window owned by `pid` to the foreground.
pub fn bring_forward(pid: u32, insist: bool) -> bool {
    #[cfg(windows)]
    {
        win::bring_forward(pid, insist)
    }
    #[cfg(not(windows))]
    {
        let _ = (pid, insist);
        false
    }
}

/// Live Windows 11 implementation of foreground inspection and focus restoration.
#[cfg(windows)]
pub mod win {
    use std::ffi::c_void;
    use std::sync::{LazyLock, Mutex};

    use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND, LPARAM, RECT};
    use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute};
    use windows::Win32::System::Threading::{
        OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
        QueryFullProcessImageNameW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        BringWindowToTop, EnumWindows, GW_OWNER, GWL_EXSTYLE, GetForegroundWindow, GetWindow,
        GetWindowLongPtrW, GetWindowRect, GetWindowThreadProcessId, IsIconic, IsWindowVisible,
        SW_RESTORE, SetForegroundWindow, ShowWindow, WS_EX_LAYERED, WS_EX_TOOLWINDOW,
        WS_EX_TRANSPARENT,
    };
    use windows::core::{BOOL, PWSTR};

    use super::{
        ActivateCandidate, FrontApp, FrontWindowId, PROCESS_IMAGE_BUF_CHARS, WindowTracker,
        ZOrderCandidate, pick_activate_hwnd, pick_top_window_pid,
    };

    static WINDOW_TRACKER: LazyLock<Mutex<WindowTracker<isize>>> =
        LazyLock::new(|| Mutex::new(WindowTracker::new()));

    struct ProcessHandle(HANDLE);

    impl Drop for ProcessHandle {
        fn drop(&mut self) {
            // SAFETY: `self.0` came from `OpenProcess` and is closed exactly once on drop.
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }

    unsafe extern "system" fn collect_hwnd(hwnd: HWND, lparam: LPARAM) -> BOOL {
        // SAFETY: `lparam` points to a `&mut Vec<HWND>` alive for the duration of `EnumWindows`.
        let out = unsafe { &mut *(lparam.0 as *mut Vec<HWND>) };
        out.push(hwnd);
        BOOL(1)
    }

    fn enum_top_level_hwnds() -> Vec<HWND> {
        let mut hwnds: Vec<HWND> = Vec::new();
        // SAFETY: `collect_hwnd` only pushes into `hwnds`, which lives until `EnumWindows` returns.
        let _ = unsafe { EnumWindows(Some(collect_hwnd), LPARAM(&mut hwnds as *mut _ as isize)) };
        hwnds
    }

    /// Returns the raw foreground `HWND`, or `None` when no window has focus.
    pub fn foreground_hwnd() -> Option<isize> {
        // SAFETY: `GetForegroundWindow` has no preconditions.
        let hwnd = unsafe { GetForegroundWindow() };
        if hwnd.0.is_null() {
            None
        } else {
            Some(hwnd.0 as isize)
        }
    }

    /// Returns the owning PID of `raw_hwnd`, or `None` on invalid/zero handles.
    pub fn window_pid(raw_hwnd: isize) -> Option<u32> {
        if raw_hwnd == 0 {
            return None;
        }
        let mut pid = 0u32;
        // SAFETY: `pid` is a valid stack out-pointer; invalid `HWND` leaves it 0.
        let tid =
            unsafe { GetWindowThreadProcessId(HWND(raw_hwnd as *mut c_void), Some(&mut pid)) };
        if tid == 0 || pid == 0 {
            None
        } else {
            Some(pid)
        }
    }

    /// Queries the full Win32 executable image path for `pid` using minimal read access.
    pub fn process_image_path(pid: u32) -> Option<String> {
        if pid == 0 {
            return None;
        }
        // SAFETY: read-only limited-query access; closed deterministically by `ProcessHandle`.
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }
            .ok()
            .map(ProcessHandle)?;

        let mut buf = vec![0u16; PROCESS_IMAGE_BUF_CHARS];
        let mut len = buf.len() as u32;
        // SAFETY: `buf` holds `len` `u16` elements and `len` receives written code units.
        unsafe {
            QueryFullProcessImageNameW(
                handle.0,
                PROCESS_NAME_WIN32,
                PWSTR(buf.as_mut_ptr()),
                &mut len,
            )
        }
        .ok()?;
        if len == 0 {
            return None;
        }
        Some(String::from_utf16_lossy(&buf[..len as usize]))
    }

    /// Reads the current foreground application on Windows.
    pub fn front_app() -> Option<FrontApp> {
        let hwnd = foreground_hwnd()?;
        let pid = window_pid(hwnd)?;
        let path = process_image_path(pid)?;
        FrontApp::from_windows_image_path(&path, Some(pid))
    }

    /// Returns the opaque `"{pid}:{window}"` token for the current foreground window.
    pub fn front_window() -> Option<FrontWindowId> {
        let hwnd = foreground_hwnd()?;
        let pid = window_pid(hwnd)?;
        let number = WINDOW_TRACKER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .track(Some(hwnd));
        Some(FrontWindowId::new(pid, number))
    }

    /// Finds the PID of the highest eligible Z-order window excluding `own_pid`.
    pub fn top_window_pid(own_pid: u32) -> Option<u32> {
        let candidates: Vec<ZOrderCandidate> = enum_top_level_hwnds()
            .into_iter()
            .filter_map(|h| {
                let mut pid = 0u32;
                // SAFETY: read-only window queries; stale handles fail harmlessly.
                unsafe { GetWindowThreadProcessId(h, Some(&mut pid)) };
                if pid == 0 {
                    return None;
                }
                let visible = unsafe { IsWindowVisible(h) }.as_bool();
                let iconic = unsafe { IsIconic(h) }.as_bool();
                let mut cloaked_val = 0u32;
                let cloaked_ok = unsafe {
                    DwmGetWindowAttribute(
                        h,
                        DWMWA_CLOAKED,
                        &mut cloaked_val as *mut _ as *mut c_void,
                        std::mem::size_of::<u32>() as u32,
                    )
                }
                .is_ok();
                let cloaked = cloaked_ok && cloaked_val != 0;
                let ex_style = unsafe { GetWindowLongPtrW(h, GWL_EXSTYLE) } as u32;
                let tool_window = (ex_style & WS_EX_TOOLWINDOW.0) != 0;
                let click_through =
                    (ex_style & WS_EX_LAYERED.0) != 0 && (ex_style & WS_EX_TRANSPARENT.0) != 0;
                let mut rect = RECT::default();
                let has_area = unsafe { GetWindowRect(h, &mut rect) }.is_ok()
                    && rect.right > rect.left
                    && rect.bottom > rect.top;
                Some(ZOrderCandidate {
                    pid,
                    visible,
                    iconic,
                    cloaked,
                    tool_window,
                    click_through,
                    has_area,
                })
            })
            .collect();
        pick_top_window_pid(&candidates, own_pid)
    }

    /// Brings a visible window belonging to `pid` to the foreground.
    ///
    /// When `insist` is `true`, restores minimized windows, calls `BringWindowToTop`,
    /// and retries `SetForegroundWindow` without touching global thread attachment state.
    pub fn bring_forward(pid: u32, insist: bool) -> bool {
        if pid == 0 {
            return false;
        }
        let candidates: Vec<ActivateCandidate> = enum_top_level_hwnds()
            .into_iter()
            .filter_map(|h| {
                let mut win_pid = 0u32;
                // SAFETY: read-only window queries.
                unsafe { GetWindowThreadProcessId(h, Some(&mut win_pid)) };
                if win_pid != pid {
                    return None;
                }
                let visible = unsafe { IsWindowVisible(h) }.as_bool();
                let owned = unsafe { GetWindow(h, GW_OWNER) }.is_ok_and(|o| !o.0.is_null());
                let iconic = unsafe { IsIconic(h) }.as_bool();
                Some(ActivateCandidate {
                    hwnd: h.0 as isize,
                    visible,
                    owned,
                    iconic,
                })
            })
            .collect();
        let Some(raw_hwnd) = pick_activate_hwnd(&candidates) else {
            return false;
        };
        let hwnd = HWND(raw_hwnd as *mut c_void);
        // SAFETY: `hwnd` was enumerated from `EnumWindows` for the target PID.
        unsafe {
            if insist && IsIconic(hwnd).as_bool() {
                let _ = ShowWindow(hwnd, SW_RESTORE);
            }
            if SetForegroundWindow(hwnd).as_bool() {
                return true;
            }
            if insist {
                let _ = BringWindowToTop(hwnd);
                return SetForegroundWindow(hwnd).as_bool();
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;

    fn app(pid: u32, name: &str) -> FrontApp {
        FrontApp::new(
            format!("{name}.exe"),
            name,
            Some(format!("{name}.exe")),
            Some(pid),
        )
    }

    #[test]
    fn strip_exe_suffix_handles_case_and_edge_inputs() {
        assert_eq!(strip_exe_suffix("chrome.exe"), "chrome");
        assert_eq!(strip_exe_suffix("Notepad.EXE"), "Notepad");
        assert_eq!(strip_exe_suffix("app.Exe"), "app");
        assert_eq!(strip_exe_suffix("foo.exe.exe"), "foo.exe");
        assert_eq!(strip_exe_suffix(".exe"), "");
        assert_eq!(strip_exe_suffix("code"), "code");
        assert_eq!(strip_exe_suffix("ex"), "ex");
        assert_eq!(strip_exe_suffix("éabc"), "éabc");
        assert_eq!(strip_exe_suffix("café.EXE"), "café");
        assert_eq!(strip_exe_suffix(""), "");
    }

    #[test]
    fn front_app_from_windows_image_path_extracts_basename() {
        let parsed = FrontApp::from_windows_image_path(
            r"C:\Program Files\Google\Chrome\chrome.exe",
            Some(42),
        )
        .expect("valid path");
        assert_eq!(parsed.id, "chrome.exe");
        assert_eq!(parsed.name, "chrome");
        assert_eq!(parsed.file.as_deref(), Some("chrome.exe"));
        assert_eq!(parsed.pid, Some(42));
        assert!(parsed.matches_exe("CHROME.EXE"));
        assert!(!parsed.matches_exe("msedge.exe"));

        let upper = FrontApp::from_windows_image_path("C:/Tools/Term.EXE\0\0", Some(0)).unwrap();
        assert_eq!(upper.id, "Term.EXE");
        assert_eq!(upper.name, "Term");
        assert_eq!(upper.pid, None);

        assert_eq!(FrontApp::from_windows_image_path("", Some(1)), None);
        assert_eq!(FrontApp::from_windows_image_path(r"C:\dir\", Some(1)), None);
    }

    #[test]
    fn front_window_id_round_trips_and_rejects_invalid_tokens() {
        let id = FrontWindowId::new(1234, 7);
        assert_eq!(id.as_token(), "1234:7");
        assert_eq!(id.to_string(), "1234:7");
        assert!(!id.is_unknown_window());
        assert_eq!(FrontWindowId::parse("1234:7"), Some(id));
        assert_eq!("1234:7".parse::<FrontWindowId>(), Ok(id));

        let unknown = FrontWindowId::new(1234, 0);
        assert!(unknown.is_unknown_window());
        assert_eq!(FrontWindowId::parse("1234:0"), Some(unknown));

        for bad in ["0:1", ":1", "1:", "1:2:3", "abc:1", "1:xyz", ""] {
            assert_eq!(FrontWindowId::parse(bad), None, "should reject {bad:?}");
        }
    }

    #[test]
    fn window_tracker_tracks_identity_without_clearing_on_none() {
        let mut tracker = WindowTracker::new();
        assert_eq!(tracker.current_number(), 0);
        assert_eq!(tracker.track(None), 0);

        assert_eq!(tracker.track(Some(100isize)), 1);
        assert_eq!(tracker.track(Some(100isize)), 1);
        assert_eq!(tracker.track(None), 0);
        assert_eq!(tracker.current_number(), 1);
        // Same window returning after a transient None keeps the same number.
        assert_eq!(tracker.track(Some(100isize)), 1);

        assert_eq!(tracker.track(Some(200isize)), 2);
        assert_eq!(tracker.track(Some(100isize)), 3);

        tracker.reset();
        assert_eq!(tracker.current_number(), 0);
        assert_eq!(tracker.track(Some(100isize)), 1);
    }

    #[test]
    fn settled_window_retries_transient_zero_up_to_six_times() {
        // Recovers on the 3rd retry (4th read).
        let mut readings = VecDeque::from([
            Some(FrontWindowId::new(50, 0)),
            Some(FrontWindowId::new(50, 0)),
            Some(FrontWindowId::new(50, 0)),
            Some(FrontWindowId::new(50, 2)),
        ]);
        let mut delays = Vec::new();
        let expected = FrontWindowId::new(50, 1);
        let result = settled_window_with(
            || readings.pop_front().flatten(),
            Some(&expected),
            |d| delays.push(d),
        );
        assert_eq!(result, Some(FrontWindowId::new(50, 2)));
        assert_eq!(delays, vec![SETTLED_WINDOW_RETRY_DELAY; 3]);

        // Exhausts all 6 retries when stuck on :0.
        let mut delay_count = 0usize;
        let result = settled_window_with(
            || Some(FrontWindowId::new(50, 0)),
            Some(&expected),
            |_| delay_count += 1,
        );
        assert_eq!(result, Some(FrontWindowId::new(50, 0)));
        assert_eq!(delay_count, SETTLED_WINDOW_MAX_RETRIES);

        // Does not retry when :0 matches expected.
        let mut matched_delays = 0usize;
        let zero_expected = FrontWindowId::new(50, 0);
        let result = settled_window_with(
            || Some(zero_expected),
            Some(&zero_expected),
            |_| matched_delays += 1,
        );
        assert_eq!(result, Some(zero_expected));
        assert_eq!(matched_delays, 0);

        // Does not retry on None.
        let mut none_delays = 0usize;
        let result = settled_window_with(|| None, Some(&expected), |_| none_delays += 1);
        assert_eq!(result, None);
        assert_eq!(none_delays, 0);
    }

    #[tokio::test]
    async fn settled_window_async_recovers() {
        let mut readings = VecDeque::from([
            Some(FrontWindowId::new(9, 0)),
            Some(FrontWindowId::new(9, 4)),
        ]);
        let expected = FrontWindowId::new(9, 4);
        let delays = Arc::new(Mutex::new(Vec::new()));
        let delays_ref = Arc::clone(&delays);
        let result = settled_window_async(
            || readings.pop_front().flatten(),
            Some(&expected),
            move |d| {
                delays_ref.lock().unwrap().push(d);
                async {}
            },
        )
        .await;
        assert_eq!(result, Some(expected));
        assert_eq!(*delays.lock().unwrap(), vec![SETTLED_WINDOW_RETRY_DELAY]);
    }

    #[test]
    fn pick_top_window_pid_skips_ineligible_windows() {
        let base = ZOrderCandidate {
            pid: 99,
            visible: true,
            iconic: false,
            cloaked: false,
            tool_window: false,
            click_through: false,
            has_area: true,
        };
        let list = vec![
            ZOrderCandidate { pid: 10, ..base }, // own_pid
            ZOrderCandidate {
                pid: 11,
                visible: false,
                ..base
            },
            ZOrderCandidate {
                pid: 12,
                iconic: true,
                ..base
            },
            ZOrderCandidate {
                pid: 13,
                cloaked: true,
                ..base
            },
            ZOrderCandidate {
                pid: 14,
                tool_window: true,
                ..base
            },
            ZOrderCandidate {
                pid: 15,
                click_through: true,
                ..base
            },
            ZOrderCandidate {
                pid: 16,
                has_area: false,
                ..base
            },
            ZOrderCandidate { pid: 42, ..base },
            ZOrderCandidate { pid: 43, ..base },
        ];
        assert_eq!(pick_top_window_pid(&list, 10), Some(42));
        assert_eq!(pick_top_window_pid(&list[..7], 10), None);
    }

    #[test]
    fn pick_activate_hwnd_prefers_unowned_non_minimized_visible() {
        let list = vec![
            ActivateCandidate {
                hwnd: 1,
                visible: false,
                owned: false,
                iconic: false,
            },
            ActivateCandidate {
                hwnd: 2,
                visible: true,
                owned: true,
                iconic: false,
            },
            ActivateCandidate {
                hwnd: 3,
                visible: true,
                owned: false,
                iconic: true,
            },
            ActivateCandidate {
                hwnd: 4,
                visible: true,
                owned: false,
                iconic: false,
            },
        ];
        assert_eq!(pick_activate_hwnd(&list), Some(4));
        assert_eq!(pick_activate_hwnd(&list[..3]), Some(3));
        assert_eq!(pick_activate_hwnd(&list[..2]), Some(2));
        assert_eq!(pick_activate_hwnd(&list[..1]), None);
    }

    #[test]
    fn last_app_escalates_insist_and_waits_for_quiet_streak() {
        let current_pid = Arc::new(Mutex::new(Some(200u32)));
        let calls = Arc::new(Mutex::new(Vec::<(u32, bool)>::new()));
        let read_pid = Arc::clone(&current_pid);
        let activate_calls = Arc::clone(&calls);

        let mut last = LastApp::new(LastAppCallbacks {
            read: Arc::new(move || read_pid.lock().unwrap().map(|p| app(p, "editor"))),
            top: Arc::new(|| None),
            activate: Arc::new(move |pid, insist| {
                activate_calls.lock().unwrap().push((pid, insist));
                true
            }),
            own_pid: 100,
        });
        assert_eq!(last.last_pid(), Some(200));
        assert!(!last.is_forward());

        // Move focus to own process; last_pid must stay 200.
        *current_pid.lock().unwrap() = Some(100);
        last.look();
        assert_eq!(last.last_pid(), Some(200));
        assert!(last.is_forward());

        // Stay forward for 4 asks (insist flips true on the 4th), then flip back for 3 quiet checks.
        let step = Arc::new(AtomicUsize::new(0));
        let delay_step = Arc::clone(&step);
        let delay_pid = Arc::clone(&current_pid);
        let signal = AbortSignal::new();
        let ok = last.restore_with_delay(&signal, 3, |d| {
            assert_eq!(d, LAST_APP_RESTORE_POLL_DELAY);
            let n = delay_step.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 4 {
                *delay_pid.lock().unwrap() = Some(200);
            }
        });
        assert!(ok);
        assert_eq!(
            *calls.lock().unwrap(),
            vec![(200, false), (200, false), (200, false), (200, true)]
        );
    }

    #[test]
    fn last_app_falls_back_to_top_and_handles_missing_target() {
        let calls = Arc::new(Mutex::new(Vec::<(u32, bool)>::new()));
        let activate_calls = Arc::clone(&calls);
        let mut last = LastApp::new(LastAppCallbacks {
            read: Arc::new(|| Some(app(100, "self"))),
            top: Arc::new(|| Some(300)),
            activate: Arc::new(move |pid, insist| {
                activate_calls.lock().unwrap().push((pid, insist));
                pid == 300
            }),
            own_pid: 100,
        });
        assert_eq!(last.last_pid(), None);

        let signal = AbortSignal::new();
        let mut delays = 0usize;
        let ok = last.restore_with_delay(&signal, 2, |_| delays += 1);
        assert!(!ok);
        assert_eq!(last.last_pid(), Some(300));
        assert_eq!(delays, LAST_APP_RESTORE_MAX_ATTEMPTS);
        assert!(calls.lock().unwrap().iter().all(|&(pid, _)| pid == 300));

        // When top() returns None, restore gives up immediately without delaying.
        let mut dead = LastApp::new(LastAppCallbacks {
            read: Arc::new(|| Some(app(100, "self"))),
            top: Arc::new(|| None),
            activate: Arc::new(|_, _| false),
            own_pid: 100,
        });
        let mut dead_delays = 0usize;
        assert!(!dead.restore_with_delay(&signal, 2, |_| dead_delays += 1));
        assert_eq!(dead_delays, 0);
    }

    #[test]
    fn last_app_respects_abort_signal() {
        let signal = AbortSignal::new();
        signal.abort();
        let mut delays = 0usize;
        let mut last = LastApp::new(LastAppCallbacks {
            read: Arc::new(|| Some(app(100, "self"))),
            top: Arc::new(|| Some(200)),
            activate: Arc::new(|_, _| true),
            own_pid: 100,
        });
        assert!(!last.restore_with_delay(&signal, 8, |_| delays += 1));
        assert_eq!(delays, 0);
    }

    #[tokio::test]
    async fn last_app_restore_async_matches_sync() {
        let current_pid = Arc::new(Mutex::new(Some(100u32)));
        let read_pid = Arc::clone(&current_pid);
        let activate_pid = Arc::clone(&current_pid);
        let mut last = LastApp::new(LastAppCallbacks {
            read: Arc::new(move || read_pid.lock().unwrap().map(|p| app(p, "term"))),
            top: Arc::new(|| Some(777)),
            activate: Arc::new(move |pid, _| {
                *activate_pid.lock().unwrap() = Some(pid);
                true
            }),
            own_pid: 100,
        });
        let signal = AbortSignal::new();
        let ok = last.restore_async(&signal, 3, |_| async {}).await;
        assert!(ok);
        assert_eq!(last.last_pid(), Some(777));
    }

    #[test]
    fn keep_front_polls_and_restores_with_eight_quiet_checks() {
        let active_pid = Arc::new(Mutex::new(Some(100u32)));
        let read_pid = Arc::clone(&active_pid);
        let activate_pid = Arc::clone(&active_pid);
        let mut keep = KeepFront::start_with_interval(
            LastAppCallbacks {
                read: Arc::new(move || read_pid.lock().unwrap().map(|p| app(p, "app"))),
                top: Arc::new(|| None),
                activate: Arc::new(move |pid, _| {
                    *activate_pid.lock().unwrap() = Some(pid);
                    true
                }),
                own_pid: 100,
            },
            Duration::from_millis(5),
        );
        *active_pid.lock().unwrap() = Some(555);
        let deadline = std::time::Instant::now() + Duration::from_millis(500);
        while keep.last_pid() != Some(555) && std::time::Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(keep.last_pid(), Some(555));

        *active_pid.lock().unwrap() = Some(100);
        let signal = AbortSignal::new();
        let mut delays = 0usize;
        assert!(keep.restore_with_delay(&signal, |_| delays += 1));
        // 1 iteration to activate 555 + 7 more quiet ticks before calm reaches 8.
        assert_eq!(delays, KEEP_FRONT_QUIET_COUNT);
        keep.stop(); // idempotent
    }
}
