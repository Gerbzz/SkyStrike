//! Listen-only Windows OS input monitor: real user input interrupts the agent,
//! and pressing `Esc` twice within the kill-switch window stops everything.
//!
//! Clean-room Rust 2024 port of Freefall's `act/interrupt.py` and
//! `act/interrupt_win.py`:
//! - Installs `WH_KEYBOARD_LL` and `WH_MOUSE_LL` hooks on a dedicated Win32
//!   message-loop thread.
//! - Listen-only: both hooks always chain via `CallNextHookEx` and never modify
//!   or block input events.
//! - Agent-injected events carry [`OUR_TAG`] in `dwExtraInfo` and are ignored
//!   by [`UserInputMonitor::handle`].
//! - If the message loop fails after startup (`GetMessageW` returns `-1`), the
//!   monitor records the error and triggers the [`InterruptKillSwitch`]
//!   fail-safely because `Esc×2` can no longer be observed.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::WinError;

/// Marks our own injected events in `dwExtraInfo` so the input hook can tell
/// agent input apart from real user input.
pub const OUR_TAG: usize = 0x05C7_D1FE;

/// Windows virtual-key code for `Escape` (`VK_ESCAPE`).
pub const ESC_KEYCODE: u32 = 0x1B;

/// Default double-Esc kill-switch window in seconds (`1.0 s`).
pub const DEFAULT_KILLSWITCH_WINDOW_S: f64 = 1.0;

/// Default timeout waiting for the hook thread to initialize (`2.0 s`).
pub const DEFAULT_STARTUP_TIMEOUT: Duration = Duration::from_secs(2);

/// Default timeout waiting for the hook thread to exit on stop (`2.0 s`).
pub const DEFAULT_STOP_JOIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Win32 low-level keyboard hook ID (`WH_KEYBOARD_LL`).
pub const WH_KEYBOARD_LL: i32 = 13;
/// Win32 low-level mouse hook ID (`WH_MOUSE_LL`).
pub const WH_MOUSE_LL: i32 = 14;

pub const WM_QUIT: u32 = 0x0012;

pub const WM_KEYDOWN: u32 = 0x0100;
pub const WM_KEYUP: u32 = 0x0101;
pub const WM_SYSKEYDOWN: u32 = 0x0104;
pub const WM_SYSKEYUP: u32 = 0x0105;

pub const WM_MOUSEMOVE: u32 = 0x0200;
pub const WM_LBUTTONDOWN: u32 = 0x0201;
pub const WM_RBUTTONDOWN: u32 = 0x0204;
pub const WM_MBUTTONDOWN: u32 = 0x0207;
pub const WM_MOUSEWHEEL: u32 = 0x020A;
pub const WM_XBUTTONDOWN: u32 = 0x020B;
pub const WM_MOUSEHWHEEL: u32 = 0x020E;

/// Normalized input event kind emitted by the monitor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InputEventKind {
    KeyDown,
    MouseDown,
    Scroll,
    MouseMove,
    MouseDrag,
}

impl InputEventKind {
    /// Returns the canonical Freefall event kind name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KeyDown => "key_down",
            Self::MouseDown => "mouse_down",
            Self::Scroll => "scroll",
            Self::MouseMove => "mouse_move",
            Self::MouseDrag => "mouse_drag",
        }
    }
}

/// Platform-neutral mirror of Win32 `KBDLLHOOKSTRUCT` for pure decoding & tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KbdHookInfo {
    pub vk_code: u32,
    pub scan_code: u32,
    pub flags: u32,
    pub time: u32,
    pub extra_info: usize,
}

/// Platform-neutral mirror of Win32 `MSLLHOOKSTRUCT` for pure decoding & tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MouseHookInfo {
    pub x: i32,
    pub y: i32,
    pub mouse_data: u32,
    pub flags: u32,
    pub time: u32,
    pub extra_info: usize,
}

/// Decoded keyboard hook event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedKeyEvent {
    pub kind: InputEventKind,
    pub vk_code: u32,
    pub tagged: bool,
}

/// Decoded mouse hook event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedMouseEvent {
    pub kind: InputEventKind,
    pub tagged: bool,
}

/// Classification of a Win32 `GetMessageW` return value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GetMessageResult {
    Message,
    Quit,
    Error,
}

/// Maps the raw `i32` returned by `GetMessageW` to [`GetMessageResult`].
#[inline]
pub const fn classify_get_message(ret: i32) -> GetMessageResult {
    match ret {
        0 => GetMessageResult::Quit,
        -1 => GetMessageResult::Error,
        _ => GetMessageResult::Message,
    }
}

/// Returns `true` when `extra_info` matches [`OUR_TAG`].
#[inline]
pub const fn is_our_tag(extra_info: usize) -> bool {
    extra_info == OUR_TAG
}

/// Maps a Win32 mouse message (`wParam`) to [`InputEventKind`], or `None` if ignored.
#[inline]
pub const fn mouse_kind(wparam: u32) -> Option<InputEventKind> {
    match wparam {
        WM_MOUSEMOVE => Some(InputEventKind::MouseMove),
        WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN | WM_XBUTTONDOWN => {
            Some(InputEventKind::MouseDown)
        }
        WM_MOUSEWHEEL | WM_MOUSEHWHEEL => Some(InputEventKind::Scroll),
        _ => None,
    }
}

/// Decodes a `WH_KEYBOARD_LL` message into `(kind, vk_code, tagged)` for key-down
/// events (`WM_KEYDOWN` / `WM_SYSKEYDOWN`), or `None` otherwise.
#[inline]
pub const fn key_event(wparam: u32, info: &KbdHookInfo) -> Option<ParsedKeyEvent> {
    match wparam {
        WM_KEYDOWN | WM_SYSKEYDOWN => Some(ParsedKeyEvent {
            kind: InputEventKind::KeyDown,
            vk_code: info.vk_code,
            tagged: is_our_tag(info.extra_info),
        }),
        _ => None,
    }
}

/// Decodes a `WH_MOUSE_LL` message into `(kind, tagged)` for tracked mouse
/// messages, or `None` otherwise.
#[inline]
pub const fn mouse_event(wparam: u32, info: &MouseHookInfo) -> Option<ParsedMouseEvent> {
    match mouse_kind(wparam) {
        Some(kind) => Some(ParsedMouseEvent {
            kind,
            tagged: is_our_tag(info.extra_info),
        }),
        None => None,
    }
}

/// Kill switch: pressing `Esc` twice within `window_s` stops everything.
///
/// Mirrors Freefall's `safety/killswitch.py::KillSwitch`.
#[derive(Debug)]
pub struct InterruptKillSwitch {
    window_s: f64,
    stopped: AtomicBool,
    state: Mutex<KillSwitchState>,
}

#[derive(Debug, Default)]
struct KillSwitchState {
    last_esc: Option<f64>,
    reason: Option<String>,
}

impl Default for InterruptKillSwitch {
    fn default() -> Self {
        Self::new(DEFAULT_KILLSWITCH_WINDOW_S)
    }
}

impl InterruptKillSwitch {
    /// Creates a new kill switch with the given double-Esc window in seconds.
    pub fn new(window_s: f64) -> Self {
        Self {
            window_s,
            stopped: AtomicBool::new(false),
            state: Mutex::new(KillSwitchState::default()),
        }
    }

    /// Configured double-Esc detection window in seconds.
    pub fn window_s(&self) -> f64 {
        self.window_s
    }

    /// Feeds an `Esc` key-down at monotonic time `t` (seconds).
    ///
    /// Returns `true` if this press completes a double-Esc within `window_s`
    /// and triggers the kill switch.
    pub fn on_escape(&self, t: f64) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = guard.last_esc {
            let dt = t - prev;
            if dt >= 0.0 && dt <= self.window_s {
                guard.last_esc = None;
                if !self.stopped.swap(true, Ordering::SeqCst) {
                    guard.reason = Some("Esc pressed twice".to_string());
                }
                return true;
            }
        }
        guard.last_esc = Some(t);
        false
    }

    /// Triggers the kill switch with `reason` if it has not already fired.
    pub fn trigger(&self, reason: impl Into<String>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !self.stopped.swap(true, Ordering::SeqCst) {
            guard.reason = Some(reason.into());
        }
    }

    /// Returns `true` once the kill switch has been triggered.
    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    /// Returns the first reason that triggered the kill switch, if any.
    pub fn reason(&self) -> Option<String> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reason
            .clone()
    }
}

/// Callback invoked on real (untagged) user input: `(kind, keycode, monotonic_s)`.
pub type OnUserInput = Arc<dyn Fn(InputEventKind, Option<u32>, f64) + Send + Sync>;

/// Callback invoked when double-Esc triggers the kill switch.
pub type OnKill = Arc<dyn Fn() + Send + Sync>;

#[derive(Debug, Default)]
struct MonitorState {
    last_user_input: Option<f64>,
    user_events: u64,
    error: Option<String>,
    hook_thread_id: Option<u32>,
    ready: bool,
}

pub(crate) struct MonitorInner {
    killswitch: Arc<InterruptKillSwitch>,
    on_user_input: Option<OnUserInput>,
    on_kill: Option<OnKill>,
    origin: Instant,
    state: Mutex<MonitorState>,
}

impl MonitorInner {
    fn monotonic_now(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }

    fn handle(&self, kind: InputEventKind, keycode: Option<u32>, tagged: bool, now: Option<f64>) {
        if tagged {
            return;
        }
        let now = now.unwrap_or_else(|| self.monotonic_now());
        if kind == InputEventKind::KeyDown
            && keycode == Some(ESC_KEYCODE)
            && self.killswitch.on_escape(now)
            && let Some(on_kill) = &self.on_kill
        {
            on_kill();
            return;
        }
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.last_user_input = Some(now);
            guard.user_events += 1;
        }
        if let Some(on_user_input) = &self.on_user_input {
            // Pass the event's own timestamp, not when the callback executes.
            on_user_input(kind, keycode, now);
        }
    }

    fn set_error(&self, msg: String) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.error = Some(msg);
    }

    fn has_error(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .error
            .is_some()
    }

    fn mark_ready(&self, thread_id: Option<u32>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.hook_thread_id = thread_id;
        guard.ready = true;
    }

    fn fail_after_or_during_start(&self, msg: String) {
        let should_trigger = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.error = Some(msg.clone());
            let was_ready = guard.ready;
            guard.ready = true;
            was_ready
        };
        if should_trigger {
            self.killswitch.trigger(msg);
        }
    }

    fn clear_hook_thread_id(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.hook_thread_id = None;
    }
}

/// Listen-only OS user input monitor backed by `WH_KEYBOARD_LL` and
/// `WH_MOUSE_LL` on Windows.
pub struct UserInputMonitor {
    inner: Arc<MonitorInner>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl UserInputMonitor {
    /// Creates a new monitor (call [`Self::start`] to install OS hooks).
    pub fn new(
        killswitch: Arc<InterruptKillSwitch>,
        on_user_input: Option<OnUserInput>,
        on_kill: Option<OnKill>,
    ) -> Self {
        Self {
            inner: Arc::new(MonitorInner {
                killswitch,
                on_user_input,
                on_kill,
                origin: Instant::now(),
                state: Mutex::new(MonitorState::default()),
            }),
            worker: Mutex::new(None),
        }
    }

    /// Monotonic seconds since this monitor was constructed.
    pub fn monotonic_now(&self) -> f64 {
        self.inner.monotonic_now()
    }

    /// Feeds a synthetic or hook-captured event through the monitor logic.
    ///
    /// Exposed for deterministic unit testing and used directly by the Win32
    /// hook callbacks.
    pub fn handle(
        &self,
        kind: InputEventKind,
        keycode: Option<u32>,
        tagged: bool,
        now: Option<f64>,
    ) {
        self.inner.handle(kind, keycode, tagged, now);
    }

    /// Seconds elapsed since the last real (untagged) user input event, or
    /// [`f64::INFINITY`] if no user input has been observed yet.
    pub fn idle_for(&self) -> f64 {
        self.idle_for_at(self.monotonic_now())
    }

    /// Deterministic variant of [`Self::idle_for`] evaluated at monotonic time `now`.
    pub fn idle_for_at(&self, now: f64) -> f64 {
        let last = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_user_input;
        match last {
            Some(t) => now - t,
            None => f64::INFINITY,
        }
    }

    /// Monotonic timestamp (seconds) of the last observed real user input.
    pub fn last_user_input(&self) -> Option<f64> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_user_input
    }

    /// Total count of real (untagged) user input events observed.
    pub fn user_events(&self) -> u64 {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .user_events
    }

    /// Error message recorded by the hook thread, if any.
    pub fn error(&self) -> Option<String> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .error
            .clone()
    }

    /// Win32 thread ID running the active hook message loop, if started.
    pub fn hook_thread_id(&self) -> Option<u32> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .hook_thread_id
    }

    /// Returns the associated [`InterruptKillSwitch`].
    pub fn killswitch(&self) -> &Arc<InterruptKillSwitch> {
        &self.inner.killswitch
    }

    /// Starts the background hook thread using [`DEFAULT_STARTUP_TIMEOUT`].
    pub fn start(&self) -> Result<(), WinError> {
        self.start_with_timeout(DEFAULT_STARTUP_TIMEOUT)
    }

    /// Starts the background hook thread and waits up to `timeout` for both
    /// hooks to install.
    pub fn start_with_timeout(&self, timeout: Duration) -> Result<(), WinError> {
        #[cfg(windows)]
        {
            win_hook::start_monitor(&self.inner, &self.worker, timeout)
        }
        #[cfg(not(windows))]
        {
            let _ = timeout;
            let msg = "Windows input monitor is only supported on Windows".to_string();
            self.inner.set_error(msg.clone());
            self.inner.mark_ready(None);
            Err(WinError::Os(msg))
        }
    }

    /// Stops the background hook thread, posts `WM_QUIT`, and unhooks cleanly.
    pub fn stop(&self) {
        #[cfg(windows)]
        {
            win_hook::stop_monitor(&self.inner, &self.worker, DEFAULT_STOP_JOIN_TIMEOUT);
        }
        #[cfg(not(windows))]
        {
            self.inner.clear_hook_thread_id();
            if let Some(handle) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for UserInputMonitor {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(windows)]
mod win_hook {
    use std::cell::RefCell;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::mpsc;
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::System::Threading::GetCurrentThreadId;
    use windows::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, GetMessageW, HHOOK, KBDLLHOOKSTRUCT, MSG, MSLLHOOKSTRUCT, PM_NOREMOVE,
        PeekMessageW, PostThreadMessageW, SetWindowsHookExW, UnhookWindowsHookEx, WH_KEYBOARD_LL,
        WH_MOUSE_LL, WM_QUIT,
    };

    use super::{
        GetMessageResult, KbdHookInfo, MonitorInner, MouseHookInfo, classify_get_message,
        key_event, mouse_event,
    };
    use crate::WinError;

    const JOIN_POLL_INTERVAL: Duration = Duration::from_millis(5);

    thread_local! {
        static ACTIVE_MONITOR: RefCell<Option<Arc<MonitorInner>>> = const { RefCell::new(None) };
    }

    fn with_active_monitor(f: impl FnOnce(&MonitorInner)) {
        ACTIVE_MONITOR.with(|cell| {
            if let Some(mon) = cell.borrow().as_ref() {
                let _ = catch_unwind(AssertUnwindSafe(|| f(mon)));
            }
        });
    }

    unsafe extern "system" fn keyboard_proc(
        n_code: i32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if n_code >= 0 {
            // SAFETY: When n_code >= 0 (HC_ACTION), lparam points to a valid KBDLLHOOKSTRUCT.
            let kb = unsafe { &*(lparam.0 as *const KBDLLHOOKSTRUCT) };
            let info = KbdHookInfo {
                vk_code: kb.vkCode,
                scan_code: kb.scanCode,
                flags: kb.flags.0,
                time: kb.time,
                extra_info: kb.dwExtraInfo,
            };
            if let Some(parsed) = key_event(wparam.0 as u32, &info) {
                with_active_monitor(|mon| {
                    mon.handle(parsed.kind, Some(parsed.vk_code), parsed.tagged, None);
                });
            }
        }
        // SAFETY: Listen-only monitor always passes events to the next hook.
        unsafe { CallNextHookEx(None, n_code, wparam, lparam) }
    }

    unsafe extern "system" fn mouse_proc(n_code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if n_code >= 0 {
            // SAFETY: When n_code >= 0 (HC_ACTION), lparam points to a valid MSLLHOOKSTRUCT.
            let ms = unsafe { &*(lparam.0 as *const MSLLHOOKSTRUCT) };
            let info = MouseHookInfo {
                x: ms.pt.x,
                y: ms.pt.y,
                mouse_data: ms.mouseData,
                flags: ms.flags,
                time: ms.time,
                extra_info: ms.dwExtraInfo,
            };
            if let Some(parsed) = mouse_event(wparam.0 as u32, &info) {
                with_active_monitor(|mon| {
                    mon.handle(parsed.kind, None, parsed.tagged, None);
                });
            }
        }
        // SAFETY: Listen-only monitor always passes events to the next hook.
        unsafe { CallNextHookEx(None, n_code, wparam, lparam) }
    }

    struct HookGuard {
        keyboard: Option<HHOOK>,
        mouse: Option<HHOOK>,
    }

    impl Drop for HookGuard {
        fn drop(&mut self) {
            // SAFETY: Handles were created by SetWindowsHookExW on this thread.
            unsafe {
                if let Some(h) = self.mouse.take() {
                    let _ = UnhookWindowsHookEx(h);
                }
                if let Some(h) = self.keyboard.take() {
                    let _ = UnhookWindowsHookEx(h);
                }
            }
        }
    }

    pub(super) fn start_monitor(
        inner: &Arc<MonitorInner>,
        worker_slot: &Mutex<Option<JoinHandle<()>>>,
        timeout: Duration,
    ) -> Result<(), WinError> {
        let mut slot = worker_slot.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some() {
            return Ok(());
        }

        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);
        let mon = Arc::clone(inner);

        let handle = thread::Builder::new()
            .name("freefall-input-tap".to_string())
            .spawn(move || {
                run_hook_thread(mon, ready_tx);
            })
            .map_err(|e| {
                let msg = format!("Windows input monitor thread spawn failed: {e}");
                inner.set_error(msg.clone());
                WinError::Os(msg)
            })?;

        *slot = Some(handle);
        drop(slot);

        match ready_rx.recv_timeout(timeout) {
            Ok(Ok(())) => Ok(()),
            Ok(Err(err)) => Err(WinError::Os(err)),
            Err(_) => {
                let msg = "input monitor startup timed out".to_string();
                inner.set_error(msg.clone());
                Err(WinError::Os(msg))
            }
        }
    }

    fn run_hook_thread(mon: Arc<MonitorInner>, ready_tx: mpsc::SyncSender<Result<(), String>>) {
        ACTIVE_MONITOR.with(|cell| {
            *cell.borrow_mut() = Some(Arc::clone(&mon));
        });

        let mut guard = HookGuard {
            keyboard: None,
            mouse: None,
        };

        // SAFETY: Win32 hook installation and message loop are confined to this thread.
        unsafe {
            let mut msg = MSG::default();
            // Create this thread's message queue before another thread can post WM_QUIT.
            let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);

            let hmod = GetModuleHandleW(None).ok().map(Into::into);
            let h_keyboard = match SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard_proc), hmod, 0) {
                Ok(h) => h,
                Err(e) => {
                    let msg = format!("could not install keyboard hook ({e})");
                    mon.set_error(msg.clone());
                    mon.mark_ready(None);
                    let _ = ready_tx.send(Err(msg));
                    clear_tls();
                    return;
                }
            };
            guard.keyboard = Some(h_keyboard);

            let h_mouse = match SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_proc), hmod, 0) {
                Ok(h) => h,
                Err(e) => {
                    drop(guard);
                    let msg = format!("could not install mouse hook ({e})");
                    mon.set_error(msg.clone());
                    mon.mark_ready(None);
                    let _ = ready_tx.send(Err(msg));
                    clear_tls();
                    return;
                }
            };
            guard.mouse = Some(h_mouse);

            let tid = GetCurrentThreadId();
            mon.mark_ready(Some(tid));
            let _ = ready_tx.send(Ok(()));

            while !mon.has_error() {
                match classify_get_message(GetMessageW(&mut msg, None, 0, 0).0) {
                    GetMessageResult::Message => {}
                    GetMessageResult::Quit => break,
                    GetMessageResult::Error => {
                        let os_err = std::io::Error::last_os_error();
                        mon.fail_after_or_during_start(format!(
                            "Windows input monitor failed: GetMessageW error {os_err}"
                        ));
                        break;
                    }
                }
            }
        }

        drop(guard);
        mon.clear_hook_thread_id();
        clear_tls();
    }

    fn clear_tls() {
        ACTIVE_MONITOR.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }

    pub(super) fn stop_monitor(
        inner: &Arc<MonitorInner>,
        worker_slot: &Mutex<Option<JoinHandle<()>>>,
        join_timeout: Duration,
    ) {
        let thread_id = {
            let guard = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.hook_thread_id
        };
        if let Some(tid) = thread_id {
            // SAFETY: Posting WM_QUIT to our own hook thread ID to exit GetMessageW.
            unsafe {
                let _ = PostThreadMessageW(tid, WM_QUIT, WPARAM(0), LPARAM(0));
            }
        }

        let handle = worker_slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(handle) = handle
            && handle.thread().id() != thread::current().id()
        {
            let deadline = Instant::now() + join_timeout;
            while !handle.is_finished() && Instant::now() < deadline {
                thread::sleep(JOIN_POLL_INTERVAL);
            }
            if handle.is_finished() {
                let _ = handle.join();
            }
        }

        inner.clear_hook_thread_id();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn key_event_decodes_keydown_and_syskeydown_only() {
        let info = KbdHookInfo {
            vk_code: ESC_KEYCODE,
            extra_info: 0,
            ..Default::default()
        };
        assert_eq!(
            key_event(WM_KEYDOWN, &info),
            Some(ParsedKeyEvent {
                kind: InputEventKind::KeyDown,
                vk_code: ESC_KEYCODE,
                tagged: false,
            })
        );
        assert_eq!(
            key_event(WM_SYSKEYDOWN, &info),
            Some(ParsedKeyEvent {
                kind: InputEventKind::KeyDown,
                vk_code: ESC_KEYCODE,
                tagged: false,
            })
        );
        assert_eq!(key_event(WM_KEYUP, &info), None);
        assert_eq!(key_event(WM_SYSKEYUP, &info), None);
    }

    #[test]
    fn key_event_detects_our_tag() {
        let tagged = KbdHookInfo {
            vk_code: 0x41,
            extra_info: OUR_TAG,
            ..Default::default()
        };
        let other = KbdHookInfo {
            vk_code: 0x41,
            extra_info: 0x1234,
            ..Default::default()
        };
        assert_eq!(
            key_event(WM_KEYDOWN, &tagged),
            Some(ParsedKeyEvent {
                kind: InputEventKind::KeyDown,
                vk_code: 0x41,
                tagged: true,
            })
        );
        assert_eq!(
            key_event(WM_KEYDOWN, &other),
            Some(ParsedKeyEvent {
                kind: InputEventKind::KeyDown,
                vk_code: 0x41,
                tagged: false,
            })
        );
    }

    #[test]
    fn mouse_event_maps_all_tracked_messages_and_ignores_others() {
        let info = MouseHookInfo {
            extra_info: 0,
            ..Default::default()
        };
        assert_eq!(
            mouse_event(WM_MOUSEMOVE, &info),
            Some(ParsedMouseEvent {
                kind: InputEventKind::MouseMove,
                tagged: false,
            })
        );
        for down in [
            WM_LBUTTONDOWN,
            WM_RBUTTONDOWN,
            WM_MBUTTONDOWN,
            WM_XBUTTONDOWN,
        ] {
            assert_eq!(
                mouse_event(down, &info),
                Some(ParsedMouseEvent {
                    kind: InputEventKind::MouseDown,
                    tagged: false,
                })
            );
        }
        for scroll in [WM_MOUSEWHEEL, WM_MOUSEHWHEEL] {
            assert_eq!(
                mouse_event(scroll, &info),
                Some(ParsedMouseEvent {
                    kind: InputEventKind::Scroll,
                    tagged: false,
                })
            );
        }
        // Button-up messages are not tracked.
        assert_eq!(mouse_event(0x0202, &info), None);

        let tagged_info = MouseHookInfo {
            extra_info: OUR_TAG,
            ..Default::default()
        };
        assert_eq!(
            mouse_event(WM_LBUTTONDOWN, &tagged_info),
            Some(ParsedMouseEvent {
                kind: InputEventKind::MouseDown,
                tagged: true,
            })
        );
    }

    #[test]
    fn classify_get_message_handles_quit_error_and_message() {
        assert_eq!(classify_get_message(0), GetMessageResult::Quit);
        assert_eq!(classify_get_message(-1), GetMessageResult::Error);
        assert_eq!(classify_get_message(1), GetMessageResult::Message);
        assert_eq!(classify_get_message(42), GetMessageResult::Message);
    }

    #[test]
    fn killswitch_triggers_on_double_esc_within_window() {
        let ks = InterruptKillSwitch::new(1.0);
        assert!(!ks.is_stopped());
        assert!(!ks.on_escape(10.0));
        assert!(!ks.is_stopped());
        // Too late (> 1.0 s) does not trigger, resets anchor to 11.5.
        assert!(!ks.on_escape(11.5));
        assert!(!ks.is_stopped());
        // Within 1.0 s of 11.5 triggers.
        assert!(ks.on_escape(12.2));
        assert!(ks.is_stopped());
        assert_eq!(ks.reason().as_deref(), Some("Esc pressed twice"));
    }

    #[test]
    fn monitor_ignores_tagged_events_and_records_untagged_with_event_time() {
        let ks = Arc::new(InterruptKillSwitch::default());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_cb = Arc::clone(&seen);
        let mon = UserInputMonitor::new(
            ks,
            Some(Arc::new(move |kind, keycode, at| {
                seen_cb.lock().unwrap().push((kind, keycode, at));
            })),
            None,
        );

        assert!(mon.idle_for().is_infinite());
        assert_eq!(mon.user_events(), 0);

        // Tagged agent events are ignored completely.
        mon.handle(InputEventKind::KeyDown, Some(0x41), true, Some(5.0));
        mon.handle(InputEventKind::MouseDown, None, true, Some(5.5));
        assert_eq!(mon.user_events(), 0);
        assert_eq!(mon.last_user_input(), None);

        // Untagged user event updates stats and invokes callback with event time.
        mon.handle(InputEventKind::KeyDown, Some(0x41), false, Some(10.0));
        assert_eq!(mon.user_events(), 1);
        assert_eq!(mon.last_user_input(), Some(10.0));
        assert!((mon.idle_for_at(12.5) - 2.5).abs() < 1e-9);

        let recorded = seen.lock().unwrap();
        assert_eq!(
            recorded.as_slice(),
            &[(InputEventKind::KeyDown, Some(0x41), 10.0)]
        );
    }

    #[test]
    fn monitor_double_esc_invokes_on_kill_and_short_circuits_on_user_input() {
        let ks = Arc::new(InterruptKillSwitch::new(1.0));
        let user_calls = Arc::new(AtomicUsize::new(0));
        let kill_calls = Arc::new(AtomicUsize::new(0));
        let user_cb = Arc::clone(&user_calls);
        let kill_cb = Arc::clone(&kill_calls);

        let mon = UserInputMonitor::new(
            Arc::clone(&ks),
            Some(Arc::new(move |_, _, _| {
                user_cb.fetch_add(1, Ordering::SeqCst);
            })),
            Some(Arc::new(move || {
                kill_cb.fetch_add(1, Ordering::SeqCst);
            })),
        );

        // First Esc counts as normal user input.
        mon.handle(InputEventKind::KeyDown, Some(ESC_KEYCODE), false, Some(1.0));
        assert!(!ks.is_stopped());
        assert_eq!(user_calls.load(Ordering::SeqCst), 1);
        assert_eq!(kill_calls.load(Ordering::SeqCst), 0);

        // Tagged Esc does not trigger double-Esc.
        mon.handle(InputEventKind::KeyDown, Some(ESC_KEYCODE), true, Some(1.2));
        assert!(!ks.is_stopped());

        // Second untagged Esc within 1.0 s triggers on_kill and returns early.
        mon.handle(InputEventKind::KeyDown, Some(ESC_KEYCODE), false, Some(1.5));
        assert!(ks.is_stopped());
        assert_eq!(kill_calls.load(Ordering::SeqCst), 1);
        assert_eq!(user_calls.load(Ordering::SeqCst), 1);
        assert_eq!(mon.user_events(), 1);
    }

    #[test]
    fn monitor_fail_after_start_triggers_killswitch() {
        let ks = Arc::new(InterruptKillSwitch::default());
        let mon = UserInputMonitor::new(Arc::clone(&ks), None, None);

        // Failure before ready does not trigger killswitch.
        mon.inner
            .fail_after_or_during_start("startup error".to_string());
        assert!(!ks.is_stopped());
        assert_eq!(mon.error().as_deref(), Some("startup error"));

        // Failure after ready triggers killswitch fail-safely.
        mon.inner
            .fail_after_or_during_start("runtime hook failure".to_string());
        assert!(ks.is_stopped());
        assert_eq!(ks.reason().as_deref(), Some("runtime hook failure"));
    }

    #[test]
    fn input_event_kind_names_match_freefall() {
        assert_eq!(InputEventKind::KeyDown.as_str(), "key_down");
        assert_eq!(InputEventKind::MouseDown.as_str(), "mouse_down");
        assert_eq!(InputEventKind::Scroll.as_str(), "scroll");
        assert_eq!(InputEventKind::MouseMove.as_str(), "mouse_move");
        assert_eq!(InputEventKind::MouseDrag.as_str(), "mouse_drag");
    }
}
