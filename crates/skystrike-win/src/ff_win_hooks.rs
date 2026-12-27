//! Clean-room Rust port and SkyStrike integration of Freefall's Windows
//! low-level Esc-Esc kill-switch & user-takeover input hooks.
//!
//! Combines the pure event-decoding and safety-arbiter design from Freefall's
//! `hooks.rs` / `safety.rs` with the listen-only `WH_KEYBOARD_LL` +
//! `WH_MOUSE_LL` message-pump lifecycle from `interrupt_win.py` / `monitor.rs`,
//! bridged directly to SkyStrike's [`SafetyHookState`].
//!
//! Design invariants:
//! - Listen-only: the hook callbacks never modify or swallow events (they
//!   always chain via `CallNextHookEx`).
//! - Tag isolation: only injected events carrying SkyStrike's
//!   [`SKYSTRIKE_EXTRA_INFO`] or Freefall's [`FREEFALL_EVENT_TAG`] in
//!   `dwExtraInfo` are ignored as agent-generated. Any other tag (including
//!   input injected by another program) counts as user input on the safe side.
//! - Non-spinning message loop: `GetMessageW` returning `-1` is classified as
//!   [`Pumped::Failed`] instead of spinning forever, and triggers a fail-safe
//!   double-Esc stop because emergency Esc×2 can no longer be observed.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::hooks::SKYSTRIKE_EXTRA_INFO;
use crate::hooks::{AbortReason, InputOrigin, SafetyHookState};

/// Freefall's legacy `dwExtraInfo` / `EVENT_TAG` marker (`0x05C7_D1FE`).
pub const FREEFALL_EVENT_TAG: i64 = 0x05C7_D1FE;
/// SkyStrike's `SendInput` `dwExtraInfo` marker (`"SKYS"`).
pub const AGENT_EXTRA_INFO: usize = SKYSTRIKE_EXTRA_INFO;

/// Default SkyStrike double-Esc kill window in seconds (`600 ms`).
pub const DEFAULT_DOUBLE_ESC_WINDOW_S: f64 = crate::hooks::DOUBLE_ESC_WINDOW_MS as f64 / 1000.0;
/// Freefall's original double-Esc kill window in seconds (`1.0 s`).
pub const FREEFALL_DOUBLE_ESC_WINDOW_S: f64 = 1.0;

/// Sliding window (seconds) for detecting deliberate pointer-movement bursts.
pub const MOUSE_MOVE_BURST_WINDOW_S: f64 = 0.25;
/// Number of `WM_MOUSEMOVE` events within [`MOUSE_MOVE_BURST_WINDOW_S`] that
/// counts as user takeover while the agent is driving.
pub const MOUSE_MOVE_BURST_THRESHOLD: usize = 3;

pub const WH_KEYBOARD_LL: i32 = 13;
pub const WH_MOUSE_LL: i32 = 14;

pub const WM_QUIT: u32 = 0x0012;

pub const WM_KEYDOWN: u32 = 0x0100;
pub const WM_KEYUP: u32 = 0x0101;
pub const WM_SYSKEYDOWN: u32 = 0x0104;
pub const WM_SYSKEYUP: u32 = 0x0105;

pub const WM_MOUSEMOVE: u32 = 0x0200;
pub const WM_LBUTTONDOWN: u32 = 0x0201;
pub const WM_LBUTTONUP: u32 = 0x0202;
pub const WM_RBUTTONDOWN: u32 = 0x0204;
pub const WM_RBUTTONUP: u32 = 0x0205;
pub const WM_MBUTTONDOWN: u32 = 0x0207;
pub const WM_MBUTTONUP: u32 = 0x0208;
pub const WM_MOUSEWHEEL: u32 = 0x020A;
pub const WM_XBUTTONDOWN: u32 = 0x020B;
pub const WM_XBUTTONUP: u32 = 0x020C;
pub const WM_MOUSEHWHEEL: u32 = 0x020E;

pub const VK_ESCAPE: u32 = 0x1B;

/// Classification of a `GetMessageW` return value.
///
/// Treating `-1` as truthy spins the hook thread forever if the message queue
/// fails; [`pumped`] isolates `0` (`Quit`) and `-1` (`Failed`) explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pumped {
    Message,
    Quit,
    Failed,
}

/// Maps the raw `i32` returned by `GetMessageW` to [`Pumped`].
pub fn pumped(get_message: i32) -> Pumped {
    match get_message {
        0 => Pumped::Quit,
        -1 => Pumped::Failed,
        _ => Pumped::Message,
    }
}

/// Returns `true` when `tag` matches SkyStrike's or Freefall's own injection tag.
#[inline]
pub fn is_agent_tag(tag: i64) -> bool {
    tag == AGENT_EXTRA_INFO as i64 || tag == FREEFALL_EVENT_TAG
}

/// Prevents a physical (non-injected) hardware event from being ignored if a
/// driver or external hook populates `dwExtraInfo` with our tag.
#[inline]
pub fn sanitize_hook_extra(injected: bool, extra: usize) -> usize {
    if !injected && is_agent_tag(extra as i64) {
        0
    } else {
        extra
    }
}

/// Normalized user/agent input event emitted by the low-level hooks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserEventKind {
    KeyDown { escape: bool },
    KeyUp,
    MouseDown,
    MouseUp,
    MouseMove,
    Scroll,
}

/// Timestamped low-level input event carrying the OS `dwExtraInfo` tag.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UserEvent {
    pub kind: UserEventKind,
    /// `dwExtraInfo` reported by the OS (`AGENT_EXTRA_INFO` or `FREEFALL_EVENT_TAG` for agent input).
    pub tag: i64,
    /// Monotonic event timestamp in seconds.
    pub t: f64,
}

/// Synthesizes a fail-safe `Esc×2` pair when the hook thread dies unexpectedly,
/// stopping the session because physical `Esc×2` can no longer be observed.
pub fn hooks_lost(t: f64) -> [UserEvent; 2] {
    let esc = |ts| UserEvent {
        kind: UserEventKind::KeyDown { escape: true },
        tag: 0,
        t: ts,
    };
    [esc(t), esc(t + 0.01)]
}

/// Returns `true` for untagged user presses and scrolls that should immediately
/// interrupt active typing; releases and plain pointer moves do not count.
pub fn counts_as_user_input(e: &UserEvent) -> bool {
    !is_agent_tag(e.tag)
        && matches!(
            e.kind,
            UserEventKind::KeyDown { .. } | UserEventKind::MouseDown | UserEventKind::Scroll
        )
}

/// Converts `KBDLLHOOKSTRUCT` fields (`wparam`, `vk`, `dwExtraInfo`) into a [`UserEvent`].
pub fn keyboard(wparam: u32, vk: u32, extra: usize, t: f64) -> Option<UserEvent> {
    let kind = match wparam {
        WM_KEYDOWN | WM_SYSKEYDOWN => UserEventKind::KeyDown {
            escape: vk == VK_ESCAPE,
        },
        WM_KEYUP | WM_SYSKEYUP => UserEventKind::KeyUp,
        _ => return None,
    };
    Some(UserEvent {
        kind,
        tag: extra as i64,
        t,
    })
}

/// Converts `MSLLHOOKSTRUCT` fields (`wparam`, `dwExtraInfo`) into a [`UserEvent`].
pub fn mouse(wparam: u32, extra: usize, t: f64) -> Option<UserEvent> {
    let kind = match wparam {
        WM_MOUSEMOVE => UserEventKind::MouseMove,
        WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN | WM_XBUTTONDOWN => {
            UserEventKind::MouseDown
        }
        WM_LBUTTONUP | WM_RBUTTONUP | WM_MBUTTONUP | WM_XBUTTONUP => UserEventKind::MouseUp,
        WM_MOUSEWHEEL | WM_MOUSEHWHEEL => UserEventKind::Scroll,
        _ => return None,
    };
    Some(UserEvent {
        kind,
        tag: extra as i64,
        t,
    })
}

/// Python-parity `interrupt_win.py::key_event` helper: returns
/// `(UserEventKind::KeyDown, vk_code, tagged)` for key-down messages, else `None`.
pub fn key_event(wparam: u32, vk: u32, extra: usize) -> Option<(UserEventKind, u32, bool)> {
    if !matches!(wparam, WM_KEYDOWN | WM_SYSKEYDOWN) {
        return None;
    }
    Some((
        UserEventKind::KeyDown {
            escape: vk == VK_ESCAPE,
        },
        vk,
        is_agent_tag(extra as i64),
    ))
}

/// Python-parity `interrupt_win.py::mouse_event` helper: returns `(kind, tagged)`
/// for mouse messages tracked by the takeover tap (clicks, wheel, moves), else `None`.
pub fn mouse_event(wparam: u32, extra: usize) -> Option<(UserEventKind, bool)> {
    let kind = match wparam {
        WM_MOUSEMOVE => UserEventKind::MouseMove,
        WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN | WM_XBUTTONDOWN => {
            UserEventKind::MouseDown
        }
        WM_MOUSEWHEEL | WM_MOUSEHWHEEL => UserEventKind::Scroll,
        _ => return None,
    };
    Some((kind, is_agent_tag(extra as i64)))
}

/// Pure `Esc×2` kill-switch state machine.
#[derive(Debug, Clone)]
pub struct KillSwitch {
    window_s: f64,
    last_escape: Option<f64>,
    reason: Option<String>,
}

impl Default for KillSwitch {
    fn default() -> Self {
        Self::new()
    }
}

impl KillSwitch {
    /// Creates a [`KillSwitch`] with SkyStrike's default `600 ms` double-Esc window.
    pub fn new() -> Self {
        Self::with_window_s(DEFAULT_DOUBLE_ESC_WINDOW_S)
    }

    /// Creates a [`KillSwitch`] with an explicit double-Esc window in seconds.
    pub fn with_window_s(window_s: f64) -> Self {
        Self {
            window_s: window_s.max(0.0),
            last_escape: None,
            reason: None,
        }
    }

    /// Configured double-Esc detection window in seconds.
    pub fn window_s(&self) -> f64 {
        self.window_s
    }

    /// Returns `true` once the kill switch has tripped.
    pub fn stopped(&self) -> bool {
        self.reason.is_some()
    }

    /// Returns the reason the kill switch tripped, if stopped.
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    /// Feeds an `Esc` key-down timestamp (seconds). Returns `true` when this
    /// press is the second within the window and trips the kill switch.
    pub fn on_escape(&mut self, t: f64) -> bool {
        if let Some(last) = self.last_escape {
            let dt = t - last;
            if dt >= 0.0 && dt <= self.window_s {
                self.trigger("Esc pressed twice");
                self.last_escape = None;
                return true;
            }
        }
        self.last_escape = Some(t);
        false
    }

    /// Latches the kill switch with `why` (first trigger reason is preserved).
    pub fn trigger(&mut self, why: &str) {
        if self.reason.is_none() {
            self.reason = Some(why.to_string());
        }
    }

    /// Clears the kill switch latch and last `Esc` timestamp.
    pub fn reset(&mut self) {
        self.reason = None;
        self.last_escape = None;
    }
}

/// Action recommended by [`InputArbiter::observe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// Event belongs to the agent or does not warrant interrupting.
    Ignore,
    /// User input occurred while the agent was busy: yield control immediately.
    Interrupt,
    /// Emergency `Esc×2` (or hook failure): abort everything and release held input.
    KillAll,
}

/// Arbiter deciding whether incoming [`UserEvent`]s should be ignored, trigger
/// user takeover, or trip emergency `Esc×2` kill.
#[derive(Debug, Clone, Default)]
pub struct InputArbiter {
    pub kill: KillSwitch,
    moves: Vec<f64>,
}

impl InputArbiter {
    /// Creates an [`InputArbiter`] with SkyStrike's default `600 ms` `Esc×2` window.
    pub fn new() -> Self {
        Self {
            kill: KillSwitch::new(),
            moves: Vec::new(),
        }
    }

    /// Creates an [`InputArbiter`] with a custom double-Esc window in seconds.
    pub fn with_window_s(window_s: f64) -> Self {
        Self {
            kill: KillSwitch::with_window_s(window_s),
            moves: Vec::new(),
        }
    }

    /// Evaluates one [`UserEvent`] given whether the agent is currently busy driving.
    pub fn observe(&mut self, e: UserEvent, agent_busy: bool) -> Decision {
        if is_agent_tag(e.tag) {
            return Decision::Ignore;
        }
        if let UserEventKind::KeyDown { escape: true } = e.kind {
            if self.kill.on_escape(e.t) {
                return Decision::KillAll;
            }
            return if agent_busy {
                Decision::Interrupt
            } else {
                Decision::Ignore
            };
        }
        if !agent_busy {
            return Decision::Ignore;
        }
        match e.kind {
            UserEventKind::KeyDown { .. } | UserEventKind::MouseDown | UserEventKind::Scroll => {
                Decision::Interrupt
            }
            UserEventKind::MouseMove => {
                self.moves.retain(|t| {
                    let dt = e.t - *t;
                    (0.0..=MOUSE_MOVE_BURST_WINDOW_S).contains(&dt)
                });
                self.moves.push(e.t);
                if self.moves.len() >= MOUSE_MOVE_BURST_THRESHOLD {
                    Decision::Interrupt
                } else {
                    Decision::Ignore
                }
            }
            UserEventKind::KeyUp | UserEventKind::MouseUp => Decision::Ignore,
        }
    }

    /// Resets both the kill switch and the pointer-movement burst window.
    pub fn reset(&mut self) {
        self.kill.reset();
        self.moves.clear();
    }
}

/// Applies a [`Decision`] to SkyStrike's shared [`SafetyHookState`].
pub fn apply_decision_to_safety(decision: Decision, safety: &SafetyHookState) {
    match decision {
        Decision::Ignore => {}
        Decision::Interrupt => {
            safety.record_physical_input();
        }
        Decision::KillAll => {
            safety.abort_with(AbortReason::DoubleEsc);
            safety.let_go_records();
        }
    }
}

/// Per-instance state shared between a hook thread and its [`FfWinHookMonitor`] handle.
#[derive(Debug)]
pub struct MonitorContext {
    tx: Mutex<Option<Sender<UserEvent>>>,
    safety: Option<Arc<SafetyHookState>>,
    user_input: AtomicU64,
    lost: AtomicBool,
    esc_down: AtomicBool,
    clock: Instant,
}

impl MonitorContext {
    /// Creates a new isolated [`MonitorContext`] and its paired [`UserEvent`] receiver.
    pub fn new(safety: Option<Arc<SafetyHookState>>) -> (Arc<Self>, Receiver<UserEvent>) {
        let (tx, rx) = mpsc::channel();
        let ctx = Arc::new(Self {
            tx: Mutex::new(Some(tx)),
            safety,
            user_input: AtomicU64::new(0),
            lost: AtomicBool::new(false),
            esc_down: AtomicBool::new(false),
            clock: Instant::now(),
        });
        (ctx, rx)
    }

    /// Seconds elapsed since this monitor started.
    #[inline]
    pub fn elapsed_s(&self) -> f64 {
        self.clock.elapsed().as_secs_f64()
    }

    /// Count of user presses/scrolls seen, or `u64::MAX` once hooks are lost so
    /// Drive loops abort typing immediately.
    pub fn user_input_count(&self) -> u64 {
        if self.lost.load(Ordering::SeqCst) {
            return u64::MAX;
        }
        self.user_input.load(Ordering::SeqCst)
    }

    /// Returns `true` if the hook message loop failed (`GetMessageW == -1`).
    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::SeqCst)
    }

    /// Marks the hooks as lost and triggers fail-safe abort on any attached [`SafetyHookState`].
    pub fn mark_lost(&self) {
        self.lost.store(true, Ordering::SeqCst);
        if let Some(safety) = &self.safety {
            safety.abort_with(AbortReason::DoubleEsc);
            safety.let_go_records();
        }
    }

    /// Forwards a parsed [`UserEvent`] to the channel and updates [`Self::user_input_count`].
    pub fn forward(&self, event: Option<UserEvent>) {
        let Some(event) = event else {
            return;
        };
        if counts_as_user_input(&event) {
            self.user_input.fetch_add(1, Ordering::SeqCst);
        }
        if let Ok(guard) = self.tx.lock()
            && let Some(tx) = guard.as_ref()
        {
            let _ = tx.send(event);
        }
    }

    /// Processes a raw keyboard hook record (`wparam`, `vk`, `injected`, `extra`)
    /// at monotonic time `t_s`, filtering OS key auto-repeat on `VK_ESCAPE`
    /// and bridging non-agent input to [`SafetyHookState`].
    pub fn handle_keyboard_raw(
        &self,
        wparam: u32,
        vk: u32,
        injected: bool,
        extra: usize,
        now_ms: u64,
        t_s: f64,
    ) {
        let is_agent = injected && is_agent_tag(extra as i64);
        let safe_extra = sanitize_hook_extra(injected, extra);
        let is_down = matches!(wparam, WM_KEYDOWN | WM_SYSKEYDOWN);
        let is_up = matches!(wparam, WM_KEYUP | WM_SYSKEYUP);

        if !is_agent && vk == VK_ESCAPE {
            if is_down && self.esc_down.swap(true, Ordering::SeqCst) {
                // Suppress OS key auto-repeat while Esc is held down.
                return;
            }
            if is_up {
                self.esc_down.store(false, Ordering::SeqCst);
            }
        }

        self.forward(keyboard(wparam, vk, safe_extra, t_s));

        if !is_agent && let Some(safety) = &self.safety {
            if vk == VK_ESCAPE {
                if is_down {
                    safety.record_physical_esc(now_ms);
                } else if is_up {
                    safety.record_physical_esc_up();
                }
            }
            if is_down {
                safety.record_physical_input_at(now_ms);
            }
        }
    }

    /// Processes a raw mouse hook record (`wparam`, `(x, y)`, `injected`, `extra`)
    /// at monotonic time `t_s`, bridging non-agent input to [`SafetyHookState`].
    pub fn handle_mouse_raw(
        &self,
        wparam: u32,
        point: (i32, i32),
        injected: bool,
        extra: usize,
        now_ms: u64,
        t_s: f64,
    ) {
        let (x, y) = point;
        let is_agent = injected && is_agent_tag(extra as i64);
        let safe_extra = sanitize_hook_extra(injected, extra);
        let event = mouse(wparam, safe_extra, t_s);
        let counts = event.as_ref().is_some_and(counts_as_user_input);
        self.forward(event);

        if !is_agent && let Some(safety) = &self.safety {
            if wparam == WM_MOUSEMOVE {
                let origin = if injected {
                    InputOrigin::OtherInjected
                } else {
                    InputOrigin::Physical
                };
                safety.record_physical_mouse_move(origin, x, y);
            } else if counts {
                safety.record_physical_input_at(now_ms);
            }
        }
    }

    /// Drains all buffered [`UserEvent`]s from `rx`; if hooks were lost, appends
    /// [`hooks_lost`] so the session aborts fail-safely.
    pub fn drain(&self, rx: &Receiver<UserEvent>) -> Vec<UserEvent> {
        let mut events: Vec<UserEvent> = rx.try_iter().collect();
        if self.lost.swap(false, Ordering::SeqCst) {
            events.extend(hooks_lost(self.elapsed_s()));
        }
        events
    }

    /// Detaches the event sender on shutdown.
    pub fn close_sender(&self) {
        if let Ok(mut guard) = self.tx.lock() {
            *guard = None;
        }
    }
}

#[cfg(windows)]
mod win_impl {
    use std::cell::RefCell;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{self, Receiver};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::System::Threading::{
        GetCurrentThread, GetCurrentThreadId, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, DispatchMessageW, GetMessageW, PeekMessageW, PostThreadMessageW,
        SetWindowsHookExW, TranslateMessage, UnhookWindowsHookEx,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        KBDLLHOOKSTRUCT, LLKHF_INJECTED, LLMHF_INJECTED, MSG, MSLLHOOKSTRUCT, PM_NOREMOVE,
        WH_KEYBOARD_LL, WH_MOUSE_LL, WM_QUIT,
    };

    use super::pumped;
    use super::{MonitorContext, Pumped, UserEvent};
    use crate::WinError;
    use crate::hooks::SafetyHookState;
    use crate::hooks::now_epoch_ms;

    const LLKHF_LOWER_IL_INJECTED_BIT: u32 = 0x0000_0002;
    const LLMHF_LOWER_IL_INJECTED_BIT: u32 = 0x0000_0002;
    const HOOK_START_TIMEOUT: Duration = Duration::from_secs(5);
    const HOOK_JOIN_POLL: Duration = Duration::from_millis(2);
    const HOOK_STOP_WAIT: Duration = Duration::from_millis(2_000);

    thread_local! {
        static HOOK_CTX: RefCell<Option<Arc<MonitorContext>>> = const { RefCell::new(None) };
    }

    fn with_ctx(f: impl FnOnce(&MonitorContext)) {
        HOOK_CTX.with(|cell| {
            if let Some(ctx) = cell.borrow().as_ref() {
                f(ctx);
            }
        });
    }

    unsafe extern "system" fn keyboard_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 {
            // SAFETY: For nCode >= 0 (HC_ACTION), lParam points to a valid KBDLLHOOKSTRUCT.
            let kb = unsafe { &*(lparam.0 as *const KBDLLHOOKSTRUCT) };
            let injected = (kb.flags.0 & (LLKHF_INJECTED.0 | LLKHF_LOWER_IL_INJECTED_BIT)) != 0;
            with_ctx(|ctx| {
                ctx.handle_keyboard_raw(
                    wparam.0 as u32,
                    kb.vkCode,
                    injected,
                    kb.dwExtraInfo,
                    now_epoch_ms(),
                    ctx.elapsed_s(),
                );
            });
        }
        // SAFETY: Listen-only monitor always passes every event down the hook chain.
        unsafe { CallNextHookEx(None, code, wparam, lparam) }
    }

    unsafe extern "system" fn mouse_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 {
            // SAFETY: For nCode >= 0 (HC_ACTION), lParam points to a valid MSLLHOOKSTRUCT.
            let ms = unsafe { &*(lparam.0 as *const MSLLHOOKSTRUCT) };
            let injected = (ms.flags & (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED_BIT)) != 0;
            with_ctx(|ctx| {
                ctx.handle_mouse_raw(
                    wparam.0 as u32,
                    (ms.pt.x, ms.pt.y),
                    injected,
                    ms.dwExtraInfo,
                    now_epoch_ms(),
                    ctx.elapsed_s(),
                );
            });
        }
        // SAFETY: Listen-only monitor always passes every event down the hook chain.
        unsafe { CallNextHookEx(None, code, wparam, lparam) }
    }

    /// Running Windows low-level input monitor (`WH_KEYBOARD_LL` + `WH_MOUSE_LL`).
    ///
    /// Installs both hooks on a dedicated `THREAD_PRIORITY_HIGHEST` message-loop
    /// thread and cleanly unhooks on [`Self::stop`] or [`Drop`].
    pub struct FfWinHookMonitor {
        ctx: Arc<MonitorContext>,
        rx: Receiver<UserEvent>,
        thread_id: u32,
        finished: Arc<AtomicBool>,
        worker: Option<JoinHandle<()>>,
    }

    impl FfWinHookMonitor {
        /// Starts a standalone Freefall-style listen-only hook monitor.
        pub fn start() -> Result<Self, WinError> {
            Self::start_inner(None)
        }

        /// Starts a listen-only hook monitor bridged to SkyStrike's [`SafetyHookState`].
        pub fn start_with_safety(safety: Arc<SafetyHookState>) -> Result<Self, WinError> {
            Self::start_inner(Some(safety))
        }

        fn start_inner(safety: Option<Arc<SafetyHookState>>) -> Result<Self, WinError> {
            let (ctx, rx) = MonitorContext::new(safety);
            let ctx_bg = Arc::clone(&ctx);
            let finished = Arc::new(AtomicBool::new(false));
            let finished_bg = Arc::clone(&finished);
            let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<u32, String>>(1);

            let worker = thread::Builder::new()
                .name("skystrike-ff-win-hooks".into())
                .spawn(move || {
                    HOOK_CTX.with(|cell| {
                        *cell.borrow_mut() = Some(Arc::clone(&ctx_bg));
                    });
                    // SAFETY: Thread-local priority boost and message queue setup on this thread.
                    unsafe {
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
                        let mut msg = MSG::default();
                        // Ensure the thread message queue exists before publishing thread_id so
                        // stop() cannot race PostThreadMessageW(WM_QUIT).
                        let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);

                        let hmod = GetModuleHandleW(None).ok().map(Into::into);
                        let kb = match SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard_proc), hmod, 0)
                        {
                            Ok(h) => h,
                            Err(e) => {
                                let _ = ready_tx.send(Err(format!(
                                    "could not install WH_KEYBOARD_LL hook: {e}"
                                )));
                                HOOK_CTX.with(|cell| {
                                    *cell.borrow_mut() = None;
                                });
                                finished_bg.store(true, Ordering::Release);
                                return;
                            }
                        };
                        let ms = match SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_proc), hmod, 0) {
                            Ok(h) => h,
                            Err(e) => {
                                let _ = UnhookWindowsHookEx(kb);
                                let _ = ready_tx.send(Err(format!(
                                    "could not install WH_MOUSE_LL hook: {e}"
                                )));
                                HOOK_CTX.with(|cell| {
                                    *cell.borrow_mut() = None;
                                });
                                finished_bg.store(true, Ordering::Release);
                                return;
                            }
                        };

                        let _ = ready_tx.send(Ok(GetCurrentThreadId()));

                        loop {
                            match pumped(GetMessageW(&mut msg, None, 0, 0).0) {
                                Pumped::Message => {
                                    let _ = TranslateMessage(&msg);
                                    DispatchMessageW(&msg);
                                }
                                Pumped::Quit => break,
                                Pumped::Failed => {
                                    tracing::error!(
                                        "GetMessageW failed on ff_win_hooks thread; triggering fail-safe"
                                    );
                                    ctx_bg.mark_lost();
                                    break;
                                }
                            }
                        }

                        let _ = UnhookWindowsHookEx(kb);
                        let _ = UnhookWindowsHookEx(ms);
                    }
                    HOOK_CTX.with(|cell| {
                        *cell.borrow_mut() = None;
                    });
                    finished_bg.store(true, Ordering::Release);
                })
                .map_err(|e| WinError::Os(format!("ff_win_hooks thread spawn failed: {e}")))?;

            let thread_id = ready_rx
                .recv_timeout(HOOK_START_TIMEOUT)
                .map_err(|_| WinError::Os("ff_win_hooks thread startup timed out".into()))?
                .map_err(WinError::Os)?;

            Ok(Self {
                ctx,
                rx,
                thread_id,
                finished,
                worker: Some(worker),
            })
        }

        /// Win32 thread ID owning the low-level hooks.
        pub fn thread_id(&self) -> u32 {
            self.thread_id
        }

        /// Count of untagged user presses/scrolls seen (`u64::MAX` if hooks failed).
        pub fn user_input_count(&self) -> u64 {
            self.ctx.user_input_count()
        }

        /// Returns `true` if the hook thread's `GetMessageW` loop failed.
        pub fn is_lost(&self) -> bool {
            self.ctx.is_lost()
        }

        /// Drains all user/agent hook events recorded since the previous call,
        /// synthesizing fail-safe `Esc×2` events if the hook loop died.
        pub fn drain(&self) -> Vec<UserEvent> {
            self.ctx.drain(&self.rx)
        }

        /// Posts `WM_QUIT` to the hook thread and waits up to 2 seconds for cleanup.
        pub fn stop(&mut self) {
            self.ctx.close_sender();
            let Some(worker) = self.worker.take() else {
                return;
            };
            // SAFETY: thread_id owns a Win32 message queue created before startup completed.
            unsafe {
                let _ = PostThreadMessageW(self.thread_id, WM_QUIT, WPARAM(0), LPARAM(0));
            }
            if worker.thread().id() == thread::current().id() {
                return;
            }
            let deadline = Instant::now() + HOOK_STOP_WAIT;
            while !self.finished.load(Ordering::Acquire) || !worker.is_finished() {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    tracing::warn!(
                        thread_id = self.thread_id,
                        "ff_win_hooks thread did not exit before timeout"
                    );
                    return;
                }
                thread::sleep(remaining.min(HOOK_JOIN_POLL));
            }
            let _ = worker.join();
        }
    }

    impl Drop for FfWinHookMonitor {
        fn drop(&mut self) {
            self.stop();
        }
    }
}

#[cfg(windows)]
pub use win_impl::FfWinHookMonitor;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_escape_twice_kills_and_agent_input_is_ignored() {
        let mut arbiter = InputArbiter::new();
        let esc = |t| keyboard(WM_KEYDOWN, VK_ESCAPE, 0, t).unwrap();
        assert_eq!(arbiter.observe(esc(0.0), true), Decision::Interrupt);
        assert_eq!(arbiter.observe(esc(0.4), true), Decision::KillAll);
        assert!(arbiter.kill.stopped());
        assert_eq!(arbiter.kill.reason(), Some("Esc pressed twice"));

        // Agent's own Esc (SkyStrike or Freefall tag) never counts toward Esc×2.
        for tag in [AGENT_EXTRA_INFO, FREEFALL_EVENT_TAG as usize] {
            let mut a = InputArbiter::new();
            let ours = |t| keyboard(WM_KEYDOWN, VK_ESCAPE, tag, t).unwrap();
            assert_eq!(a.observe(ours(0.0), true), Decision::Ignore);
            assert_eq!(a.observe(ours(0.1), true), Decision::Ignore);
            assert!(!a.kill.stopped());
        }
    }

    #[test]
    fn escape_window_expiry_and_non_monotonic_timestamps_do_not_false_kill() {
        let mut arbiter = InputArbiter::with_window_s(FREEFALL_DOUBLE_ESC_WINDOW_S);
        let esc = |t| keyboard(WM_KEYDOWN, VK_ESCAPE, 0, t).unwrap();
        assert_eq!(arbiter.observe(esc(0.0), false), Decision::Ignore);
        assert_eq!(arbiter.observe(esc(1.5), false), Decision::Ignore);
        // Backwards timestamp must not falsely satisfy dt <= window_s.
        assert_eq!(arbiter.observe(esc(1.2), false), Decision::Ignore);
        assert_eq!(arbiter.observe(esc(1.9), true), Decision::KillAll);
        assert!(arbiter.kill.stopped());
    }

    #[test]
    fn a_failed_message_loop_stops_instead_of_spinning() {
        assert_eq!(pumped(1), Pumped::Message);
        assert_eq!(pumped(0), Pumped::Quit);
        assert_eq!(pumped(-1), Pumped::Failed, "-1 is an error, not a message");

        let mut arbiter = InputArbiter::new();
        let decisions: Vec<Decision> = hooks_lost(5.0)
            .into_iter()
            .map(|e| arbiter.observe(e, false))
            .collect();
        assert_eq!(
            decisions.last(),
            Some(&Decision::KillAll),
            "losing the hooks stops the session"
        );
    }

    #[test]
    fn user_clicks_scrolls_and_moves_take_over_and_unknown_messages_are_skipped() {
        let mut arbiter = InputArbiter::new();
        assert_eq!(
            arbiter.observe(mouse(WM_LBUTTONDOWN, 0, 1.0).unwrap(), true),
            Decision::Interrupt
        );
        assert_eq!(
            arbiter.observe(mouse(WM_XBUTTONDOWN, 0, 1.05).unwrap(), true),
            Decision::Interrupt
        );
        assert_eq!(
            arbiter.observe(mouse(WM_LBUTTONDOWN, AGENT_EXTRA_INFO, 1.1).unwrap(), true),
            Decision::Ignore
        );
        assert_eq!(
            arbiter.observe(mouse(WM_MOUSEHWHEEL, 0, 1.2).unwrap(), true),
            Decision::Interrupt
        );
        assert_eq!(
            keyboard(WM_SYSKEYDOWN, 0x12, 0, 0.0).unwrap().kind,
            UserEventKind::KeyDown { escape: false }
        );
        assert_eq!(
            keyboard(WM_SYSKEYUP, 0x12, 0, 0.0).unwrap().kind,
            UserEventKind::KeyUp
        );
        assert_eq!(
            mouse(WM_XBUTTONUP, 0, 0.0).unwrap().kind,
            UserEventKind::MouseUp
        );
        assert!(mouse(0x0999, 0, 0.0).is_none());
        assert!(keyboard(0x0999, VK_ESCAPE, 0, 0.0).is_none());

        // Pointer moves require a 3-event burst inside 0.25s to interrupt.
        let mv = |t| mouse(WM_MOUSEMOVE, 0, t).unwrap();
        assert_eq!(arbiter.observe(mv(2.0), true), Decision::Ignore);
        assert_eq!(arbiter.observe(mv(2.1), true), Decision::Ignore);
        assert_eq!(arbiter.observe(mv(2.2), true), Decision::Interrupt);

        // Sparse moves separated by >0.25s do not interrupt.
        arbiter.reset();
        assert_eq!(arbiter.observe(mv(0.0), true), Decision::Ignore);
        assert_eq!(arbiter.observe(mv(0.3), true), Decision::Ignore);
        assert_eq!(arbiter.observe(mv(0.6), true), Decision::Ignore);
    }

    #[test]
    fn only_the_users_presses_and_scrolls_stop_a_typed_line() {
        let user = |e: Option<UserEvent>| counts_as_user_input(&e.unwrap());
        assert!(user(keyboard(WM_KEYDOWN, VK_ESCAPE, 0, 0.0)));
        assert!(user(keyboard(WM_SYSKEYDOWN, 0x12, 0, 0.0)));
        assert!(user(mouse(WM_RBUTTONDOWN, 0, 0.0)));
        assert!(user(mouse(WM_MBUTTONDOWN, 0, 0.0)));
        assert!(user(mouse(WM_MOUSEWHEEL, 0, 0.0)));
        assert!(user(mouse(WM_MOUSEHWHEEL, 0, 0.0)));
        // Agent's own tagged typing/clicking never stops itself.
        assert!(!user(keyboard(WM_KEYDOWN, 0x41, AGENT_EXTRA_INFO, 0.0)));
        assert!(!user(mouse(WM_LBUTTONDOWN, AGENT_EXTRA_INFO, 0.0)));
        assert!(!user(keyboard(
            WM_KEYDOWN,
            0x41,
            FREEFALL_EVENT_TAG as usize,
            0.0
        )));
        // Releases and a bumped mouse do not count.
        assert!(!user(keyboard(WM_KEYUP, 0x10, 0, 0.0)));
        assert!(!user(mouse(WM_LBUTTONUP, 0, 0.0)));
        assert!(!user(mouse(WM_MOUSEMOVE, 0, 0.0)));
    }

    #[test]
    fn other_program_injected_input_counts_as_user_and_spoofed_physical_tag_is_stripped() {
        let mut arbiter = InputArbiter::new();
        // Arbitrary third-party dwExtraInfo tag counts on the safe side.
        let third_party = keyboard(WM_KEYDOWN, VK_ESCAPE, 0xDEAD_BEEF, 0.0).unwrap();
        assert!(counts_as_user_input(&third_party));
        assert_eq!(arbiter.observe(third_party, true), Decision::Interrupt);

        // Hardware input with spoofed agent tag is sanitized back to 0.
        assert_eq!(sanitize_hook_extra(false, AGENT_EXTRA_INFO), 0);
        assert_eq!(sanitize_hook_extra(false, FREEFALL_EVENT_TAG as usize), 0);
        assert_eq!(
            sanitize_hook_extra(true, AGENT_EXTRA_INFO),
            AGENT_EXTRA_INFO
        );
    }

    #[test]
    fn python_parity_key_and_mouse_event_helpers() {
        assert_eq!(
            key_event(WM_KEYDOWN, VK_ESCAPE, 0),
            Some((UserEventKind::KeyDown { escape: true }, VK_ESCAPE, false))
        );
        assert_eq!(
            key_event(WM_SYSKEYDOWN, 0x41, AGENT_EXTRA_INFO),
            Some((UserEventKind::KeyDown { escape: false }, 0x41, true))
        );
        assert_eq!(key_event(WM_KEYUP, VK_ESCAPE, 0), None);

        assert_eq!(
            mouse_event(WM_MOUSEMOVE, 0),
            Some((UserEventKind::MouseMove, false))
        );
        assert_eq!(
            mouse_event(WM_LBUTTONDOWN, FREEFALL_EVENT_TAG as usize),
            Some((UserEventKind::MouseDown, true))
        );
        assert_eq!(
            mouse_event(WM_MOUSEWHEEL, 0),
            Some((UserEventKind::Scroll, false))
        );
        assert_eq!(mouse_event(WM_LBUTTONUP, 0), None);
    }

    #[test]
    fn apply_decision_updates_skystrike_safety_state() {
        let safety = SafetyHookState::new();
        safety.set_driving_at(true, 1000);

        apply_decision_to_safety(Decision::Ignore, &safety);
        assert!(!safety.physical_takeover_detected());
        assert!(!safety.is_aborted());

        apply_decision_to_safety(Decision::Interrupt, &safety);
        assert!(safety.take_physical_takeover());

        apply_decision_to_safety(Decision::KillAll, &safety);
        assert!(safety.is_aborted());
        assert_eq!(safety.abort_reason(), AbortReason::DoubleEsc);
        assert_eq!(safety.emergency_stop_seq(), 1);
    }

    #[test]
    fn monitor_context_filters_esc_autorepeat_and_fails_safe_on_loss() {
        let safety = SafetyHookState::new();
        safety.set_driving_at(true, 1000);
        let (ctx, rx) = MonitorContext::new(Some(Arc::clone(&safety)));

        // Agent's own injected key is ignored and does not count as user input.
        ctx.handle_keyboard_raw(WM_KEYDOWN, VK_ESCAPE, true, AGENT_EXTRA_INFO, 1010, 0.01);
        assert_eq!(ctx.user_input_count(), 0);
        assert!(!safety.is_aborted());
        assert!(!safety.physical_takeover_detected());

        // Held physical Esc (auto-repeat WM_KEYDOWN) must NOT trigger Esc×2.
        ctx.handle_keyboard_raw(WM_KEYDOWN, VK_ESCAPE, false, 0, 1100, 0.10);
        ctx.handle_keyboard_raw(WM_KEYDOWN, VK_ESCAPE, false, 0, 1150, 0.15);
        assert!(!safety.is_aborted());
        assert_eq!(ctx.user_input_count(), 1);
        assert!(safety.take_physical_takeover());

        // Releasing Esc and pressing again within 600ms trips DoubleEsc.
        ctx.handle_keyboard_raw(WM_KEYUP, VK_ESCAPE, false, 0, 1200, 0.20);
        ctx.handle_keyboard_raw(WM_KEYDOWN, VK_ESCAPE, false, 0, 1300, 0.30);
        assert!(safety.is_aborted());
        assert_eq!(safety.abort_reason(), AbortReason::DoubleEsc);
        assert_eq!(ctx.user_input_count(), 2);

        let drained = ctx.drain(&rx);
        assert_eq!(drained.len(), 4);

        // Losing hooks sets user_input_count to u64::MAX and synthesizes Esc×2 on drain.
        safety.clear_emergency_stop_latch();
        ctx.mark_lost();
        assert!(ctx.is_lost());
        assert_eq!(ctx.user_input_count(), u64::MAX);
        assert!(safety.is_aborted());
        let lost_events = ctx.drain(&rx);
        assert_eq!(lost_events.len(), 2);
        assert_eq!(lost_events[0].kind, UserEventKind::KeyDown { escape: true });
        assert_eq!(lost_events[1].kind, UserEventKind::KeyDown { escape: true });
    }
}
