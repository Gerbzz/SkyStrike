//! Tagged Win32 injected-input markers and OS event poster.
//!
//! Pure-Rust port of Freefall's `EventPoster.swift` and `InjectedInput.swift`,
//! adapted natively for Windows 11 `SendInput` (`dwExtraInfo`), own-window
//! `WndProc` filtering (`GetMessageExtraInfo`), and background `PostMessageW`
//! delivery so SkyStrike never mistakes its own clicks or keystrokes for user
//! input and can never answer its own confirmation prompts.
//!
//! Design invariants:
//! - Every synthetic `SendInput` packet carries [`SKYSTRIKE_EVENT_TAG`]
//!   (`0x534B_5953`, `"SKYS"`) in `dwExtraInfo`; detectors also recognize
//!   Freefall's legacy [`FREEFALL_EVENT_TAG`] (`0x05C7_D1FE`).
//! - Physical hardware events (`injected == Some(false)`) NEVER match as
//!   SkyStrike's own input even if a third-party driver leaves a matching
//!   value in `dwExtraInfo`.
//! - [`InjectedInput`] tracks nested executor posting spans plus a
//!   [`INJECTED_GRACE_SECS`] (`0.3 s`) in-flight grace window after posting
//!   returns, preventing confirmation pills or overlay controls from acting on
//!   events still travelling through the Win32 message queue.
//! - All planning, tagging, window-selection, key-resolution, and own-window
//!   drop logic is OS-neutral and deterministically unit-testable without
//!   injecting real desktop input.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use skystrike_core::MouseButton;
use thiserror::Error;

use crate::WinError;
use crate::hooks::SKYSTRIKE_EXTRA_INFO;

/// Unique Win32 `dwExtraInfo` marker (`"SKYS"`) stamped onto every synthetic
/// `SendInput` event SkyStrike emits.
pub const SKYSTRIKE_EVENT_TAG: usize = SKYSTRIKE_EXTRA_INFO;

/// Legacy Freefall `kCGEventSourceUserData` / `dwExtraInfo` marker (`0x05C7_D1FE`).
pub const FREEFALL_EVENT_TAG: usize = 0x05C7_D1FE;

/// Default `dwExtraInfo` marker used by [`Win32EventPoster`].
pub const DEFAULT_EVENT_TAG: usize = SKYSTRIKE_EVENT_TAG;

/// Seconds after the executor finishes posting during which incoming input
/// still counts as in-flight agent input (mirrors `InjectedInput.grace`).
pub const INJECTED_GRACE_SECS: f64 = 0.3;

/// Standard Windows scroll wheel notch delta (`WHEEL_DELTA = 120`).
pub const WHEEL_DELTA: i32 = 120;

// Win32 message constants kept OS-neutral so filtering and background encoding
// are identical and testable on every platform.
pub const WM_KEYDOWN: u32 = 0x0100;
pub const WM_KEYUP: u32 = 0x0101;
pub const WM_CHAR: u32 = 0x0102;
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

const MK_LBUTTON: usize = 0x0001;
const MK_RBUTTON: usize = 0x0002;
const MK_MBUTTON: usize = 0x0010;

/// Returns `true` when `extra_info` matches SkyStrike's [`SKYSTRIKE_EVENT_TAG`]
/// or Freefall's legacy [`FREEFALL_EVENT_TAG`].
#[inline]
pub const fn is_our_extra_info(extra_info: usize) -> bool {
    extra_info == SKYSTRIKE_EVENT_TAG || extra_info == FREEFALL_EVENT_TAG
}

/// Returns `true` only when a low-level hook event is BOTH flagged as injected
/// (`LLKHF_INJECTED` / `LLMHF_INJECTED`) AND carries one of our tags.
///
/// Rejecting `injected == false` prevents physical user input from ever being
/// ignored if a driver or external hook leaves our marker in `dwExtraInfo`.
#[inline]
pub const fn is_our_injected_event(injected: bool, extra_info: usize) -> bool {
    injected && is_our_extra_info(extra_info)
}

/// Strips our tag from `extra_info` whenever a low-level hook proves the event
/// came from physical hardware (`!injected`).
#[inline]
pub const fn sanitize_extra_info(injected: bool, extra_info: usize) -> usize {
    if !injected && is_our_extra_info(extra_info) {
        0
    } else {
        extra_info
    }
}

/// Reads the current thread's Win32 message extra info (`GetMessageExtraInfo`)
/// for own-window `WndProc` filtering. Returns `0` on non-Windows targets.
#[inline]
pub fn current_message_extra_info() -> usize {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::GetMessageExtraInfo;
        // SAFETY: `GetMessageExtraInfo` reads thread-local message metadata
        // for the currently dispatched Win32 message and has no preconditions.
        unsafe { GetMessageExtraInfo().0 as usize }
    }
    #[cfg(not(windows))]
    {
        0
    }
}

// ---------------------------------------------------------------------------
// InjectedInput (port of InjectedInput.swift)
// ---------------------------------------------------------------------------

/// Normalized Win32 input message classification mirroring `NSEvent.EventType`
/// in Freefall's `InjectedInput.inputTypes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WinInputMessage {
    KeyDown,
    KeyUp,
    ModifierChanged,
    LeftMouseDown,
    LeftMouseUp,
    RightMouseDown,
    RightMouseUp,
    MiddleMouseDown,
    MiddleMouseUp,
    OtherMouseDown,
    OtherMouseUp,
    MouseMove,
    MouseWheel,
    Other(u32),
}

impl WinInputMessage {
    /// Classifies a raw Win32 `WM_*` message identifier.
    pub const fn from_wm(wm: u32) -> Self {
        match wm {
            WM_KEYDOWN | WM_SYSKEYDOWN => Self::KeyDown,
            WM_KEYUP | WM_SYSKEYUP => Self::KeyUp,
            WM_LBUTTONDOWN => Self::LeftMouseDown,
            WM_LBUTTONUP => Self::LeftMouseUp,
            WM_RBUTTONDOWN => Self::RightMouseDown,
            WM_RBUTTONUP => Self::RightMouseUp,
            WM_MBUTTONDOWN => Self::MiddleMouseDown,
            WM_MBUTTONUP => Self::MiddleMouseUp,
            WM_XBUTTONDOWN => Self::OtherMouseDown,
            WM_XBUTTONUP => Self::OtherMouseUp,
            WM_MOUSEMOVE => Self::MouseMove,
            WM_MOUSEWHEEL | WM_MOUSEHWHEEL => Self::MouseWheel,
            other => Self::Other(other),
        }
    }

    /// Returns `true` for key and mouse-button transitions that a SkyStrike
    /// overlay or confirmation panel must drop when tagged as our own input
    /// (mirrors `InjectedInput.inputTypes`).
    pub const fn is_guarded_input(self) -> bool {
        matches!(
            self,
            Self::KeyDown
                | Self::KeyUp
                | Self::ModifierChanged
                | Self::LeftMouseDown
                | Self::LeftMouseUp
                | Self::RightMouseDown
                | Self::RightMouseUp
                | Self::MiddleMouseDown
                | Self::MiddleMouseUp
                | Self::OtherMouseDown
                | Self::OtherMouseUp
        )
    }
}

/// Metadata extracted from a Win32 hook record (`KBDLLHOOKSTRUCT` /
/// `MSLLHOOKSTRUCT`) or own-window `WndProc` (`GetMessageExtraInfo`) for
/// injected-input detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaggedInputEvent {
    pub message: WinInputMessage,
    /// `dwExtraInfo` (from LL hook) or `GetMessageExtraInfo()` (from `WndProc`).
    pub extra_info: usize,
    /// `Some(true)` / `Some(false)` when observed by a low-level hook that
    /// reports `LLKHF_INJECTED` / `LLMHF_INJECTED`; `None` when observed inside
    /// a `WndProc` where only `GetMessageExtraInfo()` is available.
    pub injected: Option<bool>,
    pub vk_code: Option<u16>,
    pub point: Option<(i32, i32)>,
}

impl TaggedInputEvent {
    /// Builds a [`TaggedInputEvent`] from low-level hook fields.
    pub const fn from_hook(wm: u32, extra_info: usize, injected: bool) -> Self {
        Self {
            message: WinInputMessage::from_wm(wm),
            extra_info,
            injected: Some(injected),
            vk_code: None,
            point: None,
        }
    }

    /// Builds a [`TaggedInputEvent`] from a `WndProc` message and
    /// `GetMessageExtraInfo()`.
    pub const fn from_wndproc(wm: u32, extra_info: usize) -> Self {
        Self {
            message: WinInputMessage::from_wm(wm),
            extra_info,
            injected: None,
            vk_code: None,
            point: None,
        }
    }

    /// Convenience builder for a synthetic keyboard event with `extra_info`.
    pub const fn keyboard(down: bool, vk: u16, extra_info: usize, injected: Option<bool>) -> Self {
        Self {
            message: if down {
                WinInputMessage::KeyDown
            } else {
                WinInputMessage::KeyUp
            },
            extra_info,
            injected,
            vk_code: Some(vk),
            point: None,
        }
    }

    /// Convenience builder for a mouse button event with `extra_info`.
    pub const fn mouse_button(
        button: MouseButton,
        down: bool,
        point: (i32, i32),
        extra_info: usize,
        injected: Option<bool>,
    ) -> Self {
        let message = match (button, down) {
            (MouseButton::Left, true) => WinInputMessage::LeftMouseDown,
            (MouseButton::Left, false) => WinInputMessage::LeftMouseUp,
            (MouseButton::Right, true) => WinInputMessage::RightMouseDown,
            (MouseButton::Right, false) => WinInputMessage::RightMouseUp,
            (MouseButton::Middle, true) => WinInputMessage::MiddleMouseDown,
            (MouseButton::Middle, false) => WinInputMessage::MiddleMouseUp,
        };
        Self {
            message,
            extra_info,
            injected,
            vk_code: None,
            point: Some(point),
        }
    }

    /// Returns `true` when this event carries SkyStrike's/Freefall's tag and
    /// was not explicitly flagged as physical hardware input.
    #[inline]
    pub const fn is_ours(&self) -> bool {
        match self.injected {
            Some(false) => false,
            Some(true) | None => is_our_extra_info(self.extra_info),
        }
    }
}

#[derive(Debug)]
struct PostingWindowState {
    active: usize,
    last_end: f64,
}

/// Tracks input SkyStrike posts itself so nothing it posts can trigger user
/// takeover or answer its own confirmation prompts.
///
/// Combines two independent safeguards:
/// 1. Every synthetic event carries [`SKYSTRIKE_EVENT_TAG`] in `dwExtraInfo`.
/// 2. The executor brackets its posting window with [`Self::begin`] /
///    [`Self::end`] (or the RAII [`Self::scope`] guard), keeping
///    [`Self::is_posting`] true while active and for [`Self::GRACE_SECS`]
///    (`0.3 s`) after returning so events still in flight are ignored.
pub struct InjectedInput {
    grace_secs: f64,
    clock: Box<dyn Fn() -> f64 + Send + Sync>,
    state: Mutex<PostingWindowState>,
}

impl fmt::Debug for InjectedInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        f.debug_struct("InjectedInput")
            .field("grace_secs", &self.grace_secs)
            .field("active", &state.active)
            .field("last_end", &state.last_end)
            .finish()
    }
}

impl Default for InjectedInput {
    fn default() -> Self {
        Self::new()
    }
}

impl InjectedInput {
    /// Seconds after the executor returns during which input still counts as
    /// its own (mirrors `InjectedInput.grace = 0.3`).
    pub const GRACE_SECS: f64 = INJECTED_GRACE_SECS;

    /// Process-wide singleton tracker mirroring `InjectedInput.shared`.
    pub fn shared() -> &'static Self {
        static SHARED: OnceLock<InjectedInput> = OnceLock::new();
        SHARED.get_or_init(Self::new)
    }

    /// Creates a new tracker backed by a monotonic `Instant` clock.
    pub fn new() -> Self {
        let epoch = Instant::now();
        Self::with_grace_and_clock(Self::GRACE_SECS, move || epoch.elapsed().as_secs_f64())
    }

    /// Creates a new tracker with an injected monotonic clock (for deterministic
    /// unit tests) and the default [`Self::GRACE_SECS`] grace window.
    pub fn with_clock(clock: impl Fn() -> f64 + Send + Sync + 'static) -> Self {
        Self::with_grace_and_clock(Self::GRACE_SECS, clock)
    }

    /// Creates a new tracker with a custom grace window (seconds) and clock.
    pub fn with_grace_and_clock(
        grace_secs: f64,
        clock: impl Fn() -> f64 + Send + Sync + 'static,
    ) -> Self {
        Self {
            grace_secs: grace_secs.max(0.0),
            clock: Box::new(clock),
            state: Mutex::new(PostingWindowState {
                active: 0,
                last_end: f64::NEG_INFINITY,
            }),
        }
    }

    /// Configured post-execution grace duration in seconds.
    #[inline]
    pub fn grace_secs(&self) -> f64 {
        self.grace_secs
    }

    /// Marks the start of a synthetic input posting span (nestable).
    pub fn begin(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active = state.active.saturating_add(1);
    }

    /// Marks the end of a synthetic input posting span and stamps `last_end`
    /// so the grace window begins from this instant.
    pub fn end(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active = state.active.saturating_sub(1);
        state.last_end = (self.clock)();
    }

    /// RAII guard that calls [`Self::begin`] immediately and [`Self::end`] on
    /// drop, even on early error return or panic.
    pub fn scope(&self) -> InjectedScope<'_> {
        self.begin();
        InjectedScope { tracker: self }
    }

    /// Number of currently active nested posting spans.
    pub fn active_count(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).active
    }

    /// Returns `true` while the executor is actively posting, or stopped less
    /// than [`Self::grace_secs`] ago.
    pub fn is_posting(&self) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.active > 0 {
            return true;
        }
        if !state.last_end.is_finite() {
            return false;
        }
        let now = (self.clock)();
        now < state.last_end + self.grace_secs
    }

    /// Resets active nesting depth and clears the grace window timestamp.
    pub fn reset(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active = 0;
        state.last_end = f64::NEG_INFINITY;
    }

    /// Returns `true` when `event` carries SkyStrike's/Freefall's tag (mirrors
    /// `InjectedInput.isOurs(_:)`). Returns `false` for `None` or untagged/
    /// physical events.
    pub fn is_ours(event: Option<&TaggedInputEvent>) -> bool {
        event.is_some_and(TaggedInputEvent::is_ours)
    }

    /// Returns `true` when a SkyStrike-owned window (overlay, confirmation
    /// pill, HUD) must drop `msg` because it is a guarded key/button event
    /// posted by SkyStrike itself (mirrors `InjectedInput.dropsAtOwnWindow`).
    pub fn drops_at_own_window(msg: WinInputMessage, event: Option<&TaggedInputEvent>) -> bool {
        msg.is_guarded_input() && Self::is_ours(event)
    }

    /// Convenience helper for Win32 `WndProc` handlers given a raw `WM_*` code
    /// and `extra_info` from `GetMessageExtraInfo()`.
    pub fn drops_wm_at_own_window(wm: u32, extra_info: usize) -> bool {
        let event = TaggedInputEvent::from_wndproc(wm, extra_info);
        Self::drops_at_own_window(event.message, Some(&event))
    }

    /// Convenience helper for Win32 `WndProc` handlers that queries
    /// [`current_message_extra_info`] directly.
    pub fn drops_current_wm_at_own_window(wm: u32) -> bool {
        Self::drops_wm_at_own_window(wm, current_message_extra_info())
    }

    /// Explains why an event must not approve a confirmation prompt, or `None`
    /// when the input appears genuinely user-initiated.
    pub fn injected_reason(&self, event: Option<&TaggedInputEvent>) -> Option<&'static str> {
        if Self::is_ours(event) {
            Some("the event was posted by SkyStrike")
        } else if self.is_posting() {
            Some("SkyStrike was posting input")
        } else {
            None
        }
    }

    /// Returns `true` when `event` or the active/grace posting window must
    /// block a confirmation-pill approval.
    pub fn should_block_confirmation(&self, event: Option<&TaggedInputEvent>) -> bool {
        self.injected_reason(event).is_some()
    }
}

/// RAII scope guard returned by [`InjectedInput::scope`].
pub struct InjectedScope<'a> {
    tracker: &'a InjectedInput,
}

impl Drop for InjectedScope<'_> {
    fn drop(&mut self) {
        self.tracker.end();
    }
}

// ---------------------------------------------------------------------------
// EventPoster types & traits (port of EventPoster.swift)
// ---------------------------------------------------------------------------

/// Where posted OS events go.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PostTarget {
    /// Global HID `SendInput` stream (Drive mode): moves the real pointer.
    System,
    /// One process PID (Background mode): targets its window without moving the
    /// real pointer.
    Process(u32),
    /// Explicit validated Win32 `HWND` (Background mode): targets this exact
    /// window without moving the real pointer.
    Window(isize),
}

/// Errors produced while creating or delivering OS input events.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PostError {
    #[error("could not create {0} event")]
    CreateFailed(String),
    #[error("no permission to post events (UIPI / input access denied)")]
    NoPostAccess,
    #[error("no on-screen target window found for pid {0}")]
    TargetWindowNotFound(u32),
    #[error("SendInput delivered {sent} of {expected} events: {detail}")]
    SendFailed {
        expected: usize,
        sent: usize,
        detail: String,
    },
}

impl From<PostError> for WinError {
    fn from(err: PostError) -> Self {
        match err {
            PostError::NoPostAccess => WinError::UipiBlocked(err.to_string()),
            other => WinError::Os(other.to_string()),
        }
    }
}

/// Kind of planned OS input event mirroring Freefall's `OSEvent.Kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OsEventKind {
    MouseMove,
    MouseDown,
    MouseUp,
    MouseDrag,
    KeyDown,
    KeyUp,
    Scroll,
    Unicode,
    Sleep,
}

impl OsEventKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MouseMove => "mouse_move",
            Self::MouseDown => "mouse_down",
            Self::MouseUp => "mouse_up",
            Self::MouseDrag => "mouse_drag",
            Self::KeyDown => "key_down",
            Self::KeyUp => "key_up",
            Self::Scroll => "scroll",
            Self::Unicode => "unicode",
            Self::Sleep => "sleep",
        }
    }
}

/// Pure OS input event value mirroring Freefall's `OSEvent`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OsEvent {
    pub kind: OsEventKind,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub button: MouseButton,
    pub click_state: u32,
    pub key: Option<String>,
    pub key_code: Option<u16>,
    pub flags: u64,
    pub text: Option<String>,
    pub dx: i32,
    pub dy: i32,
    pub ms: u32,
}

impl OsEvent {
    pub fn new(kind: OsEventKind) -> Self {
        Self {
            kind,
            x: None,
            y: None,
            button: MouseButton::Left,
            click_state: 1,
            key: None,
            key_code: None,
            flags: 0,
            text: None,
            dx: 0,
            dy: 0,
            ms: 0,
        }
    }

    pub fn mouse_move(x: f64, y: f64, flags: u64) -> Self {
        Self {
            x: Some(x),
            y: Some(y),
            flags,
            ..Self::new(OsEventKind::MouseMove)
        }
    }

    pub fn mouse_down(
        x: Option<f64>,
        y: Option<f64>,
        button: MouseButton,
        click_state: u32,
        flags: u64,
    ) -> Self {
        Self {
            x,
            y,
            button,
            click_state,
            flags,
            ..Self::new(OsEventKind::MouseDown)
        }
    }

    pub fn mouse_up(
        x: Option<f64>,
        y: Option<f64>,
        button: MouseButton,
        click_state: u32,
        flags: u64,
    ) -> Self {
        Self {
            x,
            y,
            button,
            click_state,
            flags,
            ..Self::new(OsEventKind::MouseUp)
        }
    }

    pub fn mouse_drag(x: f64, y: f64, button: MouseButton, flags: u64) -> Self {
        Self {
            x: Some(x),
            y: Some(y),
            button,
            flags,
            ..Self::new(OsEventKind::MouseDrag)
        }
    }

    pub fn key_down(key: impl Into<String>, flags: u64) -> Self {
        let key_str = key.into();
        let key_code = resolve_win32_key(&key_str).map(|s| s.vk);
        Self {
            key: Some(key_str),
            key_code,
            flags,
            ..Self::new(OsEventKind::KeyDown)
        }
    }

    pub fn key_up(key: impl Into<String>, flags: u64) -> Self {
        let key_str = key.into();
        let key_code = resolve_win32_key(&key_str).map(|s| s.vk);
        Self {
            key: Some(key_str),
            key_code,
            flags,
            ..Self::new(OsEventKind::KeyUp)
        }
    }

    pub fn scroll(x: Option<f64>, y: Option<f64>, dx: i32, dy: i32, flags: u64) -> Self {
        Self {
            x,
            y,
            dx,
            dy,
            flags,
            ..Self::new(OsEventKind::Scroll)
        }
    }

    pub fn unicode(text: impl Into<String>, flags: u64) -> Self {
        Self {
            text: Some(text.into()),
            flags,
            ..Self::new(OsEventKind::Unicode)
        }
    }

    pub fn sleep(ms: u32) -> Self {
        Self {
            ms,
            ..Self::new(OsEventKind::Sleep)
        }
    }

    /// Human-readable one-line summary mirroring `OSEvent.describe`.
    pub fn describe(&self) -> String {
        match self.kind {
            OsEventKind::MouseMove
            | OsEventKind::MouseDown
            | OsEventKind::MouseUp
            | OsEventKind::MouseDrag => {
                use std::fmt::Write as _;
                let mut out = String::with_capacity(48);
                out.push_str(self.kind.as_str());
                out.push('(');
                match (self.x, self.y) {
                    (Some(x), Some(y)) => {
                        let _ = write!(out, "{x:.1},{y:.1}");
                    }
                    _ => out.push_str("cursor"),
                }
                out.push(')');
                if self.kind != OsEventKind::MouseMove {
                    out.push_str(match self.button {
                        MouseButton::Left => " left",
                        MouseButton::Right => " right",
                        MouseButton::Middle => " middle",
                    });
                }
                if matches!(self.kind, OsEventKind::MouseDown | OsEventKind::MouseUp)
                    && self.click_state > 1
                {
                    let _ = write!(out, " n={}", self.click_state);
                }
                if self.flags != 0 {
                    let _ = write!(out, " flags={:#x}", self.flags);
                }
                out
            }
            OsEventKind::KeyDown | OsEventKind::KeyUp => {
                let k = self.key.as_deref().unwrap_or("?");
                let code = self.key_code.unwrap_or(0);
                if self.flags != 0 {
                    format!(
                        "{}({k}=0x{code:02x}) flags={:#x}",
                        self.kind.as_str(),
                        self.flags
                    )
                } else {
                    format!("{}({k}=0x{code:02x})", self.kind.as_str())
                }
            }
            OsEventKind::Scroll => {
                format!(
                    "scroll({:.1},{:.1} dx={} dy={})",
                    self.x.unwrap_or(0.0),
                    self.y.unwrap_or(0.0),
                    self.dx,
                    self.dy
                )
            }
            OsEventKind::Unicode => {
                let t = self.text.as_deref().unwrap_or("");
                match t.char_indices().nth(40) {
                    Some((idx, _)) => format!("unicode(\"{}...\")", &t[..idx]),
                    None => format!("unicode(\"{t}\")"),
                }
            }
            OsEventKind::Sleep => format!("sleep({}ms)", self.ms),
        }
    }
}

/// Sink abstraction mirroring Freefall's `EventPoster` protocol.
pub trait EventPoster: Send + Sync {
    fn post(&self, event: &OsEvent, target: PostTarget) -> Result<(), PostError>;
}

/// Records events instead of posting them to the OS (dry-run and unit tests).
#[derive(Debug, Default)]
pub struct RecordingPoster {
    log: Mutex<Vec<(OsEvent, PostTarget)>>,
}

impl RecordingPoster {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn log(&self) -> Vec<(OsEvent, PostTarget)> {
        self.log.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn len(&self) -> usize {
        self.log.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        self.log.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

impl EventPoster for RecordingPoster {
    fn post(&self, event: &OsEvent, target: PostTarget) -> Result<(), PostError> {
        self.log
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((event.clone(), target));
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Key resolution, background characters, window selection & access preflight
// ---------------------------------------------------------------------------

/// Resolved Win32 virtual keystroke stored across `KeyDown` -> `KeyUp` so key
/// releases always match the exact key code that went down.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeyStroke {
    pub vk: u16,
    pub flags: u64,
    pub extended: bool,
}

impl KeyStroke {
    pub const fn new(vk: u16, flags: u64, extended: bool) -> Self {
        Self {
            vk,
            flags,
            extended,
        }
    }
}

/// Resolves a normalized Freefall or SkyStrike key name to a Windows
/// Virtual-Key (`VK_*`) [`KeyStroke`].
pub fn resolve_win32_key(name: &str) -> Option<KeyStroke> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.len() > 24 || !trimmed.is_ascii() {
        return None;
    }
    let mut buf = [0u8; 24];
    for (dst, &src) in buf.iter_mut().zip(trimmed.as_bytes()) {
        *dst = src.to_ascii_lowercase();
    }
    let k = std::str::from_utf8(&buf[..trimmed.len()]).ok()?;
    let (vk, extended) = match k {
        // Letters (ASCII uppercase equals Win32 VK_A..=VK_Z)
        s if s.len() == 1 && s.as_bytes()[0].is_ascii_lowercase() => {
            (s.as_bytes()[0].to_ascii_uppercase() as u16, false)
        }
        // Digits (ASCII '0'..='9' equals Win32 VK_0..=VK_9)
        s if s.len() == 1 && s.as_bytes()[0].is_ascii_digit() => (s.as_bytes()[0] as u16, false),
        // Punctuation (US-ANSI OEM virtual keys)
        "=" | "+" | "equal" | "equals" | "plus" => (0xBB, false), // VK_OEM_PLUS
        "," | "comma" => (0xBC, false),                           // VK_OEM_COMMA
        "-" | "minus" | "hyphen" => (0xBD, false),                // VK_OEM_MINUS
        "." | "period" | "dot" => (0xBE, false),                  // VK_OEM_PERIOD
        ";" | "semicolon" => (0xBA, false),                       // VK_OEM_1
        "/" | "slash" => (0xBF, false),                           // VK_OEM_2
        "`" | "backtick" | "grave" => (0xC0, false),              // VK_OEM_3
        "[" => (0xDB, false),                                     // VK_OEM_4
        "\\" | "backslash" => (0xDC, false),                      // VK_OEM_5
        "]" => (0xDD, false),                                     // VK_OEM_6
        "'" | "quote" => (0xDE, false),                           // VK_OEM_7
        // Named editing & navigation keys
        "return" | "enter" | "ret" => (0x0D, false), // VK_RETURN
        "tab" => (0x09, false),                      // VK_TAB
        "space" | "spacebar" => (0x20, false),       // VK_SPACE
        "delete" | "backspace" | "bksp" => (0x08, false), // VK_BACK
        "forwarddelete" | "del" => (0x2E, true),     // VK_DELETE
        "insert" | "ins" => (0x2D, true),            // VK_INSERT
        "escape" | "esc" => (0x1B, false),           // VK_ESCAPE
        "home" => (0x24, true),                      // VK_HOME
        "end" => (0x23, true),                       // VK_END
        "pageup" | "page_up" | "pgup" => (0x21, true), // VK_PRIOR
        "pagedown" | "page_down" | "pgdn" => (0x22, true), // VK_NEXT
        "left" | "arrowleft" => (0x25, true),        // VK_LEFT
        "up" | "arrowup" => (0x26, true),            // VK_UP
        "right" | "arrowright" => (0x27, true),      // VK_RIGHT
        "down" | "arrowdown" => (0x28, true),        // VK_DOWN
        "help" => (0x2F, false),                     // VK_HELP
        "capslock" => (0x14, false),                 // VK_CAPITAL
        // Media keys
        "volumeup" | "volume_up" => (0xAF, true), // VK_VOLUME_UP
        "volumedown" | "volume_down" => (0xAE, true), // VK_VOLUME_DOWN
        "mute" | "volume_mute" => (0xAD, true),   // VK_VOLUME_MUTE
        "media_play_pause" => (0xB3, true),
        "media_stop" => (0xB2, true),
        "media_next" => (0xB0, true),
        "media_prev" => (0xB1, true),
        // Modifiers
        "shift" => (0xA0, false),                           // VK_LSHIFT
        "rightshift" => (0xA1, true),                       // VK_RSHIFT
        "control" | "ctrl" | "ctl" => (0xA2, false),        // VK_LCONTROL
        "rightcontrol" | "rightctrl" => (0xA3, true),       // VK_RCONTROL
        "option" | "alt" | "opt" | "menu" => (0xA4, false), // VK_LMENU
        "rightoption" | "rightalt" => (0xA5, true),         // VK_RMENU
        "cmd" | "command" | "meta" | "super" | "win" => (0x5B, true), // VK_LWIN
        "rightcmd" | "rightwin" => (0x5C, true),            // VK_RWIN
        // Function keys F1..=F24
        s if s.starts_with('f') && s.len() <= 3 => {
            let num: u16 = s[1..].parse().ok()?;
            if (1..=24).contains(&num) {
                (0x70 + (num - 1), false)
            } else {
                return None;
            }
        }
        _ => return None,
    };
    Some(KeyStroke::new(vk, 0, extended))
}

/// Character to attach (`WM_CHAR`) to an unmodified Return or Tab posted to one
/// process/window (Background mode). Drive mode's system `SendInput` events are
/// left alone. Mirrors `CGEventPoster.backgroundKeyCharacter`.
pub fn background_key_character(key: &str, flags: u64, target: PostTarget) -> Option<u16> {
    if matches!(target, PostTarget::System) || flags != 0 {
        return None;
    }
    match key {
        "return" => Some(0x000D),
        "tab" => Some(0x0009),
        _ => None,
    }
}

/// Preflight + request gate mirroring `CGEventPoster.ensurePostAccess`.
/// Short-circuits `request` when `preflight` already permits posting.
pub fn ensure_post_access(
    preflight: impl FnOnce() -> bool,
    request: impl FnOnce() -> bool,
) -> bool {
    preflight() || request()
}

/// Checks whether this process has permission to post events to `target_hwnd`
/// (verifying Windows UIPI integrity compatibility when a target window is
/// provided).
pub fn can_post(target_hwnd: Option<isize>) -> bool {
    #[cfg(windows)]
    {
        match target_hwnd {
            Some(hwnd) if hwnd != 0 => crate::input::check_uipi_integrity(hwnd)
                .map(|res| res.allowed)
                .unwrap_or(false),
            _ => true,
        }
    }
    #[cfg(not(windows))]
    {
        let _ = target_hwnd;
        true
    }
}

/// On-screen top-level window rectangle used by [`select_window_for_pid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetWindowRect {
    pub hwnd: isize,
    pub pid: u32,
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl TargetWindowRect {
    /// Returns `true` when `(x, y)` lies inside `[left, right) × [top, bottom)`.
    pub fn contains(&self, x: f64, y: f64) -> bool {
        x >= f64::from(self.left)
            && x < f64::from(self.right)
            && y >= f64::from(self.top)
            && y < f64::from(self.bottom)
    }
}

/// Selects the target process's on-screen window under `point`, falling back to
/// its frontmost normal window (mirrors `CGEventPoster.windowID(pid:at:)`).
///
/// `windows` must be ordered front-to-back (standard Win32 `EnumWindows`
/// z-order).
pub fn select_window_for_pid(
    windows: &[TargetWindowRect],
    pid: u32,
    point: (f64, f64),
) -> Option<isize> {
    let mut fallback = None;
    for w in windows {
        if w.pid != pid || w.hwnd == 0 || w.right <= w.left || w.bottom <= w.top {
            continue;
        }
        if w.contains(point.0, point.1) {
            return Some(w.hwnd);
        }
        if fallback.is_none() {
            fallback = Some(w.hwnd);
        }
    }
    fallback
}

/// Virtual desktop bounds used to normalize absolute mouse coordinates into
/// Win32's `[0, 65535]` `MOUSEEVENTF_VIRTUALDESK` space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DesktopBounds {
    pub left: i32,
    pub top: i32,
    pub width: i32,
    pub height: i32,
}

impl Default for DesktopBounds {
    fn default() -> Self {
        Self {
            left: 0,
            top: 0,
            width: 1920,
            height: 1080,
        }
    }
}

impl DesktopBounds {
    /// Maps screen coordinates `(x, y)` to `[0, 65535]` pixel-center bins for
    /// `MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK`.
    pub fn normalize_abs(&self, x: f64, y: f64) -> (i32, i32) {
        let bin = |v: f64, start: i32, size: i32| -> i32 {
            let denom = f64::from(size.max(1));
            let scaled = ((v - f64::from(start)) * 65_536.0 + 32_768.0) / denom;
            scaled.floor().clamp(0.0, 65_535.0) as i32
        };
        (bin(x, self.left, self.width), bin(y, self.top, self.height))
    }
}

/// Packs `(x, y)` 16-bit signed coordinates into a Win32 mouse message `LPARAM`.
#[inline]
pub const fn pack_point_lparam(x: i32, y: i32) -> isize {
    let lo = (x as i16 as u16) as usize;
    let hi = ((y as i16 as u16) as usize) << 16;
    (hi | lo) as isize
}

/// Builds a standard Win32 `WM_KEYDOWN` / `WM_KEYUP` `LPARAM` (repeat count 1,
/// extended flag bit 24, transition/previous-state bits 30-31 for key-up).
#[inline]
pub const fn key_message_lparam(down: bool, extended: bool) -> isize {
    let mut lp: u32 = 1; // repeat count = 1
    if extended {
        lp |= 1 << 24;
    }
    if !down {
        lp |= (1 << 30) | (1 << 31);
    }
    lp as isize
}

// ---------------------------------------------------------------------------
// PlannedWinInput & Win32EventPoster
// ---------------------------------------------------------------------------

/// OS-neutral representation of a single tagged Win32 input packet produced by
/// [`Win32EventPoster`]. Every input variant explicitly carries `extra_info` so
/// callers and tests can verify no synthetic event is ever emitted untagged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlannedWinInput {
    MouseMoveAbs {
        dx: i32,
        dy: i32,
        extra_info: usize,
    },
    MouseButton {
        button: MouseButton,
        down: bool,
        extra_info: usize,
    },
    MouseWheel {
        delta: i32,
        horizontal: bool,
        extra_info: usize,
    },
    KeyVk {
        vk: u16,
        down: bool,
        extended: bool,
        extra_info: usize,
    },
    KeyUnicode {
        utf16_unit: u16,
        down: bool,
        extra_info: usize,
    },
    WindowMessage {
        hwnd: isize,
        msg: u32,
        wparam: usize,
        lparam: isize,
        extra_info: usize,
    },
    Sleep {
        ms: u32,
    },
}

impl PlannedWinInput {
    /// Returns the `dwExtraInfo` tag attached to this packet, or `None` for
    /// pure `Sleep` delays.
    pub const fn extra_info(&self) -> Option<usize> {
        match *self {
            Self::MouseMoveAbs { extra_info, .. }
            | Self::MouseButton { extra_info, .. }
            | Self::MouseWheel { extra_info, .. }
            | Self::KeyVk { extra_info, .. }
            | Self::KeyUnicode { extra_info, .. }
            | Self::WindowMessage { extra_info, .. } => Some(extra_info),
            Self::Sleep { .. } => None,
        }
    }

    /// Returns `true` when this packet carries SkyStrike's or Freefall's tag.
    pub const fn is_tagged_as_ours(&self) -> bool {
        match self.extra_info() {
            Some(tag) => is_our_extra_info(tag),
            None => false,
        }
    }
}

/// Low-level OS delivery sink used by [`Win32EventPoster`], allowing live
/// Win32 delivery on Windows and deterministic in-memory inspection in tests.
pub trait WinInputSink: Send + Sync {
    fn cursor_pos(&self) -> (f64, f64);
    fn desktop_bounds(&self) -> DesktopBounds;
    fn find_window_for_pid(&self, pid: u32, point: (f64, f64)) -> Option<isize>;
    fn screen_to_client(&self, hwnd: isize, x: i32, y: i32) -> (i32, i32);
    fn send_inputs(&self, packets: &[PlannedWinInput]) -> Result<(), PostError>;
    fn post_window_message(
        &self,
        hwnd: isize,
        msg: u32,
        wparam: usize,
        lparam: isize,
        extra_info: usize,
    ) -> Result<(), PostError>;
    fn sleep_ms(&self, ms: u32);
}

#[derive(Debug, Default)]
struct PosterState {
    /// Last position posted to each target (mirrors `CGEventPoster.lastPoint`).
    last_point: HashMap<PostTarget, (f64, f64)>,
    /// Active key-down strokes so `KeyUp` releases the exact VK that went down
    /// (mirrors `CGEventPoster.downStrokes`).
    down_strokes: HashMap<String, KeyStroke>,
}

/// Builds Win32 `SendInput` / `PostMessageW` events tagged with
/// [`SKYSTRIKE_EVENT_TAG`], brackets delivery with [`InjectedInput::scope`],
/// and posts them to either the global HID stream or a background target.
pub struct Win32EventPoster {
    tag: usize,
    injected: Arc<InjectedInput>,
    sink: Box<dyn WinInputSink>,
    state: Mutex<PosterState>,
}

impl Default for Win32EventPoster {
    fn default() -> Self {
        Self::new()
    }
}

impl Win32EventPoster {
    /// Creates a live [`Win32EventPoster`] using [`DEFAULT_EVENT_TAG`] and a
    /// fresh [`InjectedInput`] tracker.
    pub fn new() -> Self {
        Self::with_injected(Arc::new(InjectedInput::new()))
    }

    /// Creates a live [`Win32EventPoster`] wired to a caller-supplied shared
    /// [`InjectedInput`] tracker (for example, shared with the confirmation
    /// pill and safety hook layer).
    pub fn with_injected(injected: Arc<InjectedInput>) -> Self {
        #[cfg(windows)]
        let sink: Box<dyn WinInputSink> = Box::new(win_impl::LiveWin32Sink);
        #[cfg(not(windows))]
        let sink: Box<dyn WinInputSink> = Box::new(NoopWinSink);
        Self::with_sink(sink, injected, DEFAULT_EVENT_TAG)
    }

    /// Creates a [`Win32EventPoster`] with a custom [`WinInputSink`],
    /// [`InjectedInput`] tracker, and `dwExtraInfo` tag.
    pub fn with_sink(
        sink: Box<dyn WinInputSink>,
        injected: Arc<InjectedInput>,
        tag: usize,
    ) -> Self {
        Self {
            tag,
            injected,
            sink,
            state: Mutex::new(PosterState::default()),
        }
    }

    /// `dwExtraInfo` tag stamped on every synthetic event emitted by this poster.
    #[inline]
    pub fn tag(&self) -> usize {
        self.tag
    }

    /// Reference to the [`InjectedInput`] tracker bracketed around every post.
    #[inline]
    pub fn injected(&self) -> &Arc<InjectedInput> {
        &self.injected
    }

    /// Last coordinate sent to `target`, if any.
    pub fn last_point(&self, target: PostTarget) -> Option<(f64, f64)> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_point
            .get(&target)
            .copied()
    }

    /// Number of keys currently recorded as held down.
    pub fn down_strokes_len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .down_strokes
            .len()
    }

    fn current_point(&self, target: PostTarget) -> (f64, f64) {
        if let Some(p) = self.last_point(target) {
            return p;
        }
        self.sink.cursor_pos()
    }

    fn event_point(&self, event: &OsEvent, target: PostTarget) -> (f64, f64) {
        match (event.x, event.y) {
            (Some(x), Some(y)) => (x, y),
            _ => self.current_point(target),
        }
    }

    fn resolve_target_hwnd(
        &self,
        target: PostTarget,
        point: (f64, f64),
    ) -> Result<Option<isize>, PostError> {
        match target {
            PostTarget::System => Ok(None),
            PostTarget::Window(hwnd) => {
                if hwnd == 0 {
                    Err(PostError::TargetWindowNotFound(0))
                } else {
                    Ok(Some(hwnd))
                }
            }
            PostTarget::Process(pid) => self
                .sink
                .find_window_for_pid(pid, point)
                .map(Some)
                .ok_or(PostError::TargetWindowNotFound(pid)),
        }
    }

    fn post_mouse(&self, event: &OsEvent, target: PostTarget) -> Result<(), PostError> {
        let point = self.event_point(event, target);
        let explicit_coords = event.x.is_some() && event.y.is_some();
        match target {
            PostTarget::System => {
                let needs_move =
                    matches!(event.kind, OsEventKind::MouseMove | OsEventKind::MouseDrag)
                        || explicit_coords;
                let move_pkt = if needs_move {
                    let (dx, dy) = self.sink.desktop_bounds().normalize_abs(point.0, point.1);
                    Some(PlannedWinInput::MouseMoveAbs {
                        dx,
                        dy,
                        extra_info: self.tag,
                    })
                } else {
                    None
                };
                let btn_pkt = match event.kind {
                    OsEventKind::MouseDown => Some(PlannedWinInput::MouseButton {
                        button: event.button,
                        down: true,
                        extra_info: self.tag,
                    }),
                    OsEventKind::MouseUp => Some(PlannedWinInput::MouseButton {
                        button: event.button,
                        down: false,
                        extra_info: self.tag,
                    }),
                    OsEventKind::MouseMove | OsEventKind::MouseDrag => None,
                    _ => unreachable!(),
                };
                match (move_pkt, btn_pkt) {
                    (Some(m), Some(b)) => self.sink.send_inputs(&[m, b])?,
                    (Some(m), None) => self.sink.send_inputs(&[m])?,
                    (None, Some(b)) => self.sink.send_inputs(&[b])?,
                    (None, None) => self.sink.send_inputs(&[])?,
                }
            }
            PostTarget::Process(_) | PostTarget::Window(_) => {
                let hwnd = self.resolve_target_hwnd(target, point)?.unwrap_or(0);
                let (cx, cy) = self.sink.screen_to_client(
                    hwnd,
                    point.0.round() as i32,
                    point.1.round() as i32,
                );
                let lparam = pack_point_lparam(cx, cy);
                let (msg, wparam) = match event.kind {
                    OsEventKind::MouseMove => (WM_MOUSEMOVE, 0),
                    OsEventKind::MouseDrag => (WM_MOUSEMOVE, button_mk_flag(event.button)),
                    OsEventKind::MouseDown => {
                        (button_wm(event.button, true), button_mk_flag(event.button))
                    }
                    OsEventKind::MouseUp => (button_wm(event.button, false), 0),
                    _ => unreachable!(),
                };
                self.sink
                    .post_window_message(hwnd, msg, wparam, lparam, self.tag)?;
            }
        }
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_point
            .insert(target, point);
        Ok(())
    }

    fn post_key(&self, event: &OsEvent, target: PostTarget) -> Result<(), PostError> {
        let Some(key_name) = event.key.as_deref() else {
            return Err(PostError::CreateFailed(event.kind.as_str().to_string()));
        };
        let down = event.kind == OsEventKind::KeyDown;
        let cached = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .down_strokes
            .get(key_name)
            .copied();
        let stroke = cached
            .or_else(|| resolve_win32_key(key_name))
            .or_else(|| event.key_code.map(|vk| KeyStroke::new(vk, 0, false)))
            .ok_or_else(|| PostError::CreateFailed(event.kind.as_str().to_string()))?;

        match target {
            PostTarget::System => {
                let packet = PlannedWinInput::KeyVk {
                    vk: stroke.vk,
                    down,
                    extended: stroke.extended,
                    extra_info: self.tag,
                };
                self.sink.send_inputs(&[packet])?;
            }
            PostTarget::Process(_) | PostTarget::Window(_) => {
                let point = if matches!(target, PostTarget::Process(_)) {
                    self.event_point(event, target)
                } else {
                    (0.0, 0.0)
                };
                let hwnd = self.resolve_target_hwnd(target, point)?.unwrap_or(0);
                let msg = if down { WM_KEYDOWN } else { WM_KEYUP };
                let lparam = key_message_lparam(down, stroke.extended);
                self.sink
                    .post_window_message(hwnd, msg, stroke.vk as usize, lparam, self.tag)?;
                if down
                    && let Some(ch) =
                        background_key_character(key_name, event.flags | stroke.flags, target)
                {
                    self.sink.post_window_message(
                        hwnd,
                        WM_CHAR,
                        ch as usize,
                        key_message_lparam(true, false),
                        self.tag,
                    )?;
                }
            }
        }

        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if down {
            if let Some(existing) = state.down_strokes.get_mut(key_name) {
                *existing = stroke;
            } else {
                state.down_strokes.insert(key_name.to_string(), stroke);
            }
        } else {
            state.down_strokes.remove(key_name);
        }
        Ok(())
    }

    fn post_unicode(&self, event: &OsEvent, target: PostTarget) -> Result<(), PostError> {
        let text = event.text.as_deref().unwrap_or("");
        if text.is_empty() {
            return Ok(());
        }
        match target {
            PostTarget::System => {
                let mut packets = Vec::with_capacity(text.len() * 2);
                for unit in text.encode_utf16() {
                    packets.push(PlannedWinInput::KeyUnicode {
                        utf16_unit: unit,
                        down: true,
                        extra_info: self.tag,
                    });
                    packets.push(PlannedWinInput::KeyUnicode {
                        utf16_unit: unit,
                        down: false,
                        extra_info: self.tag,
                    });
                }
                self.sink.send_inputs(&packets)?;
            }
            PostTarget::Process(_) | PostTarget::Window(_) => {
                let point = if matches!(target, PostTarget::Process(_)) {
                    self.event_point(event, target)
                } else {
                    (0.0, 0.0)
                };
                let hwnd = self.resolve_target_hwnd(target, point)?.unwrap_or(0);
                let lparam = key_message_lparam(true, false);
                for unit in text.encode_utf16() {
                    self.sink.post_window_message(
                        hwnd,
                        WM_CHAR,
                        unit as usize,
                        lparam,
                        self.tag,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn post_scroll(&self, event: &OsEvent, target: PostTarget) -> Result<(), PostError> {
        if event.dx == 0 && event.dy == 0 {
            return Ok(());
        }
        let explicit_point = match (event.x, event.y) {
            (Some(x), Some(y)) => Some((x, y)),
            _ => None,
        };
        let dy_delta = event.dy.saturating_mul(WHEEL_DELTA);
        let dx_delta = event.dx.saturating_mul(WHEEL_DELTA);
        match target {
            PostTarget::System => {
                let move_pkt = explicit_point.map(|point| {
                    let (dx, dy) = self.sink.desktop_bounds().normalize_abs(point.0, point.1);
                    PlannedWinInput::MouseMoveAbs {
                        dx,
                        dy,
                        extra_info: self.tag,
                    }
                });
                let dy_pkt = (dy_delta != 0).then_some(PlannedWinInput::MouseWheel {
                    delta: dy_delta,
                    horizontal: false,
                    extra_info: self.tag,
                });
                let dx_pkt = (dx_delta != 0).then_some(PlannedWinInput::MouseWheel {
                    delta: dx_delta,
                    horizontal: true,
                    extra_info: self.tag,
                });
                match (move_pkt, dy_pkt, dx_pkt) {
                    (Some(m), Some(y), Some(x)) => self.sink.send_inputs(&[m, y, x])?,
                    (Some(m), Some(y), None) => self.sink.send_inputs(&[m, y])?,
                    (Some(m), None, Some(x)) => self.sink.send_inputs(&[m, x])?,
                    (None, Some(y), Some(x)) => self.sink.send_inputs(&[y, x])?,
                    (None, Some(y), None) => self.sink.send_inputs(&[y])?,
                    (None, None, Some(x)) => self.sink.send_inputs(&[x])?,
                    (Some(m), None, None) => self.sink.send_inputs(&[m])?,
                    (None, None, None) => self.sink.send_inputs(&[])?,
                }
            }
            PostTarget::Process(_) | PostTarget::Window(_) => {
                let point = explicit_point.unwrap_or_else(|| self.current_point(target));
                let hwnd = self.resolve_target_hwnd(target, point)?.unwrap_or(0);
                // Windows wheel messages expect screen coordinates in lParam.
                let lparam = pack_point_lparam(point.0.round() as i32, point.1.round() as i32);
                if dy_delta != 0 {
                    let wparam = ((dy_delta as i16 as u16) as usize) << 16;
                    self.sink
                        .post_window_message(hwnd, WM_MOUSEWHEEL, wparam, lparam, self.tag)?;
                }
                if dx_delta != 0 {
                    let wparam = ((dx_delta as i16 as u16) as usize) << 16;
                    self.sink.post_window_message(
                        hwnd,
                        WM_MOUSEHWHEEL,
                        wparam,
                        lparam,
                        self.tag,
                    )?;
                }
            }
        }
        if let Some(point) = explicit_point {
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .last_point
                .insert(target, point);
        }
        Ok(())
    }
}

impl EventPoster for Win32EventPoster {
    fn post(&self, event: &OsEvent, target: PostTarget) -> Result<(), PostError> {
        let _scope = self.injected.scope();
        match event.kind {
            OsEventKind::Sleep => {
                if event.ms > 0 {
                    self.sink.sleep_ms(event.ms);
                }
                Ok(())
            }
            OsEventKind::MouseMove
            | OsEventKind::MouseDown
            | OsEventKind::MouseUp
            | OsEventKind::MouseDrag => self.post_mouse(event, target),
            OsEventKind::KeyDown | OsEventKind::KeyUp => self.post_key(event, target),
            OsEventKind::Unicode => self.post_unicode(event, target),
            OsEventKind::Scroll => self.post_scroll(event, target),
        }
    }
}

const fn button_wm(button: MouseButton, down: bool) -> u32 {
    match (button, down) {
        (MouseButton::Left, true) => WM_LBUTTONDOWN,
        (MouseButton::Left, false) => WM_LBUTTONUP,
        (MouseButton::Right, true) => WM_RBUTTONDOWN,
        (MouseButton::Right, false) => WM_RBUTTONUP,
        (MouseButton::Middle, true) => WM_MBUTTONDOWN,
        (MouseButton::Middle, false) => WM_MBUTTONUP,
    }
}

const fn button_mk_flag(button: MouseButton) -> usize {
    match button {
        MouseButton::Left => MK_LBUTTON,
        MouseButton::Right => MK_RBUTTON,
        MouseButton::Middle => MK_MBUTTON,
    }
}

#[cfg(not(windows))]
struct NoopWinSink;

#[cfg(not(windows))]
impl WinInputSink for NoopWinSink {
    fn cursor_pos(&self) -> (f64, f64) {
        (0.0, 0.0)
    }

    fn desktop_bounds(&self) -> DesktopBounds {
        DesktopBounds::default()
    }

    fn find_window_for_pid(&self, _pid: u32, _point: (f64, f64)) -> Option<isize> {
        None
    }

    fn screen_to_client(&self, _hwnd: isize, x: i32, y: i32) -> (i32, i32) {
        (x, y)
    }

    fn send_inputs(&self, _packets: &[PlannedWinInput]) -> Result<(), PostError> {
        Err(PostError::NoPostAccess)
    }

    fn post_window_message(
        &self,
        _hwnd: isize,
        _msg: u32,
        _wparam: usize,
        _lparam: isize,
        _extra_info: usize,
    ) -> Result<(), PostError> {
        Err(PostError::NoPostAccess)
    }

    fn sleep_ms(&self, ms: u32) {
        std::thread::sleep(std::time::Duration::from_millis(u64::from(ms)));
    }
}

// ---------------------------------------------------------------------------
// Live Windows SendInput / PostMessageW backend
// ---------------------------------------------------------------------------

#[cfg(windows)]
pub mod win_impl {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::time::Duration;

    use skystrike_core::MouseButton;
    use windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT, WPARAM};
    use windows::Win32::Graphics::Gdi::ScreenToClient;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBD_EVENT_FLAGS, KEYBDINPUT,
        KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, MOUSEEVENTF_ABSOLUTE,
        MOUSEEVENTF_HWHEEL, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN,
        MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP,
        MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL, MOUSEINPUT, SendInput, VIRTUAL_KEY,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetCursorPos, GetSystemMetrics, GetWindowRect, GetWindowThreadProcessId,
        IsIconic, IsWindowVisible, PostMessageW, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN,
        SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
    };
    use windows::core::BOOL;

    use super::{DesktopBounds, PlannedWinInput, PostError, TargetWindowRect, WinInputSink};

    /// Converts a [`PlannedWinInput`] into a tagged Win32 `INPUT` struct ready
    /// for `SendInput`. Returns `None` for `WindowMessage` and `Sleep` packets.
    pub fn to_win32_input(packet: &PlannedWinInput) -> Option<INPUT> {
        match *packet {
            PlannedWinInput::MouseMoveAbs { dx, dy, extra_info } => Some(INPUT {
                r#type: INPUT_MOUSE,
                Anonymous: INPUT_0 {
                    mi: MOUSEINPUT {
                        dx,
                        dy,
                        mouseData: 0,
                        dwFlags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                        time: 0,
                        dwExtraInfo: extra_info,
                    },
                },
            }),
            PlannedWinInput::MouseButton {
                button,
                down,
                extra_info,
            } => {
                let flags = match (button, down) {
                    (MouseButton::Left, true) => MOUSEEVENTF_LEFTDOWN,
                    (MouseButton::Left, false) => MOUSEEVENTF_LEFTUP,
                    (MouseButton::Right, true) => MOUSEEVENTF_RIGHTDOWN,
                    (MouseButton::Right, false) => MOUSEEVENTF_RIGHTUP,
                    (MouseButton::Middle, true) => MOUSEEVENTF_MIDDLEDOWN,
                    (MouseButton::Middle, false) => MOUSEEVENTF_MIDDLEUP,
                };
                Some(INPUT {
                    r#type: INPUT_MOUSE,
                    Anonymous: INPUT_0 {
                        mi: MOUSEINPUT {
                            dx: 0,
                            dy: 0,
                            mouseData: 0,
                            dwFlags: flags,
                            time: 0,
                            dwExtraInfo: extra_info,
                        },
                    },
                })
            }
            PlannedWinInput::MouseWheel {
                delta,
                horizontal,
                extra_info,
            } => Some(INPUT {
                r#type: INPUT_MOUSE,
                Anonymous: INPUT_0 {
                    mi: MOUSEINPUT {
                        dx: 0,
                        dy: 0,
                        mouseData: delta as u32,
                        dwFlags: if horizontal {
                            MOUSEEVENTF_HWHEEL
                        } else {
                            MOUSEEVENTF_WHEEL
                        },
                        time: 0,
                        dwExtraInfo: extra_info,
                    },
                },
            }),
            PlannedWinInput::KeyVk {
                vk,
                down,
                extended,
                extra_info,
            } => {
                let mut flags = KEYBD_EVENT_FLAGS(0);
                if extended {
                    flags |= KEYEVENTF_EXTENDEDKEY;
                }
                if !down {
                    flags |= KEYEVENTF_KEYUP;
                }
                Some(INPUT {
                    r#type: INPUT_KEYBOARD,
                    Anonymous: INPUT_0 {
                        ki: KEYBDINPUT {
                            wVk: VIRTUAL_KEY(vk),
                            wScan: 0,
                            dwFlags: flags,
                            time: 0,
                            dwExtraInfo: extra_info,
                        },
                    },
                })
            }
            PlannedWinInput::KeyUnicode {
                utf16_unit,
                down,
                extra_info,
            } => {
                let mut flags = KEYEVENTF_UNICODE;
                if !down {
                    flags |= KEYEVENTF_KEYUP;
                }
                Some(INPUT {
                    r#type: INPUT_KEYBOARD,
                    Anonymous: INPUT_0 {
                        ki: KEYBDINPUT {
                            wVk: VIRTUAL_KEY(0),
                            wScan: utf16_unit,
                            dwFlags: flags,
                            time: 0,
                            dwExtraInfo: extra_info,
                        },
                    },
                })
            }
            PlannedWinInput::WindowMessage { .. } | PlannedWinInput::Sleep { .. } => None,
        }
    }

    /// Enumerates visible, non-minimized top-level windows belonging to `pid`
    /// in z-order (front-to-back).
    pub fn enumerate_on_screen_windows_for_pid(pid: u32) -> Vec<TargetWindowRect> {
        struct Collector {
            pid: u32,
            rects: Vec<TargetWindowRect>,
        }

        unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
            // SAFETY: `lparam` points to a live `Collector` for the duration of `EnumWindows`.
            let collector = unsafe { &mut *(lparam.0 as *mut Collector) };
            let mut win_pid = 0u32;
            // SAFETY: `GetWindowThreadProcessId` accepts any HWND and writes into `win_pid`.
            unsafe {
                GetWindowThreadProcessId(hwnd, Some(&mut win_pid));
            }
            if win_pid != collector.pid {
                return BOOL(1);
            }
            // SAFETY: Win32 window state queries are read-only.
            if !unsafe { IsWindowVisible(hwnd).as_bool() } || unsafe { IsIconic(hwnd).as_bool() } {
                return BOOL(1);
            }
            let mut rect = RECT::default();
            // SAFETY: `GetWindowRect` populates `rect` when it returns `Ok`.
            if unsafe { GetWindowRect(hwnd, &mut rect) }.is_ok()
                && rect.right > rect.left
                && rect.bottom > rect.top
            {
                collector.rects.push(TargetWindowRect {
                    hwnd: hwnd.0 as isize,
                    pid: win_pid,
                    left: rect.left,
                    top: rect.top,
                    right: rect.right,
                    bottom: rect.bottom,
                });
            }
            BOOL(1)
        }

        let mut collector = Collector {
            pid,
            rects: Vec::new(),
        };
        // SAFETY: `enum_proc` does not unwind and `collector` outlives the call.
        let _ = unsafe {
            EnumWindows(
                Some(enum_proc),
                LPARAM(&mut collector as *mut Collector as isize),
            )
        };
        collector.rects
    }

    fn dispatch_win32_inputs(inputs: &[INPUT]) -> Result<(), PostError> {
        if inputs.is_empty() {
            return Ok(());
        }
        // SAFETY: `inputs` is a valid contiguous slice of Win32 `INPUT` structs.
        let sent = unsafe { SendInput(inputs, size_of::<INPUT>() as i32) } as usize;
        if sent == inputs.len() {
            Ok(())
        } else if sent == 0 {
            Err(PostError::NoPostAccess)
        } else {
            Err(PostError::SendFailed {
                expected: inputs.len(),
                sent,
                detail: "partial SendInput delivery (possible UIPI boundary)".into(),
            })
        }
    }

    /// Live Windows `SendInput` + `PostMessageW` delivery sink.
    #[derive(Debug, Default, Clone, Copy)]
    pub struct LiveWin32Sink;

    impl WinInputSink for LiveWin32Sink {
        fn cursor_pos(&self) -> (f64, f64) {
            let mut pt = POINT::default();
            // SAFETY: `GetCursorPos` writes to the provided `POINT`.
            if unsafe { GetCursorPos(&mut pt) }.is_ok() {
                (f64::from(pt.x), f64::from(pt.y))
            } else {
                (0.0, 0.0)
            }
        }

        fn desktop_bounds(&self) -> DesktopBounds {
            // SAFETY: `GetSystemMetrics` is a stateless Win32 query.
            unsafe {
                DesktopBounds {
                    left: GetSystemMetrics(SM_XVIRTUALSCREEN),
                    top: GetSystemMetrics(SM_YVIRTUALSCREEN),
                    width: GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1),
                    height: GetSystemMetrics(SM_CYVIRTUALSCREEN).max(1),
                }
            }
        }

        fn find_window_for_pid(&self, pid: u32, point: (f64, f64)) -> Option<isize> {
            struct SearchState {
                pid: u32,
                point: (f64, f64),
                hit: Option<isize>,
                fallback: Option<isize>,
            }

            unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
                // SAFETY: `lparam` points to a live `SearchState` for the duration of `EnumWindows`.
                let state = unsafe { &mut *(lparam.0 as *mut SearchState) };
                let raw_hwnd = hwnd.0 as isize;
                if raw_hwnd == 0 {
                    return BOOL(1);
                }
                let mut win_pid = 0u32;
                // SAFETY: `GetWindowThreadProcessId` accepts any HWND and writes into `win_pid`.
                unsafe {
                    GetWindowThreadProcessId(hwnd, Some(&mut win_pid));
                }
                if win_pid != state.pid {
                    return BOOL(1);
                }
                // SAFETY: Win32 window state queries are read-only.
                if !unsafe { IsWindowVisible(hwnd).as_bool() }
                    || unsafe { IsIconic(hwnd).as_bool() }
                {
                    return BOOL(1);
                }
                let mut rect = RECT::default();
                // SAFETY: `GetWindowRect` populates `rect` when it returns `Ok`.
                if unsafe { GetWindowRect(hwnd, &mut rect) }.is_ok()
                    && rect.right > rect.left
                    && rect.bottom > rect.top
                {
                    let candidate = TargetWindowRect {
                        hwnd: raw_hwnd,
                        pid: win_pid,
                        left: rect.left,
                        top: rect.top,
                        right: rect.right,
                        bottom: rect.bottom,
                    };
                    if candidate.contains(state.point.0, state.point.1) {
                        state.hit = Some(raw_hwnd);
                        return BOOL(0);
                    }
                    if state.fallback.is_none() {
                        state.fallback = Some(raw_hwnd);
                    }
                }
                BOOL(1)
            }

            let mut state = SearchState {
                pid,
                point,
                hit: None,
                fallback: None,
            };
            // SAFETY: `enum_proc` does not unwind and `state` outlives the call.
            let _ = unsafe {
                EnumWindows(
                    Some(enum_proc),
                    LPARAM(&mut state as *mut SearchState as isize),
                )
            };
            state.hit.or(state.fallback)
        }

        fn screen_to_client(&self, hwnd: isize, x: i32, y: i32) -> (i32, i32) {
            let mut pt = POINT { x, y };
            let h = HWND(hwnd as *mut c_void);
            // SAFETY: `ScreenToClient` safely fails on invalid HWND leaving `pt` valid.
            let _ = unsafe { ScreenToClient(h, &mut pt) };
            (pt.x, pt.y)
        }

        fn send_inputs(&self, packets: &[PlannedWinInput]) -> Result<(), PostError> {
            match packets {
                [] => Ok(()),
                [p0] => match to_win32_input(p0) {
                    Some(i0) => dispatch_win32_inputs(&[i0]),
                    None => Ok(()),
                },
                [p0, p1] => match (to_win32_input(p0), to_win32_input(p1)) {
                    (Some(i0), Some(i1)) => dispatch_win32_inputs(&[i0, i1]),
                    (Some(i0), None) => dispatch_win32_inputs(&[i0]),
                    (None, Some(i1)) => dispatch_win32_inputs(&[i1]),
                    (None, None) => Ok(()),
                },
                _ => {
                    let mut inputs = Vec::with_capacity(packets.len());
                    inputs.extend(packets.iter().filter_map(to_win32_input));
                    dispatch_win32_inputs(&inputs)
                }
            }
        }

        fn post_window_message(
            &self,
            hwnd: isize,
            msg: u32,
            wparam: usize,
            lparam: isize,
            _extra_info: usize,
        ) -> Result<(), PostError> {
            let h = HWND(hwnd as *mut c_void);
            // SAFETY: `PostMessageW` asynchronously posts to the target queue.
            unsafe { PostMessageW(Some(h), msg, WPARAM(wparam), LPARAM(lparam)) }.map_err(|e| {
                PostError::SendFailed {
                    expected: 1,
                    sent: 0,
                    detail: format!("PostMessageW({msg:#x}) failed: {e}"),
                }
            })
        }

        fn sleep_ms(&self, ms: u32) {
            std::thread::sleep(Duration::from_millis(u64::from(ms)));
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    #[derive(Debug, Default)]
    struct MockSinkState {
        cursor: (f64, f64),
        bounds: DesktopBounds,
        windows: Vec<TargetWindowRect>,
        client_offset: (i32, i32),
        sent_batches: Vec<Vec<PlannedWinInput>>,
        posted_messages: Vec<(isize, u32, usize, isize, usize)>,
        sleeps: Vec<u32>,
        fail_send: Option<PostError>,
        observed_posting_during_send: Vec<bool>,
    }

    struct MockWinSink {
        state: Arc<Mutex<MockSinkState>>,
        injected: Option<Arc<InjectedInput>>,
    }

    impl MockWinSink {
        fn new(injected: Option<Arc<InjectedInput>>) -> (Self, Arc<Mutex<MockSinkState>>) {
            let state = Arc::new(Mutex::new(MockSinkState {
                cursor: (500.0, 400.0),
                bounds: DesktopBounds {
                    left: 0,
                    top: 0,
                    width: 1920,
                    height: 1080,
                },
                ..Default::default()
            }));
            (
                Self {
                    state: Arc::clone(&state),
                    injected,
                },
                state,
            )
        }
    }

    impl WinInputSink for MockWinSink {
        fn cursor_pos(&self) -> (f64, f64) {
            self.state.lock().unwrap().cursor
        }

        fn desktop_bounds(&self) -> DesktopBounds {
            self.state.lock().unwrap().bounds
        }

        fn find_window_for_pid(&self, pid: u32, point: (f64, f64)) -> Option<isize> {
            let s = self.state.lock().unwrap();
            select_window_for_pid(&s.windows, pid, point)
        }

        fn screen_to_client(&self, _hwnd: isize, x: i32, y: i32) -> (i32, i32) {
            let off = self.state.lock().unwrap().client_offset;
            (x - off.0, y - off.1)
        }

        fn send_inputs(&self, packets: &[PlannedWinInput]) -> Result<(), PostError> {
            let mut s = self.state.lock().unwrap();
            if let Some(ref tracker) = self.injected {
                s.observed_posting_during_send.push(tracker.is_posting());
            }
            if let Some(err) = s.fail_send.clone() {
                return Err(err);
            }
            s.sent_batches.push(packets.to_vec());
            Ok(())
        }

        fn post_window_message(
            &self,
            hwnd: isize,
            msg: u32,
            wparam: usize,
            lparam: isize,
            extra_info: usize,
        ) -> Result<(), PostError> {
            let mut s = self.state.lock().unwrap();
            if let Some(ref tracker) = self.injected {
                s.observed_posting_during_send.push(tracker.is_posting());
            }
            s.posted_messages
                .push((hwnd, msg, wparam, lparam, extra_info));
            Ok(())
        }

        fn sleep_ms(&self, ms: u32) {
            self.state.lock().unwrap().sleeps.push(ms);
        }
    }

    fn clock_box(initial: f64) -> (Arc<AtomicU64>, impl Fn() -> f64 + Send + Sync + 'static) {
        let bits = Arc::new(AtomicU64::new(initial.to_bits()));
        let reader = Arc::clone(&bits);
        (bits, move || f64::from_bits(reader.load(Ordering::SeqCst)))
    }

    fn set_clock(bits: &AtomicU64, value: f64) {
        bits.store(value.to_bits(), Ordering::SeqCst);
    }

    // ---- Tag & marker tests ----

    #[test]
    fn recognizes_skystrike_and_freefall_tags_and_rejects_others() {
        assert!(is_our_extra_info(SKYSTRIKE_EVENT_TAG));
        assert!(is_our_extra_info(FREEFALL_EVENT_TAG));
        assert!(!is_our_extra_info(0));
        assert!(!is_our_extra_info(0xDEAD_BEEF));
    }

    #[test]
    fn physical_hardware_event_never_counts_as_ours_even_with_spoofed_tag() {
        assert!(is_our_injected_event(true, SKYSTRIKE_EVENT_TAG));
        assert!(is_our_injected_event(true, FREEFALL_EVENT_TAG));
        assert!(!is_our_injected_event(false, SKYSTRIKE_EVENT_TAG));
        assert!(!is_our_injected_event(false, FREEFALL_EVENT_TAG));
        assert!(!is_our_injected_event(true, 0));

        assert_eq!(sanitize_extra_info(false, SKYSTRIKE_EVENT_TAG), 0);
        assert_eq!(sanitize_extra_info(false, FREEFALL_EVENT_TAG), 0);
        assert_eq!(
            sanitize_extra_info(true, SKYSTRIKE_EVENT_TAG),
            SKYSTRIKE_EVENT_TAG
        );
        assert_eq!(sanitize_extra_info(false, 0x1234), 0x1234);
    }

    // ---- InjectedInput timing & grace window tests (mirrors ConfirmPillTests.swift) ----

    #[test]
    fn injected_input_marks_nested_spans_and_grace_window() {
        let (t, clk) = clock_box(50.0);
        let tracker = InjectedInput::with_clock(clk);
        assert!(!tracker.is_posting());
        assert_eq!(tracker.active_count(), 0);

        tracker.begin();
        assert!(tracker.is_posting());
        assert_eq!(tracker.active_count(), 1);

        tracker.begin();
        assert_eq!(tracker.active_count(), 2);
        tracker.end();
        assert!(tracker.is_posting(), "outer span is still active");
        assert_eq!(tracker.active_count(), 1);

        tracker.end();
        assert_eq!(tracker.active_count(), 0);
        assert!(tracker.is_posting(), "grace window active immediately");

        set_clock(&t, 50.0 + InjectedInput::GRACE_SECS / 2.0);
        assert!(tracker.is_posting(), "events still in flight");

        set_clock(&t, 50.0 + InjectedInput::GRACE_SECS);
        assert!(!tracker.is_posting(), "grace window elapsed");
    }

    #[test]
    fn injected_input_extra_end_saturates_at_zero() {
        let (_t, clk) = clock_box(10.0);
        let tracker = InjectedInput::with_clock(clk);
        tracker.end();
        assert_eq!(tracker.active_count(), 0);
        assert!(tracker.is_posting());
        tracker.reset();
        assert!(!tracker.is_posting());
    }

    #[test]
    fn injected_scope_releases_on_drop_and_starts_grace() {
        let (t, clk) = clock_box(100.0);
        let tracker = InjectedInput::with_clock(clk);
        {
            let _guard = tracker.scope();
            assert_eq!(tracker.active_count(), 1);
            assert!(tracker.is_posting());
        }
        assert_eq!(tracker.active_count(), 0);
        assert!(tracker.is_posting());
        set_clock(&t, 100.4);
        assert!(!tracker.is_posting());
    }

    #[test]
    fn our_tag_is_recognised_and_own_window_drops_guarded_events() {
        let tagged_key = TaggedInputEvent::keyboard(true, 0x0D, SKYSTRIKE_EVENT_TAG, Some(true));
        let legacy_key = TaggedInputEvent::keyboard(true, 0x0D, FREEFALL_EVENT_TAG, Some(true));
        let plain_key = TaggedInputEvent::keyboard(true, 0x0D, 0, Some(false));
        let spoofed_physical =
            TaggedInputEvent::keyboard(true, 0x0D, SKYSTRIKE_EVENT_TAG, Some(false));

        assert!(InjectedInput::is_ours(Some(&tagged_key)));
        assert!(InjectedInput::is_ours(Some(&legacy_key)));
        assert!(!InjectedInput::is_ours(Some(&plain_key)));
        assert!(!InjectedInput::is_ours(Some(&spoofed_physical)));
        assert!(!InjectedInput::is_ours(None));

        // Own-window drops guarded key/button events only when tagged as ours.
        for msg in [
            WinInputMessage::KeyDown,
            WinInputMessage::KeyUp,
            WinInputMessage::ModifierChanged,
            WinInputMessage::LeftMouseDown,
            WinInputMessage::LeftMouseUp,
            WinInputMessage::RightMouseDown,
            WinInputMessage::RightMouseUp,
            WinInputMessage::MiddleMouseDown,
            WinInputMessage::MiddleMouseUp,
            WinInputMessage::OtherMouseDown,
            WinInputMessage::OtherMouseUp,
        ] {
            assert!(
                InjectedInput::drops_at_own_window(msg, Some(&tagged_key)),
                "expected own-window drop for {msg:?}"
            );
            assert!(
                !InjectedInput::drops_at_own_window(msg, Some(&plain_key)),
                "user {msg:?} must pass through"
            );
        }

        // Non-guarded messages (mouse move, wheel, unknown) are not dropped by drops_at_own_window.
        for msg in [
            WinInputMessage::MouseMove,
            WinInputMessage::MouseWheel,
            WinInputMessage::Other(0x000F),
        ] {
            assert!(!InjectedInput::drops_at_own_window(msg, Some(&tagged_key)));
        }

        // WndProc convenience path.
        assert!(InjectedInput::drops_wm_at_own_window(
            WM_LBUTTONDOWN,
            SKYSTRIKE_EVENT_TAG
        ));
        assert!(InjectedInput::drops_wm_at_own_window(
            WM_KEYDOWN,
            FREEFALL_EVENT_TAG
        ));
        assert!(!InjectedInput::drops_wm_at_own_window(WM_LBUTTONDOWN, 0));
        assert!(!InjectedInput::drops_wm_at_own_window(
            WM_MOUSEMOVE,
            SKYSTRIKE_EVENT_TAG
        ));
    }

    #[test]
    fn confirmation_blocker_reports_tag_or_posting_window_reason() {
        let (t, clk) = clock_box(10.0);
        let tracker = InjectedInput::with_clock(clk);
        let tagged = TaggedInputEvent::from_wndproc(WM_LBUTTONDOWN, SKYSTRIKE_EVENT_TAG);
        let user = TaggedInputEvent::from_wndproc(WM_LBUTTONDOWN, 0);

        assert_eq!(tracker.injected_reason(Some(&user)), None);
        assert!(!tracker.should_block_confirmation(Some(&user)));

        assert_eq!(
            tracker.injected_reason(Some(&tagged)),
            Some("the event was posted by SkyStrike")
        );
        assert!(tracker.should_block_confirmation(Some(&tagged)));

        tracker.begin();
        assert_eq!(
            tracker.injected_reason(Some(&user)),
            Some("SkyStrike was posting input")
        );
        tracker.end();
        assert_eq!(
            tracker.injected_reason(Some(&user)),
            Some("SkyStrike was posting input")
        );
        set_clock(&t, 10.5);
        assert_eq!(tracker.injected_reason(Some(&user)), None);
    }

    // ---- BackgroundReturnTests.swift parity ----

    #[test]
    fn background_key_character_matches_freefall_rules() {
        assert_eq!(
            background_key_character("return", 0, PostTarget::Process(42)),
            Some(0x000D)
        );
        assert_eq!(
            background_key_character("tab", 0, PostTarget::Process(42)),
            Some(0x0009)
        );
        assert_eq!(
            background_key_character("return", 0, PostTarget::Window(0x1234)),
            Some(0x000D)
        );
        // Drive mode (System) leaves keys alone.
        assert_eq!(
            background_key_character("return", 0, PostTarget::System),
            None
        );
        assert_eq!(background_key_character("tab", 0, PostTarget::System), None);
        // Modified or other keys get no character.
        assert_eq!(
            background_key_character("return", 0x0002_0000, PostTarget::Process(42)),
            None
        );
        assert_eq!(
            background_key_character("escape", 0, PostTarget::Process(42)),
            None
        );
        assert_eq!(
            background_key_character("a", 0, PostTarget::Process(42)),
            None
        );
    }

    // ---- Access preflight & window selection ----

    #[test]
    fn ensure_post_access_short_circuits_when_preflight_succeeds() {
        let requested = AtomicBool::new(false);
        let ok = ensure_post_access(
            || true,
            || {
                requested.store(true, Ordering::SeqCst);
                false
            },
        );
        assert!(ok);
        assert!(!requested.load(Ordering::SeqCst));

        let ok2 = ensure_post_access(
            || false,
            || {
                requested.store(true, Ordering::SeqCst);
                true
            },
        );
        assert!(ok2);
        assert!(requested.load(Ordering::SeqCst));
    }

    #[test]
    fn select_window_for_pid_prefers_hit_then_frontmost_fallback() {
        let windows = vec![
            TargetWindowRect {
                hwnd: 100,
                pid: 99,
                left: 0,
                top: 0,
                right: 800,
                bottom: 600,
            },
            TargetWindowRect {
                hwnd: 201,
                pid: 42,
                left: 0,
                top: 0,
                right: 300,
                bottom: 300,
            },
            TargetWindowRect {
                hwnd: 202,
                pid: 42,
                left: 400,
                top: 0,
                right: 900,
                bottom: 500,
            },
        ];
        // Point hits second window of pid 42.
        assert_eq!(
            select_window_for_pid(&windows, 42, (500.0, 250.0)),
            Some(202)
        );
        // Point misses all windows of pid 42 -> falls back to frontmost normal window (201).
        assert_eq!(
            select_window_for_pid(&windows, 42, (1200.0, 1200.0)),
            Some(201)
        );
        // Unknown pid -> None.
        assert_eq!(select_window_for_pid(&windows, 777, (10.0, 10.0)), None);
    }

    // ---- RecordingPoster ----

    #[test]
    fn recording_poster_captures_and_clears_events() {
        let poster = RecordingPoster::new();
        assert!(poster.is_empty());
        let ev = OsEvent::mouse_down(Some(10.0), Some(20.0), MouseButton::Left, 1, 0);
        poster.post(&ev, PostTarget::System).unwrap();
        assert_eq!(poster.len(), 1);
        assert_eq!(poster.log(), vec![(ev, PostTarget::System)]);
        poster.clear();
        assert!(poster.is_empty());
    }

    // ---- Win32EventPoster end-to-end tagged packet tests ----

    #[test]
    fn system_click_tags_every_packet_and_brackets_injected_window() {
        let (t, clk) = clock_box(20.0);
        let injected = Arc::new(InjectedInput::with_clock(clk));
        let (sink, sink_state) = MockWinSink::new(Some(Arc::clone(&injected)));
        let poster =
            Win32EventPoster::with_sink(Box::new(sink), Arc::clone(&injected), SKYSTRIKE_EVENT_TAG);

        assert!(!injected.is_posting());
        poster
            .post(
                &OsEvent::mouse_down(Some(960.0), Some(540.0), MouseButton::Left, 1, 0),
                PostTarget::System,
            )
            .unwrap();
        poster
            .post(
                &OsEvent::mouse_up(None, None, MouseButton::Left, 1, 0),
                PostTarget::System,
            )
            .unwrap();

        // Still inside grace window immediately after posting.
        assert!(injected.is_posting());
        assert_eq!(injected.active_count(), 0);
        set_clock(&t, 20.5);
        assert!(!injected.is_posting());

        // Last point updated for System target.
        assert_eq!(poster.last_point(PostTarget::System), Some((960.0, 540.0)));

        let s = sink_state.lock().unwrap();
        assert_eq!(s.observed_posting_during_send, vec![true, true]);
        assert_eq!(s.sent_batches.len(), 2);
        // Batch 1: move + down, both tagged with SKYSTRIKE_EVENT_TAG.
        assert_eq!(s.sent_batches[0].len(), 2);
        assert!(
            s.sent_batches[0]
                .iter()
                .all(PlannedWinInput::is_tagged_as_ours)
        );
        assert_eq!(
            s.sent_batches[0][1],
            PlannedWinInput::MouseButton {
                button: MouseButton::Left,
                down: true,
                extra_info: SKYSTRIKE_EVENT_TAG,
            }
        );
        // Batch 2: up without coordinates emits only tagged button-up.
        assert_eq!(
            s.sent_batches[1],
            vec![PlannedWinInput::MouseButton {
                button: MouseButton::Left,
                down: false,
                extra_info: SKYSTRIKE_EVENT_TAG,
            }]
        );
    }

    #[test]
    fn key_down_and_up_track_strokes_and_tag_extended_keys() {
        let injected = Arc::new(InjectedInput::new());
        let (sink, sink_state) = MockWinSink::new(Some(Arc::clone(&injected)));
        let poster = Win32EventPoster::with_sink(Box::new(sink), injected, SKYSTRIKE_EVENT_TAG);

        poster
            .post(&OsEvent::key_down("right", 0), PostTarget::System)
            .unwrap();
        assert_eq!(poster.down_strokes_len(), 1);
        poster
            .post(&OsEvent::key_up("right", 0), PostTarget::System)
            .unwrap();
        assert_eq!(poster.down_strokes_len(), 0);

        let s = sink_state.lock().unwrap();
        assert_eq!(
            s.sent_batches[0],
            vec![PlannedWinInput::KeyVk {
                vk: 0x27,
                down: true,
                extended: true,
                extra_info: SKYSTRIKE_EVENT_TAG,
            }]
        );
        assert_eq!(
            s.sent_batches[1],
            vec![PlannedWinInput::KeyVk {
                vk: 0x27,
                down: false,
                extended: true,
                extra_info: SKYSTRIKE_EVENT_TAG,
            }]
        );
    }

    #[test]
    fn unknown_key_returns_create_failed_and_still_ends_injected_scope() {
        let (t, clk) = clock_box(5.0);
        let injected = Arc::new(InjectedInput::with_clock(clk));
        let (sink, _sink_state) = MockWinSink::new(Some(Arc::clone(&injected)));
        let poster =
            Win32EventPoster::with_sink(Box::new(sink), Arc::clone(&injected), SKYSTRIKE_EVENT_TAG);

        let err = poster
            .post(&OsEvent::key_down("not_a_real_key", 0), PostTarget::System)
            .unwrap_err();
        assert_eq!(err, PostError::CreateFailed("key_down".into()));
        assert_eq!(injected.active_count(), 0);
        set_clock(&t, 6.0);
        assert!(!injected.is_posting());
    }

    #[test]
    fn unicode_posts_tagged_utf16_pairs_including_surrogates() {
        let injected = Arc::new(InjectedInput::new());
        let (sink, sink_state) = MockWinSink::new(None);
        let poster = Win32EventPoster::with_sink(Box::new(sink), injected, SKYSTRIKE_EVENT_TAG);

        // "A🚀" -> 1 BMP unit + 2 surrogate UTF-16 units = 3 units -> 6 packets.
        poster
            .post(&OsEvent::unicode("A🚀", 0), PostTarget::System)
            .unwrap();
        let s = sink_state.lock().unwrap();
        assert_eq!(s.sent_batches.len(), 1);
        assert_eq!(s.sent_batches[0].len(), 6);
        assert!(
            s.sent_batches[0]
                .iter()
                .all(|p| p.extra_info() == Some(SKYSTRIKE_EVENT_TAG))
        );
        assert_eq!(
            s.sent_batches[0][0],
            PlannedWinInput::KeyUnicode {
                utf16_unit: 'A' as u16,
                down: true,
                extra_info: SKYSTRIKE_EVENT_TAG,
            }
        );
        assert_eq!(
            s.sent_batches[0][1],
            PlannedWinInput::KeyUnicode {
                utf16_unit: 'A' as u16,
                down: false,
                extra_info: SKYSTRIKE_EVENT_TAG,
            }
        );
    }

    #[test]
    fn background_process_posts_return_char_and_client_mouse_coords() {
        let injected = Arc::new(InjectedInput::new());
        let (sink, sink_state) = MockWinSink::new(None);
        {
            let mut s = sink_state.lock().unwrap();
            s.client_offset = (100, 50);
            s.windows.push(TargetWindowRect {
                hwnd: 0xBEEF,
                pid: 42,
                left: 100,
                top: 50,
                right: 900,
                bottom: 650,
            });
        }
        let poster = Win32EventPoster::with_sink(Box::new(sink), injected, SKYSTRIKE_EVENT_TAG);

        poster
            .post(
                &OsEvent::mouse_down(Some(250.0), Some(150.0), MouseButton::Right, 1, 0),
                PostTarget::Process(42),
            )
            .unwrap();
        poster
            .post(&OsEvent::key_down("return", 0), PostTarget::Process(42))
            .unwrap();

        let s = sink_state.lock().unwrap();
        // Mouse click delivered to resolved HWND in client coordinates (150, 100)
        // without touching global SendInput.
        assert!(s.sent_batches.is_empty());
        assert_eq!(s.posted_messages.len(), 3);
        assert_eq!(
            s.posted_messages[0],
            (
                0xBEEF,
                WM_RBUTTONDOWN,
                MK_RBUTTON,
                pack_point_lparam(150, 100),
                SKYSTRIKE_EVENT_TAG,
            )
        );
        // Unmodified Return in background mode sends WM_KEYDOWN + WM_CHAR(0x000D).
        assert_eq!(s.posted_messages[1].1, WM_KEYDOWN);
        assert_eq!(s.posted_messages[1].2, 0x0D);
        assert_eq!(s.posted_messages[2].1, WM_CHAR);
        assert_eq!(s.posted_messages[2].2, 0x000D);
    }

    #[test]
    fn scroll_and_sleep_events_deliver_expected_deltas_and_delays() {
        let injected = Arc::new(InjectedInput::new());
        let (sink, sink_state) = MockWinSink::new(None);
        let poster = Win32EventPoster::with_sink(Box::new(sink), injected, SKYSTRIKE_EVENT_TAG);

        poster
            .post(
                &OsEvent::scroll(Some(100.0), Some(200.0), -2, 3, 0),
                PostTarget::System,
            )
            .unwrap();
        poster
            .post(&OsEvent::sleep(25), PostTarget::System)
            .unwrap();

        let s = sink_state.lock().unwrap();
        assert_eq!(s.sleeps, vec![25]);
        assert_eq!(s.sent_batches.len(), 1);
        assert_eq!(s.sent_batches[0].len(), 3);
        assert_eq!(
            s.sent_batches[0][1],
            PlannedWinInput::MouseWheel {
                delta: 3 * WHEEL_DELTA,
                horizontal: false,
                extra_info: SKYSTRIKE_EVENT_TAG,
            }
        );
        assert_eq!(
            s.sent_batches[0][2],
            PlannedWinInput::MouseWheel {
                delta: -2 * WHEEL_DELTA,
                horizontal: true,
                extra_info: SKYSTRIKE_EVENT_TAG,
            }
        );
    }

    #[cfg(windows)]
    #[test]
    fn win32_input_conversion_stamps_dw_extra_info_on_every_variant() {
        use windows::Win32::UI::Input::KeyboardAndMouse::{INPUT_KEYBOARD, INPUT_MOUSE};

        let move_in = win_impl::to_win32_input(&PlannedWinInput::MouseMoveAbs {
            dx: 1234,
            dy: 5678,
            extra_info: SKYSTRIKE_EVENT_TAG,
        })
        .unwrap();
        assert_eq!(move_in.r#type, INPUT_MOUSE);
        // SAFETY: `r#type == INPUT_MOUSE` guarantees the `mi` union arm is active.
        assert_eq!(
            unsafe { move_in.Anonymous.mi.dwExtraInfo },
            SKYSTRIKE_EVENT_TAG
        );

        let key_in = win_impl::to_win32_input(&PlannedWinInput::KeyVk {
            vk: 0x0D,
            down: true,
            extended: false,
            extra_info: SKYSTRIKE_EVENT_TAG,
        })
        .unwrap();
        assert_eq!(key_in.r#type, INPUT_KEYBOARD);
        // SAFETY: `r#type == INPUT_KEYBOARD` guarantees the `ki` union arm is active.
        assert_eq!(
            unsafe { key_in.Anonymous.ki.dwExtraInfo },
            SKYSTRIKE_EVENT_TAG
        );

        let uni_in = win_impl::to_win32_input(&PlannedWinInput::KeyUnicode {
            utf16_unit: 'Z' as u16,
            down: false,
            extra_info: FREEFALL_EVENT_TAG,
        })
        .unwrap();
        assert_eq!(uni_in.r#type, INPUT_KEYBOARD);
        // SAFETY: `r#type == INPUT_KEYBOARD` guarantees the `ki` union arm is active.
        assert_eq!(
            unsafe { uni_in.Anonymous.ki.dwExtraInfo },
            FREEFALL_EVENT_TAG
        );
        assert_eq!(unsafe { uni_in.Anonymous.ki.wScan }, 'Z' as u16);

        assert!(win_impl::to_win32_input(&PlannedWinInput::Sleep { ms: 10 }).is_none());
    }
}
