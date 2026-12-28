//! Windows input dispatcher combining Freefall's `win/input.rs` (Background + Drive
//! `WinInput` with UIA password-field fail-closed guards, UIA readback verification,
//! and held-key tracking) and `act/windows.py` (`WindowsSendInputBackend` direct
//! `SendInput` event injection with DPI awareness, virtual-desktop normalization,
//! per-character Unicode pacing, and UIPI error detection).
//!
//! - **Background mode**: Window messages posted to the bound target only (the
//!   window under the point, or the target's focused/resolved key window), checked
//!   against the target's PID and process creation time; the pointer never moves.
//! - **Drive mode**: `SendInput` records tagged with [`ff_win_keys::EXTRA_INFO`] in
//!   `dwExtraInfo`, refused while the user holds a modifier (keys the agent holds
//!   aside), kept on the target's window in Private mode; held keys/buttons are
//!   tracked and released cleanly via [`InputBackend::release_all`] or
//!   [`InputBackend::let_go`].
//! - **Direct `SendInput` backend (`act/windows.py`)**: [`WindowsSendInputBackend`]
//!   and pure [`compile_os_event`] translate [`OsEvent`] directly into tagged
//!   `SendInput` steps with 15 ms per-character Unicode pacing and 4 ms tail
//!   settle.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::ff_win_background;
use crate::ff_win_hooks::MonitorContext;
use crate::ff_win_keys::{
    self, Held, HeldLayout, KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE,
    MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_HWHEEL, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL, PlannedEvent, Record,
    VK_RETURN, VK_TAB, VirtualScreen, WHEEL_DELTA,
};
use crate::ff_win_winlist::{self, TargetBinding};

/// Maximum UIA ancestor chain depth walked when verifying a control is not
/// inside a password field (fails closed beyond this depth).
pub const MAX_ANCESTOR_DEPTH: usize = 40;

/// UIA connection and transaction timeout (ms) for this client's own COM calls.
pub const UIA_TIMEOUT_MS: u32 = 2_000;

/// How long after a Start-key line the next typing batch may still see Start
/// come forward (`TypingWatch::after_start_key`).
pub const START_KEY_FRESH: Duration = Duration::from_secs(5);

/// Pause between typed characters in seconds (`act/windows.py::TYPE_GAP_S`).
///
/// One `SendInput` burst of `KEYEVENTF_UNICODE` records can drop or repeat
/// characters in Windows 11 Notepad (`RichEditD2DPT`); sending one character
/// per call 15 ms apart preserves ordering.
pub const TYPE_GAP_S: f64 = 0.015;

/// Pause between typed characters in milliseconds (`15 ms`).
pub const TYPE_GAP_MS: u64 = 15;

/// Post-type settle delay in milliseconds (`4 ms`, matching `act/windows.py`).
pub const TYPE_TAIL_SETTLE_MS: u64 = 4;

/// Longest `type` line accepted by [`WindowsSendInputBackend`] (`1,000` chars).
pub const MAX_TYPE_CHARS: usize = 1_000;

/// Virtual-key codes requiring `KEYEVENTF_EXTENDEDKEY` in `act/windows.py`.
///
/// Includes navigation keys, Insert/Delete, NumLock/PrintScreen/ScrollLock,
/// Windows keys, and right-side Control/Alt.
pub const SENDINPUT_EXTENDED_VKS: [u16; 17] = [
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2C, 0x2D, 0x2E, 0x5B, 0x5C, 0x90, 0x91, 0xA3,
    0xA5,
];

/// Execution mode for [`InputBackend::post`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputMode {
    Background,
    Drive,
    DryRun,
    Guide,
}

/// Abstract input backend matching Freefall's `backend::Input` trait.
pub trait InputBackend {
    /// Backend identifier (e.g. `"win32"`).
    fn name(&self) -> &'static str;

    /// Dispatches a batch of planned input events in `mode`, optionally bound
    /// to `target`.
    fn post(
        &mut self,
        events: &[PlannedEvent],
        mode: InputMode,
        target: Option<TargetBinding>,
    ) -> Result<&'static str, String>;

    /// Names of all keys and mouse buttons currently held down by the agent.
    fn held(&self) -> Vec<String>;

    /// Releases all held keys and buttons cleanly.
    fn release_all(&mut self) -> Result<Vec<String>, String>;

    /// Emergency-stop release: moves pointer back to drag origin before
    /// releasing held buttons/keys.
    fn let_go(&mut self) -> Result<Vec<String>, String>;
}

/// Virtual-screen pixel coordinate -> `SendInput` `MOUSEEVENTF_ABSOLUTE`
/// `0..=65535` coordinate (`act/windows.py::normalize_absolute`).
pub fn normalize_absolute(
    x: f64,
    y: f64,
    left: i32,
    top: i32,
    width: i32,
    height: i32,
) -> (i32, i32) {
    fn axis(value: f64, origin: i32, span: i32) -> i32 {
        if span <= 1 {
            return 0;
        }
        let scaled = ((value - f64::from(origin)) * 65535.0 / f64::from(span - 1)).round() as i64;
        scaled.clamp(0, 65535) as i32
    }

    (axis(x, left, width), axis(y, top, height))
}

/// Canonical key name from `act/windows.py::VK_NAMES` -> Windows virtual-key code.
pub fn act_virtual_key(key: Option<&str>) -> Result<u16, String> {
    let raw = key.unwrap_or("");
    if raw.len() == 1 {
        let b = raw.as_bytes()[0];
        if b.is_ascii_lowercase() {
            return Ok(u16::from(b.to_ascii_uppercase()));
        }
        if b.is_ascii_digit() {
            return Ok(u16::from(b));
        }
    }
    let vk = match raw {
        "=" | "+" => 0xBB,
        "-" => 0xBD,
        "[" => 0xDB,
        "]" => 0xDD,
        "'" => 0xDE,
        ";" => 0xBA,
        "\\" => 0xDC,
        "," => 0xBC,
        "/" => 0xBF,
        "." => 0xBE,
        "`" => 0xC0,
        "return" => 0x0D,
        "tab" => 0x09,
        "space" => 0x20,
        "delete" => 0x08,
        "escape" => 0x1B,
        "forwarddelete" => 0x2E,
        "home" => 0x24,
        "end" => 0x23,
        "pageup" => 0x21,
        "pagedown" => 0x22,
        "left" => 0x25,
        "up" => 0x26,
        "right" => 0x27,
        "down" => 0x28,
        "help" => 0x2F,
        "capslock" => 0x14,
        "f1" => 0x70,
        "f2" => 0x71,
        "f3" => 0x72,
        "f4" => 0x73,
        "f5" => 0x74,
        "f6" => 0x75,
        "f7" => 0x76,
        "f8" => 0x77,
        "f9" => 0x78,
        "f10" => 0x79,
        "f11" => 0x7A,
        "f12" => 0x7B,
        "volumeup" => 0xAF,
        "volumedown" => 0xAE,
        "mute" => 0xAD,
        // Meta/Super is called cmd in the shared grammar; option is Alt.
        "cmd" => 0x5B,
        "shift" => 0xA0,
        "option" => 0xA4,
        "control" => 0xA2,
        "rightcmd" => 0x5C,
        "rightshift" => 0xA1,
        "rightoption" => 0xA5,
        "rightcontrol" => 0xA3,
        _ => return Err(format!("unavailable key on Windows: {key:?}")),
    };
    Ok(vk)
}

/// Returns `true` if `vk` requires `KEYEVENTF_EXTENDEDKEY` in `act/windows.py`.
pub fn is_sendinput_extended_vk(vk: u16) -> bool {
    SENDINPUT_EXTENDED_VKS.contains(&vk)
}

/// Returns the Win32 `MOUSEEVENTF_*DOWN` flag for a named button (`"left"`,
/// `"right"`, `"middle"`).
pub fn button_down_flag(button: &str) -> Result<u32, String> {
    match button {
        "left" => Ok(MOUSEEVENTF_LEFTDOWN),
        "right" => Ok(MOUSEEVENTF_RIGHTDOWN),
        "middle" => Ok(MOUSEEVENTF_MIDDLEDOWN),
        _ => Err(format!("unknown mouse button {button:?}")),
    }
}

/// Returns the Win32 `MOUSEEVENTF_*UP` flag for a named button (`"left"`,
/// `"right"`, `"middle"`).
pub fn button_up_flag(button: &str) -> Result<u32, String> {
    match button {
        "left" => Ok(MOUSEEVENTF_LEFTUP),
        "right" => Ok(MOUSEEVENTF_RIGHTUP),
        "middle" => Ok(MOUSEEVENTF_MIDDLEUP),
        _ => Err(format!("unknown mouse button {button:?}")),
    }
}

/// Direct OS input event matching `freefall/act/events.py::OSEvent` consumed by
/// [`WindowsSendInputBackend`].
#[derive(Debug, Clone, PartialEq)]
pub enum OsEvent {
    Sleep {
        ms: u64,
    },
    MouseMove {
        x: Option<f64>,
        y: Option<f64>,
    },
    MouseDrag {
        x: Option<f64>,
        y: Option<f64>,
    },
    MouseDown {
        x: Option<f64>,
        y: Option<f64>,
        button: String,
    },
    MouseUp {
        x: Option<f64>,
        y: Option<f64>,
        button: String,
    },
    /// Scroll deltas in CGEvent line units: vertical negative = down (Windows
    /// wheel negative = down), horizontal positive = left (Windows `HWHEEL`
    /// positive = right, so horizontal is negated).
    Scroll {
        x: Option<f64>,
        y: Option<f64>,
        dx: i64,
        dy: i64,
    },
    KeyDown {
        key: Option<String>,
    },
    KeyUp {
        key: Option<String>,
    },
    Unicode {
        text: String,
    },
}

/// One compiled step emitted by [`compile_os_event`]: either a single
/// `SendInput` batch or a sleep pause in milliseconds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SendInputStep {
    Batch(Vec<Record>),
    SleepMs(u64),
}

fn vk_record(vk: u16, up: bool, map_vk_to_scan: &dyn Fn(u16) -> u16) -> Record {
    let scan = map_vk_to_scan(vk) & 0xFF;
    let mut flags = if up { KEYEVENTF_KEYUP } else { 0 };
    if is_sendinput_extended_vk(vk) {
        flags |= KEYEVENTF_EXTENDEDKEY;
    }
    Record::Key { vk, scan, flags }
}

fn move_record(x: f64, y: f64, screen: VirtualScreen) -> Record {
    let (nx, ny) = normalize_absolute(x, y, screen[0], screen[1], screen[2], screen[3]);
    Record::Mouse {
        dx: nx,
        dy: ny,
        data: 0,
        flags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
    }
}

/// Compiles an [`OsEvent`] into [`SendInputStep`] batches and pauses matching
/// `act/windows.py::WindowsBackend::post`.
pub fn compile_os_event(
    event: &OsEvent,
    virtual_screen: VirtualScreen,
    map_vk_to_scan: &dyn Fn(u16) -> u16,
) -> Result<Vec<SendInputStep>, String> {
    match event {
        OsEvent::Sleep { ms } => Ok(vec![SendInputStep::SleepMs(*ms)]),
        OsEvent::MouseMove { x, y } | OsEvent::MouseDrag { x, y } => {
            let mut inputs = Vec::new();
            if let (Some(x), Some(y)) = (*x, *y) {
                inputs.push(move_record(x, y, virtual_screen));
            }
            if inputs.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![SendInputStep::Batch(inputs)])
            }
        }
        OsEvent::MouseDown { x, y, button } => {
            let flag = button_down_flag(button)?;
            let has_pos = x.is_some() && y.is_some();
            let mut inputs = Vec::with_capacity(if has_pos { 2 } else { 1 });
            if let (Some(x), Some(y)) = (*x, *y) {
                inputs.push(move_record(x, y, virtual_screen));
            }
            inputs.push(Record::Mouse {
                dx: 0,
                dy: 0,
                data: 0,
                flags: flag,
            });
            Ok(vec![SendInputStep::Batch(inputs)])
        }
        OsEvent::MouseUp { x, y, button } => {
            let flag = button_up_flag(button)?;
            let has_pos = x.is_some() && y.is_some();
            let mut inputs = Vec::with_capacity(if has_pos { 2 } else { 1 });
            if let (Some(x), Some(y)) = (*x, *y) {
                inputs.push(move_record(x, y, virtual_screen));
            }
            inputs.push(Record::Mouse {
                dx: 0,
                dy: 0,
                data: 0,
                flags: flag,
            });
            Ok(vec![SendInputStep::Batch(inputs)])
        }
        OsEvent::Scroll { x, y, dx, dy } => {
            let cap = usize::from(x.is_some() && y.is_some())
                + usize::from(*dy != 0)
                + usize::from(*dx != 0);
            if cap == 0 {
                return Ok(Vec::new());
            }
            let mut inputs = Vec::with_capacity(cap);
            if let (Some(x), Some(y)) = (*x, *y) {
                inputs.push(move_record(x, y, virtual_screen));
            }
            if *dy != 0 {
                inputs.push(Record::Mouse {
                    dx: 0,
                    dy: 0,
                    data: (*dy * WHEEL_DELTA) as i32,
                    flags: MOUSEEVENTF_WHEEL,
                });
            }
            if *dx != 0 {
                inputs.push(Record::Mouse {
                    dx: 0,
                    dy: 0,
                    data: (-*dx * WHEEL_DELTA) as i32,
                    flags: MOUSEEVENTF_HWHEEL,
                });
            }
            Ok(vec![SendInputStep::Batch(inputs)])
        }
        OsEvent::KeyDown { key } => {
            let vk = act_virtual_key(key.as_deref())?;
            Ok(vec![SendInputStep::Batch(vec![vk_record(
                vk,
                false,
                map_vk_to_scan,
            )])])
        }
        OsEvent::KeyUp { key } => {
            let vk = act_virtual_key(key.as_deref())?;
            Ok(vec![SendInputStep::Batch(vec![vk_record(
                vk,
                true,
                map_vk_to_scan,
            )])])
        }
        OsEvent::Unicode { text } => {
            if text.is_empty() {
                return Ok(Vec::new());
            }
            let mut steps = Vec::with_capacity(text.len().saturating_mul(2));
            let mut utf16 = [0u16; 2];
            let mut chars = text.chars().peekable();
            let mut first = true;
            while let Some(ch) = chars.next() {
                // Normalize "\r\n" -> "\n" without allocating an intermediate String.
                if ch == '\r' && chars.peek() == Some(&'\n') {
                    continue;
                }
                if !first {
                    steps.push(SendInputStep::SleepMs(TYPE_GAP_MS));
                }
                first = false;
                let special_vk = match ch {
                    '\n' | '\r' => Some(VK_RETURN),
                    '\t' => Some(VK_TAB),
                    _ => None,
                };
                let batch = if let Some(vk) = special_vk {
                    vec![
                        vk_record(vk, false, map_vk_to_scan),
                        vk_record(vk, true, map_vk_to_scan),
                    ]
                } else {
                    let units = ch.encode_utf16(&mut utf16);
                    let mut batch = Vec::with_capacity(units.len() * 2);
                    for &mut code_unit in units {
                        batch.push(Record::Key {
                            vk: 0,
                            scan: code_unit,
                            flags: KEYEVENTF_UNICODE,
                        });
                        batch.push(Record::Key {
                            vk: 0,
                            scan: code_unit,
                            flags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                        });
                    }
                    batch
                };
                steps.push(SendInputStep::Batch(batch));
            }
            if !first {
                steps.push(SendInputStep::SleepMs(TYPE_TAIL_SETTLE_MS));
            }
            Ok(steps)
        }
    }
}

/// Formats the UIPI / partial-send error message matching `act/windows.py`.
pub fn format_sendinput_uipi_error(sent: usize, total: usize) -> String {
    format!("SendInput failed ({sent}/{total} events); the target window may be elevated (UIPI)")
}

/// Formats the blocked-release error message matching `win/input.rs`.
pub fn format_release_blocked(names: &[String]) -> String {
    format!("input: Windows blocked releasing {}", names.join(", "))
}

/// Encodes a signed wheel delta into the high word of a `WM_MOUSEWHEEL` /
/// `WM_MOUSEHWHEEL` `wParam`.
pub fn wheel_wparam(delta: i16) -> usize {
    ((delta as u16) as usize) << 16
}

/// Returns `true` when `start_key_at` is within [`START_KEY_FRESH`] of `now`.
pub fn start_key_is_fresh(start_key_at: Option<Instant>, now: Instant) -> bool {
    start_key_at.is_some_and(|t| now.saturating_duration_since(t) <= START_KEY_FRESH)
}

/// Converts [`ff_win_keys::PlannedEvent`] items into
/// [`ff_win_background::PlannedEvent`] items for Background message dispatch.
pub fn to_background_events(events: &[PlannedEvent]) -> Vec<ff_win_background::PlannedEvent> {
    events
        .iter()
        .map(|e| match e {
            PlannedEvent::MouseMove { x, y } => {
                ff_win_background::PlannedEvent::MouseMove { x: *x, y: *y }
            }
            PlannedEvent::MouseDown { button } => {
                ff_win_background::PlannedEvent::MouseDown { button: *button }
            }
            PlannedEvent::MouseUp { button } => {
                ff_win_background::PlannedEvent::MouseUp { button: *button }
            }
            PlannedEvent::Scroll { dx, dy } => {
                ff_win_background::PlannedEvent::Scroll { dx: *dx, dy: *dy }
            }
            PlannedEvent::KeyDown { key } => {
                ff_win_background::PlannedEvent::KeyDown { key: key.clone() }
            }
            PlannedEvent::KeyUp { key } => {
                ff_win_background::PlannedEvent::KeyUp { key: key.clone() }
            }
            PlannedEvent::Unicode { text } => {
                ff_win_background::PlannedEvent::Unicode { text: text.clone() }
            }
            PlannedEvent::Sleep { ms } => ff_win_background::PlannedEvent::Sleep { ms: *ms },
        })
        .collect()
}

/// Direct `SendInput` backend ported from `freefall/src/freefall/act/windows.py`.
///
/// Every event carries [`ff_win_keys::EXTRA_INFO`] in `dwExtraInfo` so the
/// low-level input hook distinguishes agent input from physical user input.
#[derive(Debug, Default, Clone, Copy)]
pub struct WindowsSendInputBackend;

impl WindowsSendInputBackend {
    /// Backend name (`"sendinput"`).
    pub const NAME: &'static str = "sendinput";
    /// Maximum characters accepted in one `Unicode` event (`1,000`).
    pub const MAX_TYPE_CHARS: usize = MAX_TYPE_CHARS;

    /// Initializes the backend, enabling Per-Monitor-V2 DPI awareness on Windows.
    pub fn new() -> Self {
        #[cfg(windows)]
        ensure_dpi_aware();
        Self
    }

    /// Returns `"sendinput"`.
    pub fn name(&self) -> &'static str {
        Self::NAME
    }

    /// Returns [`MAX_TYPE_CHARS`].
    pub fn max_type_chars(&self) -> usize {
        Self::MAX_TYPE_CHARS
    }

    /// Executes `event` using injectable OS hooks (`virtual_screen`,
    /// `map_vk_to_scan`, `dispatch`, `sleep`) for deterministic testing.
    pub fn post_with(
        &self,
        event: &OsEvent,
        virtual_screen: VirtualScreen,
        map_vk_to_scan: &dyn Fn(u16) -> u16,
        dispatch: &mut dyn FnMut(&[Record]) -> usize,
        sleep: &mut dyn FnMut(u64),
    ) -> Result<(), String> {
        if let OsEvent::Unicode { text } = event {
            let count = text.chars().count();
            if count > MAX_TYPE_CHARS {
                return Err(format!(
                    "type text too long ({count} chars; max {MAX_TYPE_CHARS})"
                ));
            }
        }
        let steps = compile_os_event(event, virtual_screen, map_vk_to_scan)?;
        for step in steps {
            match step {
                SendInputStep::Batch(records) => {
                    if records.is_empty() {
                        continue;
                    }
                    let sent = dispatch(&records);
                    if sent != records.len() {
                        return Err(format_sendinput_uipi_error(sent, records.len()));
                    }
                }
                SendInputStep::SleepMs(ms) => sleep(ms),
            }
        }
        Ok(())
    }

    /// Dispatches `event` live through Win32 `SendInput`.
    #[cfg(windows)]
    pub fn post(&self, event: &OsEvent) -> Result<(), String> {
        let (screen, _) = ff_win_keys::foreground_screen_and_layout();
        self.post_with(
            event,
            screen,
            &ff_win_keys::vk_to_scancode,
            &mut ff_win_keys::send_input_records,
            &mut |ms| std::thread::sleep(Duration::from_millis(ms)),
        )
    }

    /// Non-Windows stub returning an unsupported-OS error.
    #[cfg(not(windows))]
    pub fn post(&self, _event: &OsEvent) -> Result<(), String> {
        Err("sendinput: Windows SendInput backend requires Windows".into())
    }
}

/// Holds what the agent holds down in Drive mode (so the modifier guard skips
/// it and `release_all` lets go), plus lazy UIA and last-clicked state for
/// Background typing.
pub struct WinInput {
    held: Held,
    /// The keyboard layout the keys in `held` went down with.
    #[cfg(windows)]
    held_layout: HeldLayout<windows::Win32::UI::Input::KeyboardAndMouse::HKL>,
    #[cfg(not(windows))]
    held_layout: HeldLayout<usize>,
    #[cfg(windows)]
    uia: Option<windows::Win32::UI::Accessibility::IUIAutomation>,
    last_clicked: Option<(TargetBinding, isize)>,
    /// When the last Drive batch was a Start-key line (`ff_win_keys::is_start_key`);
    /// any later batch that is not only pauses clears it.
    start_key_at: Option<Instant>,
    /// Optional user-input counter callback (e.g. from [`MonitorContext`])
    /// polled between typed characters to abort on user takeover.
    user_input_counter: Option<Arc<dyn Fn() -> u64 + Send + Sync>>,
}

impl Default for WinInput {
    fn default() -> Self {
        Self::new()
    }
}

impl WinInput {
    /// Creates a new [`WinInput`] with empty held state and lazy UIA.
    pub fn new() -> Self {
        Self {
            held: Held::default(),
            held_layout: HeldLayout::default(),
            #[cfg(windows)]
            uia: None,
            last_clicked: None,
            start_key_at: None,
            user_input_counter: None,
        }
    }

    /// Creates a [`WinInput`] wired to a custom user-input counter callback.
    pub fn with_user_input_counter(counter: Arc<dyn Fn() -> u64 + Send + Sync>) -> Self {
        Self {
            user_input_counter: Some(counter),
            ..Self::new()
        }
    }

    /// Creates a [`WinInput`] wired to [`MonitorContext::user_input_count`].
    pub fn with_hook_monitor(monitor: Arc<MonitorContext>) -> Self {
        Self::with_user_input_counter(Arc::new(move || monitor.user_input_count()))
    }

    /// Returns the last clicked `(target, child_hwnd)` remembered for Background
    /// keyboard routing.
    pub fn last_clicked(&self) -> Option<(TargetBinding, isize)> {
        self.last_clicked
    }

    /// Clears the remembered Background click target.
    pub fn clear_last_clicked(&mut self) {
        self.last_clicked = None;
    }

    /// Returns the timestamp of the last Start-key Drive batch, if still armed.
    pub fn start_key_at(&self) -> Option<Instant> {
        self.start_key_at
    }

    /// Returns `true` if a recent Start-key batch is still within
    /// [`START_KEY_FRESH`].
    pub fn is_start_key_fresh(&self) -> bool {
        start_key_is_fresh(self.start_key_at, Instant::now())
    }

    /// Returns the current value of the attached user-input counter, or `0` if
    /// no monitor counter is configured.
    pub fn user_input_count(&self) -> u64 {
        self.user_input_counter.as_ref().map_or(0, |f| f())
    }
}

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;
    use std::mem::ManuallyDrop;
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT, VARIANT_TRUE, WPARAM};
    use windows::Win32::Graphics::Gdi::ScreenToClient;
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
    use windows::Win32::System::Variant::{
        VARIANT, VARIANT_0, VARIANT_0_0, VARIANT_0_0_0, VT_BOOL,
    };
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, CUIAutomation8, IUIAutomation, IUIAutomation2, IUIAutomationElement,
        IUIAutomationTextPattern, IUIAutomationValuePattern, TreeScope_Subtree,
        UIA_IsPasswordPropertyId, UIA_TextPatternId, UIA_ValuePatternId,
    };
    use windows::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
    };
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, HKL, IsWindowEnabled, MAPVK_VK_TO_VSC, MapVirtualKeyW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumChildWindows, GUITHREADINFO, GWL_STYLE, GetClassNameW, GetCursorPos,
        GetForegroundWindow, GetGUIThreadInfo, GetWindowLongPtrW, GetWindowRect,
        GetWindowThreadProcessId, IsChild, IsHungAppWindow, IsWindow, IsWindowVisible,
        PostMessageW, RealGetWindowClassW, SMTO_ABORTIFHUNG, SendMessageTimeoutW, WM_NULL,
        WindowFromPoint,
    };
    use windows::core::{BOOL, Interface};

    use super::{
        Held, InputBackend, InputMode, MAX_ANCESTOR_DEPTH, PlannedEvent, Record, START_KEY_FRESH,
        TargetBinding, UIA_TIMEOUT_MS, VirtualScreen, WinInput, ff_win_background, ff_win_keys,
        ff_win_winlist, format_release_blocked, to_background_events, wheel_wparam,
    };
    use crate::ff_win_background::Msg;
    use crate::ff_win_keys::EXTENDED_VKS;

    /// Enables Per-Monitor-V2 DPI awareness for the current process so virtual
    /// screen metrics and `SendInput` absolute coordinates use physical pixels.
    pub fn ensure_dpi_aware() {
        // SAFETY: process-wide DPI awareness hint; failure (e.g. already set) is harmless.
        let _ =
            unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    }

    fn err(what: &'static str) -> impl Fn(windows::core::Error) -> String {
        move |e| format!("input: {what}: {e}")
    }

    fn hwnd_from_raw(raw: isize) -> HWND {
        HWND(raw as *mut c_void)
    }

    fn pid_of(h: HWND) -> u32 {
        let mut pid = 0u32;
        // SAFETY: valid out pointer; stale handles yield 0.
        unsafe { GetWindowThreadProcessId(h, Some(&mut pid)) };
        pid
    }

    /// Returns `true` when `h` belongs to the bound process instance (same PID
    /// and same process creation time).
    fn owned_by(h: HWND, target: TargetBinding) -> bool {
        !h.0.is_null()
            && pid_of(h) == target.pid
            && ff_win_winlist::start_time_win(target.pid) == Some(target.start_time)
    }

    fn class_name(h: HWND) -> String {
        let mut buf = [0u16; 256];
        // SAFETY: valid out buffer; stale handles return 0.
        let n = unsafe { GetClassNameW(h, &mut buf) };
        String::from_utf16_lossy(&buf[..n.max(0) as usize])
    }

    /// The class a window was made from: `Edit` for a WinForms
    /// (`WindowsForms10.EDIT...`) or VCL (`TEdit`) edit, whose own class is not.
    fn real_class_name(h: HWND) -> String {
        let mut buf = [0u16; 256];
        // SAFETY: valid out buffer; stale handles return 0.
        let n = unsafe { RealGetWindowClassW(h, &mut buf) } as usize;
        String::from_utf16_lossy(&buf[..n.min(buf.len())])
    }

    /// An `Edit` or `RichEdit*` control by its own class or the one it was made
    /// from, so its `ES_*` style bits mean what they say.
    fn is_text_control(h: HWND) -> bool {
        ff_win_winlist::is_text_control_class(&class_name(h))
            || ff_win_winlist::is_text_control_class(&real_class_name(h))
    }

    fn edit_style(h: HWND) -> u32 {
        // SAFETY: plain style query; stale handles return 0.
        unsafe { GetWindowLongPtrW(h, GWL_STYLE) as u32 }
    }

    /// `ES_PASSWORD` on an edit of any class (`Edit`, WinForms, VCL, RichEdit).
    fn is_password_style(h: HWND) -> bool {
        is_text_control(h) && (edit_style(h) & ff_win_winlist::ES_PASSWORD) != 0
    }

    /// Whether UI Automation reports a password field at `h` or anywhere inside
    /// it, for every class. Fails closed: `true` when UIA is missing or the
    /// answer cannot be read.
    fn uia_holds_password(uia: Option<&IUIAutomation>, h: HWND) -> bool {
        let Some(uia) = uia else {
            return true;
        };
        let truth = VARIANT {
            Anonymous: VARIANT_0 {
                Anonymous: ManuallyDrop::new(VARIANT_0_0 {
                    vt: VT_BOOL,
                    Anonymous: VARIANT_0_0_0 {
                        boolVal: VARIANT_TRUE,
                    },
                    ..Default::default()
                }),
            },
        };
        // SAFETY: read-only UIA queries on a window of the target; a VT_BOOL
        // VARIANT owns nothing, so it needs no clear.
        unsafe {
            let Ok(el) = uia.ElementFromHandle(h) else {
                return true;
            };
            if el.CurrentIsPassword().map(|b| b.as_bool()).unwrap_or(true) {
                return true;
            }
            let Ok(cond) = uia.CreatePropertyCondition(UIA_IsPasswordPropertyId, &truth) else {
                return true;
            };
            match el.FindFirst(TreeScope_Subtree, &cond) {
                Ok(_) => true,
                // No match is an error with a null result in windows-rs.
                Err(e) => e.code().is_err(),
            }
        }
    }

    /// Password, or possibly password, by style or by UI Automation.
    fn may_be_password(uia: Option<&IUIAutomation>, h: HWND) -> bool {
        is_password_style(h) || uia_holds_password(uia, h)
    }

    unsafe extern "system" fn collect_child(h: HWND, lparam: LPARAM) -> BOOL {
        // SAFETY: lparam is `&mut Vec<HWND>` passed by `child_windows` below.
        let out = unsafe { &mut *(lparam.0 as *mut Vec<HWND>) };
        out.push(h);
        BOOL(1)
    }

    /// The target's child windows for the key target. The password state is
    /// read (fail closed) for every window the chooser can pick or that sits in
    /// the clicked one; any other is marked as one so it is never picked.
    fn child_windows(
        uia: Option<&IUIAutomation>,
        top: HWND,
        target: TargetBinding,
        clicked: Option<isize>,
    ) -> Vec<ff_win_winlist::ChildWindow> {
        let mut hwnds: Vec<HWND> = Vec::new();
        // SAFETY: callback pushes into `hwnds` which outlives the call.
        let _ = unsafe {
            EnumChildWindows(
                Some(top),
                Some(collect_child),
                LPARAM(&mut hwnds as *mut Vec<HWND> as isize),
            )
        };
        let clicked_hwnd = clicked.map(hwnd_from_raw);
        hwnds
            .into_iter()
            .filter(|&c| owned_by(c, target))
            .map(|c| {
                let text_control = is_text_control(c);
                let style = edit_style(c);
                // SAFETY: plain read-only queries on an owned child window.
                let (visible, enabled, rect, under_clicked) = unsafe {
                    let mut r = RECT::default();
                    let has_rect = GetWindowRect(c, &mut r).is_ok();
                    let under = clicked_hwnd.is_some_and(|ch| ch == c || IsChild(ch, c).as_bool());
                    (
                        IsWindowVisible(c).as_bool(),
                        IsWindowEnabled(c).as_bool(),
                        if has_rect { r } else { RECT::default() },
                        under,
                    )
                };
                let password = if text_control || under_clicked {
                    (text_control && (style & ff_win_winlist::ES_PASSWORD) != 0)
                        || uia_holds_password(uia, c)
                } else {
                    true
                };
                ff_win_winlist::ChildWindow {
                    hwnd: c.0 as isize,
                    text_control,
                    visible,
                    enabled,
                    has_area: rect.right > rect.left && rect.bottom > rect.top,
                    password,
                    read_only: text_control && (style & ff_win_winlist::ES_READONLY) != 0,
                    under_clicked,
                }
            })
            .collect()
    }

    /// The target's focus window (thread focus, then caret, then active, then
    /// the topmost shared window, each verified to belong to `target`).
    pub fn focus_window(target: TargetBinding) -> Result<HWND, String> {
        let windows = ff_win_winlist::windows_win();
        let top = ff_win_winlist::shared_windows(
            ff_win_winlist::paint_order(&windows, target),
            ff_win_winlist::class_name_win,
        )
        .last()
        .map(|(h, _)| hwnd_from_raw(*h))
        .ok_or("off_target_window")?;
        // A Store app's input thread is its CoreWindow's, not the frame host's.
        let top = hwnd_from_raw(ff_win_winlist::owner_of_win(top.0 as isize).1);
        // SAFETY: plain queries on a window of the target.
        unsafe {
            let thread = GetWindowThreadProcessId(top, None);
            let mut gui = GUITHREADINFO {
                cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
                ..Default::default()
            };
            let candidates = if GetGUIThreadInfo(thread, &mut gui).is_ok() {
                [gui.hwndFocus, gui.hwndCaret, gui.hwndActive].map(|h| h.0 as isize)
            } else {
                [0; 3]
            };
            let h = hwnd_from_raw(ff_win_winlist::first_window(&candidates, top.0 as isize));
            if !owned_by(h, target) {
                return Err("off_target_window".into());
            }
            Ok(h)
        }
    }

    /// Target window for Background keys/chars: thread focus or caret first
    /// (each must belong to `target`), then the last clicked text control, then
    /// a unique visible writable text child, then fallback. A window picked
    /// beyond focus and caret is re-checked for a password field just before
    /// use (fail closed).
    fn key_target(
        uia: Option<&IUIAutomation>,
        target: TargetBinding,
        last_clicked: Option<(TargetBinding, isize)>,
    ) -> Result<ff_win_winlist::KeyTarget, String> {
        let windows = ff_win_winlist::windows_win();
        let top = ff_win_winlist::shared_windows(
            ff_win_winlist::paint_order(&windows, target),
            ff_win_winlist::class_name_win,
        )
        .last()
        .map(|(h, _)| hwnd_from_raw(*h))
        .ok_or("off_target_window")?;
        let top = hwnd_from_raw(ff_win_winlist::owner_of_win(top.0 as isize).1);
        // SAFETY: plain queries on a window of the target.
        unsafe {
            let thread_id = GetWindowThreadProcessId(top, None);
            let mut gui = GUITHREADINFO {
                cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
                ..Default::default()
            };
            let thread = if GetGUIThreadInfo(thread_id, &mut gui).is_ok() {
                let tag = |h: HWND| (h.0 as isize, !h.0.is_null() && owned_by(h, target));
                ff_win_winlist::ThreadFocus {
                    focus: tag(gui.hwndFocus),
                    caret: tag(gui.hwndCaret),
                    active: tag(gui.hwndActive),
                }
            } else {
                ff_win_winlist::ThreadFocus::default()
            };
            let last_click = match last_clicked.filter(|(b, _)| *b == target) {
                None => ff_win_winlist::LastClick::None,
                Some((_, raw)) => {
                    let h = hwnd_from_raw(raw);
                    if IsWindow(Some(h)).as_bool()
                        && owned_by(h, target)
                        && (h == top || IsChild(top, h).as_bool())
                    {
                        ff_win_winlist::LastClick::Window(raw)
                    } else {
                        ff_win_winlist::LastClick::Lost
                    }
                }
            };
            let clicked = match last_click {
                ff_win_winlist::LastClick::Window(h) => Some(h),
                _ => None,
            };
            // A hung app answers no UIA call: its password state is unknown.
            let uia = if IsHungAppWindow(top).as_bool() {
                None
            } else {
                uia
            };
            let children = if thread.focus.0 == 0 && thread.caret.0 == 0 {
                child_windows(uia, top, target, clicked)
            } else {
                Vec::new()
            };
            let chosen = ff_win_winlist::background_key_target(
                thread,
                last_click,
                &children,
                top.0 as isize,
            )?;
            let h = hwnd_from_raw(chosen.hwnd());
            if !owned_by(h, target) {
                return Err("off_target_window".into());
            }
            // Read once more right before use: the field may have changed since
            // the list was read.
            if matches!(
                chosen,
                ff_win_winlist::KeyTarget::ClickedText(_)
                    | ff_win_winlist::KeyTarget::UniqueText(_)
                    | ff_win_winlist::KeyTarget::Clicked(_)
            ) && may_be_password(uia, h)
            {
                return Err(ff_win_winlist::MAY_BE_PASSWORD.into());
            }
            Ok(chosen)
        }
    }

    #[derive(Clone, Copy)]
    enum TextSource {
        TextPattern,
        ValuePattern,
    }

    struct Readback {
        hwnd: HWND,
        element: IUIAutomationElement,
        source: TextSource,
        before: ff_win_background::FieldSnapshot,
    }

    /// True when `el` or any same-process ancestor is a password field, or when
    /// that cannot be determined (fail-closed: secrets are never read).
    fn is_password_or_under(uia: &IUIAutomation, el: &IUIAutomationElement, pid: u32) -> bool {
        // SAFETY: read-only UIA queries on a live element from this thread's client.
        unsafe {
            if el.CurrentIsPassword().map(|b| b.as_bool()).unwrap_or(true) {
                return true;
            }
            let Ok(walker) = uia.RawViewWalker() else {
                return true;
            };
            let mut cur = el.clone();
            for _ in 0..MAX_ANCESTOR_DEPTH {
                let Ok(parent) = walker.GetParentElement(&cur) else {
                    return false;
                };
                let Ok(parent_pid) = parent.CurrentProcessId() else {
                    return true;
                };
                if parent_pid as u32 != pid {
                    return false;
                }
                if parent
                    .CurrentIsPassword()
                    .map(|b| b.as_bool())
                    .unwrap_or(true)
                {
                    return true;
                }
                cur = parent;
            }
            true
        }
    }

    fn read_text_pattern(tp: &IUIAutomationTextPattern) -> Option<(String, Option<String>)> {
        let cap = (ff_win_background::MAX_READBACK_CHARS + 1) as i32;
        // SAFETY: read-only UIA TextPattern queries on a verified non-password element.
        unsafe {
            let doc = tp.DocumentRange().ok()?;
            let doc_text = doc.GetText(cap).ok()?.to_string();
            if doc_text.encode_utf16().count() > ff_win_background::MAX_READBACK_CHARS {
                return None;
            }
            let selection = match tp.GetSelection() {
                Ok(arr) if arr.Length().ok() == Some(1) => {
                    let sel = arr.GetElement(0).ok()?.GetText(cap).ok()?.to_string();
                    if sel.encode_utf16().count() > ff_win_background::MAX_READBACK_CHARS {
                        return None;
                    }
                    Some(sel)
                }
                _ => None,
            };
            Some((doc_text, selection))
        }
    }

    fn read_value_pattern(el: &IUIAutomationElement) -> Option<String> {
        // SAFETY: read-only UIA ValuePattern query on a verified non-password element.
        unsafe {
            let vp = el
                .GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                .ok()?;
            let val = vp.CurrentValue().ok()?.to_string();
            (val.encode_utf16().count() <= ff_win_background::MAX_READBACK_CHARS).then_some(val)
        }
    }

    impl Readback {
        /// Whether the control's thread handles a `WM_NULL` within
        /// `SETTLE_TIMEOUT_MS`.
        fn thread_answers(&self) -> bool {
            // SAFETY: WM_NULL does nothing; SMTO_ABORTIFHUNG gives up on a hung
            // thread at once. A zero result is a timeout or a dead window.
            unsafe {
                SendMessageTimeoutW(
                    self.hwnd,
                    WM_NULL,
                    WPARAM(0),
                    LPARAM(0),
                    SMTO_ABORTIFHUNG,
                    ff_win_background::SETTLE_TIMEOUT_MS,
                    None,
                )
            }
            .0 != 0
        }

        fn read_after(&self, uia: &IUIAutomation, target: TargetBinding) -> Option<String> {
            // SAFETY: plain validity/ownership/privacy checks before reading.
            unsafe {
                if !IsWindow(Some(self.hwnd)).as_bool()
                    || !owned_by(self.hwnd, target)
                    || is_password_style(self.hwnd)
                {
                    return None;
                }
                let pid = self.element.CurrentProcessId().ok()? as u32;
                if pid != target.pid
                    || ff_win_winlist::start_time_win(pid) != Some(target.start_time)
                {
                    return None;
                }
                if is_password_or_under(uia, &self.element, pid) {
                    return None;
                }
            }
            match self.source {
                TextSource::TextPattern => {
                    // SAFETY: read-only pattern query on the previously verified element.
                    let tp = unsafe {
                        self.element
                            .GetCurrentPatternAs::<IUIAutomationTextPattern>(UIA_TextPatternId)
                    }
                    .ok()?;
                    read_text_pattern(&tp).map(|(text, _)| text)
                }
                TextSource::ValuePattern => read_value_pattern(&self.element),
            }
        }
    }

    fn post_msg(h: HWND, msg: u32, wparam: usize, lparam: isize) -> Result<(), String> {
        // SAFETY: PostMessageW copies the values; the window was verified to be the target's.
        unsafe { PostMessageW(Some(h), msg, WPARAM(wparam), LPARAM(lparam)) }.map_err(err("post"))
    }

    fn layout_fn(layout: HKL) -> impl Fn(char) -> Option<i16> {
        move |c| ff_win_keys::vk_key_scan_ex(c, layout)
    }

    type RecordsFn = fn(&Held, VirtualScreen, &dyn Fn(char) -> Option<i16>) -> Vec<Record>;

    impl WinInput {
        fn uia(&mut self) -> Option<&IUIAutomation> {
            if self.uia.is_none() {
                // SAFETY: COM is initialized by the caller. Without UIA the
                // readback is skipped and every password check fails closed.
                self.uia = unsafe {
                    CoCreateInstance::<_, IUIAutomation>(
                        &CUIAutomation8,
                        None,
                        CLSCTX_INPROC_SERVER,
                    )
                    .or_else(|_| CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER))
                }
                .ok();
                // A hung target must not hold a line for UIA's default 20 s per
                // call: a call that times out fails, and failures fail closed.
                if let Some(Ok(uia2)) = self.uia.as_ref().map(|u| u.cast::<IUIAutomation2>()) {
                    // SAFETY: plain setters on this client's own UIA object.
                    unsafe {
                        let _ = uia2.SetConnectionTimeout(UIA_TIMEOUT_MS);
                        let _ = uia2.SetTransactionTimeout(UIA_TIMEOUT_MS);
                    }
                }
            }
            self.uia.as_ref()
        }

        fn begin_readback(&mut self, h: HWND, target: TargetBinding) -> Option<Readback> {
            if is_password_style(h) {
                return None;
            }
            let uia = self.uia()?;
            // SAFETY: read-only UIA queries; password fields and other processes are refused.
            let el = unsafe { uia.ElementFromHandle(h) }.ok()?;
            let pid = unsafe { el.CurrentProcessId() }.ok()? as u32;
            if pid != target.pid || ff_win_winlist::start_time_win(pid) != Some(target.start_time) {
                return None;
            }
            let control_type = unsafe { el.CurrentControlType() }.ok()?.0;
            if !ff_win_background::reads_back_control(control_type)
                || is_password_or_under(uia, &el, pid)
            {
                return None;
            }
            if let Ok(tp) =
                unsafe { el.GetCurrentPatternAs::<IUIAutomationTextPattern>(UIA_TextPatternId) }
            {
                let (text, selection) = read_text_pattern(&tp)?;
                return Some(Readback {
                    hwnd: h,
                    element: el,
                    source: TextSource::TextPattern,
                    before: ff_win_background::FieldSnapshot { text, selection },
                });
            }
            let text = read_value_pattern(&el)?;
            Some(Readback {
                hwnd: h,
                element: el,
                source: TextSource::ValuePattern,
                before: ff_win_background::FieldSnapshot {
                    text,
                    selection: None,
                },
            })
        }

        fn resolve_key_hwnd(
            uia: Option<&IUIAutomation>,
            focus: &mut Option<HWND>,
            target: TargetBinding,
            last_clicked: Option<(TargetBinding, isize)>,
            reject_ambiguous: bool,
        ) -> Result<HWND, String> {
            if let Some(h) = *focus {
                return Ok(h);
            }
            let chosen = key_target(uia, target, last_clicked)?;
            if reject_ambiguous && matches!(chosen, ff_win_winlist::KeyTarget::AmbiguousText(_)) {
                return Err(
                    "type_not_delivered: target window has multiple text fields; click one first"
                        .into(),
                );
            }
            Ok(*focus.insert(hwnd_from_raw(chosen.hwnd())))
        }

        fn background(
            &mut self,
            events: &[PlannedEvent],
            target: TargetBinding,
        ) -> Result<&'static str, String> {
            let bg_events = to_background_events(events);
            let msgs = ff_win_background::messages(&bg_events)?;
            let expected = ff_win_background::readback_target(&bg_events);
            let has_unicode = ff_win_background::has_unicode_text(&bg_events);
            // Only a click or double line names the window keys go to next.
            let click_batch = ff_win_background::is_click_batch(&bg_events);
            let takes_keys = msgs
                .iter()
                .any(|m| matches!(m, Msg::Key { .. } | Msg::Char { .. }));
            let uia = if takes_keys {
                self.uia().cloned()
            } else {
                None
            };
            let uia = uia.as_ref();
            let mut focus: Option<HWND> = None;
            let mut readback: Option<Readback> = None;
            // Set once the whole click has posted so a refused button-up leaves
            // the previous key target intact.
            let mut clicked_now: Option<isize> = None;

            if has_unicode && expected.is_some() {
                let h = Self::resolve_key_hwnd(uia, &mut focus, target, self.last_clicked, true)?;
                readback = self.begin_readback(h, target);
            }

            for m in msgs {
                match m {
                    Msg::Mouse { msg, x, y, wparam } => {
                        let screen = POINT {
                            x: x.floor() as i32,
                            y: y.floor() as i32,
                        };
                        // SAFETY: plain query; the result is checked before use.
                        let h = unsafe { WindowFromPoint(screen) };
                        if !owned_by(h, target) {
                            return Err("off_target_window".into());
                        }
                        if matches!(
                            msg,
                            ff_win_background::WM_LBUTTONDOWN
                                | ff_win_background::WM_RBUTTONDOWN
                                | ff_win_background::WM_MBUTTONDOWN
                        ) {
                            if click_batch {
                                clicked_now = Some(h.0 as isize);
                            }
                            focus = None;
                        }
                        let mut client = screen;
                        // SAFETY: valid window and out pointer.
                        unsafe {
                            let _ = ScreenToClient(h, &mut client);
                        }
                        post_msg(
                            h,
                            msg,
                            wparam,
                            ff_win_background::point_lparam(client.x, client.y),
                        )?;
                    }
                    Msg::Wheel { msg, x, y, delta } => {
                        let screen = POINT {
                            x: x.floor() as i32,
                            y: y.floor() as i32,
                        };
                        // SAFETY: as above.
                        let h = unsafe { WindowFromPoint(screen) };
                        if !owned_by(h, target) {
                            return Err("off_target_window".into());
                        }
                        post_msg(
                            h,
                            msg,
                            wheel_wparam(delta),
                            ff_win_background::point_lparam(screen.x, screen.y),
                        )?;
                    }
                    Msg::Key { msg, vk } => {
                        let h = Self::resolve_key_hwnd(
                            uia,
                            &mut focus,
                            target,
                            self.last_clicked,
                            has_unicode,
                        )?;
                        // SAFETY: pure mapping call.
                        let scan = unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC) };
                        let extended = EXTENDED_VKS.contains(&vk);
                        post_msg(
                            h,
                            msg,
                            usize::from(vk),
                            ff_win_background::key_lparam(msg, scan, extended),
                        )?;
                    }
                    Msg::Char { unit } => {
                        let h = Self::resolve_key_hwnd(
                            uia,
                            &mut focus,
                            target,
                            self.last_clicked,
                            true,
                        )?;
                        post_msg(h, ff_win_background::WM_CHAR, usize::from(unit), 1)?;
                    }
                    Msg::Sleep { ms } => std::thread::sleep(Duration::from_millis(ms)),
                }
            }

            if let Some(h) = clicked_now {
                self.last_clicked = Some((target, h));
            }
            if let (Some(expected), Some(rb), Some(uia)) =
                (expected.as_deref(), readback, self.uia.as_ref())
            {
                ff_win_background::verify_typed(
                    &rb.before,
                    expected,
                    &mut || rb.read_after(uia, target),
                    &mut || rb.thread_answers(),
                    &mut |ms| std::thread::sleep(Duration::from_millis(ms)),
                )?;
            }
            Ok("pid-events")
        }

        fn drive(
            &mut self,
            events: &[PlannedEvent],
            target: Option<TargetBinding>,
        ) -> Result<&'static str, String> {
            // Only the batch right after a Start-key line (a `wait` between them
            // aside) may see Start come forward while it types.
            let after_start = self
                .start_key_at
                .is_some_and(|t| t.elapsed() <= START_KEY_FRESH);
            if !ff_win_keys::only_pauses(events) {
                self.start_key_at = None;
            }
            // SAFETY: GetAsyncKeyState only reads key state.
            ff_win_keys::modifier_guard(
                &|vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0,
                &ff_win_keys::held_vks(&self.held),
            )?;
            if let Some(target) = target {
                // Private mode: pointer and keys stay on the bound app, as in
                // Background mode. Checked before anything is sent.
                let mut cursor = POINT::default();
                // SAFETY: plain reads; results are checked before use.
                let (cursor, front) = unsafe {
                    let _ = GetCursorPos(&mut cursor);
                    (cursor, GetForegroundWindow())
                };
                let on_target = |x: f64, y: f64| {
                    // SAFETY: plain query; the window is checked against target.
                    owned_by(
                        unsafe {
                            WindowFromPoint(POINT {
                                x: x.floor() as i32,
                                y: y.floor() as i32,
                            })
                        },
                        target,
                    )
                };
                ff_win_keys::require_on_target(
                    events,
                    (f64::from(cursor.x), f64::from(cursor.y)),
                    &on_target,
                    owned_by(front, target),
                )?;
            }
            let (screen, front_layout) = ff_win_keys::foreground_screen_and_layout();
            let layout = self.held_layout.for_batch(front_layout);
            // Checked again before each typed character after the first: Esc, a
            // takeover, a held modifier, or another window in front stops the
            // line within one pause.
            let counter = self.user_input_counter.as_ref();
            let user_input = move || counter.map_or(0, |f| f());
            // SAFETY: GetAsyncKeyState only reads key state.
            let modifiers = |held: &Held| {
                ff_win_keys::modifier_guard(
                    &|vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0,
                    &ff_win_keys::held_vks(held),
                )
            };
            // SAFETY: plain read.
            let front = || unsafe { GetForegroundWindow() }.0 as isize;
            let on_target = |w: isize| target.is_none_or(|t| owned_by(hwnd_from_raw(w), t));
            let is_start = |w: isize| {
                ff_win_winlist::image_path_win(pid_of(hwnd_from_raw(w)))
                    .is_some_and(|p| ff_win_keys::is_start_image(&p))
            };
            let mut watch =
                ff_win_keys::TypingWatch::new(&user_input, &modifiers, &front, &on_target);
            if after_start {
                watch = watch.after_start_key(&is_start);
            }
            let driven = ff_win_keys::drive(
                events,
                screen,
                &layout_fn(layout),
                &mut self.held,
                &mut ff_win_keys::send_input_records,
                &mut |ms| std::thread::sleep(Duration::from_millis(ms)),
                &mut |ms, held| {
                    std::thread::sleep(Duration::from_millis(ms));
                    watch.check(held)
                },
            );
            self.held_layout.after_batch(&self.held, layout);
            driven?;
            if ff_win_keys::is_start_key(events) {
                self.start_key_at = Some(Instant::now());
            }
            Ok("hid-events")
        }

        fn release_with(&mut self, records_for: RecordsFn) -> Result<Vec<String>, String> {
            if self.held.is_empty() {
                return Ok(Vec::new());
            }
            let names = self.held.names();
            let (screen, front_layout) = ff_win_keys::foreground_screen_and_layout();
            let layout = self.held_layout.for_release(front_layout);
            let records = records_for(&self.held, screen, &layout_fn(layout));
            // Forget them either way: retrying a blocked release would only repeat.
            self.held.clear();
            if ff_win_keys::send_input_records(&records) < records.len() {
                return Err(format_release_blocked(&names));
            }
            Ok(names)
        }
    }

    impl InputBackend for WinInput {
        fn name(&self) -> &'static str {
            "win32"
        }

        fn post(
            &mut self,
            events: &[PlannedEvent],
            mode: InputMode,
            target: Option<TargetBinding>,
        ) -> Result<&'static str, String> {
            match mode {
                InputMode::Background => {
                    self.start_key_at = None;
                    self.background(events, target.ok_or("no_target_app")?)
                }
                InputMode::Drive => self.drive(events, target),
                InputMode::DryRun | InputMode::Guide => {
                    Err("bad_command: nothing is posted in this mode".into())
                }
            }
        }

        fn held(&self) -> Vec<String> {
            self.held.names()
        }

        fn release_all(&mut self) -> Result<Vec<String>, String> {
            self.release_with(ff_win_keys::release_records)
        }

        fn let_go(&mut self) -> Result<Vec<String>, String> {
            self.release_with(ff_win_keys::let_go_records)
        }
    }
}

#[cfg(windows)]
pub use win32::{ensure_dpi_aware, focus_window};

#[cfg(not(windows))]
impl InputBackend for WinInput {
    fn name(&self) -> &'static str {
        "win32"
    }

    fn post(
        &mut self,
        _events: &[PlannedEvent],
        mode: InputMode,
        target: Option<TargetBinding>,
    ) -> Result<&'static str, String> {
        match mode {
            InputMode::DryRun | InputMode::Guide => {
                Err("bad_command: nothing is posted in this mode".into())
            }
            InputMode::Background if target.is_none() => Err("no_target_app".into()),
            InputMode::Background | InputMode::Drive => {
                Err("input: WinInput live dispatch requires Windows".into())
            }
        }
    }

    fn held(&self) -> Vec<String> {
        self.held.names()
    }

    fn release_all(&mut self) -> Result<Vec<String>, String> {
        self.held.clear();
        Ok(Vec::new())
    }

    fn let_go(&mut self) -> Result<Vec<String>, String> {
        self.held.clear();
        Ok(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skystrike_core::MouseButton;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn normalize_absolute_maps_corners_and_clamps() {
        assert_eq!(normalize_absolute(0.0, 0.0, 0, 0, 1920, 1080), (0, 0));
        assert_eq!(
            normalize_absolute(1919.0, 1079.0, 0, 0, 1920, 1080),
            (65535, 65535)
        );
        // Secondary monitor to the left of primary (negative virtual origin).
        assert_eq!(
            normalize_absolute(-1920.0, 0.0, -1920, 0, 3840, 1080),
            (0, 0)
        );
        assert_eq!(
            normalize_absolute(1919.0, 1079.0, -1920, 0, 3840, 1080),
            (65535, 65535)
        );
        // Out-of-bounds values clamp cleanly to 0..=65535.
        assert_eq!(
            normalize_absolute(-50.0, 9999.0, 0, 0, 1920, 1080),
            (0, 65535)
        );
        // Degenerate spans return 0 without dividing by zero.
        assert_eq!(normalize_absolute(100.0, 200.0, 0, 0, 1, 0), (0, 0));
    }

    #[test]
    fn act_virtual_key_covers_letters_digits_punctuation_and_named_keys() {
        assert_eq!(act_virtual_key(Some("a")), Ok(0x41));
        assert_eq!(act_virtual_key(Some("z")), Ok(0x5A));
        assert_eq!(act_virtual_key(Some("0")), Ok(0x30));
        assert_eq!(act_virtual_key(Some("9")), Ok(0x39));
        assert_eq!(act_virtual_key(Some("=")), Ok(0xBB));
        assert_eq!(act_virtual_key(Some("+")), Ok(0xBB));
        assert_eq!(act_virtual_key(Some("return")), Ok(0x0D));
        assert_eq!(act_virtual_key(Some("tab")), Ok(0x09));
        assert_eq!(act_virtual_key(Some("delete")), Ok(0x08));
        assert_eq!(act_virtual_key(Some("forwarddelete")), Ok(0x2E));
        assert_eq!(act_virtual_key(Some("f1")), Ok(0x70));
        assert_eq!(act_virtual_key(Some("f12")), Ok(0x7B));
        assert_eq!(act_virtual_key(Some("cmd")), Ok(0x5B));
        assert_eq!(act_virtual_key(Some("option")), Ok(0xA4));
        assert_eq!(act_virtual_key(Some("rightcontrol")), Ok(0xA3));
        assert!(act_virtual_key(None).is_err());
        assert!(act_virtual_key(Some("unknown_key")).is_err());
    }

    #[test]
    fn compile_os_event_mouse_and_scroll_sign_conventions() {
        let screen = [0, 0, 1920, 1080];
        let steps = compile_os_event(
            &OsEvent::MouseDown {
                x: Some(1919.0),
                y: Some(1079.0),
                button: "left".into(),
            },
            screen,
            &|_| 0,
        )
        .unwrap();
        assert_eq!(
            steps,
            vec![SendInputStep::Batch(vec![
                Record::Mouse {
                    dx: 65535,
                    dy: 65535,
                    data: 0,
                    flags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                },
                Record::Mouse {
                    dx: 0,
                    dy: 0,
                    data: 0,
                    flags: MOUSEEVENTF_LEFTDOWN,
                },
            ])]
        );

        let scroll = compile_os_event(
            &OsEvent::Scroll {
                x: None,
                y: None,
                dx: 2,
                dy: -3,
            },
            screen,
            &|_| 0,
        )
        .unwrap();
        assert_eq!(
            scroll,
            vec![SendInputStep::Batch(vec![
                Record::Mouse {
                    dx: 0,
                    dy: 0,
                    data: -360,
                    flags: MOUSEEVENTF_WHEEL,
                },
                Record::Mouse {
                    dx: 0,
                    dy: 0,
                    data: -240,
                    flags: MOUSEEVENTF_HWHEEL,
                },
            ])]
        );

        assert!(
            compile_os_event(
                &OsEvent::MouseUp {
                    x: None,
                    y: None,
                    button: "bogus".into(),
                },
                screen,
                &|_| 0,
            )
            .is_err()
        );
    }

    #[test]
    fn compile_os_event_unicode_paces_chars_handles_crlf_tab_and_surrogates() {
        let screen = [0, 0, 1920, 1080];
        let scan_fn = |vk: u16| match vk {
            VK_RETURN => 0x1C,
            VK_TAB => 0x0F,
            _ => 0,
        };
        let steps = compile_os_event(
            &OsEvent::Unicode {
                text: "a\r\n\t😀".into(),
            },
            screen,
            &scan_fn,
        )
        .unwrap();

        // 4 logical chars ('a', '\n', '\t', '😀') => 4 batches, 3 inter-char sleeps (15ms), 1 tail sleep (4ms).
        assert_eq!(steps.len(), 8);
        assert_eq!(
            steps[0],
            SendInputStep::Batch(vec![
                Record::Key {
                    vk: 0,
                    scan: 'a' as u16,
                    flags: KEYEVENTF_UNICODE,
                },
                Record::Key {
                    vk: 0,
                    scan: 'a' as u16,
                    flags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                },
            ])
        );
        assert_eq!(steps[1], SendInputStep::SleepMs(TYPE_GAP_MS));
        assert_eq!(
            steps[2],
            SendInputStep::Batch(vec![
                Record::Key {
                    vk: VK_RETURN,
                    scan: 0x1C,
                    flags: 0,
                },
                Record::Key {
                    vk: VK_RETURN,
                    scan: 0x1C,
                    flags: KEYEVENTF_KEYUP,
                },
            ])
        );
        assert_eq!(steps[3], SendInputStep::SleepMs(TYPE_GAP_MS));
        assert_eq!(
            steps[4],
            SendInputStep::Batch(vec![
                Record::Key {
                    vk: VK_TAB,
                    scan: 0x0F,
                    flags: 0,
                },
                Record::Key {
                    vk: VK_TAB,
                    scan: 0x0F,
                    flags: KEYEVENTF_KEYUP,
                },
            ])
        );
        assert_eq!(steps[5], SendInputStep::SleepMs(TYPE_GAP_MS));
        // Surrogate pair for 😀 (U+1F600 -> 0xD83D, 0xDE00) stays in a single SendInput batch.
        assert_eq!(
            steps[6],
            SendInputStep::Batch(vec![
                Record::Key {
                    vk: 0,
                    scan: 0xD83D,
                    flags: KEYEVENTF_UNICODE,
                },
                Record::Key {
                    vk: 0,
                    scan: 0xD83D,
                    flags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                },
                Record::Key {
                    vk: 0,
                    scan: 0xDE00,
                    flags: KEYEVENTF_UNICODE,
                },
                Record::Key {
                    vk: 0,
                    scan: 0xDE00,
                    flags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                },
            ])
        );
        assert_eq!(steps[7], SendInputStep::SleepMs(TYPE_TAIL_SETTLE_MS));
    }

    #[test]
    fn compile_os_event_extended_key_sets_extended_flag() {
        let steps = compile_os_event(
            &OsEvent::KeyDown {
                key: Some("left".into()),
            },
            [0, 0, 1920, 1080],
            &|_| 0x4B,
        )
        .unwrap();
        assert_eq!(
            steps,
            vec![SendInputStep::Batch(vec![Record::Key {
                vk: 0x25,
                scan: 0x4B,
                flags: KEYEVENTF_EXTENDEDKEY,
            }])]
        );
    }

    #[test]
    fn sendinput_backend_enforces_max_type_chars_and_uipi_partial_send() {
        let backend = WindowsSendInputBackend;
        assert_eq!(backend.name(), "sendinput");
        assert_eq!(backend.max_type_chars(), 1_000);

        let too_long = OsEvent::Unicode {
            text: "x".repeat(MAX_TYPE_CHARS + 1),
        };
        let err = backend
            .post_with(
                &too_long,
                [0, 0, 1920, 1080],
                &|_| 0,
                &mut |r| r.len(),
                &mut |_| {},
            )
            .unwrap_err();
        assert!(err.contains("too long"));

        // Partial SendInput returns UIPI error.
        let err = backend
            .post_with(
                &OsEvent::KeyDown {
                    key: Some("a".into()),
                },
                [0, 0, 1920, 1080],
                &|_| 0x1E,
                &mut |_| 0,
                &mut |_| {},
            )
            .unwrap_err();
        assert!(err.contains("0/1"));
        assert!(err.contains("UIPI"));
    }

    #[test]
    fn to_background_events_preserves_all_variants() {
        let input = vec![
            PlannedEvent::MouseMove { x: 10.5, y: 20.5 },
            PlannedEvent::MouseDown {
                button: MouseButton::Left,
            },
            PlannedEvent::MouseUp {
                button: MouseButton::Right,
            },
            PlannedEvent::Scroll { dx: -1, dy: 2 },
            PlannedEvent::KeyDown {
                key: "return".into(),
            },
            PlannedEvent::KeyUp {
                key: "return".into(),
            },
            PlannedEvent::Unicode { text: "hi".into() },
            PlannedEvent::Sleep { ms: 25 },
        ];
        let converted = to_background_events(&input);
        assert_eq!(converted.len(), input.len());
        assert_eq!(
            converted[0],
            ff_win_background::PlannedEvent::MouseMove { x: 10.5, y: 20.5 }
        );
        assert_eq!(
            converted[6],
            ff_win_background::PlannedEvent::Unicode { text: "hi".into() }
        );
        assert_eq!(
            converted[7],
            ff_win_background::PlannedEvent::Sleep { ms: 25 }
        );
    }

    #[test]
    fn win_input_rejects_dry_run_guide_and_missing_background_target() {
        let mut input = WinInput::new();
        assert_eq!(input.name(), "win32");
        assert!(input.held().is_empty());
        assert!(input.post(&[], InputMode::DryRun, None).is_err());
        assert!(input.post(&[], InputMode::Guide, None).is_err());
        assert_eq!(
            input.post(&[], InputMode::Background, None),
            Err("no_target_app".into())
        );
    }

    #[test]
    fn win_input_user_input_counter_and_start_key_freshness() {
        let counter = Arc::new(AtomicU64::new(7));
        let c = Arc::clone(&counter);
        let input = WinInput::with_user_input_counter(Arc::new(move || c.load(Ordering::Relaxed)));
        assert_eq!(input.user_input_count(), 7);
        counter.store(12, Ordering::Relaxed);
        assert_eq!(input.user_input_count(), 12);

        let now = Instant::now();
        assert!(!start_key_is_fresh(None, now));
        assert!(start_key_is_fresh(Some(now), now));
        assert!(start_key_is_fresh(Some(now - Duration::from_secs(5)), now));
        assert!(!start_key_is_fresh(Some(now - Duration::from_secs(6)), now));
    }

    #[test]
    fn wheel_wparam_and_error_formatters() {
        assert_eq!(wheel_wparam(120), 120usize << 16);
        assert_eq!(wheel_wparam(-120), ((-120i16 as u16) as usize) << 16);
        assert_eq!(
            format_release_blocked(&["control".into(), "mouse_left".into()]),
            "input: Windows blocked releasing control, mouse_left"
        );
        assert_eq!(
            format_sendinput_uipi_error(1, 2),
            "SendInput failed (1/2 events); the target window may be elevated (UIPI)"
        );
    }
}
