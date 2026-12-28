//! Pure-Rust clean-room port of OpenSky's `app/input-guard.js` integrated with SkyStrike's
//! physical-vs-injected user takeover detection.
//!
//! Responsibilities:
//! - **Pointer drift & takeover thresholds** ([`PointerMode`], [`moved_during_action`],
//!   [`MovementWatcher`], [`watch_movement`], [`align_windows_pointer`]): distinguishes harmless
//!   sub-pixel/controller stick drift (`25 px/s`, `<= 64 px` ceiling, `<= 150 ms` stall clamp)
//!   from deliberate user mouse takeover.
//! - **Windows keyboard latching & gamepad exclusion** ([`WindowsKeyboard`], [`windows_keys`],
//!   [`windows_typing`], [`IDLE_KEYS`]): discounts pre-latched locks/IME/media/F13-F24 keys until
//!   their first release or fresh press, excludes XInput/Windows gamepad virtual keys
//!   (`0xC3..=0xDA`), and distinguishes pre-existing stuck keys (`stuck`) from live takeover.
//! - **Click & keystroke edge accounting** ([`PressCounter`], [`StrokeCounter`],
//!   [`HandsSnapshot`], [`HandsAllowance`]): catches sub-poll physical clicks via bit `0` of
//!   `GetAsyncKeyState` while discounting modifiers and SkyStrike's own credited synthetic input.
//! - **Exact 65,536-step virtual-desktop click encoding** ([`windows_click_records`],
//!   [`windows_click_bytes`], [`windows_click_tagged_bytes`]): ceiling-encoded multi-monitor pixel
//!   mapping with strict floor round-trip verification so display topology races fail closed.
//! - **Foreground window handoff settling & per-codepoint Windows typing** ([`wait_for_foreground`],
//!   [`is_passing_window_class`], [`type_windows_text`], [`mac_text`]): rides out transient
//!   `NULL` / taskbar (`Shell_TrayWnd`) focus gaps (`<= 400 ms`) while aborting immediately if
//!   the user takes over or focus lands on an unexpected window.
//! - **Monotonic release gates** ([`wait_for_release`], [`wait_for_approval_release`],
//!   [`wait_for_skystrike_approval_release`], [`wait_for_enter_release`]): waits up to `600 ms`
//!   for submitting `Enter` or approval chords to lift while rejecting any newly pressed or
//!   re-pressed key, mouse button, or focus interruption.
//! - **Physical vs SkyStrike-injected takeover detector** ([`OsInputGuard`]): fuses Win32
//!   low-level hook flags (`LLKHF_INJECTED`, `LLMHF_INJECTED`) and `SKYSTRIKE_EXTRA_INFO`
//!   (`"SKYS"`, `0x534B_5953`) with OpenSky's `150 ms` Escape-remapper window, active pointer
//!   borrow windows, PTT (`VK_RCONTROL`), and hardware `F8` confirmation exclusions.

use std::collections::BTreeSet;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::WinError;

use crate::hooks::{self, InputOrigin, SKYSTRIKE_EXTRA_INFO};

/// First Windows virtual-key code scanned for typing takeover (`VK_BACK = 8`).
pub const VK_SCAN_START: u16 = 8;
/// One-past-last Windows virtual-key code scanned for typing takeover (`223`).
pub const VK_SCAN_END_EXCLUSIVE: u16 = 223;
/// First Windows gamepad virtual-key code (`VK_GAMEPAD_A = 0xC3`).
pub const GAMEPAD_VK_FIRST: u16 = 0xC3;
/// Last Windows gamepad virtual-key code (`VK_GAMEPAD_RIGHT_THUMBSTICK_LEFT = 0xDA`).
pub const GAMEPAD_VK_LAST: u16 = 0xDA;

/// Virtual-key codes of physical mouse buttons tracked by [`PressCounter`]:
/// `VK_LBUTTON` (1), `VK_RBUTTON` (2), `VK_MBUTTON` (4), `VK_XBUTTON1` (5), `VK_XBUTTON2` (6).
/// Note that `3` is `VK_CANCEL`, not a mouse button.
pub const MOUSE_BUTTON_VKS: [u16; 5] = [1, 2, 4, 5, 6];

/// Primary mouse button virtual-key codes checked for active drag/press contention.
pub const PRIMARY_MOUSE_BUTTON_VKS: [u16; 3] = [1, 2, 4];

/// Modifier virtual-key codes excluded from standalone stroke counts in [`StrokeCounter`]:
/// `VK_SHIFT` (16), `VK_CONTROL` (17), `VK_MENU` (18), `VK_LWIN` (91), `VK_RWIN` (92),
/// `VK_LSHIFT`..=`VK_RMENU` (`0xA0..=0xA5`).
pub const MODIFIER_VKS: [u16; 11] = [16, 17, 18, 91, 92, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5];

/// OpenSky's `Ctrl+Shift+Enter` approval chord (including left/right modifier variants).
pub const APPROVAL_RELEASE_VKS: [u16; 7] = [13, 16, 17, 0xA0, 0xA1, 0xA2, 0xA3];

/// SkyStrike's hardware `F8` (`0x77`) + `Ctrl+Shift+Enter` approval release set.
pub const SKYSTRIKE_APPROVAL_RELEASE_VKS: [u16; 8] = [0x77, 13, 16, 17, 0xA0, 0xA1, 0xA2, 0xA3];

/// Default key set (`VK_RETURN = 13`) awaited by [`wait_for_enter_release`].
pub const DEFAULT_ENTER_RELEASE_VKS: [u16; 1] = [13];

/// `MOUSEEVENTF_MOVE (0x0001) | MOUSEEVENTF_VIRTUALDESK (0x4000) | MOUSEEVENTF_ABSOLUTE (0x8000)`.
pub const MOUSEEVENTF_MOVE_VIRTUAL_ABSOLUTE: u32 = 0xC001;

/// Byte size of a 64-bit Win32 `INPUT` structure (`40` bytes).
pub const WIN64_INPUT_STRUCT_SIZE: usize = 40;

/// Maximum cumulative logical-pixel stick drift allowed in [`PointerMode::Controller`] while waiting.
pub const CONTROLLER_MAX_TOTAL_DRIFT_PX: f64 = 64.0;
/// Maximum per-sample elapsed milliseconds credited toward stick drift (`150 ms` stall cap).
pub const CONTROLLER_MAX_SAMPLE_DT_MS: f64 = 150.0;
/// Milliseconds per logical pixel of allowed slow stick drift (`40 ms/px` = `25 px/s`).
pub const CONTROLLER_DRIFT_MS_PER_PX: f64 = 40.0;

/// Maximum duration (`400 ms`) to wait for a non-passing foreground window during focus handoff.
pub const FOREGROUND_SETTLE_TIMEOUT_MS: u64 = 400;
/// Poll interval (`5 ms`) while waiting for foreground focus handoff to settle.
pub const FOREGROUND_POLL_DELAY_MS: u64 = 5;
/// Per-codepoint pacing (`15 ms`) for safe Windows text injection (prevents Notepad `VK_PACKET` repeats).
pub const WINDOWS_TYPE_CHAR_DELAY_MS: u64 = 15;

/// Maximum duration (`600 ms`) to wait for approval or submit keys to lift before failing closed.
pub const RELEASE_TIMEOUT_MS: u64 = 600;
/// Poll interval (`12 ms`) while waiting for approval or submit keys to lift.
pub const RELEASE_POLL_DELAY_MS: u64 = 12;

/// Remapper/text-expander forwarding window (`150 ms`) after SkyStrike injects its own `Escape`
/// during which a re-injected (`OtherInjected`) `Escape` is discounted as SkyStrike's own key.
pub const ESCAPE_REMAPPER_WINDOW_MS: u64 = 150;

/// Win32 `KBDLLHOOKSTRUCT::flags` bitmask indicating synthetic injection
/// (`LLKHF_INJECTED = 0x10` | `LLKHF_LOWER_IL_INJECTED = 0x02`).
/// Note: bit `0x01` is `LLKHF_EXTENDED` and MUST NOT be treated as injected.
pub const KBDLL_INJECTED_FLAGS_MASK: u32 = 0x0000_0010 | 0x0000_0002;

/// Win32 `MSLLHOOKSTRUCT::flags` bitmask indicating synthetic injection
/// (`LLMHF_INJECTED = 0x01` | `LLMHF_LOWER_IL_INJECTED = 0x02`).
pub const MSLL_INJECTED_FLAGS_MASK: u32 = 0x0000_0001 | 0x0000_0002;

/// Virtual-key codes that neither type, move, nor modify other keys when held continuously
/// (locks, IME toggles, `F13..=F24`, controller navigation, browser, volume, media, app launch,
/// and unassigned codes).
///
/// An IME, media driver, or macro pad can leave one of these reported down indefinitely.
/// [`WindowsKeyboard`] discounts such a key *only* when its down state predates `begin()`, and
/// cancels the exception on the first release or fresh press.
pub const IDLE_KEYS: [u16; 75] = [
    // Pause, Caps Lock, Kana/Hangul, IME On, Junja, Final, Hanja/Kanji, IME Off,
    // Convert, NonConvert, Accept, ModeChange (0x1B = Escape is intentionally excluded).
    0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1C, 0x1D, 0x1E, 0x1F,
    // Select, Print, Execute, PrintScreen, Help, Reserved, Sleep
    // (0x2D = Insert and 0x2E = Delete are intentionally excluded).
    0x29, 0x2A, 0x2B, 0x2C, 0x2F, 0x5E, 0x5F,
    // 0x7C..0xA0: F13..=F24 (0x7C..=0x87), unassigned, NumLock (0x90), ScrollLock (0x91),
    // OEM specific, unassigned up to 0x9F (0xA0 = VK_LSHIFT is excluded).
    0x7C, 0x7D, 0x7E, 0x7F, 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x8B,
    0x8C, 0x8D, 0x8E, 0x8F, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0x9B,
    0x9C, 0x9D, 0x9E, 0x9F,
    // 0xA6..0xBA: Browser keys (0xA6..=0xAC), Volume (0xAD..=0xAF), Media (0xB0..=0xB3),
    // App launch (0xB4..=0xB7), reserved (0xB8..=0xB9). (0xBA = VK_OEM_1 is excluded).
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE, 0xAF, 0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5,
    0xB6, 0xB7, 0xB8, 0xB9,
];

/// Errors emitted by OpenSky input-guard checks and physical takeover gates.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum InputGuardError {
    #[error("Paused · The pointer moved off target")]
    PointerOffTarget,
    #[error("Display changed. Ask again.")]
    DisplayChanged,
    #[error("Paused · The target changed. Ask again.")]
    TargetChanged,
    #[error("Paused · You took control")]
    UserTookControl,
    #[error(
        "Paused · A key is still held down. Press Ctrl, Shift and Alt once, then choose Carry on."
    )]
    KeyStuck,
    #[error("Cancelled")]
    Aborted,
    #[error("{0}")]
    Custom(String),
}

impl From<InputGuardError> for WinError {
    fn from(err: InputGuardError) -> Self {
        match err {
            InputGuardError::DisplayChanged => WinError::Os(err.to_string()),
            InputGuardError::PointerOffTarget
            | InputGuardError::TargetChanged
            | InputGuardError::UserTookControl
            | InputGuardError::KeyStuck
            | InputGuardError::Aborted
            | InputGuardError::Custom(_) => WinError::Aborted(err.to_string()),
        }
    }
}

/// Floating-point logical desktop coordinate (DIPs).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct LogicalPoint {
    pub x: f64,
    pub y: f64,
}

impl LogicalPoint {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn distance(self, other: Self) -> f64 {
        (self.x - other.x).hypot(self.y - other.y)
    }
}

impl From<(f64, f64)> for LogicalPoint {
    #[inline]
    fn from((x, y): (f64, f64)) -> Self {
        Self { x, y }
    }
}

impl From<(i32, i32)> for LogicalPoint {
    #[inline]
    fn from((x, y): (i32, i32)) -> Self {
        Self {
            x: f64::from(x),
            y: f64::from(y),
        }
    }
}

impl From<PixelPoint> for LogicalPoint {
    #[inline]
    fn from(p: PixelPoint) -> Self {
        Self {
            x: f64::from(p.x),
            y: f64::from(p.y),
        }
    }
}

/// Integer desktop/screen coordinate (DIPs or physical Win32 pixels depending on stage).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct PixelPoint {
    pub x: i32,
    pub y: i32,
}

impl PixelPoint {
    #[inline]
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub const fn to_logical(self) -> LogicalPoint {
        LogicalPoint {
            x: self.x as f64,
            y: self.y as f64,
        }
    }

    #[inline]
    pub fn distance(self, other: Self) -> f64 {
        self.to_logical().distance(other.to_logical())
    }
}

impl From<(i32, i32)> for PixelPoint {
    #[inline]
    fn from((x, y): (i32, i32)) -> Self {
        Self { x, y }
    }
}

/// Euclidean distance between two logical screen coordinates (`Math.hypot(a.x - b.x, a.y - b.y)`).
#[inline]
pub fn distance(a: LogicalPoint, b: LogicalPoint) -> f64 {
    a.distance(b)
}

/// Pointer takeover sensitivity profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PointerMode {
    /// Strictest profile (`5 px` during actions, `6 px` while watching model waits).
    Sensitive,
    /// Windows default (`10 px` tolerance for subtle desk/trackpad jitter).
    Standard,
    /// Gamepad/stick profile (`16 px` jump limit, follows gradual drift up to `25 px/s` and `64 px` total).
    Controller,
}

impl PointerMode {
    /// Resolves a preference string with bounded platform defaults (`"win32"` / `"windows"` ->
    /// [`PointerMode::Standard`]; all other platforms -> [`PointerMode::Sensitive`]).
    pub fn parse_for_platform(value: Option<&str>, platform: &str) -> Self {
        match value {
            Some("sensitive") => Self::Sensitive,
            Some("standard") => Self::Standard,
            Some("controller") => Self::Controller,
            _ if platform == "win32" || platform == "windows" => Self::Standard,
            _ => Self::Sensitive,
        }
    }

    /// Resolves a preference string for the current compile-time target OS.
    pub fn parse_for_current_os(value: Option<&str>) -> Self {
        Self::parse_for_platform(value, std::env::consts::OS)
    }

    /// Canonical lowercase mode identifier matching OpenSky's `pointerMode`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sensitive => "sensitive",
            Self::Standard => "standard",
            Self::Controller => "controller",
        }
    }

    /// Maximum logical-pixel offset allowed from the intended target during an active gesture.
    pub const fn limit_px(self) -> f64 {
        match self {
            Self::Sensitive => 5.0,
            Self::Standard => 10.0,
            Self::Controller => 16.0,
        }
    }

    /// Maximum per-sample logical-pixel jump allowed while watching idle pointer movement
    /// (`Math.max(6, limits[mode])`).
    pub const fn watch_limit_px(self) -> f64 {
        match self {
            Self::Sensitive => 6.0,
            Self::Standard => 10.0,
            Self::Controller => 16.0,
        }
    }
}

impl Default for PointerMode {
    fn default() -> Self {
        Self::parse_for_current_os(None)
    }
}

impl std::fmt::Display for PointerMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Pure function equivalent of OpenSky's `pointerMode(value, platform)`.
#[inline]
pub fn pointer_mode(value: Option<&str>, platform: &str) -> PointerMode {
    PointerMode::parse_for_platform(value, platform)
}

/// Checks whether the pointer drifted beyond `mode`'s action limit relative to `expected`.
///
/// Always measures from the intended target position (`expected`) so a tolerated offset on one
/// step can never accumulate across subsequent steps.
#[inline]
pub fn moved_during_action(
    mode: PointerMode,
    expected: LogicalPoint,
    current: LogicalPoint,
) -> bool {
    distance(expected, current) > mode.limit_px()
}

/// String-configured convenience wrapper matching `movedDuringAction(mode, expected, current)`.
#[inline]
pub fn moved_during_action_str(
    mode: Option<&str>,
    platform: &str,
    expected: LogicalPoint,
    current: LogicalPoint,
) -> bool {
    moved_during_action(pointer_mode(mode, platform), expected, current)
}

/// Stateful movement watcher for a single model wait (`watchMovement(mode)`).
///
/// Only [`PointerMode::Controller`] follows gradual stick drift:
/// - Compares offset against `watch_limit_px()` *before* updating the anchor.
/// - Caps total excursion from `origin` to `64` logical pixels.
/// - Caps per-sample elapsed time to `150 ms` (`<= 3.75 px` per sample at `25 px/s`) so neither
///   an event-loop stall nor rapid micro-steps can mask a deliberate user takeover.
#[derive(Debug, Clone)]
pub struct MovementWatcher {
    mode: PointerMode,
    limit: f64,
    origin: Option<LogicalPoint>,
    anchor: LogicalPoint,
    previous_ms: f64,
}

impl MovementWatcher {
    pub const fn new(mode: PointerMode) -> Self {
        Self {
            mode,
            limit: mode.watch_limit_px(),
            origin: None,
            anchor: LogicalPoint::new(0.0, 0.0),
            previous_ms: 0.0,
        }
    }

    pub const fn mode(&self) -> PointerMode {
        self.mode
    }

    pub const fn origin(&self) -> Option<LogicalPoint> {
        self.origin
    }

    pub const fn anchor(&self) -> Option<LogicalPoint> {
        if self.origin.is_some() {
            Some(self.anchor)
        } else {
            None
        }
    }

    pub fn reset(&mut self) {
        self.origin = None;
        self.anchor = LogicalPoint::new(0.0, 0.0);
        self.previous_ms = 0.0;
    }

    /// Observes `point` at monotonic timestamp `now_ms`. Returns `true` if user pointer takeover
    /// is detected.
    pub fn sample(&mut self, point: LogicalPoint, now_ms: f64) -> bool {
        let Some(origin) = self.origin else {
            self.origin = Some(point);
            self.anchor = point;
            self.previous_ms = now_ms;
            return false;
        };

        let offset = distance(self.anchor, point);
        if offset > self.limit {
            return true;
        }

        if self.mode == PointerMode::Controller {
            if distance(origin, point) > CONTROLLER_MAX_TOTAL_DRIFT_PX {
                return true;
            }
            // Allow up to 25 logical pixels per second of slow stick drift.
            let clamped_dt = (now_ms - self.previous_ms).clamp(0.0, CONTROLLER_MAX_SAMPLE_DT_MS);
            let allowance = clamped_dt / CONTROLLER_DRIFT_MS_PER_PX;
            self.previous_ms = now_ms;
            let fraction = if offset != 0.0 {
                (allowance / offset).min(1.0)
            } else {
                0.0
            };
            self.anchor = LogicalPoint {
                x: self.anchor.x + (point.x - self.anchor.x) * fraction,
                y: self.anchor.y + (point.y - self.anchor.y) * fraction,
            };
        }

        false
    }
}

/// Constructs a fresh [`MovementWatcher`] for a model wait (`watchMovement(mode)`).
#[inline]
pub const fn watch_movement(mode: PointerMode) -> MovementWatcher {
    MovementWatcher::new(mode)
}

/// Realigns the Windows cursor onto `target` before clicking (`alignWindowsPointer`).
///
/// Windows dispatches clicks wherever the cursor sits. Tolerance (`mode`) is used *only* to decide
/// whether to retry a slightly drifting pointer once — never to accept a nearby off-target click.
pub fn align_windows_pointer(
    target: PixelPoint,
    current: PixelPoint,
    dip_to_screen: impl Fn(PixelPoint) -> PixelPoint,
    mut get_cursor_dip: impl FnMut() -> PixelPoint,
    mut move_physical: impl FnMut(PixelPoint),
    mode: Option<PointerMode>,
) -> Result<(), InputGuardError> {
    if current == target {
        return Ok(());
    }
    let physical = dip_to_screen(target);
    move_physical(physical);
    let observed = get_cursor_dip();
    if observed == target {
        return Ok(());
    }
    if let Some(m) = mode
        && !moved_during_action(m, target.to_logical(), observed.to_logical())
    {
        move_physical(physical);
        if get_cursor_dip() == target {
            return Ok(());
        }
    }
    Err(InputGuardError::PointerOffTarget)
}

/// Live Win32 cursor alignment in physical screen pixels (`GetCursorPos` + `SetCursorPos`).
#[cfg(windows)]
pub fn align_windows_pointer_live(
    target_physical: PixelPoint,
    mode: Option<PointerMode>,
) -> Result<(), InputGuardError> {
    use windows::Win32::UI::WindowsAndMessaging::SetCursorPos;

    let current = current_cursor_pixel().ok_or(InputGuardError::TargetChanged)?;
    let mut move_failed = false;
    let res = align_windows_pointer(
        target_physical,
        current,
        |p| p,
        || {
            current_cursor_pixel().unwrap_or(PixelPoint::new(
                target_physical.x.saturating_add(1),
                target_physical.y,
            ))
        },
        |p| {
            if unsafe { SetCursorPos(p.x, p.y) }.is_err() {
                move_failed = true;
            }
        },
        mode,
    );
    if move_failed && res.is_err() {
        return Err(InputGuardError::PointerOffTarget);
    }
    res
}

/// Returns `true` if `vk` is in [`IDLE_KEYS`] (locks, IME, F13-F24, browser/media/volume/app keys).
#[inline]
pub fn is_idle_key(vk: u16) -> bool {
    matches!(
        vk,
        0x13..=0x1A
            | 0x1C..=0x1F
            | 0x29..=0x2C
            | 0x2F
            | 0x5E..=0x5F
            | 0x7C..=0x9F
            | 0xA6..=0xB9
    )
}

/// Returns `true` if `vk` is a Windows XInput/Gamepad virtual-key code (`0xC3..=0xDA`).
#[inline]
pub const fn is_gamepad_vk(vk: u16) -> bool {
    vk >= GAMEPAD_VK_FIRST && vk <= GAMEPAD_VK_LAST
}

/// Returns `true` if `vk` is one of the 5 tracked physical mouse button VKs (`1, 2, 4, 5, 6`).
#[inline]
pub const fn is_mouse_button_vk(vk: u16) -> bool {
    matches!(vk, 1 | 2 | 4 | 5 | 6)
}

/// Returns `true` if `vk` is a Shift, Ctrl, Alt, or Windows modifier key.
#[inline]
pub const fn is_modifier_vk(vk: u16) -> bool {
    matches!(vk, 16 | 17 | 18 | 91 | 92 | 0xA0..=0xA5)
}

/// Collects all currently held keyboard virtual-key codes in `8..223`, excluding Windows gamepad
/// states (`0xC3..=0xDA`), matching OpenSky's `windowsKeys(held)`.
pub fn windows_keys(mut held: impl FnMut(u16) -> i16) -> Vec<u16> {
    let mut keys = Vec::new();
    for vk in VK_SCAN_START..VK_SCAN_END_EXCLUSIVE {
        if is_gamepad_vk(vk) {
            continue;
        }
        if held(vk) < 0 {
            keys.push(vk);
        }
    }
    keys
}

/// Returns `true` when any non-gamepad keyboard key in `8..223` is held down (`windowsTyping`).
pub fn windows_typing(mut held: impl FnMut(u16) -> i16) -> bool {
    for vk in VK_SCAN_START..VK_SCAN_END_EXCLUSIVE {
        if is_gamepad_vk(vk) {
            continue;
        }
        if held(vk) < 0 {
            return true;
        }
    }
    false
}

/// Stateful Windows keyboard latch & stuck-key tracker (`windowsKeyboard(read)`).
///
/// - Discounts [`IDLE_KEYS`] that were *already* reported down when [`Self::begin`] ran, ending
///   the exception as soon as the key is observed released (`state >= 0`) or freshly pressed
///   (`(state & 1) != 0`).
/// - Tracks non-idle keys that were already down at [`Self::begin`] in `before`; if one of them
///   remains continuously held (`Self::is_stuck`), the caller can surface an actionable
///   "key is still held down" recovery notice instead of misattributing it to a live takeover.
#[derive(Debug, Clone, Default)]
pub struct WindowsKeyboard {
    latched: BTreeSet<u16>,
    before: BTreeSet<u16>,
}

impl WindowsKeyboard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Snapshots pre-existing idle keys and stuck keys at the start of a request (`held.begin`).
    pub fn begin(&mut self, mut read: impl FnMut(u16) -> i16) {
        self.latched.clear();
        self.before.clear();
        for key in IDLE_KEYS {
            if read(key) < 0 {
                self.latched.insert(key);
            }
        }
        for vk in VK_SCAN_START..VK_SCAN_END_EXCLUSIVE {
            if is_gamepad_vk(vk) {
                continue;
            }
            if self.held(vk, &mut read) < 0 {
                self.before.insert(vk);
            }
        }
    }

    /// Filters a single `GetAsyncKeyState`-style sample (`i16`, negative = currently down,
    /// bit `0` = pressed since last query) through the pre-request idle latch.
    pub fn held(&mut self, key: u16, read: impl FnOnce(u16) -> i16) -> i16 {
        let state = read(key);
        if state >= 0 {
            self.before.remove(&key);
        }
        if !self.latched.contains(&key) {
            return state;
        }
        if state < 0 && (state & 1) == 0 {
            return 0;
        }
        self.latched.remove(&key);
        state
    }

    /// Returns all currently held non-gamepad keyboard VKs after discounting latched idle keys.
    pub fn held_keys(&mut self, mut read: impl FnMut(u16) -> i16) -> Vec<u16> {
        windows_keys(|vk| self.held(vk, &mut read))
    }

    /// Returns `true` when any non-latched, non-gamepad key in `8..223` is held down.
    pub fn is_typing(&mut self, mut read: impl FnMut(u16) -> i16) -> bool {
        // Short-circuit on first held key, matching `windowsTyping(held)`.
        windows_typing(|vk| self.held(vk, &mut read))
    }

    /// Returns `true` if a non-idle key held *before* [`Self::begin`] is still continuously down
    /// (`held.stuck()`).
    pub fn is_stuck(&mut self, mut read: impl FnMut(u16) -> i16) -> bool {
        let mut stuck = false;
        for vk in VK_SCAN_START..VK_SCAN_END_EXCLUSIVE {
            if is_gamepad_vk(vk) {
                continue;
            }
            if self.held(vk, &mut read) < 0 && self.before.contains(&vk) {
                stuck = true;
            }
        }
        stuck
    }

    pub const fn latched_keys(&self) -> &BTreeSet<u16> {
        &self.latched
    }

    pub const fn preexisting_keys(&self) -> &BTreeSet<u16> {
        &self.before
    }
}

/// Encoded Win32 `MOUSEINPUT` record produced by [`windows_click_records`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaggedMouseRecord {
    pub dx: i32,
    pub dy: i32,
    pub mouse_data: u32,
    pub dw_flags: u32,
    pub time: u32,
    pub dw_extra_info: usize,
}

/// Ceiling-encodes a 0-based pixel coordinate `value` across virtual desktop `size` into Windows'
/// `0..65536` absolute coordinate space, verifying that Windows' floor decoding lands back on the
/// exact pixel (`Math.floor((encoded * size) / 65536) === value`).
pub fn encode_virtual_desktop_step(value: i64, size: i64) -> Result<i32, InputGuardError> {
    if size <= 0 || size > 65_536 || value < 0 || value >= size {
        return Err(InputGuardError::DisplayChanged);
    }
    let val128 = i128::from(value);
    let size128 = i128::from(size);
    let encoded = (val128 * 65_536 + size128 - 1) / size128;
    if !(0..65_536).contains(&encoded) || (encoded * size128) / 65_536 != val128 {
        return Err(InputGuardError::DisplayChanged);
    }
    i32::try_from(encoded).map_err(|_| InputGuardError::DisplayChanged)
}

/// Builds a move-then-press/release sequence of [`TaggedMouseRecord`]s across the virtual desktop
/// `[left, top, width, height]`, tagged with [`SKYSTRIKE_EXTRA_INFO`] so SkyStrike's low-level
/// hooks classify them as [`InputOrigin::SkyStrike`].
pub fn windows_click_records(
    point: PixelPoint,
    virtual_area: [i32; 4],
    down_flag: u32,
    count: u8,
) -> Result<Vec<TaggedMouseRecord>, InputGuardError> {
    let [left, top, width, height] = virtual_area;
    let dx = encode_virtual_desktop_step(i64::from(point.x) - i64::from(left), i64::from(width))?;
    let dy = encode_virtual_desktop_step(i64::from(point.y) - i64::from(top), i64::from(height))?;

    let up_flag = down_flag
        .checked_mul(2)
        .ok_or(InputGuardError::DisplayChanged)?;
    let total_records = 1 + usize::from(count) * 2;
    let mut records = Vec::with_capacity(total_records);

    records.push(TaggedMouseRecord {
        dx,
        dy,
        mouse_data: 0,
        dw_flags: MOUSEEVENTF_MOVE_VIRTUAL_ABSOLUTE,
        time: 0,
        dw_extra_info: SKYSTRIKE_EXTRA_INFO,
    });
    for _ in 0..count {
        records.push(TaggedMouseRecord {
            dx: 0,
            dy: 0,
            mouse_data: 0,
            dw_flags: down_flag,
            time: 0,
            dw_extra_info: SKYSTRIKE_EXTRA_INFO,
        });
        records.push(TaggedMouseRecord {
            dx: 0,
            dy: 0,
            mouse_data: 0,
            dw_flags: up_flag,
            time: 0,
            dw_extra_info: SKYSTRIKE_EXTRA_INFO,
        });
    }
    Ok(records)
}

fn serialize_win64_mouse_records(
    records: &[TaggedMouseRecord],
    include_extra_tag: bool,
) -> Vec<u8> {
    let mut buf = vec![0u8; records.len() * WIN64_INPUT_STRUCT_SIZE];
    for (i, rec) in records.iter().enumerate() {
        let base = i * WIN64_INPUT_STRUCT_SIZE;
        // Offset 0..4: INPUT_MOUSE (0u32) — already zeroed.
        if i == 0 {
            buf[base + 8..base + 12].copy_from_slice(&rec.dx.to_le_bytes());
            buf[base + 12..base + 16].copy_from_slice(&rec.dy.to_le_bytes());
        }
        buf[base + 16..base + 20].copy_from_slice(&rec.mouse_data.to_le_bytes());
        buf[base + 20..base + 24].copy_from_slice(&rec.dw_flags.to_le_bytes());
        buf[base + 24..base + 28].copy_from_slice(&rec.time.to_le_bytes());
        if include_extra_tag {
            buf[base + 32..base + 40].copy_from_slice(&(rec.dw_extra_info as u64).to_le_bytes());
        }
    }
    buf
}

/// Exact byte-for-byte port of OpenSky's 64-bit `windowsClick(point, area, flag, count)` (`40`
/// bytes per `INPUT` record).
pub fn windows_click_bytes(
    point: PixelPoint,
    virtual_area: [i32; 4],
    down_flag: u32,
    count: u8,
) -> Result<Vec<u8>, InputGuardError> {
    let records = windows_click_records(point, virtual_area, down_flag, count)?;
    Ok(serialize_win64_mouse_records(&records, false))
}

/// Same 40-byte x64 `INPUT` buffer as [`windows_click_bytes`], additionally stamping
/// [`SKYSTRIKE_EXTRA_INFO`] at offset `32..40` (`MOUSEINPUT::dwExtraInfo`).
pub fn windows_click_tagged_bytes(
    point: PixelPoint,
    virtual_area: [i32; 4],
    down_flag: u32,
    count: u8,
) -> Result<Vec<u8>, InputGuardError> {
    let records = windows_click_records(point, virtual_area, down_flag, count)?;
    Ok(serialize_win64_mouse_records(&records, true))
}

/// Converts [`windows_click_records`] directly into native Win32 `INPUT` structs tagged with
/// [`SKYSTRIKE_EXTRA_INFO`].
#[cfg(windows)]
pub fn windows_click_inputs(
    point: PixelPoint,
    virtual_area: [i32; 4],
    down_flag: u32,
    count: u8,
) -> Result<Vec<windows::Win32::UI::Input::KeyboardAndMouse::INPUT>, InputGuardError> {
    use windows::Win32::UI::Input::KeyboardAndMouse as km;

    let records = windows_click_records(point, virtual_area, down_flag, count)?;
    Ok(records
        .into_iter()
        .map(|r| km::INPUT {
            r#type: km::INPUT_MOUSE,
            Anonymous: km::INPUT_0 {
                mi: km::MOUSEINPUT {
                    dx: r.dx,
                    dy: r.dy,
                    mouseData: r.mouse_data,
                    dwFlags: km::MOUSE_EVENT_FLAGS(r.dw_flags),
                    time: r.time,
                    dwExtraInfo: r.dw_extra_info,
                },
            },
        })
        .collect())
}

/// Counts mouse button down transitions across `[1, 2, 4, 5, 6]`, catching both sub-poll presses
/// (`(state & 1) != 0`) and sustained holds whose bit `0` was consumed by an earlier caller
/// (`state < 0 && !down.contains(&key)`), matching OpenSky's `countPresses(read)`.
#[derive(Debug, Clone, Default)]
pub struct PressCounter {
    down_mask: u8,
    count: u64,
}

impl PressCounter {
    pub const fn new() -> Self {
        Self {
            down_mask: 0,
            count: 0,
        }
    }

    #[inline]
    const fn button_bit(vk: u16) -> Option<u8> {
        match vk {
            1 => Some(1 << 0),
            2 => Some(1 << 1),
            4 => Some(1 << 2),
            5 => Some(1 << 3),
            6 => Some(1 << 4),
            _ => None,
        }
    }

    /// Reads `key` via `read` and updates click count if `key` is a tracked mouse button.
    pub fn held(&mut self, key: u16, read: impl FnOnce(u16) -> i16) -> i16 {
        let state = read(key);
        let Some(bit) = Self::button_bit(key) else {
            return state;
        };
        let was_down = (self.down_mask & bit) != 0;
        if (state & 1) != 0 || (state < 0 && !was_down) {
            self.count += 1;
        }
        if state < 0 {
            self.down_mask |= bit;
        } else {
            self.down_mask &= !bit;
        }
        state
    }

    /// Polls all 5 mouse buttons (`1, 2, 4, 5, 6`) and returns the cumulative press count.
    pub fn clicks(&mut self, mut read: impl FnMut(u16) -> i16) -> u64 {
        for btn in MOUSE_BUTTON_VKS {
            self.held(btn, &mut read);
        }
        self.count
    }

    /// Returns `true` if any primary mouse button (`1, 2, 4`) is currently held down.
    pub fn is_pressing(&mut self, mut read: impl FnMut(u16) -> i16) -> bool {
        let mut any = false;
        for btn in PRIMARY_MOUSE_BUTTON_VKS {
            if self.held(btn, &mut read) < 0 {
                any = true;
            }
        }
        any
    }

    pub const fn current_count(&self) -> u64 {
        self.count
    }
}

/// Counts non-modifier keyboard key-down transitions across `8..223` (excluding gamepad VKs),
/// matching OpenSky's `countStrokes(held)`.
#[derive(Debug, Clone, Default)]
pub struct StrokeCounter {
    down: [u64; 4],
    count: u64,
}

impl StrokeCounter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Scans all keyboard VKs via `held`, increments the counter for each newly pressed
    /// non-modifier key, and returns the cumulative stroke count.
    pub fn sample(&mut self, mut held: impl FnMut(u16) -> i16) -> u64 {
        let mut now = [0u64; 4];
        for vk in VK_SCAN_START..VK_SCAN_END_EXCLUSIVE {
            if is_gamepad_vk(vk) {
                continue;
            }
            if held(vk) < 0 {
                let word = (vk >> 6) as usize;
                let bit = 1u64 << (vk & 63);
                now[word] |= bit;
                if (self.down[word] & bit) == 0 && !is_modifier_vk(vk) {
                    self.count += 1;
                }
            }
        }
        self.down = now;
        self.count
    }

    pub const fn current_count(&self) -> u64 {
        self.count
    }
}

/// Timestamped snapshot of observed mouse clicks and non-modifier keystrokes (`guard.hands()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HandsSnapshot {
    pub at_ms: u64,
    pub clicks: u64,
    pub strokes: u64,
}

/// Expected click/stroke delta authorized by SkyStrike's own injected events or an explicit user
/// approval gesture (`allowed: { clicks, strokes }`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HandsAllowance {
    pub clicks: u64,
    pub strokes: u64,
}

impl HandsSnapshot {
    /// Returns `true` if `current` exceeds `baseline` by more than `allowance` in either clicks
    /// or strokes.
    #[inline]
    pub const fn user_intervened_since(self, current: Self, allowance: HandsAllowance) -> bool {
        current.clicks.saturating_sub(self.clicks) > allowance.clicks
            || current.strokes.saturating_sub(self.strokes) > allowance.strokes
    }
}

/// Returns `true` for transient Win32 shell/taskbar window classes that briefly hold focus (< 15 ms)
/// while Windows transfers keyboard focus between applications (`native.js:passing`).
pub fn is_passing_window_class(class_name: &str) -> bool {
    matches!(
        class_name.trim(),
        "Shell_TrayWnd"
            | "Shell_SecondaryTrayWnd"
            | "NotifyIconOverflowWindow"
            | "TopLevelWindowForOverflowXamlIsland"
    )
}

enum ForegroundStep<CheckFut, DelayFut> {
    PollWindow,
    Delaying(Pin<Box<DelayFut>>),
    Checking(Pin<Box<CheckFut>>),
    Finished,
}

struct WaitForForegroundInner<W, ActiveFn, CheckFn, CheckFut, DelayFn, DelayFut, NowFn, PassingFn> {
    active: ActiveFn,
    check: CheckFn,
    delay: DelayFn,
    now_ms: NowFn,
    expected: Option<W>,
    passing: PassingFn,
    deadline: Option<u64>,
    step: ForegroundStep<CheckFut, DelayFut>,
}

/// Future returned by [`wait_for_foreground`].
type WaitForForegroundBox<W, ActiveFn, CheckFn, CheckFut, DelayFn, DelayFut, NowFn, PassingFn> =
    Box<
        WaitForForegroundInner<W, ActiveFn, CheckFn, CheckFut, DelayFn, DelayFut, NowFn, PassingFn>,
    >;

pub struct WaitForForegroundFuture<
    W,
    ActiveFn,
    CheckFn,
    CheckFut,
    DelayFn,
    DelayFut,
    NowFn,
    PassingFn,
>(WaitForForegroundBox<W, ActiveFn, CheckFn, CheckFut, DelayFn, DelayFut, NowFn, PassingFn>);

impl<W, ActiveFn, CheckFn, CheckFut, DelayFn, DelayFut, NowFn, PassingFn> Future
    for WaitForForegroundFuture<W, ActiveFn, CheckFn, CheckFut, DelayFn, DelayFut, NowFn, PassingFn>
where
    W: Copy + Eq,
    ActiveFn: FnMut() -> Option<W>,
    CheckFn: FnMut() -> CheckFut,
    CheckFut: Future<Output = Result<(), InputGuardError>>,
    DelayFn: FnMut(u64) -> DelayFut,
    DelayFut: Future<Output = ()>,
    NowFn: FnMut() -> u64,
    PassingFn: FnMut(W) -> bool,
{
    type Output = Result<Option<W>, InputGuardError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let inner = &mut *self.0;
        loop {
            match &mut inner.step {
                ForegroundStep::PollWindow => {
                    let deadline = *inner.deadline.get_or_insert_with(|| {
                        (inner.now_ms)().saturating_add(FOREGROUND_SETTLE_TIMEOUT_MS)
                    });
                    let window = (inner.active)();
                    if window.is_some_and(|w| Some(w) == inner.expected || !(inner.passing)(w))
                        || (inner.now_ms)() >= deadline
                    {
                        inner.step = ForegroundStep::Finished;
                        return Poll::Ready(Ok(window));
                    }
                    let fut = Box::pin((inner.delay)(FOREGROUND_POLL_DELAY_MS));
                    inner.step = ForegroundStep::Delaying(fut);
                }
                ForegroundStep::Delaying(fut) => match fut.as_mut().poll(cx) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(()) => {
                        let check_fut = Box::pin((inner.check)());
                        inner.step = ForegroundStep::Checking(check_fut);
                    }
                },
                ForegroundStep::Checking(fut) => match fut.as_mut().poll(cx) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(Ok(())) => {
                        inner.step = ForegroundStep::PollWindow;
                    }
                    Poll::Ready(Err(err)) => {
                        inner.step = ForegroundStep::Finished;
                        return Poll::Ready(Err(err));
                    }
                },
                ForegroundStep::Finished => {
                    panic!("WaitForForegroundFuture polled after completion")
                }
            }
        }
    }
}

/// Waits up to [`FOREGROUND_SETTLE_TIMEOUT_MS`] (`400 ms`) in [`FOREGROUND_POLL_DELAY_MS`] (`5 ms`)
/// increments while Windows reports `None` or a transient `passing` window (such as the taskbar)
/// during focus handoff (`foreground(active, check, delay, { expected, passing })`).
///
/// If `expected` itself is a passing window (e.g., the user intentionally targeted the taskbar),
/// it returns immediately without waiting. `check` runs after every pause to catch user takeover.
pub fn wait_for_foreground<W, ActiveFn, CheckFn, CheckFut, DelayFn, DelayFut, NowFn, PassingFn>(
    active: ActiveFn,
    check: CheckFn,
    delay: DelayFn,
    now_ms: NowFn,
    expected: Option<W>,
    passing: PassingFn,
) -> WaitForForegroundFuture<W, ActiveFn, CheckFn, CheckFut, DelayFn, DelayFut, NowFn, PassingFn>
where
    W: Copy + Eq,
    ActiveFn: FnMut() -> Option<W>,
    CheckFn: FnMut() -> CheckFut,
    CheckFut: Future<Output = Result<(), InputGuardError>>,
    DelayFn: FnMut(u64) -> DelayFut,
    DelayFut: Future<Output = ()>,
    NowFn: FnMut() -> u64,
    PassingFn: FnMut(W) -> bool,
{
    WaitForForegroundFuture(Box::new(WaitForForegroundInner {
        active,
        check,
        delay,
        now_ms,
        expected,
        passing,
        deadline: None,
        step: ForegroundStep::PollWindow,
    }))
}

/// Normalizes `\r\n` and standalone `\r` into `\n` (`text.replace(/\r\n?/g, "\n")`).
pub fn normalize_windows_newlines(text: &str) -> String {
    if !text.as_bytes().contains(&b'\r') {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\r' {
            if chars.peek() == Some(&'\n') {
                let _ = chars.next();
            }
            out.push('\n');
        } else {
            out.push(c);
        }
    }
    out
}

enum TypeTextStep<W, CheckFut, TypeFut, DelayFut> {
    NextChar,
    InitialCheck {
        ch: char,
        fut: Pin<Box<CheckFut>>,
    },
    SettleForeground {
        ch: char,
        expected_target: W,
        deadline: u64,
    },
    ForegroundDelay {
        ch: char,
        expected_target: W,
        deadline: u64,
        fut: Pin<Box<DelayFut>>,
    },
    ForegroundCheck {
        ch: char,
        expected_target: W,
        deadline: u64,
        fut: Pin<Box<CheckFut>>,
    },
    Typing {
        fut: Pin<Box<TypeFut>>,
    },
    PostCharDelay {
        fut: Pin<Box<DelayFut>>,
    },
    Finished,
}

struct TypeWindowsTextInner<
    W,
    ActiveFn,
    PassingFn,
    TypeFn,
    TypeFut,
    CheckFn,
    CheckFut,
    DelayFn,
    DelayFut,
    NowFn,
> {
    chars: std::vec::IntoIter<char>,
    target: Option<W>,
    active: ActiveFn,
    passing: PassingFn,
    type_char: TypeFn,
    check: CheckFn,
    delay: DelayFn,
    now_ms: NowFn,
    step: TypeTextStep<W, CheckFut, TypeFut, DelayFut>,
}

/// Future returned by [`type_windows_text`].
type TypeWindowsTextBox<
    W,
    ActiveFn,
    PassingFn,
    TypeFn,
    TypeFut,
    CheckFn,
    CheckFut,
    DelayFn,
    DelayFut,
    NowFn,
> = Box<
    TypeWindowsTextInner<
        W,
        ActiveFn,
        PassingFn,
        TypeFn,
        TypeFut,
        CheckFn,
        CheckFut,
        DelayFn,
        DelayFut,
        NowFn,
    >,
>;

pub struct TypeWindowsTextFuture<
    W,
    ActiveFn,
    PassingFn,
    TypeFn,
    TypeFut,
    CheckFn,
    CheckFut,
    DelayFn,
    DelayFut,
    NowFn,
>(
    TypeWindowsTextBox<
        W,
        ActiveFn,
        PassingFn,
        TypeFn,
        TypeFut,
        CheckFn,
        CheckFut,
        DelayFn,
        DelayFut,
        NowFn,
    >,
);

impl<W, ActiveFn, PassingFn, TypeFn, TypeFut, CheckFn, CheckFut, DelayFn, DelayFut, NowFn> Future
    for TypeWindowsTextFuture<
        W,
        ActiveFn,
        PassingFn,
        TypeFn,
        TypeFut,
        CheckFn,
        CheckFut,
        DelayFn,
        DelayFut,
        NowFn,
    >
where
    W: Copy + Eq,
    ActiveFn: FnMut() -> Option<W>,
    PassingFn: FnMut(W) -> bool,
    TypeFn: FnMut(char) -> TypeFut,
    TypeFut: Future<Output = Result<(), InputGuardError>>,
    CheckFn: FnMut() -> CheckFut,
    CheckFut: Future<Output = Result<(), InputGuardError>>,
    DelayFn: FnMut(u64) -> DelayFut,
    DelayFut: Future<Output = ()>,
    NowFn: FnMut() -> u64,
{
    type Output = Result<(), InputGuardError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let inner = &mut *self.0;
        loop {
            match &mut inner.step {
                TypeTextStep::NextChar => {
                    let Some(ch) = inner.chars.next() else {
                        inner.step = TypeTextStep::Finished;
                        return Poll::Ready(Ok(()));
                    };
                    let fut = Box::pin((inner.check)());
                    inner.step = TypeTextStep::InitialCheck { ch, fut };
                }
                TypeTextStep::InitialCheck { ch, fut } => {
                    let current_ch = *ch;
                    match fut.as_mut().poll(cx) {
                        Poll::Pending => return Poll::Pending,
                        Poll::Ready(Err(err)) => {
                            inner.step = TypeTextStep::Finished;
                            return Poll::Ready(Err(err));
                        }
                        Poll::Ready(Ok(())) => {
                            let Some(expected_target) = inner.target else {
                                inner.step = TypeTextStep::Finished;
                                return Poll::Ready(Err(InputGuardError::TargetChanged));
                            };
                            let deadline =
                                (inner.now_ms)().saturating_add(FOREGROUND_SETTLE_TIMEOUT_MS);
                            inner.step = TypeTextStep::SettleForeground {
                                ch: current_ch,
                                expected_target,
                                deadline,
                            };
                        }
                    }
                }
                TypeTextStep::SettleForeground {
                    ch,
                    expected_target,
                    deadline,
                } => {
                    let current_ch = *ch;
                    let expected = *expected_target;
                    let limit = *deadline;
                    let window = (inner.active)();
                    if window.is_some_and(|w| w == expected || !(inner.passing)(w))
                        || (inner.now_ms)() >= limit
                    {
                        if window != Some(expected) {
                            inner.step = TypeTextStep::Finished;
                            return Poll::Ready(Err(InputGuardError::TargetChanged));
                        }
                        let fut = Box::pin((inner.type_char)(current_ch));
                        inner.step = TypeTextStep::Typing { fut };
                    } else {
                        let fut = Box::pin((inner.delay)(FOREGROUND_POLL_DELAY_MS));
                        inner.step = TypeTextStep::ForegroundDelay {
                            ch: current_ch,
                            expected_target: expected,
                            deadline: limit,
                            fut,
                        };
                    }
                }
                TypeTextStep::ForegroundDelay {
                    ch,
                    expected_target,
                    deadline,
                    fut,
                } => {
                    let current_ch = *ch;
                    let expected = *expected_target;
                    let limit = *deadline;
                    match fut.as_mut().poll(cx) {
                        Poll::Pending => return Poll::Pending,
                        Poll::Ready(()) => {
                            let check_fut = Box::pin((inner.check)());
                            inner.step = TypeTextStep::ForegroundCheck {
                                ch: current_ch,
                                expected_target: expected,
                                deadline: limit,
                                fut: check_fut,
                            };
                        }
                    }
                }
                TypeTextStep::ForegroundCheck {
                    ch,
                    expected_target,
                    deadline,
                    fut,
                } => {
                    let current_ch = *ch;
                    let expected = *expected_target;
                    let limit = *deadline;
                    match fut.as_mut().poll(cx) {
                        Poll::Pending => return Poll::Pending,
                        Poll::Ready(Ok(())) => {
                            inner.step = TypeTextStep::SettleForeground {
                                ch: current_ch,
                                expected_target: expected,
                                deadline: limit,
                            };
                        }
                        Poll::Ready(Err(err)) => {
                            inner.step = TypeTextStep::Finished;
                            return Poll::Ready(Err(err));
                        }
                    }
                }
                TypeTextStep::Typing { fut } => match fut.as_mut().poll(cx) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(Ok(())) => {
                        let delay_fut = Box::pin((inner.delay)(WINDOWS_TYPE_CHAR_DELAY_MS));
                        inner.step = TypeTextStep::PostCharDelay { fut: delay_fut };
                    }
                    Poll::Ready(Err(err)) => {
                        inner.step = TypeTextStep::Finished;
                        return Poll::Ready(Err(err));
                    }
                },
                TypeTextStep::PostCharDelay { fut } => match fut.as_mut().poll(cx) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(()) => {
                        inner.step = TypeTextStep::NextChar;
                    }
                },
                TypeTextStep::Finished => {
                    panic!("TypeWindowsTextFuture polled after completion")
                }
            }
        }
    }
}

/// Types text one Unicode code point at a time (`typeWindowsText`) with `15 ms` pacing, running
/// `check` and verifying foreground target window ownership before *every* character so neither
/// stop, takeover, nor focus drift can leak remaining characters into another window.
#[allow(clippy::too_many_arguments)]
pub fn type_windows_text<
    W,
    ActiveFn,
    PassingFn,
    TypeFn,
    TypeFut,
    CheckFn,
    CheckFut,
    DelayFn,
    DelayFut,
    NowFn,
>(
    text: &str,
    target: Option<W>,
    active: ActiveFn,
    passing: PassingFn,
    type_char: TypeFn,
    check: CheckFn,
    delay: DelayFn,
    now_ms: NowFn,
) -> TypeWindowsTextFuture<
    W,
    ActiveFn,
    PassingFn,
    TypeFn,
    TypeFut,
    CheckFn,
    CheckFut,
    DelayFn,
    DelayFut,
    NowFn,
>
where
    W: Copy + Eq,
    ActiveFn: FnMut() -> Option<W>,
    PassingFn: FnMut(W) -> bool,
    TypeFn: FnMut(char) -> TypeFut,
    TypeFut: Future<Output = Result<(), InputGuardError>>,
    CheckFn: FnMut() -> CheckFut,
    CheckFut: Future<Output = Result<(), InputGuardError>>,
    DelayFn: FnMut(u64) -> DelayFut,
    DelayFut: Future<Output = ()>,
    NowFn: FnMut() -> u64,
{
    let mut chars = Vec::with_capacity(text.len());
    let mut iter = text.chars().peekable();
    while let Some(c) = iter.next() {
        if c == '\r' {
            if iter.peek() == Some(&'\n') {
                let _ = iter.next();
            }
            chars.push('\n');
        } else {
            chars.push(c);
        }
    }
    TypeWindowsTextFuture(Box::new(TypeWindowsTextInner {
        chars: chars.into_iter(),
        target,
        active,
        passing,
        type_char,
        check,
        delay,
        now_ms,
        step: TypeTextStep::NextChar,
    }))
}

#[inline]
fn is_cc_control(c: char) -> bool {
    let u = c as u32;
    u <= 0x1F || (0x7F..=0x9F).contains(&u)
}

#[inline]
fn is_regional_indicator(c: char) -> bool {
    ('\u{1F1E6}'..='\u{1F1FF}').contains(&c)
}

#[inline]
fn is_grapheme_extending(c: char) -> bool {
    let u = c as u32;
    // Combining marks, variation selectors, skin-tone modifiers, ZWJ, tag characters,
    // and enclosing keycap mark.
    matches!(
        u,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x200C..=0x200D
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
            | 0x1F3FB..=0x1F3FF
            | 0xE0020..=0xE007F
            | 0xE0100..=0xE01EF
    )
}

fn segment_graphemes(text: &str) -> Vec<&str> {
    let mut segments: Vec<&str> = Vec::new();
    let mut seg_start = 0usize;
    let mut prev_was_cr = false;
    let mut prev_was_zwj = false;
    let mut regional_run = 0usize;

    for (idx, ch) in text.char_indices() {
        if idx == 0 {
            seg_start = 0;
            prev_was_cr = ch == '\r';
            prev_was_zwj = ch == '\u{200D}';
            regional_run = usize::from(is_regional_indicator(ch));
            continue;
        }
        let join = (prev_was_cr && ch == '\n')
            || prev_was_zwj
            || is_grapheme_extending(ch)
            || (is_regional_indicator(ch) && regional_run % 2 == 1);

        if !join {
            segments.push(&text[seg_start..idx]);
            seg_start = idx;
        }

        prev_was_cr = !join && ch == '\r';
        prev_was_zwj = ch == '\u{200D}';
        if is_regional_indicator(ch) {
            regional_run += 1;
        } else {
            regional_run = 0;
        }
    }
    if !text.is_empty() {
        segments.push(&text[seg_start..]);
    }
    segments
}

/// Pure-Rust port of OpenSky's `macText(text)` grapheme-preserving, control-aware text batcher
/// (parts of at most `60` Unicode code points, keeping spaces/tabs/newlines attached to neighbors
/// and never splitting emoji/accents/ZWJ clusters unless a cluster exceeds `20` UTF-16 units).
pub fn mac_text(text: &str) -> Vec<Vec<String>> {
    let segments = segment_graphemes(text);
    let mut pieces: Vec<&str> = Vec::with_capacity(segments.len());
    for seg in segments {
        let utf16_units: usize = seg.chars().map(char::len_utf16).sum();
        if utf16_units > 20 {
            let mut chunk_start = 0usize;
            let mut count = 0usize;
            for (idx, ch) in seg.char_indices() {
                count += 1;
                if count == 10 {
                    let end = idx + ch.len_utf8();
                    pieces.push(&seg[chunk_start..end]);
                    chunk_start = end;
                    count = 0;
                }
            }
            if chunk_start < seg.len() {
                pieces.push(&seg[chunk_start..]);
            }
        } else {
            pieces.push(seg);
        }
    }

    let has_control = text.chars().any(is_cc_control);
    let alone = !has_control && (pieces.len() <= 60 || !text.chars().any(char::is_alphabetic));

    let mut batches: Vec<Vec<String>> = Vec::new();
    let mut part: Vec<String> = Vec::new();
    let mut total = 0usize;
    let mut last_utf16 = 0usize;
    let mut last_cps = 0usize;

    for piece in pieces {
        let mut length = 0usize;
        let mut piece_utf16 = 0usize;
        let mut all_control = !piece.is_empty();
        for ch in piece.chars() {
            length += 1;
            piece_utf16 += ch.len_utf16();
            if all_control && !is_cc_control(ch) {
                all_control = false;
            }
        }
        let control = all_control;
        if total + length > 60 && !control && !part.is_empty() {
            batches.push(std::mem::take(&mut part));
            total = 0;
            last_utf16 = 0;
            last_cps = 0;
        }
        total += length;
        let joined_utf16 = last_utf16 + piece_utf16;
        let joined_cps = last_cps + length;

        if (alone && piece != " ")
            || part.is_empty()
            || joined_utf16 > if control { 20 } else { 18 }
            || (joined_cps > 12 && !control)
        {
            part.push(piece.to_owned());
            last_utf16 = piece_utf16;
            last_cps = length;
        } else if let Some(last) = part.last_mut() {
            last.push_str(piece);
            last_utf16 = joined_utf16;
            last_cps = joined_cps;
        }
    }
    if !part.is_empty() {
        batches.push(part);
    }
    batches
}

enum ReleaseStep<DelayFut> {
    Sample,
    Delaying(Pin<Box<DelayFut>>),
    Finished,
}

struct WaitForReleaseInner<HeldFn, AbortFn, InterruptFn, ReadyFn, DelayFn, DelayFut, NowFn> {
    held: HeldFn,
    remaining: [u64; 4],
    aborted: AbortFn,
    interrupted: InterruptFn,
    ready: ReadyFn,
    delay: DelayFn,
    now_ms: NowFn,
    deadline: Option<u64>,
    step: ReleaseStep<DelayFut>,
}

/// Future returned by [`wait_for_release`], [`wait_for_approval_release`],
/// [`wait_for_skystrike_approval_release`], and [`wait_for_enter_release`].
pub struct WaitForReleaseFuture<HeldFn, AbortFn, InterruptFn, ReadyFn, DelayFn, DelayFut, NowFn>(
    Box<WaitForReleaseInner<HeldFn, AbortFn, InterruptFn, ReadyFn, DelayFn, DelayFut, NowFn>>,
);

impl<HeldFn, AbortFn, InterruptFn, ReadyFn, DelayFn, DelayFut, NowFn> Future
    for WaitForReleaseFuture<HeldFn, AbortFn, InterruptFn, ReadyFn, DelayFn, DelayFut, NowFn>
where
    HeldFn: FnMut(u16) -> i16,
    AbortFn: FnMut() -> bool,
    InterruptFn: FnMut() -> bool,
    ReadyFn: FnMut() -> bool,
    DelayFn: FnMut(u64) -> DelayFut,
    DelayFut: Future<Output = ()>,
    NowFn: FnMut() -> u64,
{
    type Output = Result<(), InputGuardError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let inner = &mut *self.0;
        loop {
            match &mut inner.step {
                ReleaseStep::Sample => {
                    let deadline = *inner
                        .deadline
                        .get_or_insert_with(|| (inner.now_ms)().saturating_add(RELEASE_TIMEOUT_MS));
                    if (inner.aborted)() {
                        inner.step = ReleaseStep::Finished;
                        return Poll::Ready(Err(InputGuardError::Aborted));
                    }
                    let mut next_remaining = [0u64; 4];
                    let mut any_down = false;
                    let mut disallowed_key = false;
                    for vk in VK_SCAN_START..VK_SCAN_END_EXCLUSIVE {
                        if is_gamepad_vk(vk) {
                            continue;
                        }
                        if (inner.held)(vk) < 0 {
                            any_down = true;
                            let word = (vk >> 6) as usize;
                            let bit = 1u64 << (vk & 63);
                            next_remaining[word] |= bit;
                            if (inner.remaining[word] & bit) == 0 {
                                disallowed_key = true;
                            }
                        }
                    }
                    let mouse_down = MOUSE_BUTTON_VKS
                        .iter()
                        .any(|&button| (inner.held)(button) < 0);

                    if (inner.now_ms)() >= deadline
                        || (inner.interrupted)()
                        || mouse_down
                        || disallowed_key
                    {
                        inner.step = ReleaseStep::Finished;
                        return Poll::Ready(Err(InputGuardError::UserTookControl));
                    }
                    if !any_down && (inner.ready)() {
                        inner.step = ReleaseStep::Finished;
                        return Poll::Ready(Ok(()));
                    }
                    inner.remaining = next_remaining;
                    let fut = Box::pin((inner.delay)(RELEASE_POLL_DELAY_MS));
                    inner.step = ReleaseStep::Delaying(fut);
                }
                ReleaseStep::Delaying(fut) => match fut.as_mut().poll(cx) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(()) => {
                        inner.step = ReleaseStep::Sample;
                    }
                },
                ReleaseStep::Finished => {
                    panic!("WaitForReleaseFuture polled after completion")
                }
            }
        }
    }
}

/// Waits up to [`RELEASE_TIMEOUT_MS`] (`600 ms`) for all keys in `allowed` to lift before
/// allowing SkyStrike to inject input (`waitForRelease`).
///
/// Only keys held at the initial sample may remain down, and each key permanently loses its
/// exception the moment it is observed released (`remaining = Set(down)`). Any mouse button press,
/// focus interruption, unpermitted key, re-pressed key, or `600 ms` timeout fails closed with
/// [`InputGuardError::UserTookControl`].
pub fn wait_for_release<HeldFn, AbortFn, InterruptFn, ReadyFn, DelayFn, DelayFut, NowFn>(
    held: HeldFn,
    allowed: &[u16],
    aborted: AbortFn,
    interrupted: InterruptFn,
    ready: ReadyFn,
    delay: DelayFn,
    now_ms: NowFn,
) -> WaitForReleaseFuture<HeldFn, AbortFn, InterruptFn, ReadyFn, DelayFn, DelayFut, NowFn>
where
    HeldFn: FnMut(u16) -> i16,
    AbortFn: FnMut() -> bool,
    InterruptFn: FnMut() -> bool,
    ReadyFn: FnMut() -> bool,
    DelayFn: FnMut(u64) -> DelayFut,
    DelayFut: Future<Output = ()>,
    NowFn: FnMut() -> u64,
{
    let mut remaining = [0u64; 4];
    for &vk in allowed {
        if vk < 256 {
            remaining[(vk >> 6) as usize] |= 1u64 << (vk & 63);
        }
    }
    WaitForReleaseFuture(Box::new(WaitForReleaseInner {
        held,
        remaining,
        aborted,
        interrupted,
        ready,
        delay,
        now_ms,
        deadline: None,
        step: ReleaseStep::Sample,
    }))
}

/// Waits for OpenSky's `Ctrl+Shift+Enter` approval chord (`[13, 16, 17, 0xA0..=0xA3]`) to lift
/// (`waitForApprovalRelease`).
pub fn wait_for_approval_release<HeldFn, AbortFn, InterruptFn, ReadyFn, DelayFn, DelayFut, NowFn>(
    held: HeldFn,
    aborted: AbortFn,
    interrupted: InterruptFn,
    ready: ReadyFn,
    delay: DelayFn,
    now_ms: NowFn,
) -> WaitForReleaseFuture<HeldFn, AbortFn, InterruptFn, ReadyFn, DelayFn, DelayFut, NowFn>
where
    HeldFn: FnMut(u16) -> i16,
    AbortFn: FnMut() -> bool,
    InterruptFn: FnMut() -> bool,
    ReadyFn: FnMut() -> bool,
    DelayFn: FnMut(u64) -> DelayFut,
    DelayFut: Future<Output = ()>,
    NowFn: FnMut() -> u64,
{
    wait_for_release(
        held,
        &APPROVAL_RELEASE_VKS,
        aborted,
        interrupted,
        ready,
        delay,
        now_ms,
    )
}

/// Waits for SkyStrike's hardware `F8` (`0x77`) or `Ctrl+Shift+Enter` approval keys to lift.
pub fn wait_for_skystrike_approval_release<
    HeldFn,
    AbortFn,
    InterruptFn,
    ReadyFn,
    DelayFn,
    DelayFut,
    NowFn,
>(
    held: HeldFn,
    aborted: AbortFn,
    interrupted: InterruptFn,
    ready: ReadyFn,
    delay: DelayFn,
    now_ms: NowFn,
) -> WaitForReleaseFuture<HeldFn, AbortFn, InterruptFn, ReadyFn, DelayFn, DelayFut, NowFn>
where
    HeldFn: FnMut(u16) -> i16,
    AbortFn: FnMut() -> bool,
    InterruptFn: FnMut() -> bool,
    ReadyFn: FnMut() -> bool,
    DelayFn: FnMut(u64) -> DelayFut,
    DelayFut: Future<Output = ()>,
    NowFn: FnMut() -> u64,
{
    wait_for_release(
        held,
        &SKYSTRIKE_APPROVAL_RELEASE_VKS,
        aborted,
        interrupted,
        ready,
        delay,
        now_ms,
    )
}

/// Waits for the submitting `Enter` key (plus any fast-typing trailing keys captured in `keys` at
/// submission time; defaults to `[13]` when `keys` is `None`) to lift (`waitForEnterRelease`).
pub fn wait_for_enter_release<HeldFn, AbortFn, InterruptFn, ReadyFn, DelayFn, DelayFut, NowFn>(
    held: HeldFn,
    keys: Option<&[u16]>,
    aborted: AbortFn,
    interrupted: InterruptFn,
    ready: ReadyFn,
    delay: DelayFn,
    now_ms: NowFn,
) -> WaitForReleaseFuture<HeldFn, AbortFn, InterruptFn, ReadyFn, DelayFn, DelayFut, NowFn>
where
    HeldFn: FnMut(u16) -> i16,
    AbortFn: FnMut() -> bool,
    InterruptFn: FnMut() -> bool,
    ReadyFn: FnMut() -> bool,
    DelayFn: FnMut(u64) -> DelayFut,
    DelayFut: Future<Output = ()>,
    NowFn: FnMut() -> u64,
{
    let allowed = keys.unwrap_or(&DEFAULT_ENTER_RELEASE_VKS);
    wait_for_release(held, allowed, aborted, interrupted, ready, delay, now_ms)
}

/// Classifies a Win32 `WH_KEYBOARD_LL` (`KBDLLHOOKSTRUCT`) event into physical hardware input,
/// SkyStrike's own `SKYSTRIKE_EXTRA_INFO`-tagged injection, or third-party injected input.
#[inline]
pub fn classify_keyboard_hook_event(kbdll_flags: u32, dw_extra_info: usize) -> InputOrigin {
    let injected = (kbdll_flags & KBDLL_INJECTED_FLAGS_MASK) != 0;
    hooks::classify_input_origin(injected, dw_extra_info)
}

/// Classifies a Win32 `WH_MOUSE_LL` (`MSLLHOOKSTRUCT`) event into physical hardware input,
/// SkyStrike's own `SKYSTRIKE_EXTRA_INFO`-tagged injection, or third-party injected input.
#[inline]
pub fn classify_mouse_hook_event(msll_flags: u32, dw_extra_info: usize) -> InputOrigin {
    let injected = (msll_flags & MSLL_INJECTED_FLAGS_MASK) != 0;
    hooks::classify_input_origin(injected, dw_extra_info)
}

/// Policy controlling how third-party synthetic input (`InputOrigin::OtherInjected`, e.g. macro
/// tools, accessibility utilities, or key remappers) is treated when not matched by SkyStrike's
/// Escape-remapper grace window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum OtherInjectedPolicy {
    /// Only genuine non-injected hardware input triggers physical takeover (default).
    #[default]
    Ignore,
    /// Unrecognized third-party injected input also triggers takeover.
    TreatAsTakeover,
}

/// Current execution phase of the desktop agent used to select pointer takeover rules.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum GuardActionPhase {
    /// Not actively driving or monitoring.
    #[default]
    Idle,
    /// Model is thinking / streaming between steps (`MovementWatcher`).
    WaitingForModel,
    /// Agent has borrowed/placed the pointer for an active gesture at `expected_target`.
    ExecutingPointerAction { expected_target: LogicalPoint },
}

/// Specific physical event that caused user takeover.
#[derive(Debug, Clone, PartialEq)]
pub enum TakeoverReason {
    PhysicalKey {
        vk: u16,
    },
    PhysicalMouseButton {
        button_vk: u16,
    },
    PhysicalMouseWheel {
        delta: i32,
    },
    PointerMovedDuringAction {
        expected: LogicalPoint,
        observed: LogicalPoint,
        limit_px: f64,
    },
    PointerMovedWhileWaiting {
        observed: LogicalPoint,
    },
    PolledInputExceededAllowance {
        baseline: HandsSnapshot,
        observed: HandsSnapshot,
        allowance: HandsAllowance,
    },
    OtherInjectedInput {
        vk_or_button: u16,
    },
}

/// Verdict returned by [`OsInputGuard`] when inspecting hook or polled input events.
#[derive(Debug, Clone, PartialEq)]
pub enum TakeoverVerdict {
    /// No physical user takeover occurred (either idle, discounted, or SkyStrike's own input).
    Clear,
    /// Input came from SkyStrike's own `SKYSTRIKE_EXTRA_INFO`-tagged `SendInput` (or remapped Escape).
    OwnInjected,
    /// A non-idle key was already held down before the turn began (`WindowsKeyboard::is_stuck`).
    KeyStuck,
    /// The physical user took control of the mouse or keyboard.
    UserTakeover(TakeoverReason),
}

impl TakeoverVerdict {
    #[inline]
    pub const fn is_takeover(&self) -> bool {
        matches!(self, Self::UserTakeover(_))
    }

    #[inline]
    pub const fn should_pause(&self) -> bool {
        matches!(self, Self::UserTakeover(_) | Self::KeyStuck)
    }
}

/// Unified stateful physical user takeover detector combining OpenSky's `input-guard.js` state
/// machines with SkyStrike's `SKYSTRIKE_EXTRA_INFO` (`0x534B_5953`) low-level hook discrimination.
///
/// Key capabilities:
/// - **Self-injection immunity**: `InputOrigin::SkyStrike` keyboard, click, wheel, and pointer-move
///   events increment synthetic diagnostics and polling allowances without ever tripping takeover.
/// - **Escape remapper forwarding immunity**: when SkyStrike injects `VK_ESCAPE` (`0x1B`),
///   re-injected `OtherInjected` `VK_ESCAPE` events within [`ESCAPE_REMAPPER_WINDOW_MS`] (`150 ms`)
///   are discounted as SkyStrike's own Escape, while a physical (`InputOrigin::Physical`) Escape
///   still stops immediately.
/// - **Non-fighting pointer coexistence**: on Windows (`own_pointer_coexistence = true`), moving
///   the mouse while the model thinks records `pointer_strayed` without killing the request, while
///   drifting off `expected_target` during an active pointer gesture (`moved_during_action`) or
///   moving during shared-pointer mode (`own_pointer_coexistence = false`) trips takeover.
/// - **Reserved hardware hotkeys**: physical `Right Ctrl` (`0xA3`) push-to-talk and armed `F8`
///   (`0x77`) hardware confirmation never falsely trip takeover.
/// - **Submit / approval release gate**: keys held at turn start (`release_allowed`) may lift
///   monotonically without tripping takeover, but lose their exception the instant they lift.
#[derive(Debug, Clone)]
pub struct OsInputGuard {
    pointer_mode: PointerMode,
    own_pointer_coexistence: bool,
    allow_ptt_rcontrol: bool,
    f8_approval_armed: bool,
    other_injected_policy: OtherInjectedPolicy,
    phase: GuardActionPhase,
    watcher: MovementWatcher,
    pointer_strayed: bool,
    last_mouse_moved_ms: Option<f64>,
    keyboard: WindowsKeyboard,
    presses: PressCounter,
    strokes: StrokeCounter,
    release_allowed: BTreeSet<u16>,
    escape_remapper_until_ms: Option<u64>,
    sky_injected_clicks: u64,
    sky_injected_strokes: u64,
    sky_injected_moves: u64,
    baseline_hands: Option<HandsSnapshot>,
    latched_verdict: TakeoverVerdict,
}

impl Default for OsInputGuard {
    fn default() -> Self {
        Self::new(PointerMode::Standard)
    }
}

impl OsInputGuard {
    /// Creates a new Windows physical takeover guard with non-fighting pointer coexistence and
    /// `Right Ctrl` push-to-talk exclusion enabled.
    pub fn new(pointer_mode: PointerMode) -> Self {
        Self {
            pointer_mode,
            own_pointer_coexistence: true,
            allow_ptt_rcontrol: true,
            f8_approval_armed: false,
            other_injected_policy: OtherInjectedPolicy::Ignore,
            phase: GuardActionPhase::Idle,
            watcher: watch_movement(pointer_mode),
            pointer_strayed: false,
            last_mouse_moved_ms: None,
            keyboard: WindowsKeyboard::new(),
            presses: PressCounter::new(),
            strokes: StrokeCounter::new(),
            release_allowed: BTreeSet::new(),
            escape_remapper_until_ms: None,
            sky_injected_clicks: 0,
            sky_injected_strokes: 0,
            sky_injected_moves: 0,
            baseline_hands: None,
            latched_verdict: TakeoverVerdict::Clear,
        }
    }

    pub const fn pointer_mode(&self) -> PointerMode {
        self.pointer_mode
    }

    pub fn set_pointer_mode(&mut self, mode: PointerMode) {
        self.pointer_mode = mode;
        self.watcher = watch_movement(mode);
    }

    /// Configures whether SkyStrike borrows and returns the cursor (`true`, Windows/macOS default)
    /// or shares a single non-restored pointer (`false`, where movement while waiting pauses).
    pub fn set_own_pointer_coexistence(&mut self, enabled: bool) {
        self.own_pointer_coexistence = enabled;
    }

    pub const fn own_pointer_coexistence(&self) -> bool {
        self.own_pointer_coexistence
    }

    /// Enables or disables exemption for physical `VK_RCONTROL` (`0xA3`) push-to-talk edges.
    pub fn set_allow_ptt_rcontrol(&mut self, allow: bool) {
        self.allow_ptt_rcontrol = allow;
    }

    /// Arms or disarms hardware `F8` (`0x77`) confirmation so pressing physical `F8` to approve
    /// a sensitive step does not trip user takeover.
    pub fn set_f8_approval_armed(&mut self, armed: bool) {
        self.f8_approval_armed = armed;
    }

    pub fn set_other_injected_policy(&mut self, policy: OtherInjectedPolicy) {
        self.other_injected_policy = policy;
    }

    pub const fn phase(&self) -> GuardActionPhase {
        self.phase
    }

    pub const fn pointer_strayed(&self) -> bool {
        self.pointer_strayed
    }

    pub const fn last_mouse_moved_ms(&self) -> Option<f64> {
        self.last_mouse_moved_ms
    }

    pub const fn sky_injected_clicks(&self) -> u64 {
        self.sky_injected_clicks
    }

    pub const fn sky_injected_strokes(&self) -> u64 {
        self.sky_injected_strokes
    }

    pub const fn sky_injected_moves(&self) -> u64 {
        self.sky_injected_moves
    }

    pub const fn verdict(&self) -> &TakeoverVerdict {
        &self.latched_verdict
    }

    /// Begins a new guarded turn at `now_ms`, latching pre-existing idle keys, recording any
    /// initial release-allowed keys (e.g. `[13]` when submitted via `Enter`), and snapshotting
    /// baseline click/stroke counts.
    pub fn begin_turn(
        &mut self,
        mut read_key: impl FnMut(u16) -> i16,
        initial_release_keys: &[u16],
        initial_cursor: Option<LogicalPoint>,
        now_ms: u64,
    ) -> HandsSnapshot {
        self.latched_verdict = TakeoverVerdict::Clear;
        self.phase = GuardActionPhase::WaitingForModel;
        self.watcher = watch_movement(self.pointer_mode);
        self.pointer_strayed = false;
        self.escape_remapper_until_ms = None;
        self.sky_injected_clicks = 0;
        self.sky_injected_strokes = 0;
        self.sky_injected_moves = 0;

        if let Some(pt) = initial_cursor {
            let _ = self.watcher.sample(pt, now_ms as f64);
        }

        self.keyboard.begin(&mut read_key);
        self.release_allowed.clear();
        for &vk in initial_release_keys {
            if self.keyboard.held(vk, &mut read_key) < 0 {
                self.release_allowed.insert(vk);
            }
        }

        let snap = self.sample_hands(&mut read_key, now_ms);
        self.baseline_hands = Some(snap);
        snap
    }

    /// Enters [`GuardActionPhase::WaitingForModel`] and resets the movement watcher anchor.
    pub fn begin_model_wait(&mut self, cursor: Option<LogicalPoint>, now_ms: f64) {
        self.phase = GuardActionPhase::WaitingForModel;
        self.watcher = watch_movement(self.pointer_mode);
        if let Some(pt) = cursor {
            let _ = self.watcher.sample(pt, now_ms);
        }
    }

    /// Marks the start of an active SkyStrike pointer action aimed at `expected_target`.
    pub fn begin_pointer_action(&mut self, expected_target: LogicalPoint) {
        self.phase = GuardActionPhase::ExecutingPointerAction { expected_target };
    }

    /// Marks completion of a SkyStrike pointer action (e.g. after returning the borrowed cursor
    /// to `restored_cursor`), re-anchoring [`MovementWatcher`] so SkyStrike's own cursor restore
    /// is never mistaken for user movement.
    pub fn end_pointer_action(&mut self, restored_cursor: Option<LogicalPoint>, now_ms: f64) {
        self.phase = GuardActionPhase::WaitingForModel;
        self.watcher = watch_movement(self.pointer_mode);
        if let Some(pt) = restored_cursor {
            let _ = self.watcher.sample(pt, now_ms);
        }
    }

    /// Stops active takeover monitoring when the turn finishes.
    pub fn disarm(&mut self) {
        self.phase = GuardActionPhase::Idle;
        self.release_allowed.clear();
        self.escape_remapper_until_ms = None;
    }

    /// Credits expected synthetic clicks/strokes (or user approval clicks/shortcuts) so subsequent
    /// `GetAsyncKeyState` polls do not mistake them for unexpected physical takeover.
    pub fn credit_expected_input(&mut self, clicks: u64, strokes: u64) {
        self.sky_injected_clicks = self.sky_injected_clicks.saturating_add(clicks);
        self.sky_injected_strokes = self.sky_injected_strokes.saturating_add(strokes);
    }

    /// Samples current click and stroke counts through the `WindowsKeyboard -> PressCounter ->
    /// StrokeCounter` pipeline (`guard.hands()`).
    pub fn sample_hands(
        &mut self,
        mut read_key: impl FnMut(u16) -> i16,
        now_ms: u64,
    ) -> HandsSnapshot {
        let clicks = self
            .presses
            .clicks(|vk| self.keyboard.held(vk, &mut read_key));
        let strokes = self.strokes.sample(|vk| {
            self.presses
                .held(vk, |k| self.keyboard.held(k, &mut read_key))
        });
        HandsSnapshot {
            at_ms: now_ms,
            clicks,
            strokes,
        }
    }

    /// Processes a low-level keyboard hook event (`WH_KEYBOARD_LL`) after classification via
    /// [`classify_keyboard_hook_event`].
    pub fn on_keyboard_event(
        &mut self,
        origin: InputOrigin,
        vk: u16,
        down: bool,
        now_ms: u64,
    ) -> TakeoverVerdict {
        if is_gamepad_vk(vk) {
            return TakeoverVerdict::Clear;
        }

        match origin {
            InputOrigin::SkyStrike => {
                if down && !is_modifier_vk(vk) {
                    self.sky_injected_strokes = self.sky_injected_strokes.saturating_add(1);
                }
                if vk == 0x1B {
                    self.escape_remapper_until_ms =
                        Some(now_ms.saturating_add(ESCAPE_REMAPPER_WINDOW_MS));
                }
                return TakeoverVerdict::OwnInjected;
            }
            InputOrigin::OtherInjected => {
                if vk == 0x1B
                    && self
                        .escape_remapper_until_ms
                        .is_some_and(|until| now_ms <= until)
                {
                    return TakeoverVerdict::OwnInjected;
                }
                if self.phase != GuardActionPhase::Idle
                    && down
                    && self.other_injected_policy == OtherInjectedPolicy::TreatAsTakeover
                {
                    return self
                        .latch_takeover(TakeoverReason::OtherInjectedInput { vk_or_button: vk });
                }
                return TakeoverVerdict::Clear;
            }
            InputOrigin::Physical => {}
        }

        if self.phase == GuardActionPhase::Idle {
            return TakeoverVerdict::Clear;
        }

        // Physical Right Ctrl (push-to-talk) and armed F8 hardware confirmation are SkyStrike
        // control channels, never unintended takeover.
        if vk == 0xA3 && self.allow_ptt_rcontrol {
            return TakeoverVerdict::Clear;
        }
        if vk == 0x77 && self.f8_approval_armed {
            return TakeoverVerdict::Clear;
        }

        if !down {
            // Releasing an allowed submission/approval key permanently removes its exception.
            self.release_allowed.remove(&vk);
            return self.latched_verdict.clone();
        }

        // Any physical key-down during active guard monitoring (even re-pressing a key that was
        // previously in `release_allowed` and lifted, or pressing another key while Enter is held)
        // is a physical user takeover unless it is an auto-repeat of a still-allowed release key.
        if self.release_allowed.contains(&vk) {
            return TakeoverVerdict::Clear;
        }

        self.latch_takeover(TakeoverReason::PhysicalKey { vk })
    }

    /// Raw Win32 `KBDLLHOOKSTRUCT` convenience entry point.
    pub fn on_kbdll_hook(
        &mut self,
        vk_code: u32,
        kbdll_flags: u32,
        dw_extra_info: usize,
        down: bool,
        now_ms: u64,
    ) -> TakeoverVerdict {
        let Ok(vk) = u16::try_from(vk_code) else {
            return TakeoverVerdict::Clear;
        };
        let origin = classify_keyboard_hook_event(kbdll_flags, dw_extra_info);
        self.on_keyboard_event(origin, vk, down, now_ms)
    }

    /// Processes a low-level mouse button hook event (`WM_LBUTTONDOWN`, `WM_RBUTTONDOWN`, etc.).
    pub fn on_mouse_button_event(
        &mut self,
        origin: InputOrigin,
        button_vk: u16,
        down: bool,
        _now_ms: u64,
    ) -> TakeoverVerdict {
        match origin {
            InputOrigin::SkyStrike => {
                if down && is_mouse_button_vk(button_vk) {
                    self.sky_injected_clicks = self.sky_injected_clicks.saturating_add(1);
                }
                return TakeoverVerdict::OwnInjected;
            }
            InputOrigin::OtherInjected => {
                if self.phase != GuardActionPhase::Idle
                    && down
                    && self.other_injected_policy == OtherInjectedPolicy::TreatAsTakeover
                {
                    return self.latch_takeover(TakeoverReason::OtherInjectedInput {
                        vk_or_button: button_vk,
                    });
                }
                return TakeoverVerdict::Clear;
            }
            InputOrigin::Physical => {}
        }

        if self.phase == GuardActionPhase::Idle {
            return TakeoverVerdict::Clear;
        }

        self.latch_takeover(TakeoverReason::PhysicalMouseButton { button_vk })
    }

    /// Processes a low-level mouse wheel / horizontal wheel hook event.
    pub fn on_mouse_wheel_event(
        &mut self,
        origin: InputOrigin,
        delta: i32,
        _now_ms: u64,
    ) -> TakeoverVerdict {
        match origin {
            InputOrigin::SkyStrike => return TakeoverVerdict::OwnInjected,
            InputOrigin::OtherInjected => {
                if self.phase != GuardActionPhase::Idle
                    && self.other_injected_policy == OtherInjectedPolicy::TreatAsTakeover
                {
                    return self
                        .latch_takeover(TakeoverReason::OtherInjectedInput { vk_or_button: 0 });
                }
                return TakeoverVerdict::Clear;
            }
            InputOrigin::Physical => {}
        }

        if self.phase == GuardActionPhase::Idle {
            return TakeoverVerdict::Clear;
        }

        self.latch_takeover(TakeoverReason::PhysicalMouseWheel { delta })
    }

    /// Processes a low-level or sampled mouse-move event.
    pub fn on_mouse_move_event(
        &mut self,
        origin: InputOrigin,
        point: LogicalPoint,
        now_ms: f64,
    ) -> TakeoverVerdict {
        match origin {
            InputOrigin::SkyStrike => {
                self.sky_injected_moves = self.sky_injected_moves.saturating_add(1);
                // Re-anchor movement watcher to SkyStrike's own synthetic cursor move so subsequent
                // physical deltas are measured from where SkyStrike placed it.
                self.watcher = watch_movement(self.pointer_mode);
                let _ = self.watcher.sample(point, now_ms);
                return TakeoverVerdict::OwnInjected;
            }
            InputOrigin::OtherInjected => return TakeoverVerdict::Clear,
            InputOrigin::Physical => {}
        }

        match self.phase {
            GuardActionPhase::Idle => TakeoverVerdict::Clear,
            GuardActionPhase::ExecutingPointerAction { expected_target } => {
                if moved_during_action(self.pointer_mode, expected_target, point) {
                    self.pointer_strayed = true;
                    self.last_mouse_moved_ms = Some(now_ms);
                    self.latch_takeover(TakeoverReason::PointerMovedDuringAction {
                        expected: expected_target,
                        observed: point,
                        limit_px: self.pointer_mode.limit_px(),
                    })
                } else {
                    self.latched_verdict.clone()
                }
            }
            GuardActionPhase::WaitingForModel => {
                if self.watcher.sample(point, now_ms) {
                    self.pointer_strayed = true;
                    self.last_mouse_moved_ms = Some(now_ms);
                    // Re-anchor from `point` just like `sawPointer` in `main.js`.
                    self.watcher = watch_movement(self.pointer_mode);
                    let _ = self.watcher.sample(point, now_ms);
                    if !self.own_pointer_coexistence {
                        return self.latch_takeover(TakeoverReason::PointerMovedWhileWaiting {
                            observed: point,
                        });
                    }
                }
                self.latched_verdict.clone()
            }
        }
    }

    /// Raw Win32 `MSLLHOOKSTRUCT` mouse-move convenience entry point.
    pub fn on_msll_move_hook(
        &mut self,
        point: PixelPoint,
        msll_flags: u32,
        dw_extra_info: usize,
        now_ms: f64,
    ) -> TakeoverVerdict {
        let origin = classify_mouse_hook_event(msll_flags, dw_extra_info);
        self.on_mouse_move_event(origin, point.to_logical(), now_ms)
    }

    /// Polls `GetAsyncKeyState`-style state to catch physical typing, stuck pre-request keys,
    /// or uncredited click/stroke count increases between ticks (`arm()` / `countInput()`).
    pub fn poll_key_state(
        &mut self,
        mut read_key: impl FnMut(u16) -> i16,
        extra_allowance: HandsAllowance,
        now_ms: u64,
    ) -> TakeoverVerdict {
        if self.phase == GuardActionPhase::Idle {
            return TakeoverVerdict::Clear;
        }
        if self.latched_verdict.should_pause() {
            return self.latched_verdict.clone();
        }

        // Update release_allowed: drop any key that has lifted since the previous poll.
        let held_now = self.keyboard.held_keys(&mut read_key);
        self.release_allowed
            .retain(|vk| held_now.binary_search(vk).is_ok());

        let hands = self.sample_hands(&mut read_key, now_ms);

        // Filter out reserved control keys & still-lifting initial submit/approval keys.
        let first_unexpected = held_now.into_iter().find(|&vk| {
            !(vk == 0xA3 && self.allow_ptt_rcontrol)
                && !(vk == 0x77 && self.f8_approval_armed)
                && !self.release_allowed.contains(&vk)
        });

        if let Some(vk) = first_unexpected {
            if self.keyboard.is_stuck(&mut read_key) {
                self.latched_verdict = TakeoverVerdict::KeyStuck;
                return TakeoverVerdict::KeyStuck;
            }
            return self.latch_takeover(TakeoverReason::PhysicalKey { vk });
        }

        if let Some(baseline) = self.baseline_hands {
            let total_allowance = HandsAllowance {
                clicks: self
                    .sky_injected_clicks
                    .saturating_add(extra_allowance.clicks),
                strokes: self
                    .sky_injected_strokes
                    .saturating_add(extra_allowance.strokes),
            };
            if baseline.user_intervened_since(hands, total_allowance) {
                return self.latch_takeover(TakeoverReason::PolledInputExceededAllowance {
                    baseline,
                    observed: hands,
                    allowance: total_allowance,
                });
            }
        }

        TakeoverVerdict::Clear
    }

    fn latch_takeover(&mut self, reason: TakeoverReason) -> TakeoverVerdict {
        let verdict = TakeoverVerdict::UserTakeover(reason);
        self.latched_verdict = verdict.clone();
        verdict
    }
}

/// Reads Win32 `GetAsyncKeyState(vk)` directly.
#[cfg(windows)]
#[inline]
pub fn read_win32_async_key_state(vk: u16) -> i16 {
    use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    unsafe { GetAsyncKeyState(i32::from(vk)) }
}

/// Reads the current physical cursor position via Win32 `GetCursorPos`.
#[cfg(windows)]
pub fn current_cursor_pixel() -> Option<PixelPoint> {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;
    let mut pt = POINT::default();
    if unsafe { GetCursorPos(&mut pt) }.is_ok() {
        Some(PixelPoint::new(pt.x, pt.y))
    } else {
        None
    }
}

/// Returns the current Win32 foreground window `HWND` as a non-zero `isize`, or `None`.
#[cfg(windows)]
pub fn active_foreground_hwnd() -> Option<isize> {
    use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
    let fg = unsafe { GetForegroundWindow() };
    let raw = fg.0 as isize;
    (!fg.is_invalid() && raw != 0).then_some(raw)
}

/// Reads the Win32 class name of `hwnd` via `GetClassNameW`.
#[cfg(windows)]
pub fn window_class_name(hwnd: isize) -> String {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::GetClassNameW;
    if hwnd == 0 {
        return String::new();
    }
    let mut buf = [0u16; 128];
    let len = unsafe { GetClassNameW(HWND(hwnd as *mut core::ffi::c_void), &mut buf) };
    if len > 0 {
        String::from_utf16_lossy(&buf[..len as usize])
    } else {
        String::new()
    }
}

/// Returns `true` if `hwnd` belongs to a transient passing shell/taskbar window class.
#[cfg(windows)]
pub fn is_passing_hwnd(hwnd: isize) -> bool {
    is_passing_window_class(&window_class_name(hwnd))
}

/// Queries the current multi-monitor virtual desktop `[left, top, width, height]` in physical
/// pixels via `GetSystemMetrics(SM_XVIRTUALSCREEN..SM_CYVIRTUALSCREEN)`.
#[cfg(windows)]
pub fn virtual_screen_area() -> [i32; 4] {
    use windows::Win32::UI::WindowsAndMessaging::{
        GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
        SM_YVIRTUALSCREEN,
    };
    unsafe {
        [
            GetSystemMetrics(SM_XVIRTUALSCREEN),
            GetSystemMetrics(SM_YVIRTUALSCREEN),
            GetSystemMetrics(SM_CXVIRTUALSCREEN),
            GetSystemMetrics(SM_CYVIRTUALSCREEN),
        ]
    }
}

/// Returns `true` when the user has swapped primary/secondary mouse buttons (`SM_SWAPBUTTON`).
#[cfg(windows)]
pub fn are_mouse_buttons_swapped() -> bool {
    use windows::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_SWAPBUTTON};
    unsafe { GetSystemMetrics(SM_SWAPBUTTON) != 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::{BTreeMap, BTreeSet};
    use std::pin::Pin;
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    /// Deterministic single-turn executor for clock-injected async state-machine tests.
    fn block_on_ready<F: Future>(fut: F) -> F::Output {
        fn noop(_: *const ()) {}
        fn clone(p: *const ()) -> RawWaker {
            RawWaker::new(p, &VTABLE)
        }
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        let waker = unsafe { Waker::from_raw(RawWaker::new(core::ptr::null(), &VTABLE)) };
        let mut cx = Context::from_waker(&waker);
        let mut fut = Box::pin(fut);
        match Pin::as_mut(&mut fut).poll(&mut cx) {
            Poll::Ready(val) => val,
            Poll::Pending => panic!("deterministic test future unexpectedly returned Pending"),
        }
    }

    const fn lpt(x: i32, y: i32) -> LogicalPoint {
        LogicalPoint::new(x as f64, y as f64)
    }

    const fn ppt(x: i32, y: i32) -> PixelPoint {
        PixelPoint::new(x, y)
    }

    #[test]
    fn gamepad_state_cannot_masquerade_as_typing_or_mask_real_keys() {
        let held = RefCell::new(BTreeSet::<u16>::new());
        let state = |vk: u16| -> i16 {
            if held.borrow().contains(&vk) {
                -32768
            } else {
                0
            }
        };

        for vk in GAMEPAD_VK_FIRST..=GAMEPAD_VK_LAST {
            held.borrow_mut().insert(vk);
        }
        assert!(!windows_typing(state));
        assert!(windows_keys(state).is_empty());

        for key in [8u16, 13, 16, 27, 65, 0xC0, 0xDB, 0xDE] {
            held.borrow_mut().insert(key);
            assert!(windows_typing(state));
            assert_eq!(windows_keys(state), vec![key]);
            held.borrow_mut().remove(&key);
        }

        // Positive bit-0 ("pressed earlier, now up") is not currently held typing.
        assert!(!windows_typing(|_| 1));
    }

    #[test]
    fn idle_keys_table_matches_opensky_reference_and_excludes_escape_and_modifiers() {
        assert_eq!(IDLE_KEYS.len(), 75);
        for &vk in &IDLE_KEYS {
            assert!(is_idle_key(vk), "expected {vk:#x} to be idle");
        }
        // Escape, Insert, Delete, Left/Right Shift/Ctrl/Alt, and OEM_1 must NOT be idle keys.
        for excluded in [
            0x1Bu16, 0x2D, 0x2E, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xBA,
        ] {
            assert!(!is_idle_key(excluded), "{excluded:#x} must not be idle");
        }
    }

    #[test]
    fn latched_idle_keys_are_discounted_until_released_or_freshly_pressed() {
        for (_name, key) in [
            ("Hangul", 0x15u16),
            ("Kanji", 0x19),
            ("Caps Lock", 0x14),
            ("F13", 0x7C),
            ("Play/Pause", 0xB3),
        ] {
            let down = RefCell::new(BTreeMap::<u16, i16>::new());
            down.borrow_mut().insert(key, -32768);

            let mut kb = WindowsKeyboard::new();
            kb.begin(|vk| *down.borrow().get(&vk).unwrap_or(&0));

            assert!(kb.latched_keys().contains(&key));
            assert!(!kb.is_typing(|vk| *down.borrow().get(&vk).unwrap_or(&0)));
            assert!(!kb.is_stuck(|vk| *down.borrow().get(&vk).unwrap_or(&0)));

            // Another real key while latched still triggers typing immediately.
            down.borrow_mut().insert(65, -32768);
            assert!(kb.is_typing(|vk| *down.borrow().get(&vk).unwrap_or(&0)));
            down.borrow_mut().remove(&65);

            // Releasing the latched idle key clears its latch without triggering typing.
            down.borrow_mut().remove(&key);
            assert!(!kb.is_typing(|vk| *down.borrow().get(&vk).unwrap_or(&0)));
            assert!(!kb.latched_keys().contains(&key));

            // Pressing it fresh afterwards DOES count as typing takeover.
            down.borrow_mut().insert(key, -32768);
            assert!(kb.is_typing(|vk| *down.borrow().get(&vk).unwrap_or(&0)));
        }
    }

    #[test]
    fn latched_idle_key_fresh_press_bit_breaks_latch_and_stuck_ctrl_is_detected() {
        let state = RefCell::new(BTreeMap::<u16, i16>::new());
        state.borrow_mut().insert(0x14, -32768); // Caps Lock
        state.borrow_mut().insert(17, -32768); // Ctrl (non-idle!)

        let mut kb = WindowsKeyboard::new();
        kb.begin(|vk| *state.borrow().get(&vk).unwrap_or(&0));

        // Ctrl was held before `begin`, so both `is_typing` and `is_stuck` are true.
        assert!(kb.is_typing(|vk| *state.borrow().get(&vk).unwrap_or(&0)));
        assert!(kb.is_stuck(|vk| *state.borrow().get(&vk).unwrap_or(&0)));

        // Once Ctrl lifts, `is_stuck` clears permanently even if Ctrl is pressed again later.
        state.borrow_mut().remove(&17);
        assert!(!kb.is_stuck(|vk| *state.borrow().get(&vk).unwrap_or(&0)));
        state.borrow_mut().insert(17, -32768);
        assert!(kb.is_typing(|vk| *state.borrow().get(&vk).unwrap_or(&0)));
        assert!(!kb.is_stuck(|vk| *state.borrow().get(&vk).unwrap_or(&0)));
        state.borrow_mut().remove(&17);

        // Fresh press bit (`-32767 == -32768 | 1`) on latched Caps Lock ends the exception.
        state.borrow_mut().insert(0x14, -32767);
        assert!(kb.is_typing(|vk| *state.borrow().get(&vk).unwrap_or(&0)));
    }

    #[test]
    fn windows_click_carries_exact_position_across_negative_multi_monitor_desktop() {
        let area = [-1920, 0, 4480, 1440];
        for (x, y) in [(0, 0), (-1920, 1439), (1279, 719), (2559, 1)] {
            let events = windows_click_bytes(ppt(x, y), area, 2, 2).unwrap();
            assert_eq!(events.len(), 5 * WIN64_INPUT_STRUCT_SIZE);

            let flags: Vec<u32> = (0..5)
                .map(|i| {
                    let off = i * 40 + 20;
                    u32::from_le_bytes(events[off..off + 4].try_into().unwrap())
                })
                .collect();
            assert_eq!(flags, vec![0xC001, 2, 4, 2, 4]);

            let dx = i32::from_le_bytes(events[8..12].try_into().unwrap());
            let dy = i32::from_le_bytes(events[12..16].try_into().unwrap());
            let decoded_x = ((i64::from(dx) * 4480) / 65_536) as i32 - 1920;
            let decoded_y = ((i64::from(dy) * 1440) / 65_536) as i32;
            assert_eq!((decoded_x, decoded_y), (x, y));

            // Tagged variant stamps SKYSTRIKE_EXTRA_INFO at offset 32..40 on every record.
            let tagged = windows_click_tagged_bytes(ppt(x, y), area, 2, 2).unwrap();
            for i in 0..5 {
                let off = i * 40 + 32;
                let extra = u64::from_le_bytes(tagged[off..off + 8].try_into().unwrap());
                assert_eq!(extra, SKYSTRIKE_EXTRA_INFO as u64);
            }
        }

        // Out-of-bounds or invalid display topology fails closed with DisplayChanged.
        assert_eq!(
            windows_click_bytes(ppt(2560, 0), area, 2, 1),
            Err(InputGuardError::DisplayChanged)
        );
        assert_eq!(
            windows_click_bytes(ppt(-1921, 0), area, 2, 1),
            Err(InputGuardError::DisplayChanged)
        );
        // Oversized virtual width (> 65536) cannot map every pixel losslessly and fails closed.
        assert_eq!(
            windows_click_bytes(ppt(1, 0), [0, 0, 70_000, 1440], 2, 1),
            Err(InputGuardError::DisplayChanged)
        );
    }

    #[test]
    fn windows_types_one_unicode_codepoint_per_turn_and_normalizes_line_breaks() {
        #[derive(Debug, PartialEq)]
        enum Event {
            Check,
            Char(char),
            Delay(u64),
        }

        let text = "hello 123\n你好🌐!";
        let events = RefCell::new(Vec::new());
        block_on_ready(type_windows_text(
            text,
            Some(1usize),
            || Some(1usize),
            |_| false,
            |ch| {
                events.borrow_mut().push(Event::Char(ch));
                std::future::ready(Ok(()))
            },
            || {
                events.borrow_mut().push(Event::Check);
                std::future::ready(Ok(()))
            },
            |ms| {
                events.borrow_mut().push(Event::Delay(ms));
                std::future::ready(())
            },
            || 0,
        ))
        .unwrap();

        let expected: Vec<Event> = text
            .chars()
            .flat_map(|c| [Event::Check, Event::Char(c), Event::Delay(15)])
            .collect();
        assert_eq!(*events.borrow(), expected);

        // Mixed CRLF, CR, and LF normalize to one '\n' each.
        let typed = RefCell::new(String::new());
        block_on_ready(type_windows_text(
            "a\r\nb\rc\n\nd",
            Some(1usize),
            || Some(1usize),
            |_| false,
            |ch| {
                typed.borrow_mut().push(ch);
                std::future::ready(Ok(()))
            },
            || std::future::ready(Ok(())),
            |_| std::future::ready(()),
            || 0,
        ))
        .unwrap();
        assert_eq!(typed.into_inner(), "a\nb\nc\n\nd");
    }

    #[test]
    fn windows_typing_stops_on_takeover_or_window_change_and_tolerates_passing_taskbar() {
        // Stop or takeover during the 15 ms pause prevents any subsequent character.
        for err in [InputGuardError::Aborted, InputGuardError::UserTookControl] {
            let typed = RefCell::new(Vec::new());
            let stopped = Cell::new(false);
            let res = block_on_ready(type_windows_text(
                "abc",
                Some(1usize),
                || Some(1usize),
                |_| false,
                |ch| {
                    typed.borrow_mut().push(ch);
                    std::future::ready(Ok(()))
                },
                || {
                    let fail = stopped.get();
                    let e = err.clone();
                    std::future::ready(if fail { Err(e) } else { Ok(()) })
                },
                |_| {
                    stopped.set(true);
                    std::future::ready(())
                },
                || 0,
            ));
            assert_eq!(res, Err(err));
            assert_eq!(*typed.borrow(), vec!['a']);
        }

        // Focus switching to another window or disappearing aborts after the first character.
        for next in [Some(2usize), None] {
            let typed = RefCell::new(Vec::new());
            let active = Cell::new(Some(1usize));
            let clock = Cell::new(0u64);
            let res = block_on_ready(type_windows_text(
                "abc",
                Some(1usize),
                || active.get(),
                |_| false,
                |ch| {
                    typed.borrow_mut().push(ch);
                    std::future::ready(Ok(()))
                },
                || std::future::ready(Ok(())),
                |ms| {
                    clock.set(clock.get() + ms);
                    active.set(next);
                    std::future::ready(())
                },
                || clock.get(),
            ));
            assert_eq!(res, Err(InputGuardError::TargetChanged));
            assert_eq!(*typed.borrow(), vec!['a']);
        }

        // Missing target fails closed before typing or sleeping.
        let res = block_on_ready(type_windows_text(
            "abc",
            None::<usize>,
            || Some(2usize),
            |_| false,
            |_| -> std::future::Ready<Result<(), InputGuardError>> {
                panic!("must not type without target")
            },
            || std::future::ready(Ok(())),
            |_| -> std::future::Ready<()> { panic!("must not delay without target") },
            || 0,
        ));
        assert_eq!(res, Err(InputGuardError::TargetChanged));

        // Transient taskbar (`Shell_TrayWnd` -> window 99) lasting 15 ms settles back to target 1.
        assert!(is_passing_window_class("Shell_TrayWnd"));
        assert!(is_passing_window_class("Shell_SecondaryTrayWnd"));
        assert!(!is_passing_window_class("Notepad"));
        let clock = Cell::new(0u64);
        let settled = block_on_ready(wait_for_foreground(
            || {
                let t = clock.get();
                if t < 10 {
                    None
                } else if t < 20 {
                    Some(99usize)
                } else {
                    Some(1usize)
                }
            },
            || std::future::ready(Ok(())),
            |ms| {
                clock.set(clock.get() + ms);
                std::future::ready(())
            },
            || clock.get(),
            Some(1usize),
            |w| w == 99,
        ))
        .unwrap();
        assert_eq!(settled, Some(1usize));
        assert_eq!(clock.get(), 20);
    }

    fn run_release_samples(
        is_approval: bool,
        samples: &[&[u16]],
        interrupt_at: Option<usize>,
        abort_at: Option<usize>,
    ) -> (Result<(), InputGuardError>, u64) {
        let index = Cell::new(0usize);
        let elapsed = Cell::new(0u64);
        let aborted = Cell::new(false);

        let held = |key: u16| -> i16 {
            let idx = index.get().min(samples.len() - 1);
            if samples[idx].contains(&key) {
                -32768
            } else {
                0
            }
        };

        let res = if is_approval {
            block_on_ready(wait_for_approval_release(
                held,
                || aborted.get(),
                || Some(index.get()) == interrupt_at,
                || true,
                |ms| {
                    elapsed.set(elapsed.get() + ms);
                    let next = index.get() + 1;
                    index.set(next);
                    if Some(next) == abort_at {
                        aborted.set(true);
                    }
                    std::future::ready(())
                },
                || elapsed.get(),
            ))
        } else {
            block_on_ready(wait_for_enter_release(
                held,
                None,
                || aborted.get(),
                || Some(index.get()) == interrupt_at,
                || true,
                |ms| {
                    elapsed.set(elapsed.get() + ms);
                    let next = index.get() + 1;
                    index.set(next);
                    if Some(next) == abort_at {
                        aborted.set(true);
                    }
                    std::future::ready(())
                },
                || elapsed.get(),
            ))
        };
        (res, elapsed.get())
    }

    #[test]
    fn approval_and_enter_release_gates_enforce_monotonic_lift_and_600ms_timeout() {
        let chord: &[u16] = &[13, 16, 17, 0xA0, 0xA3];
        let mut seq: Vec<&[u16]> = vec![chord; 12];
        seq.push(&[17, 0xA3]);
        seq.push(&[]);
        let (res, elapsed) = run_release_samples(true, &seq, None, None);
        assert_eq!(res, Ok(()));
        assert!(elapsed > 85);

        let (res_empty, elapsed_empty) = run_release_samples(true, &[&[]], None, None);
        assert_eq!(res_empty, Ok(()));
        assert_eq!(elapsed_empty, 0);

        // Mouse buttons, non-allowed keys, fresh modifiers, or re-pressed Enter fail closed.
        for key in [1u16, 2, 4, 5, 6, 13, 18, 27, 65, 0xA1, 0xA3] {
            let s2 = [16u16, 17, key];
            let (res, _) =
                run_release_samples(true, &[&[13, 16, 17], &[16, 17], &s2, &[]], None, None);
            assert_eq!(res, Err(InputGuardError::UserTookControl));
        }

        // Focus interruption, stuck 600 ms chord, and explicit abort.
        let (int_res, _) = run_release_samples(true, &[&[16], &[16], &[]], Some(1), None);
        assert_eq!(int_res, Err(InputGuardError::UserTookControl));

        let (stuck_res, stuck_ms) = run_release_samples(true, &[&[13, 16, 17]], None, None);
        assert_eq!(stuck_res, Err(InputGuardError::UserTookControl));
        assert_eq!(stuck_ms, 600);

        let (abort_res, _) = run_release_samples(true, &[&[13], &[]], None, Some(1));
        assert_eq!(abort_res, Err(InputGuardError::Aborted));

        // Submitting Enter release:
        let (enter_ok, enter_ms) =
            run_release_samples(false, &[&[13], &[13], &[13], &[]], None, None);
        assert_eq!(enter_ok, Ok(()));
        assert!(enter_ms > 0);

        for key in [1u16, 2, 4, 5, 6, 16, 17, 18, 27, 65] {
            let s1 = [13u16, key];
            let (res, _) = run_release_samples(false, &[&[13], &s1, &[]], None, None);
            assert_eq!(res, Err(InputGuardError::UserTookControl));
        }
    }

    #[test]
    fn pointer_modes_action_drift_and_controller_stick_drift_match_opensky() {
        for bad in [
            None,
            Some(""),
            Some("off"),
            Some("constructor"),
            Some("999"),
        ] {
            assert_eq!(pointer_mode(bad, "win32"), PointerMode::Standard);
            assert_eq!(pointer_mode(bad, "windows"), PointerMode::Standard);
            assert_eq!(pointer_mode(bad, "darwin"), PointerMode::Sensitive);
            assert_eq!(pointer_mode(bad, "linux"), PointerMode::Sensitive);
        }
        assert_eq!(
            pointer_mode(Some("controller"), "win32"),
            PointerMode::Controller
        );

        for (mode, limit) in [
            (PointerMode::Sensitive, 5),
            (PointerMode::Standard, 10),
            (PointerMode::Controller, 16),
        ] {
            let target = lpt(-20, 80);
            for x in 0..=limit {
                assert!(!moved_during_action(mode, target, lpt(x - 20, 80)));
            }
            assert!(moved_during_action(mode, target, lpt(limit - 20, 81)));
            assert!(moved_during_action(mode, target, lpt(-20, 79 - limit)));
        }

        for (mode, limit) in [(PointerMode::Standard, 10), (PointerMode::Sensitive, 6)] {
            let mut moved = watch_movement(mode);
            for i in 0..=limit {
                assert!(!moved.sample(lpt(i, 0), 45.0 * f64::from(i)));
            }
            assert!(moved.sample(lpt(limit + 1, 0), 45.0 * f64::from(limit + 1)));
            assert!(!watch_movement(mode).sample(lpt(300, 0), 0.0));
        }

        // Controller tolerates slow 1px / 45ms stick drift up to 64px, then stops at 65px.
        let mut ctrl = watch_movement(PointerMode::Controller);
        for i in 0..=64 {
            assert!(!ctrl.sample(lpt(i, 0), 45.0 * f64::from(i)));
        }
        assert!(ctrl.sample(lpt(65, 0), 45.0 * 65.0));

        // Controller still catches deliberate jumps, sustained rapid movement, and post-stall moves.
        let mut jump = watch_movement(PointerMode::Controller);
        assert!(!jump.sample(lpt(0, 0), 0.0));
        assert!(jump.sample(lpt(17, 0), 10_000.0));

        let mut sustained = watch_movement(PointerMode::Controller);
        assert!(!sustained.sample(lpt(0, 0), 0.0));
        assert!(!sustained.sample(lpt(8, 0), 45.0));
        assert!(!sustained.sample(lpt(16, 0), 90.0));
        assert!(sustained.sample(lpt(24, 0), 135.0));

        let mut stalled = watch_movement(PointerMode::Controller);
        assert!(!stalled.sample(lpt(0, 0), 0.0));
        assert!(!stalled.sample(lpt(16, 0), 10_000.0));
        assert!(stalled.sample(lpt(20, 0), 10_045.0));
    }

    #[test]
    fn align_windows_pointer_retries_tolerated_drift_once_and_requires_exact_landing() {
        let target = ppt(-500, 300);
        let moves = RefCell::new(Vec::new());

        align_windows_pointer(
            target,
            target,
            |p| ppt(p.x * 2, p.y * 2),
            || target,
            |p| moves.borrow_mut().push(p),
            None,
        )
        .unwrap();
        assert!(moves.borrow().is_empty());

        align_windows_pointer(
            target,
            ppt(-494, 300),
            |p| ppt(p.x * 2, p.y * 2),
            || target,
            |p| moves.borrow_mut().push(p),
            None,
        )
        .unwrap();
        assert_eq!(*moves.borrow(), vec![ppt(-1000, 600)]);

        assert_eq!(
            align_windows_pointer(
                target,
                ppt(-494, 300),
                |p| ppt(p.x * 2, p.y * 2),
                || ppt(-493, 300),
                |_| {},
                None,
            ),
            Err(InputGuardError::PointerOffTarget)
        );

        for (mode, offset, final_offset, attempts, ok) in [
            (PointerMode::Controller, 1, 0, 2usize, true),
            (PointerMode::Controller, 16, 0, 2, true),
            (PointerMode::Controller, 16, 1, 2, false),
            (PointerMode::Controller, 17, 0, 1, false),
            (PointerMode::Standard, 10, 0, 2, true),
            (PointerMode::Standard, 11, 0, 1, false),
            (PointerMode::Sensitive, 6, 0, 1, false),
        ] {
            let tries = RefCell::new(Vec::new());
            let res = align_windows_pointer(
                target,
                ppt(-499, 300),
                |p| ppt(p.x * 2, p.y * 2),
                || {
                    let delta = if tries.borrow().len() == 1 {
                        offset
                    } else {
                        final_offset
                    };
                    ppt(target.x + delta, target.y)
                },
                |p| tries.borrow_mut().push(p),
                Some(mode),
            );
            assert_eq!(res.is_ok(), ok);
            assert_eq!(*tries.borrow(), vec![ppt(-1000, 600); attempts]);
        }
    }

    #[test]
    fn mouse_press_and_keystroke_counters_count_each_edge_once_and_ignore_modifiers() {
        let state = RefCell::new(BTreeMap::<u16, i16>::new());
        let read = |key: u16| -> i16 {
            let mut map = state.borrow_mut();
            let val = *map.get(&key).unwrap_or(&0);
            if (val & 1) != 0 {
                map.insert(key, val & !1);
            }
            val
        };

        let mut presses = PressCounter::new();
        assert_eq!(presses.clicks(read), 0);
        // Pressed and released between two polls.
        state.borrow_mut().insert(1, 1);
        assert_eq!(presses.clicks(read), 1);
        assert_eq!(presses.clicks(read), 1);
        // Seen by single-button check first and held across poll.
        state.borrow_mut().insert(2, -32767);
        assert!(presses.held(2, read) < 0);
        assert_eq!(presses.clicks(read), 2);
        // Bit 0 consumed elsewhere while down.
        state.borrow_mut().insert(2, 0);
        presses.clicks(read);
        state.borrow_mut().insert(2, -32768);
        assert_eq!(presses.clicks(read), 3);
        // Keyboard keys never increment mouse clicks.
        state.borrow_mut().insert(13, -32767);
        presses.held(13, read);
        assert_eq!(presses.clicks(read), 3);

        let down = RefCell::new(BTreeSet::<u16>::new());
        let mut strokes = StrokeCounter::new();
        assert_eq!(
            strokes.sample(|k| if down.borrow().contains(&k) {
                -32768
            } else {
                0
            }),
            0
        );
        // Ctrl+Shift+Enter chord counts as exactly 1 non-modifier stroke.
        for key in [17u16, 0xA2, 16, 0xA0, 13] {
            down.borrow_mut().insert(key);
            strokes.sample(|k| {
                if down.borrow().contains(&k) {
                    -32768
                } else {
                    0
                }
            });
        }
        assert_eq!(
            strokes.sample(|k| if down.borrow().contains(&k) {
                -32768
            } else {
                0
            }),
            1
        );
        down.borrow_mut().clear();
        strokes.sample(|k| {
            if down.borrow().contains(&k) {
                -32768
            } else {
                0
            }
        });
        down.borrow_mut().insert(13);
        down.borrow_mut().insert(65);
        assert_eq!(
            strokes.sample(|k| if down.borrow().contains(&k) {
                -32768
            } else {
                0
            }),
            3
        );
        // Mouse button 1 does not increment keyboard strokes.
        down.borrow_mut().insert(1);
        assert_eq!(
            strokes.sample(|k| if down.borrow().contains(&k) {
                -32768
            } else {
                0
            }),
            3
        );
    }

    #[test]
    fn os_input_guard_distinguishes_skystrike_injected_events_from_physical_takeover() {
        // Verify LLKHF_EXTENDED (0x01) on physical arrow/RControl keys is NOT misclassified as injected!
        assert_eq!(classify_keyboard_hook_event(0x01, 0), InputOrigin::Physical);
        assert_eq!(
            classify_keyboard_hook_event(0x10, SKYSTRIKE_EXTRA_INFO),
            InputOrigin::SkyStrike
        );
        assert_eq!(
            classify_keyboard_hook_event(0x10, 0),
            InputOrigin::OtherInjected
        );
        assert_eq!(
            classify_mouse_hook_event(0x01, SKYSTRIKE_EXTRA_INFO),
            InputOrigin::SkyStrike
        );
        assert_eq!(classify_mouse_hook_event(0x00, 0), InputOrigin::Physical);

        let down = RefCell::new(BTreeSet::<u16>::new());
        // Enter (13) is held at submission; Caps Lock (0x14) is pre-latched.
        down.borrow_mut().insert(13);
        down.borrow_mut().insert(0x14);

        let mut guard = OsInputGuard::new(PointerMode::Standard);
        guard.begin_turn(
            |vk| {
                if down.borrow().contains(&vk) {
                    -32768
                } else {
                    0
                }
            },
            &[13],
            Some(lpt(500, 500)),
            1_000,
        );

        // 1. SkyStrike's own injected keystrokes, Escape, clicks, and pointer moves NEVER trip takeover.
        assert_eq!(
            guard.on_kbdll_hook(0x41, 0x10, SKYSTRIKE_EXTRA_INFO, true, 1_010),
            TakeoverVerdict::OwnInjected
        );
        assert_eq!(
            guard.on_kbdll_hook(0x1B, 0x10, SKYSTRIKE_EXTRA_INFO, true, 1_020),
            TakeoverVerdict::OwnInjected
        );
        // Remapper re-emitting SkyStrike's Escape 100 ms later (<= 150 ms) is also discounted!
        assert_eq!(
            guard.on_kbdll_hook(0x1B, 0x10, 0, true, 1_120),
            TakeoverVerdict::OwnInjected
        );
        assert_eq!(
            guard.on_mouse_button_event(InputOrigin::SkyStrike, 1, true, 1_130),
            TakeoverVerdict::OwnInjected
        );
        assert_eq!(
            guard.on_msll_move_hook(ppt(900, 200), 0x01, SKYSTRIKE_EXTRA_INFO, 1_140.0),
            TakeoverVerdict::OwnInjected
        );
        assert_eq!(guard.sky_injected_strokes(), 2);
        assert_eq!(guard.sky_injected_clicks(), 1);
        assert_eq!(guard.sky_injected_moves(), 1);
        assert!(!guard.verdict().should_pause());

        // 2. Physical Right Ctrl (PTT) and armed physical F8 confirmation do NOT trip takeover.
        assert_eq!(
            guard.on_kbdll_hook(0xA3, 0x01, 0, true, 1_150),
            TakeoverVerdict::Clear
        );
        guard.set_f8_approval_armed(true);
        assert_eq!(
            guard.on_kbdll_hook(0x77, 0x00, 0, true, 1_160),
            TakeoverVerdict::Clear
        );
        guard.set_f8_approval_armed(false);

        // 3. Submitting Enter lifts cleanly; re-pressing Enter afterwards trips physical takeover!
        down.borrow_mut().remove(&13);
        assert_eq!(
            guard.on_kbdll_hook(13, 0x00, 0, false, 1_170),
            TakeoverVerdict::Clear
        );
        let verdict = guard.on_kbdll_hook(13, 0x00, 0, true, 1_180);
        assert_eq!(
            verdict,
            TakeoverVerdict::UserTakeover(TakeoverReason::PhysicalKey { vk: 13 })
        );
    }

    #[test]
    fn os_input_guard_enforces_pointer_coexistence_while_waiting_and_strict_target_during_action() {
        let mut guard = OsInputGuard::new(PointerMode::Standard);
        guard.begin_turn(|_| 0, &[], Some(lpt(100, 100)), 0);

        // On Windows (own_pointer_coexistence = true), moving mouse while model thinks records
        // `pointer_strayed` without pausing the turn.
        assert_eq!(
            guard.on_msll_move_hook(ppt(300, 300), 0, 0, 50.0),
            TakeoverVerdict::Clear
        );
        assert!(guard.pointer_strayed());

        // During an active pointer borrow at (400, 400), <= 10px drift is tolerated, > 10px pauses!
        guard.begin_pointer_action(lpt(400, 400));
        assert_eq!(
            guard.on_msll_move_hook(ppt(410, 400), 0, 0, 60.0),
            TakeoverVerdict::Clear
        );
        let takeover = guard.on_msll_move_hook(ppt(411, 400), 0, 0, 65.0);
        assert!(matches!(
            takeover,
            TakeoverVerdict::UserTakeover(TakeoverReason::PointerMovedDuringAction { .. })
        ));
    }

    #[test]
    fn mac_text_preserves_graphemes_and_batches_long_prose() {
        // Short numeric/calculator string gets one event per character (spaces attached).
        let calc = mac_text("12345");
        assert_eq!(
            calc,
            vec![vec![
                "1".to_string(),
                "2".to_string(),
                "3".to_string(),
                "4".to_string(),
                "5".to_string()
            ]]
        );

        // Emoji ZWJ family stays intact as a single grapheme piece.
        let emoji = mac_text("👨‍👩‍👧‍👦");
        assert_eq!(emoji, vec![vec!["👨‍👩‍👧‍👦".to_string()]]);

        // Prose longer than 60 characters splits cleanly into <= 60-codepoint batches.
        let long_text =
            "The quick brown fox jumps over the lazy dog and keeps running across the meadow.";
        let batches = mac_text(long_text);
        assert!(batches.len() >= 2);
        let reconstructed: String = batches.into_iter().flatten().collect();
        assert_eq!(reconstructed, long_text);
    }

    #[test]
    fn os_input_guard_poll_key_state_distinguishes_stuck_key_credited_injections_and_user_clicks() {
        // 1. Pre-existing stuck Ctrl surfaces TakeoverVerdict::KeyStuck rather than live takeover.
        let stuck_state = RefCell::new(BTreeMap::<u16, i16>::new());
        stuck_state.borrow_mut().insert(17, -32768);
        let mut stuck_guard = OsInputGuard::new(PointerMode::Standard);
        stuck_guard.begin_turn(
            |vk| *stuck_state.borrow().get(&vk).unwrap_or(&0),
            &[],
            None,
            0,
        );
        assert_eq!(
            stuck_guard.poll_key_state(
                |vk| *stuck_state.borrow().get(&vk).unwrap_or(&0),
                HandsAllowance::default(),
                45,
            ),
            TakeoverVerdict::KeyStuck
        );

        // 2. Credited SkyStrike synthetic clicks pass GetAsyncKeyState polling cleanly, whereas an
        //    uncredited sub-poll physical click triggers PolledInputExceededAllowance.
        let state = RefCell::new(BTreeMap::<u16, i16>::new());
        let read = |key: u16| -> i16 {
            let mut map = state.borrow_mut();
            let val = *map.get(&key).unwrap_or(&0);
            if (val & 1) != 0 {
                map.insert(key, val & !1);
            }
            val
        };

        let mut guard = OsInputGuard::new(PointerMode::Standard);
        guard.begin_turn(read, &[], None, 100);

        // SkyStrike injects 1 left click (hook saw SKYSTRIKE_EXTRA_INFO, GetAsyncKeyState bit 0 set).
        assert_eq!(
            guard.on_mouse_button_event(InputOrigin::SkyStrike, 1, true, 110),
            TakeoverVerdict::OwnInjected
        );
        state.borrow_mut().insert(1, 1);
        assert_eq!(
            guard.poll_key_state(read, HandsAllowance::default(), 120),
            TakeoverVerdict::Clear
        );

        // Physical user clicks right mouse button between polls (no SkyStrike credit).
        state.borrow_mut().insert(2, 1);
        let verdict = guard.poll_key_state(read, HandsAllowance::default(), 165);
        assert!(matches!(
            verdict,
            TakeoverVerdict::UserTakeover(TakeoverReason::PolledInputExceededAllowance { .. })
        ));
    }
}
