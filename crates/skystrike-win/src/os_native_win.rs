//! Clean-room pure-Rust port of OpenSky's Windows native host driver (`opensky/app/native.js`).
//!
//! Binds directly to Win32 (`user32`, `dwmapi`, `kernel32`, `advapi32`) via the `windows` crate
//! with zero shell or helper processes on the input path. Pure logic, key tables, chord
//! normalization, UIPI integrity checks, Z-order filtering, display enumeration matching,
//! cursor pinning, click/key encoding, and browser-aware typing are abstracted behind
//! [`NativeWinBackend`] so the entire [`NativeWindowsDriver`] state machine is unit-testable
//! without OS side effects.
//!
//! Reuses [`crate::os_input_guard`] primitives (`WindowsKeyboard`, `PressCounter`,
//! `StrokeCounter`, `windows_keys`, `windows_typing`, `windows_click_records`,
//! `is_passing_window_class`, `wait_for_approval_release`, `wait_for_enter_release`) and
//! stamps live Win32 synthetic input with [`crate::hooks::SKYSTRIKE_EXTRA_INFO`].

use std::collections::BTreeMap;
use std::future::Future;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::WinError;
use crate::os_input_guard::{
    InputGuardError, PixelPoint, PressCounter, StrokeCounter, WindowsKeyboard,
    is_passing_window_class, wait_for_approval_release, wait_for_enter_release,
    windows_click_records,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Error message emitted when Windows refuses input (UIPI / `SendInput` / `SetCursorPos`).
pub const BLOCKED_INPUT_MSG: &str = "Windows blocked input to this window.";
/// Error message emitted when the cursor or target window changed unexpectedly.
pub const TARGET_CHANGED_MSG: &str = "Paused · The target changed. Ask again.";
/// Error message emitted when monitor geometry no longer matches the captured estimate.
pub const DISPLAY_CHANGED_MSG: &str = "Display changed. Ask again.";
/// Error message emitted when a shortcut chord is malformed or unsupported.
pub const UNSUPPORTED_SHORTCUT_MSG: &str = "Unsupported shortcut";

/// Maximum keys permitted in a single shortcut chord (up to 4 modifiers + 1 key).
pub const MAX_SHORTCUT_CHORD_LEN: usize = 5;
/// Maximum number of top-level windows inspected when searching for [`NativeWindowsDriver::latest`].
pub const MAX_Z_ORDER_WALK: usize = 1000;
/// Maximum display device indices probed via `EnumDisplayDevicesW`.
pub const MAX_DISPLAY_DEVICES: u32 = 64;

/// Win32 `WDA_EXCLUDEFROMCAPTURE` display affinity value (`0x11`).
pub const WDA_EXCLUDEFROMCAPTURE_VALUE: u32 = 0x11;
/// `SWP_NOSENDCHANGING (0x400) | SWP_NOACTIVATE (0x10) | SWP_NOZORDER (0x4) | SWP_NOMOVE (0x2)`.
pub const RESIZE_EXACT_SWP_FLAGS: u32 = 0x0416;

/// `WS_EX_TOPMOST (0x8) | WS_EX_TOOLWINDOW (0x80) | WS_EX_NOACTIVATE (0x0800_0000)`.
pub const WS_EX_NON_LATEST_MASK: u32 = 0x0000_0008 | 0x0000_0080 | 0x0800_0000;

/// `DISPLAY_DEVICE_ATTACHED_TO_DESKTOP (1) | DISPLAY_DEVICE_PRIMARY_DEVICE (4)`.
pub const DISPLAY_DEVICE_ATTACHED_FLAG: u32 = 1;
pub const DISPLAY_DEVICE_PRIMARY_FLAG: u32 = 4;
pub const DISPLAY_DEVICE_ACTIVE_PRIMARY_FLAGS: u32 =
    DISPLAY_DEVICE_ATTACHED_FLAG | DISPLAY_DEVICE_PRIMARY_FLAG;

/// `GetSystemMetrics` index for swapped left/right mouse buttons (`SM_SWAPBUTTON`).
pub const SM_SWAPBUTTON_INDEX: i32 = 23;
/// `GetSystemMetrics` indices for virtual screen origin and dimensions.
pub const SM_XVIRTUALSCREEN_INDEX: i32 = 76;
pub const SM_YVIRTUALSCREEN_INDEX: i32 = 77;
pub const SM_CXVIRTUALSCREEN_INDEX: i32 = 78;
pub const SM_CYVIRTUALSCREEN_INDEX: i32 = 79;

/// `MOUSEEVENTF_LEFTDOWN` (`2`) and `MOUSEEVENTF_RIGHTDOWN` (`8`).
pub const MOUSEEVENTF_LEFTDOWN_FLAG: u32 = 2;
pub const MOUSEEVENTF_RIGHTDOWN_FLAG: u32 = 8;
/// `MOUSEEVENTF_WHEEL` (`2048`).
pub const MOUSEEVENTF_WHEEL_FLAG: u32 = 2048;

/// `INPUT_KEYBOARD` (`1`).
pub const INPUT_TYPE_KEYBOARD: u32 = 1;
/// `KEYEVENTF_EXTENDEDKEY` (`1`), `KEYEVENTF_KEYUP` (`2`), `KEYEVENTF_UNICODE` (`4`).
pub const KEYEVENTF_EXTENDEDKEY_FLAG: u32 = 1;
pub const KEYEVENTF_KEYUP_FLAG: u32 = 2;
pub const KEYEVENTF_UNICODE_FLAG: u32 = 4;
/// Byte size of a 64-bit Win32 `INPUT` struct (`40` bytes).
pub const WIN64_INPUT_SIZE: usize = 40;

/// Byte size of Win32 `MONITORINFO`, `MONITORINFOEXW`, `DISPLAY_DEVICEW`, and `GUITHREADINFO`.
pub const MONITORINFO_SIZE: u32 = 40;
pub const MONITORINFOEXW_SIZE: u32 = 104;
pub const DISPLAY_DEVICEW_SIZE: u32 = 840;
pub const GUITHREADINFO_SIZE: u32 = 72;

/// Primary mouse button VKs polled by [`NativeWindowsDriver::pressing`].
pub const PRESSING_MOUSE_VKS: [u16; 3] = [1, 2, 4];
/// `VK_RETURN` (`13`).
pub const VK_RETURN_CODE: u16 = 13;

/// Virtual-key codes requiring `KEYEVENTF_EXTENDEDKEY` (`native.js:extended`):
/// `PageUp` (33), `PageDown` (34), `End` (35), `Home` (36),
/// `Left` (37), `Up` (38), `Right` (39), `Down` (40), `Delete` (46), `LWin` (91).
///
/// Without this flag, Num Lock causes Windows to release Shift around navigation keys,
/// and the Windows key only has an extended scan code.
pub const EXTENDED_VKS: [u16; 10] = [33, 34, 35, 36, 37, 38, 39, 40, 46, 91];

/// Modifier flag bit masks shared with OpenSky's cross-platform `press()` chord table.
pub const MOD_FLAG_SHIFT: u64 = 1 << 17;
pub const MOD_FLAG_CTRL: u64 = 1 << 18;
pub const MOD_FLAG_ALT: u64 = 1 << 19;
pub const MOD_FLAG_META: u64 = 1 << 20;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed error returned by [`NativeWindowsDriver`] and shortcut helpers.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NativeWinError {
    #[error("{BLOCKED_INPUT_MSG}")]
    BlockedInput,
    #[error("{TARGET_CHANGED_MSG}")]
    TargetChanged,
    #[error("{DISPLAY_CHANGED_MSG}")]
    DisplayChanged,
    #[error("{UNSUPPORTED_SHORTCUT_MSG}")]
    UnsupportedShortcut,
    #[error("{0}")]
    InputGuard(#[from] InputGuardError),
}

impl From<NativeWinError> for WinError {
    fn from(err: NativeWinError) -> Self {
        match err {
            NativeWinError::BlockedInput => WinError::UipiBlocked(err.to_string()),
            NativeWinError::TargetChanged => WinError::Aborted(err.to_string()),
            NativeWinError::DisplayChanged | NativeWinError::UnsupportedShortcut => {
                WinError::Os(err.to_string())
            }
            NativeWinError::InputGuard(inner) => inner.into(),
        }
    }
}

// ---------------------------------------------------------------------------
// Geometry & Input Types
// ---------------------------------------------------------------------------

/// Physical pixel rectangle (`{ x, y, width, height }`) matching `native.js`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct ScreenRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl ScreenRect {
    #[inline]
    pub const fn new(x: i32, y: i32, width: i32, height: i32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Converts Win32 `(left, top, right, bottom)` into `{ x, y, width, height }`.
    #[inline]
    pub const fn from_ltrb(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self {
            x: left,
            y: top,
            width: right.saturating_sub(left),
            height: bottom.saturating_sub(top),
        }
    }

    /// Decodes a little-endian Win32 `RECT` from `buffer[at..at + 16]`.
    #[inline]
    pub fn from_le_bytes(buffer: &[u8], at: usize) -> Option<Self> {
        let slice = buffer.get(at..at.checked_add(16)?)?;
        let left = i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
        let top = i32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]);
        let right = i32::from_le_bytes([slice[8], slice[9], slice[10], slice[11]]);
        let bottom = i32::from_le_bytes([slice[12], slice[13], slice[14], slice[15]]);
        Some(Self::from_ltrb(left, top, right, bottom))
    }

    /// Converts `{ x, y, width, height }` back to `[left, top, right, bottom]`.
    #[inline]
    pub const fn to_ltrb(self) -> [i32; 4] {
        [
            self.x,
            self.y,
            self.x.saturating_add(self.width),
            self.y.saturating_add(self.height),
        ]
    }

    /// Returns `true` when both `width` and `height` are strictly positive.
    #[inline]
    pub const fn is_positive(self) -> bool {
        self.width > 0 && self.height > 0
    }
}

/// Mouse button accepted by [`NativeWindowsDriver::click`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MouseButtonKind {
    Left,
    Right,
}

impl MouseButtonKind {
    /// Parses `"right"` as [`Self::Right`] and all other names as [`Self::Left`], matching `native.js`.
    #[inline]
    pub fn from_name(name: &str) -> Self {
        if name == "right" {
            Self::Right
        } else {
            Self::Left
        }
    }
}

/// Cross-platform key code pair matching `native.js`'s `keys` table (`[mac_keycode, win_vk]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeyCodePair {
    pub mac: u16,
    pub win_vk: u16,
}

/// Raw Win32 display device entry returned by `EnumDisplayDevicesW`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisplayDeviceEntry {
    pub state_flags: u32,
    pub device_name: String,
}

/// Result of `MonitorFromRect` + `GetMonitorInfoW` (optionally `MONITORINFOEXW`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonitorBoundsInfo {
    pub monitor_rect: ScreenRect,
    pub device_name: Option<String>,
}

/// Single key event emitted through [`NativeWinBackend::send_key`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyEventSpec {
    pub code: u16,
    pub scan_code: u16,
    pub down: bool,
    pub unicode: bool,
    pub extended: bool,
}

// ---------------------------------------------------------------------------
// Key Table & Shortcut Normalization (opensky/app/native.js + commands.js)
// ---------------------------------------------------------------------------

/// Looks up a canonical OpenSky key name in the `native.js` table (`[mac, win_vk]`).
pub fn lookup_key_pair(name: &str) -> Option<KeyCodePair> {
    let (mac, win_vk) = match name {
        "enter" => (36, 13),
        "tab" => (48, 9),
        "space" => (49, 32),
        "escape" => (53, 27),
        "backspace" => (51, 8),
        "delete" => (117, 46),
        "left" => (123, 37),
        "right" => (124, 39),
        "down" => (125, 40),
        "up" => (126, 38),
        "home" => (115, 36),
        "end" => (119, 35),
        "pageup" => (116, 33),
        "pagedown" => (121, 34),
        "primary" => (55, 17),
        "ctrl" => (59, 17),
        "shift" => (56, 16),
        "alt" => (58, 18),
        "meta" => (55, 91),
        "-" => (27, 189),
        "=" => (24, 187),
        "," => (43, 188),
        "." => (47, 190),
        "/" => (44, 191),
        "[" => (33, 219),
        "]" => (30, 221),
        "a" => (0, 65),
        "b" => (11, 66),
        "c" => (8, 67),
        "d" => (2, 68),
        "e" => (14, 69),
        "f" => (3, 70),
        "g" => (5, 71),
        "h" => (4, 72),
        "i" => (34, 73),
        "j" => (38, 74),
        "k" => (40, 75),
        "l" => (37, 76),
        "m" => (46, 77),
        "n" => (45, 78),
        "o" => (31, 79),
        "p" => (35, 80),
        "q" => (12, 81),
        "r" => (15, 82),
        "s" => (1, 83),
        "t" => (17, 84),
        "u" => (32, 85),
        "v" => (9, 86),
        "w" => (13, 87),
        "x" => (7, 88),
        "y" => (16, 89),
        "z" => (6, 90),
        "0" => (29, 48),
        "1" => (18, 49),
        "2" => (19, 50),
        "3" => (20, 51),
        "4" => (21, 52),
        "5" => (23, 53),
        "6" => (22, 54),
        "7" => (26, 55),
        "8" => (28, 56),
        "9" => (25, 57),
        _ => return None,
    };
    Some(KeyCodePair { mac, win_vk })
}

/// Looks up the Windows virtual-key code for a canonical OpenSky key name.
#[inline]
pub fn lookup_key_vk(name: &str) -> Option<u16> {
    lookup_key_pair(name).map(|p| p.win_vk)
}

/// Returns the modifier flag bit if `name` is one of `primary`, `meta`, `shift`, `ctrl`, or `alt`.
#[inline]
pub fn modifier_flag_bit(name: &str) -> Option<u64> {
    match name {
        "primary" | "meta" => Some(MOD_FLAG_META),
        "shift" => Some(MOD_FLAG_SHIFT),
        "ctrl" => Some(MOD_FLAG_CTRL),
        "alt" => Some(MOD_FLAG_ALT),
        _ => None,
    }
}

/// Returns `true` when `name` is an allowed shortcut modifier token.
#[inline]
pub fn is_modifier_key_name(name: &str) -> bool {
    modifier_flag_bit(name).is_some()
}

/// Returns `true` when `vk` requires `KEYEVENTF_EXTENDEDKEY` on Windows.
#[inline]
pub fn is_extended_vk(vk: u16) -> bool {
    matches!(vk, 33..=40 | 46 | 91)
}

fn shortcut_alias(part: &str) -> &str {
    match part {
        "control" | "ctl" => "ctrl",
        "cmd" | "command" => "primary",
        "win" | "windows" | "super" | "os" | "gui" => "meta",
        "option" | "opt" => "alt",
        "return" | "cr" => "enter",
        "esc" => "escape",
        "del" => "delete",
        "bs" => "backspace",
        "spacebar" | "space bar" => "space",
        "arrowup" | "arrow_up" | "arrow up" => "up",
        "arrowdown" | "arrow_down" | "arrow down" => "down",
        "arrowleft" | "arrow_left" | "arrow left" => "left",
        "arrowright" | "arrow_right" | "arrow right" => "right",
        "pgup" | "page_up" | "page up" | "prior" => "pageup",
        "pgdn" | "page_down" | "page down" | "next" => "pagedown",
        "equal" | "equals" => "=",
        "minus" | "dash" | "hyphen" => "-",
        "comma" => ",",
        "period" | "dot" => ".",
        "slash" | "forwardslash" => "/",
        "bracketleft" | "leftbracket" => "[",
        "bracketright" | "rightbracket" => "]",
        other => other,
    }
}

fn normalize_shortcut_part<'a>(raw_part: &'a str, buf: &'a mut String) -> &'a str {
    let trimmed = raw_part.trim();
    if trimmed
        .bytes()
        .all(|b| b.is_ascii() && !b.is_ascii_uppercase() && !b.is_ascii_whitespace())
    {
        return shortcut_alias(trimmed);
    }
    buf.clear();
    for (w_idx, word) in trimmed.split_whitespace().enumerate() {
        if w_idx > 0 {
            buf.push(' ');
        }
        for ch in word.chars() {
            if ch.is_ascii() {
                buf.push(ch.to_ascii_lowercase());
            } else {
                for lc in ch.to_lowercase() {
                    buf.push(lc);
                }
            }
        }
    }
    shortcut_alias(buf.as_str())
}

/// Exact port of `opensky/app/commands.js:normalizeShortcut`.
///
/// Empty components are preserved so inputs such as `"+delete"`, `"ctrl++a"`, and
/// `"ctrl+enter+"` stay rejected by chord validation rather than silently dropping tokens.
pub fn normalize_shortcut(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut part_buf = String::new();
    for (idx, raw_part) in value.split('+').enumerate() {
        if idx > 0 {
            out.push('+');
        }
        out.push_str(normalize_shortcut_part(raw_part, &mut part_buf));
    }
    out
}

/// Parsed chord key step `(canonical_name, win_vk, modifier_flag_bit)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChordKeyStep {
    pub name: String,
    pub win_vk: u16,
    pub modifier_flag: u64,
}

/// Parses and validates a shortcut chord using the exact `native.js:press` rules:
/// - At most `5` keys.
/// - Every token must exist in [`lookup_key_pair`].
/// - Every token before the final key must be a modifier (`primary`, `meta`, `shift`, `ctrl`, `alt`).
pub fn parse_shortcut_chord(value: &str) -> Result<Vec<ChordKeyStep>, NativeWinError> {
    let count = value.bytes().filter(|&b| b == b'+').count() + 1;
    if count > MAX_SHORTCUT_CHORD_LEN {
        return Err(NativeWinError::UnsupportedShortcut);
    }
    let last_idx = count - 1;
    let mut steps = Vec::with_capacity(count);
    let mut part_buf = String::new();
    for (i, raw_part) in value.split('+').enumerate() {
        let token = normalize_shortcut_part(raw_part, &mut part_buf);
        let Some(pair) = lookup_key_pair(token) else {
            return Err(NativeWinError::UnsupportedShortcut);
        };
        let mod_bit = modifier_flag_bit(token);
        if i < last_idx && mod_bit.is_none() {
            return Err(NativeWinError::UnsupportedShortcut);
        }
        steps.push(ChordKeyStep {
            name: token.to_owned(),
            win_vk: pair.win_vk,
            modifier_flag: mod_bit.unwrap_or(0),
        });
    }
    Ok(steps)
}

fn parse_shortcut_vks(
    value: &str,
) -> Result<([u16; MAX_SHORTCUT_CHORD_LEN], usize), NativeWinError> {
    let count = value.bytes().filter(|&b| b == b'+').count() + 1;
    if count > MAX_SHORTCUT_CHORD_LEN {
        return Err(NativeWinError::UnsupportedShortcut);
    }
    let last_idx = count - 1;
    let mut vks = [0u16; MAX_SHORTCUT_CHORD_LEN];
    let mut part_buf = String::new();
    for (i, raw_part) in value.split('+').enumerate() {
        let token = normalize_shortcut_part(raw_part, &mut part_buf);
        let Some(pair) = lookup_key_pair(token) else {
            return Err(NativeWinError::UnsupportedShortcut);
        };
        if i < last_idx && modifier_flag_bit(token).is_none() {
            return Err(NativeWinError::UnsupportedShortcut);
        }
        vks[i] = pair.win_vk;
    }
    Ok((vks, count))
}

// ---------------------------------------------------------------------------
// Pure Helpers (Class Matchers, Encoding, Monitor Matching)
// ---------------------------------------------------------------------------

/// Transient shell/taskbar window classes that briefly hold focus during app switches.
#[inline]
pub fn is_passing_class(class_name: &str) -> bool {
    is_passing_window_class(class_name)
}

/// Empty desktop window classes (`Progman` or `WorkerW`), spanning every display.
#[inline]
pub fn is_desktop_class(class_name: &str) -> bool {
    matches!(class_name, "Progman" | "WorkerW")
}

/// Window classes skipped when walking Z-order in [`NativeWindowsDriver::latest`].
#[inline]
pub fn is_non_latest_class(class_name: &str) -> bool {
    matches!(
        class_name,
        "Progman" | "WorkerW" | "Windows.UI.Core.CoreWindow"
    )
}

/// Desktop and taskbar classes that return `None` from [`NativeWindowsDriver::frame_of`].
#[inline]
pub fn is_frameless_shell_class(class_name: &str) -> bool {
    matches!(
        class_name,
        "Progman" | "WorkerW" | "Shell_TrayWnd" | "Shell_SecondaryTrayWnd"
    )
}

/// Browser/Chromium/Gecko window classes where `\n` must be sent as `shift+enter`.
#[inline]
pub fn is_browser_class(class_name: &str) -> bool {
    class_name.starts_with("Chrome_") || class_name.starts_with("Mozilla")
}

/// Packs a Win32 `POINT` into the single 64-bit integer value passed to `WindowFromPoint(int64_t)`.
#[inline]
pub const fn pack_point_lparam(point: PixelPoint) -> i64 {
    ((point.y as i64) << 32) | (point.x as u32 as i64)
}

/// Decodes a NUL-terminated UTF-16 slice (such as `DISPLAY_DEVICEW::DeviceName`).
pub fn decode_utf16_z(units: &[u16]) -> String {
    let end = units.iter().position(|&c| c == 0).unwrap_or(units.len());
    String::from_utf16_lossy(&units[..end])
}

/// Computes the `MOUSEEVENTF_*DOWN` flag for `click`, honoring `SM_SWAPBUTTON`.
#[inline]
pub const fn resolve_click_button_flag(button: MouseButtonKind, swapped: bool) -> u32 {
    let right = matches!(button, MouseButtonKind::Right);
    if right != swapped {
        MOUSEEVENTF_RIGHTDOWN_FLAG
    } else {
        MOUSEEVENTF_LEFTDOWN_FLAG
    }
}

/// Converts a signed scroll delta `dy` into the unsigned Win32 `mouse_event` wheel delta (`-dy >>> 0`).
#[inline]
pub const fn encode_wheel_delta(dy: i32) -> u32 {
    dy.wrapping_neg() as u32
}

/// Computes the `KEYBDINPUT::dwFlags` value for a key event.
#[inline]
pub fn key_event_flags(code: u16, down: bool, unicode: bool) -> u32 {
    let base = if unicode {
        KEYEVENTF_UNICODE_FLAG
    } else if is_extended_vk(code) {
        KEYEVENTF_EXTENDEDKEY_FLAG
    } else {
        0
    };
    base | if down { 0 } else { KEYEVENTF_KEYUP_FLAG }
}

/// Serializes a 64-bit Win32 keyboard `INPUT` record (`40` bytes), matching `native.js:key`.
///
/// Layout on x64 Windows:
/// - `0..4`: `type` (`1` = `INPUT_KEYBOARD`)
/// - `8..10`: `wVk` (`0` for unicode, `code` otherwise)
/// - `10..12`: `wScan` (`code` for unicode, `scan_code` otherwise)
/// - `12..16`: `dwFlags`
/// - `16..20`: `time` (`0`)
/// - `24..32`: `dwExtraInfo` (`extra_info`)
pub fn encode_key_input_record_with_extra(
    code: u16,
    scan_code: u16,
    down: bool,
    unicode: bool,
    extra_info: usize,
) -> [u8; WIN64_INPUT_SIZE] {
    let mut b = [0u8; WIN64_INPUT_SIZE];
    b[0..4].copy_from_slice(&INPUT_TYPE_KEYBOARD.to_le_bytes());
    let (w_vk, w_scan) = if unicode {
        (0u16, code)
    } else {
        (code, scan_code)
    };
    b[8..10].copy_from_slice(&w_vk.to_le_bytes());
    b[10..12].copy_from_slice(&w_scan.to_le_bytes());
    let flags = key_event_flags(code, down, unicode);
    b[12..16].copy_from_slice(&flags.to_le_bytes());
    b[24..32].copy_from_slice(&(extra_info as u64).to_le_bytes());
    b
}

/// Exact byte-for-byte untagged 40-byte keyboard `INPUT` record from `native.js:key`.
#[inline]
pub fn encode_key_input_record(
    code: u16,
    scan_code: u16,
    down: bool,
    unicode: bool,
) -> [u8; WIN64_INPUT_SIZE] {
    encode_key_input_record_with_extra(code, scan_code, down, unicode, 0)
}

/// Verifies `actual` monitor pixels against a DIP-rounded `estimate` within `ceil(scale)` px per field.
pub fn match_monitor_pixels(
    estimate: ScreenRect,
    actual: ScreenRect,
    scale: f64,
) -> Result<ScreenRect, NativeWinError> {
    if !actual.is_positive() {
        return Err(NativeWinError::DisplayChanged);
    }
    let tolerance = scale.ceil().max(0.0);
    let within = |a: i32, b: i32| (i64::from(a) - i64::from(b)).abs() as f64 <= tolerance;
    if within(actual.x, estimate.x)
        && within(actual.y, estimate.y)
        && within(actual.width, estimate.width)
        && within(actual.height, estimate.height)
    {
        Ok(actual)
    } else {
        Err(NativeWinError::DisplayChanged)
    }
}

/// Returns the unique attached+primary display index, or `None` if zero or multiple match.
pub fn find_primary_screen_index(devices: &[DisplayDeviceEntry]) -> Option<usize> {
    let mut found = None;
    for (idx, dev) in devices.iter().enumerate() {
        if (dev.state_flags & DISPLAY_DEVICE_ACTIVE_PRIMARY_FLAGS)
            == DISPLAY_DEVICE_ACTIVE_PRIMARY_FLAGS
        {
            if found.is_some() {
                return None;
            }
            found = Some(idx);
        }
    }
    found
}

/// Matches an attached display device by exact native name (`DISPLAY_DEVICEW::DeviceName`).
/// Returns `None` if zero or multiple attached devices share `monitor_name`.
pub fn find_screen_number_by_name(
    devices: &[DisplayDeviceEntry],
    monitor_name: &str,
) -> Option<usize> {
    if monitor_name.is_empty() {
        return None;
    }
    let mut found = None;
    for (idx, dev) in devices.iter().enumerate() {
        if (dev.state_flags & DISPLAY_DEVICE_ATTACHED_FLAG) == 0 || dev.device_name != monitor_name
        {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(idx);
    }
    found
}

/// Extracts the integrity level RID from a raw `GetTokenInformation(TokenIntegrityLevel)` buffer.
///
/// The integrity RID is the final little-endian `u32` inside the returned buffer when
/// `12 <= returned_size <= buffer.len()`.
pub fn parse_integrity_level_from_token_buffer(buffer: &[u8], returned_size: u32) -> Option<u32> {
    let end = returned_size as usize;
    if !(12..=buffer.len()).contains(&end) || end > 96 {
        return None;
    }
    let start = end - 4;
    Some(u32::from_le_bytes([
        buffer[start],
        buffer[start + 1],
        buffer[start + 2],
        buffer[start + 3],
    ]))
}

// ---------------------------------------------------------------------------
// Backend Trait
// ---------------------------------------------------------------------------

/// Host Win32 abstraction backing [`NativeWindowsDriver`].
///
/// Window handles are represented as `isize` (`0` = null/none), matching the rest of
/// `skystrike-win`.
pub trait NativeWinBackend {
    fn own_pid(&self) -> u32;
    fn active_window(&self) -> isize;
    fn set_foreground_window(&mut self, hwnd: isize) -> bool;
    fn top_window(&self) -> isize;
    fn window_next(&self, hwnd: isize) -> isize;
    fn window_ex_style(&self, hwnd: isize) -> i32;
    fn window_pid(&self, hwnd: isize) -> Option<u32>;
    fn gui_focus_window(&self) -> isize;
    fn is_window_visible(&self, hwnd: isize) -> bool;
    fn is_window_iconic(&self, hwnd: isize) -> bool;
    fn is_window_cloaked(&self, hwnd: isize) -> bool;
    fn window_class_name(&self, hwnd: isize) -> String;
    fn window_extended_frame_bounds(&self, hwnd: isize) -> Option<ScreenRect>;
    fn window_rect(&self, hwnd: isize) -> Option<ScreenRect>;
    fn get_cursor_pos(&self) -> Option<PixelPoint>;
    fn set_cursor_pos(&mut self, point: PixelPoint) -> bool;
    fn clip_cursor(&mut self, rect: Option<ScreenRect>) -> bool;
    fn get_system_metric(&self, index: i32) -> i32;
    fn window_from_point(&self, point: PixelPoint) -> isize;
    fn process_integrity_level(&self, pid: u32) -> Option<u32>;
    fn monitor_info(&self, rect: ScreenRect, extended: bool) -> Option<MonitorBoundsInfo>;
    fn enum_display_device(&self, index: u32) -> Option<DisplayDeviceEntry>;
    fn window_display_affinity(&self, hwnd: isize) -> Option<u32>;
    fn resize_window_exact(&mut self, hwnd: isize, width: i32, height: i32) -> bool;
    fn read_async_key_state(&mut self, vk: u16) -> i16;
    fn map_scan_code_for_window(&self, hwnd: isize, vk: u16) -> u16;
    fn send_key(&mut self, event: KeyEventSpec) -> bool;
    fn send_click_events(
        &mut self,
        point: PixelPoint,
        virtual_area: [i32; 4],
        down_flag: u32,
        count: u8,
    ) -> Result<usize, NativeWinError>;
    fn send_wheel(&mut self, wheel_delta: u32);
}

// ---------------------------------------------------------------------------
// NativeWindowsDriver
// ---------------------------------------------------------------------------

/// Stateful Windows native host driver porting `opensky/app/native.js:windows()` + `press()`.
pub struct NativeWindowsDriver<B: NativeWinBackend> {
    backend: B,
    keyboard: WindowsKeyboard,
    presses: PressCounter,
    strokes: StrokeCounter,
    own_integrity: Option<u32>,
    cached_integrity: Option<(u32, Option<u32>)>,
    pinned: bool,
}

impl<B: NativeWinBackend> Drop for NativeWindowsDriver<B> {
    fn drop(&mut self) {
        self.unpin();
    }
}

impl<B: NativeWinBackend> NativeWindowsDriver<B> {
    /// Creates a driver wrapping `backend`, snapshotting the current process integrity level once.
    pub fn new(backend: B) -> Self {
        let own_integrity = backend.process_integrity_level(backend.own_pid());
        Self {
            backend,
            keyboard: WindowsKeyboard::new(),
            presses: PressCounter::new(),
            strokes: StrokeCounter::new(),
            own_integrity,
            cached_integrity: None,
            pinned: false,
        }
    }

    /// Borrows the underlying backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutably borrows the underlying backend.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Returns `true` when the cursor is currently clipped to a single pixel via [`Self::pin`].
    pub const fn is_pinned(&self) -> bool {
        self.pinned
    }

    /// Returns the cached integrity level of this process, if available.
    pub const fn own_integrity_level(&self) -> Option<u32> {
        self.own_integrity
    }

    /// Returns the current foreground window handle (`0` if none).
    #[inline]
    pub fn active(&self) -> isize {
        self.backend.active_window()
    }

    /// Brings `hwnd` to the foreground.
    #[inline]
    pub fn focus(&mut self, hwnd: isize) -> bool {
        self.backend.set_foreground_window(hwnd)
    }

    /// Returns `true` if `hwnd` is a transient taskbar/overflow window.
    pub fn passing(&self, hwnd: isize) -> bool {
        if hwnd == 0 {
            return false;
        }
        is_passing_class(&self.backend.window_class_name(hwnd))
    }

    /// Returns `true` if `hwnd` is cloaked by DWM (e.g., hidden Start/Search).
    pub fn cloaked(&self, hwnd: isize) -> bool {
        hwnd != 0 && self.backend.is_window_cloaked(hwnd)
    }

    /// Returns `true` when a user can still return to `hwnd` (visible, not minimized, not cloaked).
    pub fn standing(&self, hwnd: isize) -> bool {
        hwnd != 0
            && self.backend.is_window_visible(hwnd)
            && !self.backend.is_window_iconic(hwnd)
            && !self.cloaked(hwnd)
    }

    /// Returns the topmost visible non-floating app window owned by another process.
    pub fn latest(&self) -> Option<isize> {
        let own_pid = self.backend.own_pid();
        let mut hwnd = self.backend.top_window();
        for _ in 0..MAX_Z_ORDER_WALK {
            if hwnd == 0 {
                break;
            }
            if self.standing(hwnd) {
                let ex_style = self.backend.window_ex_style(hwnd) as u32;
                if (ex_style & WS_EX_NON_LATEST_MASK) == 0 {
                    let class = self.backend.window_class_name(hwnd);
                    if !is_non_latest_class(&class) {
                        let pid = self.backend.window_pid(hwnd).unwrap_or(0);
                        if pid != own_pid {
                            return Some(hwnd);
                        }
                    }
                }
            }
            hwnd = self.backend.window_next(hwnd);
        }
        None
    }

    /// Returns `true` when `hwnd` is the empty desktop (`Progman` or `WorkerW`).
    pub fn desktop(&self, hwnd: isize) -> bool {
        hwnd != 0 && is_desktop_class(&self.backend.window_class_name(hwnd))
    }

    /// Returns the visible physical bounds of `hwnd`, or `None` for desktop/taskbar/invalid windows.
    ///
    /// Prefers `DWMWA_EXTENDED_FRAME_BOUNDS` so invisible maximized resize borders bleeding onto
    /// adjacent monitors are excluded, falling back to `GetWindowRect`.
    pub fn frame_of(&self, hwnd: isize) -> Option<ScreenRect> {
        if hwnd == 0 {
            return None;
        }
        let class = self.backend.window_class_name(hwnd);
        if is_frameless_shell_class(&class) {
            return None;
        }
        if let Some(frame) = self.backend.window_extended_frame_bounds(hwnd)
            && frame.is_positive()
        {
            return Some(frame);
        }
        if let Some(frame) = self.backend.window_rect(hwnd)
            && frame.is_positive()
        {
            return Some(frame);
        }
        None
    }

    /// Checks whether the focused text target belongs to a Chromium or Mozilla browser window.
    pub fn in_browser(&self) -> bool {
        let focus_hwnd = self.backend.gui_focus_window();
        let target = if focus_hwnd != 0 {
            focus_hwnd
        } else {
            self.active()
        };
        if target == 0 {
            return false;
        }
        is_browser_class(&self.backend.window_class_name(target))
    }

    /// Rejects input if any target window belongs to a higher-integrity (e.g. elevated) process.
    pub fn may_use(&mut self, windows: &[isize]) -> Result<(), NativeWinError> {
        let Some(own) = self.own_integrity else {
            return Ok(());
        };
        for &hwnd in windows {
            if hwnd == 0 {
                continue;
            }
            let Some(pid) = self.backend.window_pid(hwnd) else {
                continue;
            };
            let level = match self.cached_integrity {
                Some((cached_pid, cached_level)) if cached_pid == pid => cached_level,
                _ => {
                    let probed = self.backend.process_integrity_level(pid);
                    self.cached_integrity = Some((pid, probed));
                    probed
                }
            };
            if let Some(target_level) = level
                && target_level > own
            {
                return Err(NativeWinError::BlockedInput);
            }
        }
        Ok(())
    }

    /// Layered `GetAsyncKeyState` read matching `countPresses(windowsKeyboard(GetAsyncKeyState))`.
    fn read_held(&mut self, vk: u16) -> i16 {
        let backend = &mut self.backend;
        let keyboard = &mut self.keyboard;
        self.presses.held(vk, |k| {
            keyboard.held(k, |r| backend.read_async_key_state(r))
        })
    }

    /// Snapshots pre-request latched idle keys and pre-existing held keys.
    pub fn begin_input(&mut self) {
        let backend = &mut self.backend;
        let presses = &mut self.presses;
        self.keyboard
            .begin(|vk| presses.held(vk, |k| backend.read_async_key_state(k)));
    }

    /// Returns `true` if any key held before [`Self::begin_input`] is still stuck down.
    pub fn key_stuck(&mut self) -> bool {
        let backend = &mut self.backend;
        let presses = &mut self.presses;
        self.keyboard
            .is_stuck(|vk| presses.held(vk, |k| backend.read_async_key_state(k)))
    }

    /// Returns `true` if any non-latched, non-gamepad keyboard key is currently pressed.
    pub fn typing(&mut self) -> bool {
        let backend = &mut self.backend;
        let presses = &mut self.presses;
        self.keyboard
            .is_typing(|vk| presses.held(vk, |k| backend.read_async_key_state(k)))
    }

    /// Returns `true` if any primary mouse button (`VK_LBUTTON`, `VK_RBUTTON`, `VK_MBUTTON`) is down.
    pub fn pressing(&mut self) -> bool {
        PRESSING_MOUSE_VKS
            .into_iter()
            .any(|vk| self.read_held(vk) < 0)
    }

    /// Polls all tracked mouse buttons and returns the cumulative press count.
    pub fn clicks(&mut self) -> u64 {
        let backend = &mut self.backend;
        let keyboard = &mut self.keyboard;
        self.presses
            .clicks(|vk| keyboard.held(vk, |k| backend.read_async_key_state(k)))
    }

    /// Polls keyboard keys and returns the cumulative non-modifier keystroke count.
    pub fn strokes(&mut self) -> u64 {
        let backend = &mut self.backend;
        let keyboard = &mut self.keyboard;
        let presses = &mut self.presses;
        self.strokes.sample(|vk| {
            presses.held(vk, |k| {
                keyboard.held(k, |r| backend.read_async_key_state(r))
            })
        })
    }

    /// Returns `true` if `VK_RETURN` is currently pressed.
    pub fn enter_held(&mut self) -> bool {
        self.read_held(VK_RETURN_CODE) < 0
    }

    /// Returns all currently held non-latched, non-gamepad virtual keys.
    pub fn held_keys(&mut self) -> Vec<u16> {
        let backend = &mut self.backend;
        let presses = &mut self.presses;
        self.keyboard
            .held_keys(|vk| presses.held(vk, |k| backend.read_async_key_state(k)))
    }

    /// Reads the current physical cursor position in screen pixels.
    pub fn cursor_pixels(&self) -> Result<PixelPoint, NativeWinError> {
        self.backend
            .get_cursor_pos()
            .ok_or(NativeWinError::TargetChanged)
    }

    /// Validates a DIP-rounded monitor `estimate` against actual Win32 `MONITORINFO` bounds.
    pub fn monitor_pixels(
        &self,
        estimate: ScreenRect,
        scale: f64,
    ) -> Result<ScreenRect, NativeWinError> {
        let info = self
            .backend
            .monitor_info(estimate, false)
            .ok_or(NativeWinError::DisplayChanged)?;
        match_monitor_pixels(estimate, info.monitor_rect, scale)
    }

    /// Returns the Windows enumeration index of the sole attached primary display, if unambiguous.
    pub fn primary_screen(&self) -> Option<usize> {
        let mut found = None;
        for i in 0..MAX_DISPLAY_DEVICES {
            let Some(dev) = self.backend.enum_display_device(i) else {
                break;
            };
            if (dev.state_flags & DISPLAY_DEVICE_ACTIVE_PRIMARY_FLAGS)
                == DISPLAY_DEVICE_ACTIVE_PRIMARY_FLAGS
            {
                if found.is_some() {
                    return None;
                }
                found = Some(i as usize);
            }
        }
        found
    }

    /// Matches a monitor with exact physical `bounds` to its Windows display enumeration index.
    pub fn screen_number(&self, bounds: ScreenRect) -> Option<usize> {
        let info = self.backend.monitor_info(bounds, true)?;
        if info.monitor_rect != bounds {
            return None;
        }
        let name = info.device_name?;
        if name.is_empty() {
            return None;
        }
        let mut found = None;
        for i in 0..MAX_DISPLAY_DEVICES {
            let Some(dev) = self.backend.enum_display_device(i) else {
                break;
            };
            if (dev.state_flags & DISPLAY_DEVICE_ATTACHED_FLAG) == 0 || dev.device_name != name {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(i as usize);
        }
        found
    }

    /// Returns `true` when Windows confirmed `WDA_EXCLUDEFROMCAPTURE` (`0x11`) on `hwnd`.
    pub fn left_out(&self, hwnd: isize) -> bool {
        hwnd != 0
            && self
                .backend
                .window_display_affinity(hwnd)
                .is_some_and(|affinity| affinity == WDA_EXCLUDEFROMCAPTURE_VALUE)
    }

    /// Resizes `hwnd` to exactly `(width, height)` pixels without moving, raising, or activating.
    pub fn resize(&mut self, hwnd: isize, width: i32, height: i32) -> bool {
        self.backend.resize_window_exact(hwnd, width, height)
    }

    /// Waits up to `600 ms` for the `Ctrl+Shift+Enter` approval chord to release.
    pub fn wait_for_approval_release<'a, AbortFn, InterruptFn, ReadyFn, DelayFn, DelayFut, NowFn>(
        &'a mut self,
        is_aborted: AbortFn,
        interrupted: InterruptFn,
        ready: ReadyFn,
        delay: DelayFn,
        now_ms: NowFn,
    ) -> impl Future<Output = Result<(), InputGuardError>> + 'a
    where
        AbortFn: FnMut() -> bool + 'a,
        InterruptFn: FnMut() -> bool + 'a,
        ReadyFn: FnMut() -> bool + 'a,
        DelayFn: FnMut(u64) -> DelayFut + 'a,
        DelayFut: Future<Output = ()> + 'a,
        NowFn: FnMut() -> u64 + 'a,
    {
        wait_for_approval_release(
            move |vk| self.read_held(vk),
            is_aborted,
            interrupted,
            ready,
            delay,
            now_ms,
        )
    }

    /// Waits up to `600 ms` for `keys` (defaulting to `[VK_RETURN]`) to lift after Enter submit.
    pub fn wait_for_enter_release<'a, AbortFn, InterruptFn, ReadyFn, DelayFn, DelayFut, NowFn>(
        &'a mut self,
        keys: Option<Vec<u16>>,
        is_aborted: AbortFn,
        interrupted: InterruptFn,
        ready: ReadyFn,
        delay: DelayFn,
        now_ms: NowFn,
    ) -> impl Future<Output = Result<(), InputGuardError>> + 'a
    where
        AbortFn: FnMut() -> bool + 'a,
        InterruptFn: FnMut() -> bool + 'a,
        ReadyFn: FnMut() -> bool + 'a,
        DelayFn: FnMut(u64) -> DelayFut + 'a,
        DelayFut: Future<Output = ()> + 'a,
        NowFn: FnMut() -> u64 + 'a,
    {
        wait_for_enter_release(
            move |vk| self.read_held(vk),
            keys.as_deref(),
            is_aborted,
            interrupted,
            ready,
            delay,
            now_ms,
        )
    }

    /// Moves the cursor to physical screen coordinate `point`.
    pub fn move_to(&mut self, point: PixelPoint) -> Result<(), NativeWinError> {
        if !self.backend.set_cursor_pos(point) {
            return Err(NativeWinError::BlockedInput);
        }
        Ok(())
    }

    /// Clips the pointer to the single pixel `(point.x, point.y)` until [`Self::unpin`].
    pub fn pin(&mut self, point: PixelPoint) -> Result<(), NativeWinError> {
        let rect = ScreenRect::new(point.x, point.y, 1, 1);
        if !self.backend.clip_cursor(Some(rect)) {
            return Err(NativeWinError::TargetChanged);
        }
        self.pinned = true;
        Ok(())
    }

    /// Releases any active pointer clip installed by [`Self::pin`].
    pub fn unpin(&mut self) {
        if self.pinned {
            let _ = self.backend.clip_cursor(None);
        }
        self.pinned = false;
    }

    /// Sends `count` mouse clicks at `point` with virtual-desktop round-trip verification.
    pub fn click(
        &mut self,
        point: PixelPoint,
        button: MouseButtonKind,
        count: u8,
    ) -> Result<(), NativeWinError> {
        let swapped = self.backend.get_system_metric(SM_SWAPBUTTON_INDEX) != 0;
        let down_flag = resolve_click_button_flag(button, swapped);
        let area = [
            self.backend.get_system_metric(SM_XVIRTUALSCREEN_INDEX),
            self.backend.get_system_metric(SM_YVIRTUALSCREEN_INDEX),
            self.backend.get_system_metric(SM_CXVIRTUALSCREEN_INDEX),
            self.backend.get_system_metric(SM_CYVIRTUALSCREEN_INDEX),
        ];
        // Pre-validate virtual desktop coordinate round-trip before checking UIPI/sending.
        let expected_records = windows_click_records(point, area, down_flag, count)?.len();

        let active = self.active();
        let under = self.backend.window_from_point(point);
        self.may_use(&[active, under])?;

        if self.pinned {
            let at = self.cursor_pixels()?;
            if at != point {
                return Err(NativeWinError::TargetChanged);
            }
        }

        let sent = self
            .backend
            .send_click_events(point, area, down_flag, count)?;
        if sent != expected_records {
            return Err(NativeWinError::BlockedInput);
        }
        Ok(())
    }

    /// Sends a vertical wheel scroll at the current cursor position (`-dy >>> 0`).
    pub fn scroll(&mut self, dy: i32) -> Result<(), NativeWinError> {
        let cursor = self.cursor_pixels()?;
        let active = self.active();
        let under = self.backend.window_from_point(cursor);
        self.may_use(&[active, under])?;
        self.backend.send_wheel(encode_wheel_delta(dy));
        Ok(())
    }

    /// Emits a single virtual-key or UTF-16 unicode key event.
    ///
    /// Integrity checks run only on key-down so an already-pressed key can always be released.
    pub fn key(&mut self, code: u16, down: bool, unicode: bool) -> Result<(), NativeWinError> {
        let active = if down || !unicode { self.active() } else { 0 };
        if down {
            self.may_use(&[active])?;
        }
        let scan_code = if unicode {
            code
        } else {
            self.backend.map_scan_code_for_window(active, code) & 0xff
        };
        let event = KeyEventSpec {
            code,
            scan_code,
            down,
            unicode,
            extended: !unicode && is_extended_vk(code),
        };
        if !self.backend.send_key(event) {
            return Err(NativeWinError::BlockedInput);
        }
        Ok(())
    }

    /// Emits a single non-unicode virtual-key press/release (`native.js:driver.key`).
    #[inline]
    pub fn key_vk(&mut self, vk: u16, down: bool) -> Result<(), NativeWinError> {
        self.key(vk, down, false)
    }

    /// Types UTF-16 code units, mapping `\n` to `shift+enter` inside Chromium/Mozilla windows.
    pub fn type_text(&mut self, value: &str) -> Result<(), NativeWinError> {
        for unit in value.encode_utf16() {
            if unit == u16::from(b'\n') && self.in_browser() {
                self.press_vks(&[16, VK_RETURN_CODE])?;
            } else {
                self.key(unit, true, true)?;
                self.key(unit, false, true)?;
            }
        }
        Ok(())
    }

    fn press_vks(&mut self, vks: &[u16]) -> Result<(), NativeWinError> {
        let mut held = [0u16; MAX_SHORTCUT_CHORD_LEN];
        let mut held_len = 0usize;
        let mut press_error: Option<NativeWinError> = None;
        let mut release_error: Option<NativeWinError> = None;

        for &vk in vks {
            match self.key_vk(vk, true) {
                Ok(()) => {
                    held[held_len] = vk;
                    held_len += 1;
                }
                Err(err) => {
                    press_error = Some(err);
                    break;
                }
            }
        }

        for &vk in held[..held_len].iter().rev() {
            if let Err(err) = self.key_vk(vk, false)
                && release_error.is_none()
            {
                release_error = Some(err);
            }
        }

        if let Some(err) = press_error {
            Err(err)
        } else if let Some(err) = release_error {
            Err(err)
        } else {
            Ok(())
        }
    }

    /// Presses and releases a shortcut chord in strict LIFO order.
    ///
    /// Attempts every remaining release even when a press or earlier release fails, preserving
    /// the original press error (or the first release error if all presses succeeded).
    pub fn press(&mut self, value: &str) -> Result<(), NativeWinError> {
        let (vks, len) = parse_shortcut_vks(value)?;
        self.press_vks(&vks[..len])
    }
}

/// Builds a canonical OpenSky key-name -> `[mac, win_vk]` lookup map for diagnostics or tests.
pub fn all_key_bindings() -> BTreeMap<&'static str, KeyCodePair> {
    let mut map = BTreeMap::new();
    const NAMED: &[&str] = &[
        "enter",
        "tab",
        "space",
        "escape",
        "backspace",
        "delete",
        "left",
        "right",
        "down",
        "up",
        "home",
        "end",
        "pageup",
        "pagedown",
        "primary",
        "ctrl",
        "shift",
        "alt",
        "meta",
        "-",
        "=",
        ",",
        ".",
        "/",
        "[",
        "]",
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
        "h",
        "i",
        "j",
        "k",
        "l",
        "m",
        "n",
        "o",
        "p",
        "q",
        "r",
        "s",
        "t",
        "u",
        "v",
        "w",
        "x",
        "y",
        "z",
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
    ];
    for &name in NAMED {
        if let Some(pair) = lookup_key_pair(name) {
            map.insert(name, pair);
        }
    }
    map
}

// ---------------------------------------------------------------------------
// Live Win32 Backend
// ---------------------------------------------------------------------------

#[cfg(windows)]
#[derive(Debug, Default)]
pub struct Win32NativeBackend;

#[cfg(windows)]
impl Win32NativeBackend {
    pub const fn new() -> Self {
        Self
    }
}

#[cfg(windows)]
fn to_hwnd(raw: isize) -> windows::Win32::Foundation::HWND {
    windows::Win32::Foundation::HWND(raw as *mut std::ffi::c_void)
}

#[cfg(windows)]
impl NativeWinBackend for Win32NativeBackend {
    fn own_pid(&self) -> u32 {
        std::process::id()
    }

    fn active_window(&self) -> isize {
        // SAFETY: `GetForegroundWindow` takes no pointers and returns `HWND` (null if none).
        unsafe { windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow().0 as isize }
    }

    fn set_foreground_window(&mut self, hwnd: isize) -> bool {
        if hwnd == 0 {
            return false;
        }
        // SAFETY: `to_hwnd(hwnd)` is passed directly to Win32; invalid handles return FALSE.
        unsafe {
            windows::Win32::UI::WindowsAndMessaging::SetForegroundWindow(to_hwnd(hwnd)).as_bool()
        }
    }

    fn top_window(&self) -> isize {
        // SAFETY: `GetTopWindow(None)` returns the top Z-order window handle or error.
        unsafe {
            windows::Win32::UI::WindowsAndMessaging::GetTopWindow(None)
                .map(|h| h.0 as isize)
                .unwrap_or(0)
        }
    }

    fn window_next(&self, hwnd: isize) -> isize {
        if hwnd == 0 {
            return 0;
        }
        // SAFETY: `GW_HWNDNEXT` walks the Z-order list; errors yield 0 to terminate iteration.
        unsafe {
            windows::Win32::UI::WindowsAndMessaging::GetWindow(
                to_hwnd(hwnd),
                windows::Win32::UI::WindowsAndMessaging::GW_HWNDNEXT,
            )
            .map(|h| h.0 as isize)
            .unwrap_or(0)
        }
    }

    fn window_ex_style(&self, hwnd: isize) -> i32 {
        if hwnd == 0 {
            return 0;
        }
        // SAFETY: `GetWindowLongW` safely returns 0 on invalid handles.
        unsafe {
            windows::Win32::UI::WindowsAndMessaging::GetWindowLongW(
                to_hwnd(hwnd),
                windows::Win32::UI::WindowsAndMessaging::GWL_EXSTYLE,
            )
        }
    }

    fn window_pid(&self, hwnd: isize) -> Option<u32> {
        if hwnd == 0 {
            return None;
        }
        let mut pid = 0u32;
        // SAFETY: `pid` is a valid stack slot initialized for `GetWindowThreadProcessId`.
        let tid = unsafe {
            windows::Win32::UI::WindowsAndMessaging::GetWindowThreadProcessId(
                to_hwnd(hwnd),
                Some(&mut pid),
            )
        };
        (tid != 0 && pid != 0).then_some(pid)
    }

    fn gui_focus_window(&self) -> isize {
        use windows::Win32::UI::WindowsAndMessaging::{GUITHREADINFO, GetGUIThreadInfo};

        let mut state = GUITHREADINFO {
            cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
            ..Default::default()
        };
        // SAFETY: `cbSize` matches `GUITHREADINFO` and `state` is initialized on the stack.
        if unsafe { GetGUIThreadInfo(0, &mut state) }.is_ok() {
            state.hwndFocus.0 as isize
        } else {
            0
        }
    }

    fn is_window_visible(&self, hwnd: isize) -> bool {
        if hwnd == 0 {
            return false;
        }
        // SAFETY: `IsWindowVisible` accepts any `HWND` value and returns FALSE if invalid.
        unsafe { windows::Win32::UI::WindowsAndMessaging::IsWindowVisible(to_hwnd(hwnd)).as_bool() }
    }

    fn is_window_iconic(&self, hwnd: isize) -> bool {
        if hwnd == 0 {
            return false;
        }
        // SAFETY: `IsIconic` accepts any `HWND` value and returns FALSE if invalid.
        unsafe { windows::Win32::UI::WindowsAndMessaging::IsIconic(to_hwnd(hwnd)).as_bool() }
    }

    fn is_window_cloaked(&self, hwnd: isize) -> bool {
        use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute};

        if hwnd == 0 {
            return false;
        }
        let mut cloaked = 0u32;
        // SAFETY: `cloaked` is a valid 4-byte `u32` matching `DWMWA_CLOAKED`.
        let ok = unsafe {
            DwmGetWindowAttribute(
                to_hwnd(hwnd),
                DWMWA_CLOAKED,
                (&raw mut cloaked).cast(),
                std::mem::size_of::<u32>() as u32,
            )
            .is_ok()
        };
        ok && cloaked > 0
    }

    fn window_class_name(&self, hwnd: isize) -> String {
        crate::os_input_guard::window_class_name(hwnd)
    }

    fn window_extended_frame_bounds(&self, hwnd: isize) -> Option<ScreenRect> {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Dwm::{DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute};

        if hwnd == 0 {
            return None;
        }
        let mut rect = RECT::default();
        // SAFETY: `rect` is a valid `RECT` buffer matching `DWMWA_EXTENDED_FRAME_BOUNDS`.
        unsafe {
            DwmGetWindowAttribute(
                to_hwnd(hwnd),
                DWMWA_EXTENDED_FRAME_BOUNDS,
                (&raw mut rect).cast(),
                std::mem::size_of::<RECT>() as u32,
            )
            .ok()?;
        }
        Some(ScreenRect::from_ltrb(
            rect.left,
            rect.top,
            rect.right,
            rect.bottom,
        ))
    }

    fn window_rect(&self, hwnd: isize) -> Option<ScreenRect> {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::UI::WindowsAndMessaging::GetWindowRect;

        if hwnd == 0 {
            return None;
        }
        let mut rect = RECT::default();
        // SAFETY: `rect` is a valid stack slot for `GetWindowRect`.
        unsafe { GetWindowRect(to_hwnd(hwnd), &mut rect).ok()? };
        Some(ScreenRect::from_ltrb(
            rect.left,
            rect.top,
            rect.right,
            rect.bottom,
        ))
    }

    fn get_cursor_pos(&self) -> Option<PixelPoint> {
        crate::os_input_guard::current_cursor_pixel()
    }

    fn set_cursor_pos(&mut self, point: PixelPoint) -> bool {
        // SAFETY: `SetCursorPos` takes value coordinates only.
        unsafe { windows::Win32::UI::WindowsAndMessaging::SetCursorPos(point.x, point.y).is_ok() }
    }

    fn clip_cursor(&mut self, rect: Option<ScreenRect>) -> bool {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::UI::WindowsAndMessaging::ClipCursor;

        match rect {
            Some(r) => {
                let [left, top, right, bottom] = r.to_ltrb();
                let win_rect = RECT {
                    left,
                    top,
                    right,
                    bottom,
                };
                // SAFETY: `win_rect` outlives the synchronous `ClipCursor` call.
                unsafe { ClipCursor(Some(&win_rect)).is_ok() }
            }
            // SAFETY: `None` removes the active cursor clip rectangle.
            None => unsafe { ClipCursor(None).is_ok() },
        }
    }

    fn get_system_metric(&self, index: i32) -> i32 {
        use windows::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SYSTEM_METRICS_INDEX};

        // SAFETY: `GetSystemMetrics` takes an integer metric index and returns 0 if invalid.
        unsafe { GetSystemMetrics(SYSTEM_METRICS_INDEX(index)) }
    }

    fn window_from_point(&self, point: PixelPoint) -> isize {
        use windows::Win32::Foundation::POINT;
        use windows::Win32::UI::WindowsAndMessaging::WindowFromPoint;

        // SAFETY: `POINT` is passed by value.
        unsafe {
            WindowFromPoint(POINT {
                x: point.x,
                y: point.y,
            })
            .0 as isize
        }
    }

    fn process_integrity_level(&self, pid: u32) -> Option<u32> {
        use windows::Win32::Foundation::{CloseHandle, HANDLE};
        use windows::Win32::Security::{GetTokenInformation, TOKEN_QUERY, TokenIntegrityLevel};
        use windows::Win32::System::Threading::{
            OpenProcess, OpenProcessToken, PROCESS_QUERY_LIMITED_INFORMATION,
        };

        // SAFETY: opens a limited query handle and closes both process and token handles on exit.
        unsafe {
            let process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
            let mut token = HANDLE::default();
            let result = (|| {
                OpenProcessToken(process, TOKEN_QUERY, &mut token).ok()?;
                let mut label = [0u8; 96];
                let mut returned = 0u32;
                GetTokenInformation(
                    token,
                    TokenIntegrityLevel,
                    Some(label.as_mut_ptr().cast()),
                    label.len() as u32,
                    &mut returned,
                )
                .ok()?;
                parse_integrity_level_from_token_buffer(&label, returned)
            })();
            if !token.is_invalid() {
                let _ = CloseHandle(token);
            }
            let _ = CloseHandle(process);
            result
        }
    }

    fn monitor_info(&self, rect: ScreenRect, extended: bool) -> Option<MonitorBoundsInfo> {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Gdi::{
            GetMonitorInfoW, MONITOR_DEFAULTTONULL, MONITORINFO, MONITORINFOEXW, MonitorFromRect,
        };

        let [left, top, right, bottom] = rect.to_ltrb();
        let win_rect = RECT {
            left,
            top,
            right,
            bottom,
        };
        // SAFETY: `MONITOR_DEFAULTTONULL` avoids nearest-monitor fallback.
        let handle = unsafe { MonitorFromRect(&win_rect, MONITOR_DEFAULTTONULL) };
        if handle.is_invalid() {
            return None;
        }
        if extended {
            let mut info = MONITORINFOEXW::default();
            info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
            // SAFETY: `MONITORINFOEXW` starts with `MONITORINFO` (`#[repr(C)]`) and `cbSize` is set.
            if !unsafe { GetMonitorInfoW(handle, (&raw mut info).cast::<MONITORINFO>()).as_bool() }
            {
                return None;
            }
            let rc = info.monitorInfo.rcMonitor;
            Some(MonitorBoundsInfo {
                monitor_rect: ScreenRect::from_ltrb(rc.left, rc.top, rc.right, rc.bottom),
                device_name: Some(decode_utf16_z(&info.szDevice)),
            })
        } else {
            let mut info = MONITORINFO {
                cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            // SAFETY: `cbSize` matches `MONITORINFO`.
            if !unsafe { GetMonitorInfoW(handle, &mut info).as_bool() } {
                return None;
            }
            let rc = info.rcMonitor;
            Some(MonitorBoundsInfo {
                monitor_rect: ScreenRect::from_ltrb(rc.left, rc.top, rc.right, rc.bottom),
                device_name: None,
            })
        }
    }

    fn enum_display_device(&self, index: u32) -> Option<DisplayDeviceEntry> {
        use windows::Win32::Graphics::Gdi::{DISPLAY_DEVICEW, EnumDisplayDevicesW};
        use windows::core::PCWSTR;

        let mut dd = DISPLAY_DEVICEW {
            cb: std::mem::size_of::<DISPLAY_DEVICEW>() as u32,
            ..Default::default()
        };
        // SAFETY: `cb` is set to `size_of::<DISPLAY_DEVICEW>()` and `PCWSTR::null()` selects root adapters.
        if !unsafe { EnumDisplayDevicesW(PCWSTR::null(), index, &mut dd, 0).as_bool() } {
            return None;
        }
        Some(DisplayDeviceEntry {
            state_flags: dd.StateFlags.0,
            device_name: decode_utf16_z(&dd.DeviceName),
        })
    }

    fn window_display_affinity(&self, hwnd: isize) -> Option<u32> {
        use windows::Win32::UI::WindowsAndMessaging::GetWindowDisplayAffinity;

        if hwnd == 0 {
            return None;
        }
        let mut value = 0u32;
        // SAFETY: `value` is a valid stack `u32` pointer for `GetWindowDisplayAffinity`.
        unsafe { GetWindowDisplayAffinity(to_hwnd(hwnd), &mut value).ok()? };
        Some(value)
    }

    fn resize_window_exact(&mut self, hwnd: isize, width: i32, height: i32) -> bool {
        use windows::Win32::UI::WindowsAndMessaging::{SET_WINDOW_POS_FLAGS, SetWindowPos};

        if hwnd == 0 {
            return false;
        }
        // SAFETY: `SWP_NOSENDCHANGING | SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOMOVE` resizes in place.
        unsafe {
            SetWindowPos(
                to_hwnd(hwnd),
                None,
                0,
                0,
                width,
                height,
                SET_WINDOW_POS_FLAGS(RESIZE_EXACT_SWP_FLAGS),
            )
            .is_ok()
        }
    }

    fn read_async_key_state(&mut self, vk: u16) -> i16 {
        crate::os_input_guard::read_win32_async_key_state(vk)
    }

    fn map_scan_code_for_window(&self, hwnd: isize, vk: u16) -> u16 {
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            GetKeyboardLayout, MAPVK_VK_TO_VSC, MapVirtualKeyExW,
        };
        use windows::Win32::UI::WindowsAndMessaging::GetWindowThreadProcessId;

        // SAFETY: `GetWindowThreadProcessId` returns 0 on invalid HWND, which selects current thread layout.
        let tid = if hwnd != 0 {
            unsafe { GetWindowThreadProcessId(to_hwnd(hwnd), None) }
        } else {
            0
        };
        // SAFETY: `GetKeyboardLayout` returns the thread's `HKL`; `MapVirtualKeyExW` maps VK to scan code.
        let scan = unsafe {
            let hkl = GetKeyboardLayout(tid);
            MapVirtualKeyExW(u32::from(vk), MAPVK_VK_TO_VSC, Some(hkl))
        };
        (scan & 0xff) as u16
    }

    fn send_key(&mut self, event: KeyEventSpec) -> bool {
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            INPUT, INPUT_0, INPUT_KEYBOARD, KEYBD_EVENT_FLAGS, KEYBDINPUT, SendInput, VIRTUAL_KEY,
        };

        let (w_vk, w_scan) = if event.unicode {
            (VIRTUAL_KEY(0), event.code)
        } else {
            (VIRTUAL_KEY(event.code), event.scan_code)
        };
        let dw_flags = KEYBD_EVENT_FLAGS(key_event_flags(event.code, event.down, event.unicode));
        let input = INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: w_vk,
                    wScan: w_scan,
                    dwFlags: dw_flags,
                    time: 0,
                    dwExtraInfo: crate::hooks::SKYSTRIKE_EXTRA_INFO,
                },
            },
        };
        // SAFETY: `input` is a valid initialized `INPUT` struct matching `size_of::<INPUT>()`.
        unsafe { SendInput(&[input], std::mem::size_of::<INPUT>() as i32) == 1 }
    }

    fn send_click_events(
        &mut self,
        point: PixelPoint,
        virtual_area: [i32; 4],
        down_flag: u32,
        count: u8,
    ) -> Result<usize, NativeWinError> {
        use windows::Win32::UI::Input::KeyboardAndMouse::{INPUT, SendInput};

        let inputs =
            crate::os_input_guard::windows_click_inputs(point, virtual_area, down_flag, count)?;
        // SAFETY: `inputs` contains valid initialized `INPUT` records tagged with `SKYSTRIKE_EXTRA_INFO`.
        let sent = unsafe { SendInput(&inputs, std::mem::size_of::<INPUT>() as i32) as usize };
        Ok(sent)
    }

    fn send_wheel(&mut self, wheel_delta: u32) {
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_WHEEL, MOUSEINPUT, SendInput,
        };

        let input = INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx: 0,
                    dy: 0,
                    mouseData: wheel_delta,
                    dwFlags: MOUSEEVENTF_WHEEL,
                    time: 0,
                    dwExtraInfo: crate::hooks::SKYSTRIKE_EXTRA_INFO,
                },
            },
        };
        // SAFETY: `input` is a valid initialized `INPUT` struct tagged with `SKYSTRIKE_EXTRA_INFO`.
        let _ = unsafe { SendInput(&[input], std::mem::size_of::<INPUT>() as i32) };
    }
}

#[cfg(windows)]
impl NativeWindowsDriver<Win32NativeBackend> {
    /// Creates a live driver bound to Windows Win32 APIs.
    pub fn windows() -> Self {
        Self::new(Win32NativeBackend::new())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[derive(Debug, Clone)]
    struct MockWindow {
        pid: u32,
        visible: bool,
        iconic: bool,
        cloaked: bool,
        ex_style: i32,
        class: String,
        ext_frame: Option<ScreenRect>,
        rect: Option<ScreenRect>,
        affinity: Option<u32>,
    }

    impl Default for MockWindow {
        fn default() -> Self {
            Self {
                pid: 200,
                visible: true,
                iconic: false,
                cloaked: false,
                ex_style: 0,
                class: "Notepad".into(),
                ext_frame: Some(ScreenRect::new(100, 100, 800, 600)),
                rect: Some(ScreenRect::new(93, 100, 814, 607)),
                affinity: Some(0),
            }
        }
    }

    #[derive(Debug, Clone)]
    struct MockBackend {
        own_pid: u32,
        active: isize,
        gui_focus: isize,
        z_order: Vec<isize>,
        windows: HashMap<isize, MockWindow>,
        integrity_by_pid: HashMap<u32, u32>,
        integrity_probes: std::cell::RefCell<Vec<u32>>,
        cursor: Option<PixelPoint>,
        swapped_buttons: bool,
        virtual_area: [i32; 4],
        window_at_point: HashMap<PixelPoint, isize>,
        monitors: HashMap<ScreenRect, MonitorBoundsInfo>,
        displays: Vec<DisplayDeviceEntry>,
        keys_state: HashMap<u16, i16>,
        scan_codes: HashMap<(isize, u16), u16>,
        sent_keys: Vec<KeyEventSpec>,
        fail_key_on_call: Option<usize>,
        fail_release_on_call: Option<usize>,
        key_calls: usize,
        sent_clicks: Vec<(PixelPoint, u32, u8)>,
        sent_click_return: Option<usize>,
        sent_wheels: Vec<u32>,
        clips: Vec<Option<ScreenRect>>,
        fail_clip: bool,
        fail_move: bool,
        resized: Vec<(isize, i32, i32)>,
        focused: Vec<isize>,
    }

    impl Default for MockBackend {
        fn default() -> Self {
            Self {
                own_pid: 100,
                active: 10,
                gui_focus: 0,
                z_order: vec![],
                windows: HashMap::new(),
                integrity_by_pid: HashMap::from([(100, 0x2000), (200, 0x2000), (300, 0x3000)]),
                integrity_probes: std::cell::RefCell::new(vec![]),
                cursor: Some(PixelPoint::new(500, 300)),
                swapped_buttons: false,
                virtual_area: [0, 0, 1920, 1080],
                window_at_point: HashMap::new(),
                monitors: HashMap::new(),
                displays: vec![],
                keys_state: HashMap::new(),
                scan_codes: HashMap::new(),
                sent_keys: vec![],
                fail_key_on_call: None,
                fail_release_on_call: None,
                key_calls: 0,
                sent_clicks: vec![],
                sent_click_return: None,
                sent_wheels: vec![],
                clips: vec![],
                fail_clip: false,
                fail_move: false,
                resized: vec![],
                focused: vec![],
            }
        }
    }

    impl NativeWinBackend for MockBackend {
        fn own_pid(&self) -> u32 {
            self.own_pid
        }
        fn active_window(&self) -> isize {
            self.active
        }
        fn set_foreground_window(&mut self, hwnd: isize) -> bool {
            self.focused.push(hwnd);
            self.active = hwnd;
            true
        }
        fn top_window(&self) -> isize {
            self.z_order.first().copied().unwrap_or(0)
        }
        fn window_next(&self, hwnd: isize) -> isize {
            self.z_order
                .iter()
                .position(|&h| h == hwnd)
                .and_then(|i| self.z_order.get(i + 1).copied())
                .unwrap_or(0)
        }
        fn window_ex_style(&self, hwnd: isize) -> i32 {
            self.windows.get(&hwnd).map_or(0, |w| w.ex_style)
        }
        fn window_pid(&self, hwnd: isize) -> Option<u32> {
            self.windows.get(&hwnd).map(|w| w.pid)
        }
        fn gui_focus_window(&self) -> isize {
            self.gui_focus
        }
        fn is_window_visible(&self, hwnd: isize) -> bool {
            self.windows.get(&hwnd).is_some_and(|w| w.visible)
        }
        fn is_window_iconic(&self, hwnd: isize) -> bool {
            self.windows.get(&hwnd).is_some_and(|w| w.iconic)
        }
        fn is_window_cloaked(&self, hwnd: isize) -> bool {
            self.windows.get(&hwnd).is_some_and(|w| w.cloaked)
        }
        fn window_class_name(&self, hwnd: isize) -> String {
            self.windows
                .get(&hwnd)
                .map(|w| w.class.clone())
                .unwrap_or_default()
        }
        fn window_extended_frame_bounds(&self, hwnd: isize) -> Option<ScreenRect> {
            self.windows.get(&hwnd).and_then(|w| w.ext_frame)
        }
        fn window_rect(&self, hwnd: isize) -> Option<ScreenRect> {
            self.windows.get(&hwnd).and_then(|w| w.rect)
        }
        fn get_cursor_pos(&self) -> Option<PixelPoint> {
            self.cursor
        }
        fn set_cursor_pos(&mut self, point: PixelPoint) -> bool {
            if self.fail_move {
                return false;
            }
            self.cursor = Some(point);
            true
        }
        fn clip_cursor(&mut self, rect: Option<ScreenRect>) -> bool {
            if self.fail_clip {
                return false;
            }
            self.clips.push(rect);
            true
        }
        fn get_system_metric(&self, index: i32) -> i32 {
            match index {
                SM_SWAPBUTTON_INDEX => i32::from(self.swapped_buttons),
                SM_XVIRTUALSCREEN_INDEX => self.virtual_area[0],
                SM_YVIRTUALSCREEN_INDEX => self.virtual_area[1],
                SM_CXVIRTUALSCREEN_INDEX => self.virtual_area[2],
                SM_CYVIRTUALSCREEN_INDEX => self.virtual_area[3],
                _ => 0,
            }
        }
        fn window_from_point(&self, point: PixelPoint) -> isize {
            self.window_at_point.get(&point).copied().unwrap_or(0)
        }
        fn process_integrity_level(&self, pid: u32) -> Option<u32> {
            self.integrity_probes.borrow_mut().push(pid);
            self.integrity_by_pid.get(&pid).copied()
        }
        fn monitor_info(&self, rect: ScreenRect, _extended: bool) -> Option<MonitorBoundsInfo> {
            self.monitors.get(&rect).cloned()
        }
        fn enum_display_device(&self, index: u32) -> Option<DisplayDeviceEntry> {
            self.displays.get(index as usize).cloned()
        }
        fn window_display_affinity(&self, hwnd: isize) -> Option<u32> {
            self.windows.get(&hwnd).and_then(|w| w.affinity)
        }
        fn resize_window_exact(&mut self, hwnd: isize, width: i32, height: i32) -> bool {
            self.resized.push((hwnd, width, height));
            true
        }
        fn read_async_key_state(&mut self, vk: u16) -> i16 {
            self.keys_state.get(&vk).copied().unwrap_or(0)
        }
        fn map_scan_code_for_window(&self, hwnd: isize, vk: u16) -> u16 {
            self.scan_codes.get(&(hwnd, vk)).copied().unwrap_or(0x1e)
        }
        fn send_key(&mut self, event: KeyEventSpec) -> bool {
            let idx = self.key_calls;
            self.key_calls += 1;
            if self.fail_key_on_call == Some(idx) {
                return false;
            }
            if !event.down && self.fail_release_on_call == Some(idx) {
                return false;
            }
            self.sent_keys.push(event);
            true
        }
        fn send_click_events(
            &mut self,
            point: PixelPoint,
            virtual_area: [i32; 4],
            down_flag: u32,
            count: u8,
        ) -> Result<usize, NativeWinError> {
            let len = windows_click_records(point, virtual_area, down_flag, count)?.len();
            self.sent_clicks.push((point, down_flag, count));
            Ok(self.sent_click_return.unwrap_or(len))
        }
        fn send_wheel(&mut self, wheel_delta: u32) {
            self.sent_wheels.push(wheel_delta);
        }
    }

    #[test]
    fn key_table_and_shortcut_normalization_match_opensky() {
        let bindings = all_key_bindings();
        assert_eq!(bindings.len(), 62);
        assert_eq!(
            bindings["enter"],
            KeyCodePair {
                mac: 36,
                win_vk: 13
            }
        );
        assert_eq!(bindings["a"], KeyCodePair { mac: 0, win_vk: 65 });
        assert_eq!(bindings["z"], KeyCodePair { mac: 6, win_vk: 90 });
        assert_eq!(
            bindings["0"],
            KeyCodePair {
                mac: 29,
                win_vk: 48
            }
        );
        assert_eq!(
            bindings["9"],
            KeyCodePair {
                mac: 25,
                win_vk: 57
            }
        );
        assert_eq!(
            bindings["meta"],
            KeyCodePair {
                mac: 55,
                win_vk: 91
            }
        );
        assert_eq!(
            bindings["["],
            KeyCodePair {
                mac: 33,
                win_vk: 219
            }
        );
        assert_eq!(
            bindings["]"],
            KeyCodePair {
                mac: 30,
                win_vk: 221
            }
        );

        assert_eq!(
            normalize_shortcut(" Cmd + Option + Return "),
            "primary+alt+enter"
        );
        assert_eq!(normalize_shortcut("Control+Arrow Up"), "ctrl+up");
        assert_eq!(normalize_shortcut("ctrl++a"), "ctrl++a");
        assert_eq!(normalize_shortcut("+delete"), "+delete");

        assert!(parse_shortcut_chord("ctrl+shift+primary+alt+a").is_ok());
        assert_eq!(
            parse_shortcut_chord("ctrl+shift+primary+alt+meta+a"),
            Err(NativeWinError::UnsupportedShortcut)
        );
        assert_eq!(
            parse_shortcut_chord("a+b"),
            Err(NativeWinError::UnsupportedShortcut)
        );
        assert_eq!(
            parse_shortcut_chord("ctrl++a"),
            Err(NativeWinError::UnsupportedShortcut)
        );
        assert_eq!(
            parse_shortcut_chord("+delete"),
            Err(NativeWinError::UnsupportedShortcut)
        );
    }

    #[test]
    fn press_releases_lifo_and_preserves_press_error() {
        let mut backend = MockBackend::default();
        backend.windows.insert(10, MockWindow::default());
        backend.fail_key_on_call = Some(2); // Fail on final key 'l'
        let mut driver = NativeWindowsDriver::new(backend);

        assert_eq!(
            driver.press("ctrl+shift+l"),
            Err(NativeWinError::BlockedInput)
        );
        let events: Vec<(u16, bool)> = driver
            .backend()
            .sent_keys
            .iter()
            .map(|e| (e.code, e.down))
            .collect();
        // ctrl down, shift down, ('l' down fails), shift up, ctrl up.
        assert_eq!(
            events,
            vec![(17, true), (16, true), (16, false), (17, false)]
        );
    }

    #[test]
    fn press_attempts_all_releases_even_when_one_release_fails() {
        let mut backend = MockBackend::default();
        backend.windows.insert(10, MockWindow::default());
        backend.fail_release_on_call = Some(2); // Fail releasing 'l'
        let mut driver = NativeWindowsDriver::new(backend);

        assert_eq!(driver.press("ctrl+l"), Err(NativeWinError::BlockedInput));
        // ctrl down (0), l down (1), l up fails (2), ctrl up (3) still executes.
        let events: Vec<(u16, bool)> = driver
            .backend()
            .sent_keys
            .iter()
            .map(|e| (e.code, e.down))
            .collect();
        assert_eq!(events, vec![(17, true), (76, true), (17, false)]);
    }

    #[test]
    fn key_encoding_and_extended_flags_match_win64_layout() {
        let arrow = encode_key_input_record(37, 0x4b, true, false);
        assert_eq!(u32::from_le_bytes(arrow[0..4].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(arrow[8..10].try_into().unwrap()), 37);
        assert_eq!(u16::from_le_bytes(arrow[10..12].try_into().unwrap()), 0x4b);
        assert_eq!(u32::from_le_bytes(arrow[12..16].try_into().unwrap()), 1); // EXTENDED

        let uni_up = encode_key_input_record_with_extra(0x0041, 0, false, true, 0x534b_5953);
        assert_eq!(u16::from_le_bytes(uni_up[8..10].try_into().unwrap()), 0);
        assert_eq!(
            u16::from_le_bytes(uni_up[10..12].try_into().unwrap()),
            0x0041
        );
        assert_eq!(
            u32::from_le_bytes(uni_up[12..16].try_into().unwrap()),
            4 | 2
        ); // UNICODE | KEYUP
        assert_eq!(
            u64::from_le_bytes(uni_up[24..32].try_into().unwrap()),
            0x534b_5953
        );
    }

    #[test]
    fn browser_newline_sends_shift_enter_and_non_browser_sends_unicode() {
        let mut backend = MockBackend::default();
        backend.windows.insert(
            10,
            MockWindow {
                class: "Chrome_WidgetWin_1".into(),
                ..Default::default()
            },
        );
        let mut driver = NativeWindowsDriver::new(backend);
        driver.type_text("a\nb").unwrap();

        let keys: Vec<(u16, bool, bool)> = driver
            .backend()
            .sent_keys
            .iter()
            .map(|e| (e.code, e.down, e.unicode))
            .collect();
        assert_eq!(
            keys,
            vec![
                (b'a' as u16, true, true),
                (b'a' as u16, false, true),
                (16, true, false),  // shift down
                (13, true, false),  // enter down
                (13, false, false), // enter up
                (16, false, false), // shift up
                (b'b' as u16, true, true),
                (b'b' as u16, false, true),
            ]
        );

        let mut notepad = MockBackend::default();
        notepad.windows.insert(10, MockWindow::default());
        let mut driver2 = NativeWindowsDriver::new(notepad);
        driver2.type_text("\n").unwrap();
        assert_eq!(driver2.backend().sent_keys.len(), 2);
        assert!(
            driver2
                .backend()
                .sent_keys
                .iter()
                .all(|e| e.unicode && e.code == 10)
        );
    }

    #[test]
    fn uipi_blocks_elevated_window_on_keydown_only_allowing_keyup() {
        let mut backend = MockBackend {
            active: 20,
            ..Default::default()
        };
        backend.windows.insert(
            20,
            MockWindow {
                pid: 300, // elevated 0x3000 > own 0x2000
                ..Default::default()
            },
        );
        let mut driver = NativeWindowsDriver::new(backend);
        assert_eq!(driver.key_vk(65, true), Err(NativeWinError::BlockedInput));
        // Repeated checks on the same PID reuse the cached integrity level.
        assert_eq!(driver.key_vk(65, true), Err(NativeWinError::BlockedInput));
        assert_eq!(*driver.backend().integrity_probes.borrow(), vec![100, 300]);
        // Key release MUST still succeed even when an elevated app is focused.
        assert_eq!(driver.key_vk(65, false), Ok(()));
    }

    #[test]
    fn latest_and_frame_of_filter_shell_cloaked_topmost_and_own_windows() {
        let mut backend = MockBackend {
            z_order: vec![1, 2, 3, 4, 5, 6],
            ..Default::default()
        };
        backend.windows.insert(
            1,
            MockWindow {
                pid: 100, // own process
                ..Default::default()
            },
        );
        backend.windows.insert(
            2,
            MockWindow {
                cloaked: true,
                ..Default::default()
            },
        );
        backend.windows.insert(
            3,
            MockWindow {
                ex_style: 0x8, // WS_EX_TOPMOST
                ..Default::default()
            },
        );
        backend.windows.insert(
            4,
            MockWindow {
                class: "Windows.UI.Core.CoreWindow".into(),
                ..Default::default()
            },
        );
        backend.windows.insert(
            5,
            MockWindow {
                class: "Progman".into(),
                ..Default::default()
            },
        );
        backend.windows.insert(6, MockWindow::default());

        let driver = NativeWindowsDriver::new(backend);
        assert_eq!(driver.latest(), Some(6));
        assert!(driver.desktop(5));
        assert!(!driver.desktop(6));
        assert_eq!(driver.frame_of(5), None);
        assert_eq!(
            driver.frame_of(6),
            Some(ScreenRect::new(100, 100, 800, 600))
        );
    }

    #[test]
    fn click_honors_swapped_buttons_pin_recheck_and_scroll_sign() {
        let mut backend = MockBackend::default();
        backend.windows.insert(10, MockWindow::default());
        backend.swapped_buttons = true;
        backend.cursor = Some(PixelPoint::new(100, 200));
        let mut driver = NativeWindowsDriver::new(backend);

        driver.pin(PixelPoint::new(100, 200)).unwrap();
        assert!(driver.is_pinned());
        // With swapped buttons, "right" maps to LEFTDOWN (2).
        driver
            .click(PixelPoint::new(100, 200), MouseButtonKind::Right, 2)
            .unwrap();
        assert_eq!(
            driver.backend().sent_clicks,
            vec![(PixelPoint::new(100, 200), MOUSEEVENTF_LEFTDOWN_FLAG, 2)]
        );

        // Moving cursor while pinned must fail closed before sending clicks.
        driver.backend_mut().cursor = Some(PixelPoint::new(101, 200));
        assert_eq!(
            driver.click(PixelPoint::new(100, 200), MouseButtonKind::Left, 1),
            Err(NativeWinError::TargetChanged)
        );
        driver.unpin();
        assert!(!driver.is_pinned());
        assert_eq!(
            driver.backend().clips,
            vec![Some(ScreenRect::new(100, 200, 1, 1)), None]
        );

        // Wheel delta negates dy (-dy >>> 0).
        driver.scroll(120).unwrap();
        driver.scroll(-60).unwrap();
        assert_eq!(driver.backend().sent_wheels, vec![(-120i32) as u32, 60]);
    }

    #[test]
    fn monitor_pixels_primary_screen_and_screen_number_matching() {
        let est = ScreenRect::new(0, 0, 1920, 1080);
        let actual = ScreenRect::new(0, 0, 1921, 1079);
        assert_eq!(match_monitor_pixels(est, actual, 1.5), Ok(actual));
        assert_eq!(
            match_monitor_pixels(est, ScreenRect::new(0, 0, 1925, 1080), 1.5),
            Err(NativeWinError::DisplayChanged)
        );

        let devices = vec![
            DisplayDeviceEntry {
                state_flags: 1,
                device_name: r"\\.\DISPLAY2".into(),
            },
            DisplayDeviceEntry {
                state_flags: 5,
                device_name: r"\\.\DISPLAY1".into(),
            },
        ];
        assert_eq!(find_primary_screen_index(&devices), Some(1));
        assert_eq!(
            find_screen_number_by_name(&devices, r"\\.\DISPLAY2"),
            Some(0)
        );
        assert_eq!(find_screen_number_by_name(&devices, r"\\.\DISPLAY9"), None);

        // Duplicate primary or duplicate name returns None (ambiguous).
        let dup = vec![
            DisplayDeviceEntry {
                state_flags: 5,
                device_name: r"\\.\DISPLAY1".into(),
            },
            DisplayDeviceEntry {
                state_flags: 5,
                device_name: r"\\.\DISPLAY1".into(),
            },
        ];
        assert_eq!(find_primary_screen_index(&dup), None);
        assert_eq!(find_screen_number_by_name(&dup, r"\\.\DISPLAY1"), None);

        assert_eq!(
            pack_point_lparam(PixelPoint::new(-10, 20)),
            (20i64 << 32) | ((-10i32) as u32 as i64)
        );

        // Token integrity parser reads final u32 within [12, 96].
        let mut buf = [0u8; 96];
        buf[24..28].copy_from_slice(&0x2000u32.to_le_bytes());
        assert_eq!(
            parse_integrity_level_from_token_buffer(&buf, 28),
            Some(0x2000)
        );
        assert_eq!(parse_integrity_level_from_token_buffer(&buf, 8), None);
        assert_eq!(parse_integrity_level_from_token_buffer(&buf, 100), None);
    }

    #[test]
    fn left_out_and_input_tracking_delegate_to_input_guard() {
        let mut backend = MockBackend::default();
        backend.windows.insert(
            10,
            MockWindow {
                affinity: Some(WDA_EXCLUDEFROMCAPTURE_VALUE),
                ..Default::default()
            },
        );
        backend.windows.insert(
            11,
            MockWindow {
                affinity: Some(0),
                ..Default::default()
            },
        );
        backend.keys_state.insert(0x14, -32768); // CapsLock latched before begin()
        let mut driver = NativeWindowsDriver::new(backend);

        assert!(driver.left_out(10));
        assert!(!driver.left_out(11));

        driver.begin_input();
        assert!(!driver.typing()); // pre-latched CapsLock is discounted
        driver.backend_mut().keys_state.insert(65, -32768); // 'A' down
        assert!(driver.typing());
        assert_eq!(driver.held_keys(), vec![65]);
        assert_eq!(driver.strokes(), 1);
        driver.backend_mut().keys_state.insert(1, -32767); // LMB pressed
        assert!(driver.pressing());
        assert!(driver.clicks() >= 1);
    }

    #[test]
    fn focus_resize_passing_move_and_monitor_queries_work_end_to_end() {
        let est = ScreenRect::new(0, 0, 1920, 1080);
        let mut backend = MockBackend::default();
        backend.windows.insert(
            10,
            MockWindow {
                class: "Shell_TrayWnd".into(),
                ..Default::default()
            },
        );
        backend.windows.insert(
            20,
            MockWindow {
                visible: true,
                iconic: true,
                ..Default::default()
            },
        );
        backend.windows.insert(
            30,
            MockWindow {
                visible: true,
                iconic: false,
                cloaked: true,
                ..Default::default()
            },
        );
        backend.monitors.insert(
            est,
            MonitorBoundsInfo {
                monitor_rect: est,
                device_name: Some(r"\\.\DISPLAY1".into()),
            },
        );
        backend.displays = vec![DisplayDeviceEntry {
            state_flags: DISPLAY_DEVICE_ACTIVE_PRIMARY_FLAGS,
            device_name: r"\\.\DISPLAY1".into(),
        }];
        backend.keys_state.insert(VK_RETURN_CODE, -32768);

        let mut driver = NativeWindowsDriver::new(backend);
        assert!(driver.passing(10));
        assert!(!driver.passing(20));
        assert!(!driver.standing(20));
        assert!(driver.cloaked(30));
        assert!(!driver.standing(30));

        assert!(driver.focus(30));
        assert_eq!(driver.active(), 30);
        assert_eq!(driver.backend().focused, vec![30]);

        assert!(driver.resize(30, 1280, 720));
        assert_eq!(driver.backend().resized, vec![(30, 1280, 720)]);

        driver.move_to(PixelPoint::new(250, 400)).unwrap();
        assert_eq!(driver.cursor_pixels(), Ok(PixelPoint::new(250, 400)));
        assert_eq!(driver.monitor_pixels(est, 1.0), Ok(est));
        assert_eq!(driver.primary_screen(), Some(0));
        assert_eq!(driver.screen_number(est), Some(0));

        driver.begin_input();
        assert!(driver.enter_held());
        assert!(driver.key_stuck());
        driver.backend_mut().keys_state.insert(VK_RETURN_CODE, 0);
        assert!(!driver.enter_held());
        assert!(!driver.key_stuck());
    }
}
