//! Background-window message automation without stealing user focus.
//!
//! Clean-room port and SkyStrike integration of Freefall's Windows background
//! input pipeline (`background.rs` + `win/input.rs` + `winlist.rs` key-target
//! selection). Window messages (`WM_LBUTTONDOWN`, `WM_MOUSEWHEEL`,
//! `WM_KEYDOWN`, `WM_CHAR`, etc.) are posted directly to verified target
//! windows owned by the bound process (`pid` + `creation_time_100ns`) via
//! `PostMessageW`:
//!
//! - The user's pointer never moves and `SendInput` is never called.
//! - `SetForegroundWindow`, `SetActiveWindow`, and `AttachThreadInput` are
//!   never called, so foreground focus stays untouched.
//! - Posted messages do not mutate keyboard modifier state, so modifier
//!   shortcuts (`ctrl+s`, `alt+f4`, `win+r`, etc.) are refused up front.
//! - Password fields (`ES_PASSWORD`, UIA `IsPassword` on the control, its
//!   subtree, or any same-process ancestor) fail closed and are never read back
//!   or typed into silently.
//! - Background typing verifies delivery via UI Automation (`TextPattern` /
//!   `ValuePattern`) with a `WM_NULL` UI-thread settle check and never leaks
//!   field or typed text in error strings.

use skystrike_core::parser::normalize_combo;
use skystrike_core::{ActionCommand, MouseButton, WindowIdentity};

use crate::WinError;
use crate::uia_worker::BoundPrivateWindow;
use crate::uia_worker::is_bound_window_still_valid;

/// Longest field or document read back through UI Automation after background
/// typing. Larger documents skip readback rather than copying megabytes across
/// COM or false-failing past a truncation boundary.
pub const MAX_READBACK_CHARS: usize = 65_536;
/// How long background typing polls the target control's UIA text after
/// posting messages before running a thread-settle check.
pub const READBACK_WAIT_MS: u64 = 1_000;
/// Poll interval while waiting for UIA text to reflect posted background keys.
pub const READBACK_STEP_MS: u64 = 25;
/// Extra grace window after the control's UI thread answers `WM_NULL`.
pub const READBACK_SETTLE_MS: u64 = 300;
/// Timeout for `SendMessageTimeoutW(WM_NULL, SMTO_ABORTIFHUNG)` during settle.
pub const SETTLE_TIMEOUT_MS: u32 = 2_000;
/// UIA connection/transaction timeout so a hung target never stalls a turn.
pub const UIA_TIMEOUT_MS: u32 = 2_000;
/// Maximum ancestor depth walked when verifying a control is not under a password node.
pub const MAX_ANCESTOR_DEPTH: usize = 40;

pub const WM_KEYDOWN: u32 = 0x0100;
pub const WM_KEYUP: u32 = 0x0101;
pub const WM_CHAR: u32 = 0x0102;
pub const WM_LBUTTONDOWN: u32 = 0x0201;
pub const WM_LBUTTONUP: u32 = 0x0202;
pub const WM_RBUTTONDOWN: u32 = 0x0204;
pub const WM_RBUTTONUP: u32 = 0x0205;
pub const WM_MBUTTONDOWN: u32 = 0x0207;
pub const WM_MBUTTONUP: u32 = 0x0208;
pub const WM_MOUSEWHEEL: u32 = 0x020A;
pub const WM_MOUSEHWHEEL: u32 = 0x020E;

pub const MK_LBUTTON: usize = 0x0001;
pub const MK_RBUTTON: usize = 0x0002;
pub const MK_MBUTTON: usize = 0x0010;

/// Default Windows scroll lines per wheel notch (`SPI_GETWHEELSCROLLLINES`).
pub const LINES_PER_NOTCH: i64 = 3;
/// Standard Windows wheel notch delta (`120`, 40 units per line).
pub const WHEEL_DELTA: i64 = 120;

pub const VK_TAB: u16 = 0x09;
pub const VK_RETURN: u16 = 0x0D;

/// Virtual-key codes that require the extended-key bit (`1 << 24`) in `lParam`.
pub const EXTENDED_VKS: [u16; 16] = [
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2E, 0x5B, 0x5C, 0xA3, 0xA5, 0xAD, 0xAE, 0xAF,
];

/// Win32 edit-control style flags checked so background typing skips secret or
/// read-only controls.
pub const ES_PASSWORD: u32 = 0x0020;
pub const ES_READONLY: u32 = 0x0800;

/// Error returned when the candidate key target is, contains, or may be a
/// password field without active keyboard focus.
pub const MAY_BE_PASSWORD: &str = "type_not_delivered: the field these keys would go to is or may be a password \
     field; Background mode types into a password field only when the app reports it has keyboard focus";

/// UIA `ControlTypeId` constants relevant to background text readback.
pub mod control {
    pub const BUTTON: i32 = 50000;
    pub const CHECK_BOX: i32 = 50002;
    pub const COMBO_BOX: i32 = 50003;
    pub const EDIT: i32 = 50004;
    pub const HYPERLINK: i32 = 50005;
    pub const IMAGE: i32 = 50006;
    pub const LIST_ITEM: i32 = 50007;
    pub const MENU_ITEM: i32 = 50011;
    pub const RADIO_BUTTON: i32 = 50013;
    pub const SLIDER: i32 = 50015;
    pub const SPINNER: i32 = 50016;
    pub const TAB_ITEM: i32 = 50019;
    pub const TEXT: i32 = 50020;
    pub const TREE_ITEM: i32 = 50024;
    pub const DATA_ITEM: i32 = 50029;
    pub const DOCUMENT: i32 = 50030;
    pub const SPLIT_BUTTON: i32 = 50031;
    pub const WINDOW: i32 = 50032;
}

/// Mouse button alias matching `skystrike_core::MouseButton`.
pub type Button = MouseButton;

/// OS-neutral planned input event compiled into Win32 window messages by
/// [`messages`].
#[derive(Debug, Clone, PartialEq)]
pub enum PlannedEvent {
    MouseMove {
        x: f64,
        y: f64,
    },
    MouseDown {
        button: Button,
    },
    MouseUp {
        button: Button,
    },
    /// Scroll lines, positive up and left (matching Freefall's planner sign).
    Scroll {
        dx: i64,
        dy: i64,
    },
    KeyDown {
        key: String,
    },
    KeyUp {
        key: String,
    },
    Unicode {
        text: String,
    },
    Sleep {
        ms: u64,
    },
}

/// One window message (or inter-step sleep) to post to a verified target HWND.
///
/// Mouse messages carry screen coordinates that the Win32 dispatcher translates
/// with `ScreenToClient`; wheel messages keep screen coordinates as Windows
/// expects (`WM_MOUSEWHEEL` / `WM_MOUSEHWHEEL`).
#[derive(Debug, Clone, PartialEq)]
pub enum Msg {
    Mouse {
        msg: u32,
        x: f64,
        y: f64,
        wparam: usize,
    },
    Wheel {
        msg: u32,
        x: f64,
        y: f64,
        delta: i16,
    },
    Key {
        msg: u32,
        vk: u16,
    },
    Char {
        unit: u16,
    },
    Sleep {
        ms: u64,
    },
}

/// Resolved virtual key or layout-dependent punctuation character.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtualKey {
    Code(u16),
    NeedsLayout(char),
}

/// One unit of Unicode text prepared for Win32 message posting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedPiece {
    Key(u16),
    Unit(u16),
}

const NAMED_VKS: &[(&str, u16)] = &[
    ("delete", 0x08),
    ("backspace", 0x08),
    ("tab", 0x09),
    ("return", 0x0D),
    ("enter", 0x0D),
    ("capslock", 0x14),
    ("escape", 0x1B),
    ("esc", 0x1B),
    ("space", 0x20),
    ("pageup", 0x21),
    ("page_up", 0x21),
    ("pgup", 0x21),
    ("pagedown", 0x22),
    ("page_down", 0x22),
    ("pgdn", 0x22),
    ("end", 0x23),
    ("home", 0x24),
    ("left", 0x25),
    ("up", 0x26),
    ("right", 0x27),
    ("down", 0x28),
    ("del", 0x2E),
    ("forwarddelete", 0x2E),
    ("help", 0x2F),
    ("cmd", 0x5B),
    ("win", 0x5B),
    ("super", 0x5B),
    ("meta", 0x5B),
    ("command", 0x5B),
    ("rightcmd", 0x5C),
    ("rightwin", 0x5C),
    ("shift", 0xA0),
    ("rightshift", 0xA1),
    ("control", 0xA2),
    ("ctrl", 0xA2),
    ("ctl", 0xA2),
    ("rightcontrol", 0xA3),
    ("rightctrl", 0xA3),
    ("option", 0xA4),
    ("alt", 0xA4),
    ("opt", 0xA4),
    ("menu", 0xA4),
    ("rightoption", 0xA5),
    ("rightalt", 0xA5),
    ("mute", 0xAD),
    ("volume_mute", 0xAD),
    ("volumedown", 0xAE),
    ("volume_down", 0xAE),
    ("volumeup", 0xAF),
    ("volume_up", 0xAF),
    ("media_next", 0xB0),
    ("media_prev", 0xB1),
    ("media_stop", 0xB2),
    ("media_play_pause", 0xB3),
];

const MODIFIER_NAMES: [&str; 25] = [
    "cmd",
    "win",
    "super",
    "meta",
    "command",
    "⌘",
    "rightcmd",
    "rightwin",
    "shift",
    "⇧",
    "rightshift",
    "control",
    "ctrl",
    "ctl",
    "⌃",
    "rightcontrol",
    "rightctrl",
    "option",
    "alt",
    "opt",
    "menu",
    "⌥",
    "rightoption",
    "rightalt",
    "fn",
];

fn button_msgs(button: Button) -> (u32, u32, usize) {
    match button {
        Button::Left => (WM_LBUTTONDOWN, WM_LBUTTONUP, MK_LBUTTON),
        Button::Right => (WM_RBUTTONDOWN, WM_RBUTTONUP, MK_RBUTTON),
        Button::Middle => (WM_MBUTTONDOWN, WM_MBUTTONUP, MK_MBUTTON),
    }
}

/// Converts scroll lines (positive up or left) into Windows wheel units
/// (`40` per line, matching `WHEEL_DELTA / LINES_PER_NOTCH`), returning `None`
/// if the result overflows signed 16-bit wheel deltas.
pub fn wheel_units(lines: i64) -> Option<i16> {
    lines
        .checked_mul(WHEEL_DELTA / LINES_PER_NOTCH)
        .and_then(|units| i16::try_from(units).ok())
}

/// Returns `true` when `key` names a modifier key (including platform aliases
/// such as `⌘`, `⌃`, `⌥`, `⇧`, `super`, `meta`, `opt`, `ctl`, `fn`).
pub fn is_modifier_key_name(key: &str) -> bool {
    let trimmed = key.trim();
    MODIFIER_NAMES
        .iter()
        .any(|name| trimmed.eq_ignore_ascii_case(name))
}

/// Maps a key name or single character to a Windows virtual-key code or a
/// layout-dependent character.
pub fn virtual_key(key: &str) -> Result<VirtualKey, String> {
    let k = key.trim();
    if let Some((_, vk)) = NAMED_VKS
        .iter()
        .find(|(name, _)| k.eq_ignore_ascii_case(name))
    {
        return Ok(VirtualKey::Code(*vk));
    }
    if let Some(n) = k
        .strip_prefix(['f', 'F'])
        .and_then(|s| s.parse::<u16>().ok())
        .filter(|n| (1..=12).contains(n))
    {
        return Ok(VirtualKey::Code(0x70 + n - 1));
    }
    let mut chars = k.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) if c.is_ascii_alphanumeric() => {
            Ok(VirtualKey::Code(c.to_ascii_uppercase() as u16))
        }
        (Some(c), None) => Ok(VirtualKey::NeedsLayout(c)),
        _ => Err(format!("unsupported Windows key: {key}")),
    }
}

/// Returns `true` when `vk` carries the Win32 extended-key flag (`1 << 24`).
pub fn is_extended_vk(vk: u16) -> bool {
    EXTENDED_VKS.contains(&vk)
}

/// Encodes `text` into raw UTF-16 code units.
pub fn utf16_units(text: &str) -> Vec<u16> {
    text.encode_utf16().collect()
}

fn for_each_typed_piece(text: &str, mut f: impl FnMut(TypedPiece)) {
    let mut buf = [0u16; 2];
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                f(TypedPiece::Key(VK_RETURN));
            }
            '\n' => f(TypedPiece::Key(VK_RETURN)),
            '\t' => f(TypedPiece::Key(VK_TAB)),
            _ => {
                for u in ch.encode_utf16(&mut buf) {
                    f(TypedPiece::Unit(*u));
                }
            }
        }
    }
}

/// Splits typed Unicode text into `VK_RETURN` / `VK_TAB` key presses and UTF-16
/// `WM_CHAR` units, collapsing `\r\n` to a single `VK_RETURN`.
pub fn typed_pieces(text: &str) -> Vec<TypedPiece> {
    let mut out = Vec::with_capacity(text.len());
    for_each_typed_piece(text, |piece| out.push(piece));
    out
}

/// Compiles planned events into Win32 background window messages.
///
/// Mouse clicks and scrolls require a preceding `MouseMove` point. Modifier
/// keys are refused because `PostMessageW` does not alter system key state.
pub fn messages(events: &[PlannedEvent]) -> Result<Vec<Msg>, String> {
    let mut out = Vec::with_capacity(events.len());
    let mut at: Option<(f64, f64)> = None;
    let mut buttons = 0usize;

    for event in events {
        match event {
            PlannedEvent::MouseMove { x, y } => at = Some((*x, *y)),
            PlannedEvent::MouseDown { button } | PlannedEvent::MouseUp { button } => {
                let (x, y) = at.ok_or("bad_command: no point for the click")?;
                let (down, up, mk) = button_msgs(*button);
                let msg = if matches!(event, PlannedEvent::MouseDown { .. }) {
                    buttons |= mk;
                    down
                } else {
                    buttons &= !mk;
                    up
                };
                out.push(Msg::Mouse {
                    msg,
                    x,
                    y,
                    wparam: buttons,
                });
            }
            PlannedEvent::Scroll { dx, dy } => {
                let (x, y) = at.ok_or("bad_command: no point for the scroll")?;
                let (Some(up), Some(left)) = (wheel_units(*dy), wheel_units(*dx)) else {
                    return Err("scroll distance exceeds the Windows wheel range".into());
                };
                let right = left
                    .checked_neg()
                    .ok_or("scroll distance exceeds the Windows wheel range")?;
                for (msg, delta) in [(WM_MOUSEWHEEL, up), (WM_MOUSEHWHEEL, right)] {
                    if delta != 0 {
                        out.push(Msg::Wheel { msg, x, y, delta });
                    }
                }
            }
            PlannedEvent::KeyDown { key } | PlannedEvent::KeyUp { key } => {
                if is_modifier_key_name(key) {
                    return Err(
                        "bad_command: shortcuts with modifiers need drive mode on Windows".into(),
                    );
                }
                let vk = match virtual_key(key)? {
                    VirtualKey::Code(vk) => vk,
                    VirtualKey::NeedsLayout(c) => {
                        if matches!(event, PlannedEvent::KeyDown { .. }) {
                            let mut buf = [0u16; 2];
                            out.extend(
                                c.encode_utf16(&mut buf)
                                    .iter()
                                    .map(|&unit| Msg::Char { unit }),
                            );
                        }
                        continue;
                    }
                };
                let msg = if matches!(event, PlannedEvent::KeyDown { .. }) {
                    WM_KEYDOWN
                } else {
                    WM_KEYUP
                };
                out.push(Msg::Key { msg, vk });
            }
            PlannedEvent::Unicode { text } => {
                out.reserve(text.len());
                for_each_typed_piece(text, |piece| match piece {
                    TypedPiece::Key(vk) => {
                        out.push(Msg::Key {
                            msg: WM_KEYDOWN,
                            vk,
                        });
                        out.push(Msg::Key { msg: WM_KEYUP, vk });
                    }
                    TypedPiece::Unit(unit) => out.push(Msg::Char { unit }),
                });
            }
            PlannedEvent::Sleep { ms } => out.push(Msg::Sleep { ms: *ms }),
        }
    }

    Ok(out)
}

fn split_combo_tokens(raw: &str) -> Result<Vec<String>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("bad_command: empty key combo".into());
    }
    if let Ok(normalized) = normalize_combo(trimmed) {
        return Ok(normalized.split('+').map(str::to_string).collect());
    }
    let parts: Vec<String> = trimmed
        .split('+')
        .map(|part| part.trim().to_string())
        .filter(|part| !part.is_empty())
        .collect();
    if parts.is_empty() {
        return Err(format!("unsupported Windows key combo: {raw}"));
    }
    Ok(parts)
}

/// Converts a SkyStrike [`ActionCommand`] into [`PlannedEvent`]s suitable for
/// background-window message compilation.
pub fn planned_events_from_command(cmd: &ActionCommand) -> Result<Vec<PlannedEvent>, String> {
    match cmd {
        ActionCommand::Move { x, y } => Ok(vec![PlannedEvent::MouseMove {
            x: f64::from(*x),
            y: f64::from(*y),
        }]),
        ActionCommand::Click {
            x,
            y,
            button,
            count,
        } => {
            if *count == 0 {
                return Err("bad_command: click count must be at least 1".into());
            }
            let mut events = Vec::with_capacity(1 + usize::from(*count) * 2);
            events.push(PlannedEvent::MouseMove {
                x: f64::from(*x),
                y: f64::from(*y),
            });
            for _ in 0..*count {
                events.push(PlannedEvent::MouseDown { button: *button });
                events.push(PlannedEvent::MouseUp { button: *button });
            }
            Ok(events)
        }
        ActionCommand::DoubleClick { x, y } => Ok(vec![
            PlannedEvent::MouseMove {
                x: f64::from(*x),
                y: f64::from(*y),
            },
            PlannedEvent::MouseDown {
                button: Button::Left,
            },
            PlannedEvent::MouseUp {
                button: Button::Left,
            },
            PlannedEvent::MouseDown {
                button: Button::Left,
            },
            PlannedEvent::MouseUp {
                button: Button::Left,
            },
        ]),
        ActionCommand::RightClick { x, y } => Ok(vec![
            PlannedEvent::MouseMove {
                x: f64::from(*x),
                y: f64::from(*y),
            },
            PlannedEvent::MouseDown {
                button: Button::Right,
            },
            PlannedEvent::MouseUp {
                button: Button::Right,
            },
        ]),
        ActionCommand::Drag { x1, y1, x2, y2 } => Ok(vec![
            PlannedEvent::MouseMove {
                x: f64::from(*x1),
                y: f64::from(*y1),
            },
            PlannedEvent::MouseDown {
                button: Button::Left,
            },
            PlannedEvent::MouseMove {
                x: f64::from(*x2),
                y: f64::from(*y2),
            },
            PlannedEvent::MouseUp {
                button: Button::Left,
            },
        ]),
        ActionCommand::Stroke { points } => {
            if points.len() < 2 {
                return Err("stroke requires at least two points".into());
            }
            let mut events = Vec::with_capacity(points.len() + 2);
            let (x0, y0) = points[0];
            events.push(PlannedEvent::MouseMove {
                x: f64::from(x0),
                y: f64::from(y0),
            });
            events.push(PlannedEvent::MouseDown {
                button: Button::Left,
            });
            for &(px, py) in &points[1..] {
                events.push(PlannedEvent::MouseMove {
                    x: f64::from(px),
                    y: f64::from(py),
                });
            }
            events.push(PlannedEvent::MouseUp {
                button: Button::Left,
            });
            Ok(events)
        }
        ActionCommand::Scroll { x, y, dx, dy } => {
            let mut events = Vec::with_capacity(2);
            if let (Some(px), Some(py)) = (*x, *y) {
                events.push(PlannedEvent::MouseMove {
                    x: f64::from(px),
                    y: f64::from(py),
                });
            }
            events.push(PlannedEvent::Scroll {
                dx: i64::from(*dx),
                dy: i64::from(*dy),
            });
            Ok(events)
        }
        ActionCommand::Type { text } => Ok(vec![PlannedEvent::Unicode { text: text.clone() }]),
        ActionCommand::Press { combo } => {
            let tokens = split_combo_tokens(combo)?;
            let mut events = Vec::with_capacity(tokens.len() * 2);
            for token in &tokens {
                if is_modifier_key_name(token) {
                    return Err(
                        "bad_command: shortcuts with modifiers need drive mode on Windows".into(),
                    );
                }
                let _ = virtual_key(token)?;
                events.push(PlannedEvent::KeyDown { key: token.clone() });
            }
            for token in tokens.into_iter().rev() {
                events.push(PlannedEvent::KeyUp { key: token });
            }
            Ok(events)
        }
        ActionCommand::Wait { ms } => Ok(vec![PlannedEvent::Sleep { ms: *ms }]),
        _ => Err("bad_command: command is not a background raw input batch".into()),
    }
}

/// Packs `lParam` for `WM_KEYDOWN` / `WM_KEYUP` with repeat count `1`, scan code,
/// extended bit (`1 << 24`), and previous/transition bits on key-up.
pub fn key_lparam(msg: u32, scan: u32, extended: bool) -> isize {
    let mut l = 1u32 | ((scan & 0xFF) << 16);
    if extended {
        l |= 1 << 24;
    }
    if msg == WM_KEYUP {
        l |= (1 << 30) | (1 << 31);
    }
    l as i32 as isize
}

/// Packs a signed `(x, y)` coordinate into Win32 `lParam` (`MAKELPARAM`).
pub fn point_lparam(x: i32, y: i32) -> isize {
    (((y as u16 as u32) << 16) | (x as u16 as u32)) as i32 as isize
}

/// Snapshot of a non-password control's text and optional selection before
/// background typing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldSnapshot {
    pub text: String,
    /// Selected text before typing when UIA `TextPattern` reports a single
    /// selection range (`Some("")` = caret with no selection, `None` = unknown,
    /// e.g., `ValuePattern`-only controls).
    pub selection: Option<String>,
}

/// Returns `true` for UIA control types whose text can be read back after
/// background typing: edits, editable combo boxes, and documents.
pub fn reads_back_control(control_type: i32) -> bool {
    matches!(
        control_type,
        control::EDIT | control::COMBO_BOX | control::DOCUMENT
    )
}

/// Returns `true` when the planned batch includes any non-empty `Unicode` text.
pub fn has_unicode_text(events: &[PlannedEvent]) -> bool {
    events
        .iter()
        .any(|e| matches!(e, PlannedEvent::Unicode { text } if !text.is_empty()))
}

/// Returns the literal text a background typing batch is expected to insert, or
/// `None` when readback verification should be skipped (mixed pointer/key
/// batches, control characters like `\n`/`\t`, empty text, or strings over
/// [`MAX_READBACK_CHARS`]).
pub fn readback_target(events: &[PlannedEvent]) -> Option<String> {
    let mut total_bytes = 0usize;
    let mut total_chars = 0usize;
    for event in events {
        match event {
            PlannedEvent::Unicode { text } => {
                total_bytes += text.len();
                for ch in text.chars() {
                    if ch.is_control() {
                        return None;
                    }
                    total_chars += 1;
                    if total_chars > MAX_READBACK_CHARS {
                        return None;
                    }
                }
            }
            PlannedEvent::Sleep { .. } => {}
            _ => return None,
        }
    }
    if total_bytes == 0 {
        return None;
    }
    let mut expected = String::with_capacity(total_bytes);
    for event in events {
        if let PlannedEvent::Unicode { text } = event {
            expected.push_str(text);
        }
    }
    Some(expected)
}

/// Normalizes `\r\n` and `\r` line endings to `\n`.
pub fn normalize_newlines(s: &str) -> String {
    if !s.as_bytes().contains(&b'\r') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\r' {
            out.push_str(&s[start..i]);
            out.push('\n');
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 2;
            } else {
                i += 1;
            }
            start = i;
        } else {
            i += 1;
        }
    }
    out.push_str(&s[start..]);
    out
}

fn normalize_newlines_cow(s: &str) -> std::borrow::Cow<'_, str> {
    if !s.as_bytes().contains(&b'\r') {
        return std::borrow::Cow::Borrowed(s);
    }
    std::borrow::Cow::Owned(normalize_newlines(s))
}

/// Returns `true` when the batch is a `click` or `double` line: one move
/// followed by one or more press/release pairs of the same button with nothing
/// else in between.
pub fn is_click_batch(events: &[PlannedEvent]) -> bool {
    let [PlannedEvent::MouseMove { .. }, rest @ ..] = events else {
        return false;
    };
    let Some(PlannedEvent::MouseDown { button }) = rest.first() else {
        return false;
    };
    rest.len().is_multiple_of(2)
        && rest.chunks(2).all(|pair| {
            matches!(
                pair,
                [
                    PlannedEvent::MouseDown { button: down },
                    PlannedEvent::MouseUp { button: up }
                ] if down == button && up == button
            )
        })
}

fn unchanged_is_plausible(before: &FieldSnapshot, expected: &str) -> bool {
    let expected = normalize_newlines_cow(expected);
    match before.selection.as_deref() {
        Some(sel) => normalize_newlines_cow(sel).as_ref() == expected.as_ref(),
        None => normalize_newlines_cow(&before.text).contains(expected.as_ref()),
    }
}

/// Polls the target control's text after background typing.
///
/// Succeeds as soon as the normalized text differs from `before.text`, when an
/// unchanged field is plausibly explained by replacing an identical selection
/// (or unknown selection already containing `expected`), when `read_after`
/// returns `None` (password/disappeared/unreadable), or when `settle` fails to
/// respond. Error messages never include field or typed text.
pub fn verify_typed(
    before: &FieldSnapshot,
    expected: &str,
    read_after: &mut dyn FnMut() -> Option<String>,
    settle: &mut dyn FnMut() -> bool,
    sleep: &mut dyn FnMut(u64),
) -> Result<(), String> {
    if expected.is_empty() || unchanged_is_plausible(before, expected) {
        return Ok(());
    }
    let before_text = normalize_newlines_cow(&before.text);
    let mut changed_within = |limit: u64| -> Option<bool> {
        let mut waited = 0u64;
        loop {
            let after = read_after()?;
            if normalize_newlines_cow(&after).as_ref() != before_text.as_ref() {
                return Some(true);
            }
            if waited >= limit {
                return Some(false);
            }
            let step = READBACK_STEP_MS.min(limit - waited);
            sleep(step);
            waited += step;
        }
    };
    match changed_within(READBACK_WAIT_MS) {
        None | Some(true) => return Ok(()),
        Some(false) => {}
    }
    if !settle() {
        return Ok(());
    }
    match changed_within(READBACK_SETTLE_MS) {
        None | Some(true) => Ok(()),
        Some(false) => Err(
            "type_not_delivered: the target control's text did not change; look at a new screenshot before typing it again"
                .into(),
        ),
    }
}

/// Returns `true` for classic and DirectWrite Win32 text-editing control
/// classes (`Edit` and `RichEdit*`, including `RichEditD2DPT`).
pub fn is_text_control_class(class: &str) -> bool {
    let trimmed = class.trim();
    trimmed.eq_ignore_ascii_case("edit")
        || trimmed
            .get(..8)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("richedit"))
}

/// Metadata for a descendant child window under the target's top-level window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChildWindowInfo {
    pub hwnd: isize,
    pub text_control: bool,
    pub visible: bool,
    pub enabled: bool,
    pub has_area: bool,
    /// Fail-closed: `true` if `ES_PASSWORD`, UIA `IsPassword`, or unreadable.
    pub password: bool,
    pub read_only: bool,
    pub under_clicked: bool,
}

impl ChildWindowInfo {
    /// Returns `true` when this child is a visible, enabled, non-password,
    /// writable text control with non-zero bounds.
    pub fn is_writable_text(&self) -> bool {
        self.visible
            && self.enabled
            && self.has_area
            && !self.password
            && !self.read_only
            && self.text_control
    }
}

/// Last click-batch window state observed by [`BackgroundSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LastClickState {
    None,
    Window(isize),
    Lost,
}

/// Target thread's `GUITHREADINFO` window handles paired with target ownership.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ThreadFocusInfo {
    pub focus: (isize, bool),
    pub caret: (isize, bool),
    pub active: (isize, bool),
}

/// Target window chosen for background `WM_KEYDOWN`/`WM_CHAR` messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackgroundKeyTarget {
    Focus(isize),
    ClickedText(isize),
    UniqueText(isize),
    Clicked(isize),
    AmbiguousText(isize),
    TopFallback(isize),
}

impl BackgroundKeyTarget {
    pub fn hwnd(self) -> isize {
        match self {
            Self::Focus(h)
            | Self::ClickedText(h)
            | Self::UniqueText(h)
            | Self::Clicked(h)
            | Self::AmbiguousText(h)
            | Self::TopFallback(h) => h,
        }
    }
}

/// Selects the target child HWND for background key/char messages without
/// stealing foreground focus.
///
/// Prefers thread focus/caret owned by the target, then a previously clicked
/// writable text control, then a unique visible writable text child (such as
/// `RichEditD2DPT` inside Windows 11 Notepad), refusing foreign-process focus
/// (`off_target_window`) and clicked/ambiguous password fields (`MAY_BE_PASSWORD`).
pub fn select_background_key_target(
    thread: ThreadFocusInfo,
    last_click: LastClickState,
    children: &[ChildWindowInfo],
    top: isize,
) -> Result<BackgroundKeyTarget, &'static str> {
    let ThreadFocusInfo {
        focus,
        caret,
        active,
    } = thread;
    if [focus, caret, active]
        .iter()
        .any(|&(hwnd, owned)| hwnd != 0 && !owned)
    {
        return Err("off_target_window");
    }
    if let Some(hwnd) = [focus.0, caret.0].into_iter().find(|&h| h != 0) {
        return Ok(BackgroundKeyTarget::Focus(hwnd));
    }
    let fallback = if active.0 != 0 { active.0 } else { top };
    let clicked = match last_click {
        LastClickState::None => None,
        LastClickState::Window(c) if c == 0 || c == top => {
            return Ok(BackgroundKeyTarget::TopFallback(fallback));
        }
        LastClickState::Lost => return Ok(BackgroundKeyTarget::TopFallback(fallback)),
        LastClickState::Window(c) => Some(c),
    };
    let mut writable_count = 0usize;
    let mut first_writable_hwnd = 0isize;
    let mut under_writable_count = 0usize;
    let mut first_under_writable_hwnd = 0isize;
    for c in children {
        if c.is_writable_text() {
            if writable_count == 0 {
                first_writable_hwnd = c.hwnd;
            }
            writable_count += 1;
            if c.under_clicked {
                if under_writable_count == 0 {
                    first_under_writable_hwnd = c.hwnd;
                }
                under_writable_count += 1;
            }
        }
    }
    let mut clicked_window = None;
    if let Some(clicked_hwnd) = clicked {
        let Some(exact) = children.iter().find(|c| c.hwnd == clicked_hwnd) else {
            return Err(MAY_BE_PASSWORD);
        };
        if exact.password || children.iter().any(|c| c.under_clicked && c.password) {
            return Err(MAY_BE_PASSWORD);
        }
        if exact.is_writable_text() {
            return Ok(BackgroundKeyTarget::ClickedText(clicked_hwnd));
        }
        if under_writable_count == 1 {
            return Ok(BackgroundKeyTarget::ClickedText(first_under_writable_hwnd));
        }
        clicked_window = Some(exact);
    }
    if writable_count == 1 {
        return Ok(BackgroundKeyTarget::UniqueText(first_writable_hwnd));
    }
    if writable_count > 1 {
        return Ok(BackgroundKeyTarget::AmbiguousText(fallback));
    }
    if let Some(c) = clicked_window.filter(|c| c.visible && c.enabled) {
        return Ok(BackgroundKeyTarget::Clicked(c.hwnd));
    }
    Ok(BackgroundKeyTarget::TopFallback(fallback))
}

/// Receipt returned after background window-message dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundDispatchReceipt {
    pub kind: &'static str,
    pub messages_posted: usize,
    pub key_target_hwnd: Option<isize>,
    pub readback_verified: bool,
}

/// Stateful coordinator for background window-message automation bound to a
/// [`BoundPrivateWindow`]. Tracks the last clicked child HWND across turns so
/// subsequent background typing lands in the clicked pane.
#[derive(Debug, Default, Clone)]
pub struct BackgroundSession {
    last_clicked: Option<(WindowIdentity, isize)>,
}

impl BackgroundSession {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn last_clicked(&self) -> Option<(WindowIdentity, isize)> {
        self.last_clicked
    }

    pub fn clear_last_clicked(&mut self) {
        self.last_clicked = None;
    }

    /// Records a verified click-batch target window (exposed for pure state tests
    /// and internal post-dispatch commit).
    pub fn commit_click_target(&mut self, target: &BoundPrivateWindow, child_hwnd: isize) {
        if child_hwnd != 0 {
            self.last_clicked = Some((target.identity(), child_hwnd));
        }
    }

    /// Compiles and dispatches `cmd` to `target` without moving the cursor or
    /// stealing foreground focus.
    pub fn dispatch_command(
        &mut self,
        target: &BoundPrivateWindow,
        cmd: &ActionCommand,
    ) -> Result<BackgroundDispatchReceipt, WinError> {
        let events = planned_events_from_command(cmd).map_err(WinError::Os)?;
        self.dispatch_events(target, &events)
    }

    /// Compiles and dispatches `events` to `target` without moving the cursor or
    /// stealing foreground focus.
    pub fn dispatch_events(
        &mut self,
        target: &BoundPrivateWindow,
        events: &[PlannedEvent],
    ) -> Result<BackgroundDispatchReceipt, WinError> {
        if !is_bound_window_still_valid(target) {
            return Err(WinError::PrivacyBlocked(
                "private/background target window is invalid, closed, or re-bound".into(),
            ));
        }

        #[cfg(windows)]
        {
            win_impl::dispatch_events_win(self, target, events)
        }

        #[cfg(not(windows))]
        {
            let _msgs = messages(events).map_err(WinError::Os)?;
            Err(WinError::Os(
                "Background Win32 window-message delivery requires Windows".into(),
            ))
        }
    }
}

#[cfg(windows)]
mod win_impl {
    use std::ffi::c_void;
    use std::mem::ManuallyDrop;
    use std::time::Duration;

    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Foundation::FILETIME;
    use windows::Win32::Foundation::HWND;
    use windows::Win32::Foundation::LPARAM;
    use windows::Win32::Foundation::POINT;
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Foundation::VARIANT_TRUE;
    use windows::Win32::Foundation::WAIT_TIMEOUT;
    use windows::Win32::Foundation::WPARAM;
    use windows::Win32::Graphics::Gdi::ScreenToClient;
    use windows::Win32::System::Com::CLSCTX_INPROC_SERVER;
    use windows::Win32::System::Com::COINIT_MULTITHREADED;
    use windows::Win32::System::Com::CoCreateInstance;
    use windows::Win32::System::Com::CoInitializeEx;
    use windows::Win32::System::Com::CoUninitialize;
    use windows::Win32::System::Threading::GetProcessTimes;
    use windows::Win32::System::Threading::OpenProcess;
    use windows::Win32::System::Threading::PROCESS_QUERY_LIMITED_INFORMATION;
    use windows::Win32::System::Threading::PROCESS_SYNCHRONIZE;
    use windows::Win32::System::Threading::WaitForSingleObject;
    use windows::Win32::System::Variant::VARIANT;
    use windows::Win32::System::Variant::VARIANT_0;
    use windows::Win32::System::Variant::VARIANT_0_0;
    use windows::Win32::System::Variant::VARIANT_0_0_0;
    use windows::Win32::System::Variant::VT_BOOL;
    use windows::Win32::UI::Accessibility::CUIAutomation;
    use windows::Win32::UI::Accessibility::CUIAutomation8;
    use windows::Win32::UI::Accessibility::IUIAutomation;
    use windows::Win32::UI::Accessibility::IUIAutomation2;
    use windows::Win32::UI::Accessibility::IUIAutomationElement;
    use windows::Win32::UI::Accessibility::IUIAutomationTextPattern;
    use windows::Win32::UI::Accessibility::IUIAutomationValuePattern;
    use windows::Win32::UI::Accessibility::TreeScope_Subtree;
    use windows::Win32::UI::Accessibility::UIA_IsPasswordPropertyId;
    use windows::Win32::UI::Accessibility::UIA_TextPatternId;
    use windows::Win32::UI::Accessibility::UIA_ValuePatternId;
    use windows::Win32::UI::Input::KeyboardAndMouse::IsWindowEnabled;
    use windows::Win32::UI::Input::KeyboardAndMouse::MAPVK_VK_TO_VSC;
    use windows::Win32::UI::Input::KeyboardAndMouse::MapVirtualKeyW;
    use windows::Win32::UI::WindowsAndMessaging::EnumChildWindows;
    use windows::Win32::UI::WindowsAndMessaging::GUITHREADINFO;
    use windows::Win32::UI::WindowsAndMessaging::GWL_STYLE;
    use windows::Win32::UI::WindowsAndMessaging::GetClassNameW;
    use windows::Win32::UI::WindowsAndMessaging::GetGUIThreadInfo;
    use windows::Win32::UI::WindowsAndMessaging::GetWindowLongPtrW;
    use windows::Win32::UI::WindowsAndMessaging::GetWindowRect;
    use windows::Win32::UI::WindowsAndMessaging::GetWindowThreadProcessId;
    use windows::Win32::UI::WindowsAndMessaging::IsChild;
    use windows::Win32::UI::WindowsAndMessaging::IsHungAppWindow;
    use windows::Win32::UI::WindowsAndMessaging::IsWindow;
    use windows::Win32::UI::WindowsAndMessaging::IsWindowVisible;
    use windows::Win32::UI::WindowsAndMessaging::PostMessageW;
    use windows::Win32::UI::WindowsAndMessaging::RealGetWindowClassW;
    use windows::Win32::UI::WindowsAndMessaging::SMTO_ABORTIFHUNG;
    use windows::Win32::UI::WindowsAndMessaging::SendMessageTimeoutW;
    use windows::Win32::UI::WindowsAndMessaging::WM_NULL;
    use windows::Win32::UI::WindowsAndMessaging::WindowFromPoint;
    use windows::core::BOOL;
    use windows::core::Interface;

    use super::*;

    const FRAME_HOST_CLASS: &str = "ApplicationFrameWindow";
    const CORE_WINDOW_CLASS: &str = "Windows.UI.Core.CoreWindow";

    struct ComGuard(bool);

    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.0 {
                // SAFETY: balances the CoInitializeEx call in the same thread.
                unsafe { CoUninitialize() };
            }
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
        before: FieldSnapshot,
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

    fn live_start_time(pid: u32) -> Option<u64> {
        if pid == 0 {
            return None;
        }
        // SAFETY: handle is closed in all paths before returning.
        let process = unsafe {
            OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
                false,
                pid,
            )
        }
        .ok()?;
        let res = (|| {
            // SAFETY: zero-timeout wait checks the process has not exited.
            if unsafe { WaitForSingleObject(process, 0) } != WAIT_TIMEOUT {
                return None;
            }
            let (mut created, mut exited, mut kernel, mut user) = (
                FILETIME::default(),
                FILETIME::default(),
                FILETIME::default(),
                FILETIME::default(),
            );
            // SAFETY: four valid out pointers for the call duration.
            unsafe {
                GetProcessTimes(process, &mut created, &mut exited, &mut kernel, &mut user).ok()?;
            }
            let t = (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime);
            (t != 0).then_some(t)
        })();
        // SAFETY: process came from OpenProcess above and is closed once.
        unsafe {
            let _ = CloseHandle(process);
        }
        res
    }

    fn owned_by(h: HWND, target: &BoundPrivateWindow) -> bool {
        !h.0.is_null()
            // SAFETY: read-only window validity check.
            && unsafe { IsWindow(Some(h)).as_bool() }
            && pid_of(h) == target.pid
            && live_start_time(target.pid) == Some(target.creation_time_100ns)
    }

    fn class_name(h: HWND) -> String {
        let mut buf = [0u16; 256];
        // SAFETY: valid out buffer; stale handles return 0.
        let n = unsafe { GetClassNameW(h, &mut buf) };
        String::from_utf16_lossy(&buf[..n.max(0) as usize])
    }

    fn real_class_name(h: HWND) -> String {
        let mut buf = [0u16; 256];
        // SAFETY: valid out buffer; stale handles return 0.
        let n = unsafe { RealGetWindowClassW(h, &mut buf) } as usize;
        String::from_utf16_lossy(&buf[..n.min(buf.len())])
    }

    fn is_text_control(h: HWND) -> bool {
        is_text_control_class(&class_name(h)) || is_text_control_class(&real_class_name(h))
    }

    fn edit_style(h: HWND) -> u32 {
        // SAFETY: read-only style query.
        unsafe { GetWindowLongPtrW(h, GWL_STYLE) as u32 }
    }

    fn is_password_style(h: HWND) -> bool {
        is_text_control(h) && (edit_style(h) & ES_PASSWORD) != 0
    }

    fn create_uia() -> Option<IUIAutomation> {
        // SAFETY: COM is initialized on this thread; failure fails closed.
        let uia: IUIAutomation = unsafe {
            CoCreateInstance::<_, IUIAutomation>(&CUIAutomation8, None, CLSCTX_INPROC_SERVER)
                .or_else(|_| CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER))
        }
        .ok()?;
        if let Ok(uia2) = uia.cast::<IUIAutomation2>() {
            // SAFETY: plain timeout setters on our own UIA client object.
            unsafe {
                let _ = uia2.SetConnectionTimeout(UIA_TIMEOUT_MS);
                let _ = uia2.SetTransactionTimeout(UIA_TIMEOUT_MS);
            }
        }
        Some(uia)
    }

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
        // SAFETY: read-only UIA queries; VT_BOOL VARIANT owns no external allocations.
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
                Err(e) => e.code().is_err(),
            }
        }
    }

    fn may_be_password(uia: Option<&IUIAutomation>, h: HWND) -> bool {
        is_password_style(h) || uia_holds_password(uia, h)
    }

    fn is_password_or_under(uia: &IUIAutomation, el: &IUIAutomationElement, pid: u32) -> bool {
        // SAFETY: read-only UIA queries on an element owned by this thread's client.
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

    unsafe extern "system" fn collect_child(h: HWND, lparam: LPARAM) -> BOOL {
        // SAFETY: lparam points to a Vec<HWND> alive for the EnumChildWindows call.
        let out = unsafe { &mut *(lparam.0 as *mut Vec<HWND>) };
        out.push(h);
        BOOL(1)
    }

    fn enum_children(parent: HWND) -> Vec<HWND> {
        let mut hwnds = Vec::new();
        // SAFETY: callback pushes into `hwnds` which outlives the call.
        let _ = unsafe {
            EnumChildWindows(
                Some(parent),
                Some(collect_child),
                LPARAM(&mut hwnds as *mut Vec<HWND> as isize),
            )
        };
        hwnds
    }

    /// Resolves the input-thread HWND for `target`: for Store app frame hosts,
    /// drills into the owned `Windows.UI.Core.CoreWindow` child.
    fn resolve_input_top(target: &BoundPrivateWindow) -> HWND {
        let top = hwnd_from_raw(target.hwnd);
        if class_name(top) == FRAME_HOST_CLASS {
            for child in enum_children(top) {
                if pid_of(child) == target.pid && class_name(child) == CORE_WINDOW_CLASS {
                    return child;
                }
            }
        }
        top
    }

    fn collect_child_windows(
        uia: Option<&IUIAutomation>,
        top: HWND,
        target: &BoundPrivateWindow,
        clicked: Option<isize>,
    ) -> Vec<ChildWindowInfo> {
        let clicked_hwnd = clicked.map(hwnd_from_raw);
        enum_children(top)
            .into_iter()
            .filter(|&c| owned_by(c, target))
            .map(|c| {
                let text_control = is_text_control(c);
                let style = edit_style(c);
                // SAFETY: read-only queries on a verified child window.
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
                    (text_control && (style & ES_PASSWORD) != 0) || uia_holds_password(uia, c)
                } else {
                    true
                };
                ChildWindowInfo {
                    hwnd: c.0 as isize,
                    text_control,
                    visible,
                    enabled,
                    has_area: rect.right > rect.left && rect.bottom > rect.top,
                    password,
                    read_only: text_control && (style & ES_READONLY) != 0,
                    under_clicked,
                }
            })
            .collect()
    }

    fn resolve_key_target(
        uia: Option<&IUIAutomation>,
        target: &BoundPrivateWindow,
        last_clicked: Option<(WindowIdentity, isize)>,
        reject_ambiguous: bool,
    ) -> Result<HWND, WinError> {
        let top = resolve_input_top(target);
        if !owned_by(top, target) {
            return Err(WinError::PrivacyBlocked("off_target_window".into()));
        }
        // SAFETY: read-only GUITHREADINFO query on the target thread.
        let thread = unsafe {
            let thread_id = GetWindowThreadProcessId(top, None);
            let mut gui = GUITHREADINFO {
                cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
                ..Default::default()
            };
            if GetGUIThreadInfo(thread_id, &mut gui).is_ok() {
                let tag = |h: HWND| (h.0 as isize, !h.0.is_null() && owned_by(h, target));
                ThreadFocusInfo {
                    focus: tag(gui.hwndFocus),
                    caret: tag(gui.hwndCaret),
                    active: tag(gui.hwndActive),
                }
            } else {
                ThreadFocusInfo::default()
            }
        };
        let target_id = target.identity();
        let last_click = match last_clicked.filter(|(id, _)| *id == target_id) {
            None => LastClickState::None,
            Some((_, raw)) => {
                let h = hwnd_from_raw(raw);
                // SAFETY: read-only window hierarchy check.
                let still_under_top = unsafe {
                    IsWindow(Some(h)).as_bool()
                        && owned_by(h, target)
                        && (h == top || IsChild(top, h).as_bool())
                };
                if still_under_top {
                    LastClickState::Window(raw)
                } else {
                    LastClickState::Lost
                }
            }
        };
        let clicked = match last_click {
            LastClickState::Window(h) => Some(h),
            _ => None,
        };
        // SAFETY: read-only hung check; hung apps cannot answer UIA calls.
        let uia_if_responsive = if unsafe { IsHungAppWindow(top).as_bool() } {
            None
        } else {
            uia
        };
        let children = if thread.focus.0 == 0 && thread.caret.0 == 0 {
            collect_child_windows(uia_if_responsive, top, target, clicked)
        } else {
            Vec::new()
        };
        let chosen = select_background_key_target(thread, last_click, &children, top.0 as isize)
            .map_err(|e| {
                if e == "off_target_window" {
                    WinError::PrivacyBlocked(e.into())
                } else {
                    WinError::Os(e.into())
                }
            })?;
        if reject_ambiguous && matches!(chosen, BackgroundKeyTarget::AmbiguousText(_)) {
            return Err(WinError::Os(
                "type_not_delivered: target window has multiple text fields; click one first"
                    .into(),
            ));
        }
        let h = hwnd_from_raw(chosen.hwnd());
        if !owned_by(h, target) {
            return Err(WinError::PrivacyBlocked("off_target_window".into()));
        }
        if matches!(
            chosen,
            BackgroundKeyTarget::ClickedText(_)
                | BackgroundKeyTarget::UniqueText(_)
                | BackgroundKeyTarget::Clicked(_)
        ) && may_be_password(uia_if_responsive, h)
        {
            return Err(WinError::Os(MAY_BE_PASSWORD.into()));
        }
        Ok(h)
    }

    fn read_text_pattern(tp: &IUIAutomationTextPattern) -> Option<(String, Option<String>)> {
        let cap = (MAX_READBACK_CHARS + 1) as i32;
        // SAFETY: read-only UIA TextPattern queries on a verified non-password element.
        unsafe {
            let doc = tp.DocumentRange().ok()?;
            let doc_text = doc.GetText(cap).ok()?.to_string();
            if doc_text.encode_utf16().count() > MAX_READBACK_CHARS {
                return None;
            }
            let selection = match tp.GetSelection() {
                Ok(arr) if arr.Length().ok() == Some(1) => {
                    let sel = arr.GetElement(0).ok()?.GetText(cap).ok()?.to_string();
                    if sel.encode_utf16().count() > MAX_READBACK_CHARS {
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
            (val.encode_utf16().count() <= MAX_READBACK_CHARS).then_some(val)
        }
    }

    impl Readback {
        fn thread_answers(&self) -> bool {
            // SAFETY: WM_NULL is a no-op; SMTO_ABORTIFHUNG returns 0 on hung/dead windows.
            unsafe {
                SendMessageTimeoutW(
                    self.hwnd,
                    WM_NULL,
                    WPARAM(0),
                    LPARAM(0),
                    SMTO_ABORTIFHUNG,
                    SETTLE_TIMEOUT_MS,
                    None,
                )
            }
            .0 != 0
        }

        fn read_after(&self, uia: &IUIAutomation, target: &BoundPrivateWindow) -> Option<String> {
            // SAFETY: validity, ownership, and password checks before reading UIA text.
            unsafe {
                if !owned_by(self.hwnd, target) || is_password_style(self.hwnd) {
                    return None;
                }
                let pid = self.element.CurrentProcessId().ok()? as u32;
                if pid != target.pid || live_start_time(pid) != Some(target.creation_time_100ns) {
                    return None;
                }
                if is_password_or_under(uia, &self.element, pid) {
                    return None;
                }
            }
            match self.source {
                TextSource::TextPattern => {
                    // SAFETY: read-only UIA pattern query on a verified element.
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

    fn begin_readback(
        uia: Option<&IUIAutomation>,
        h: HWND,
        target: &BoundPrivateWindow,
    ) -> Option<Readback> {
        if is_password_style(h) {
            return None;
        }
        let uia = uia?;
        // SAFETY: read-only UIA queries; password fields and foreign processes are refused.
        unsafe {
            let el = uia.ElementFromHandle(h).ok()?;
            let pid = el.CurrentProcessId().ok()? as u32;
            if pid != target.pid || live_start_time(pid) != Some(target.creation_time_100ns) {
                return None;
            }
            let control_type = el.CurrentControlType().ok()?.0;
            if !reads_back_control(control_type) || is_password_or_under(uia, &el, pid) {
                return None;
            }
            if let Ok(tp) = el.GetCurrentPatternAs::<IUIAutomationTextPattern>(UIA_TextPatternId) {
                let (text, selection) = read_text_pattern(&tp)?;
                return Some(Readback {
                    hwnd: h,
                    element: el,
                    source: TextSource::TextPattern,
                    before: FieldSnapshot { text, selection },
                });
            }
            let text = read_value_pattern(&el)?;
            Some(Readback {
                hwnd: h,
                element: el,
                source: TextSource::ValuePattern,
                before: FieldSnapshot {
                    text,
                    selection: None,
                },
            })
        }
    }

    fn post_msg(h: HWND, msg: u32, wparam: usize, lparam: isize) -> Result<(), WinError> {
        // SAFETY: PostMessageW asynchronously enqueues the message without changing focus.
        unsafe { PostMessageW(Some(h), msg, WPARAM(wparam), LPARAM(lparam)) }
            .map_err(|e| WinError::Os(format!("PostMessageW({msg:#x}) failed: {e}")))
    }

    pub fn dispatch_events_win(
        session: &mut BackgroundSession,
        target: &BoundPrivateWindow,
        events: &[PlannedEvent],
    ) -> Result<BackgroundDispatchReceipt, WinError> {
        let msgs = messages(events).map_err(WinError::Os)?;
        let expected = readback_target(events);
        let has_unicode = has_unicode_text(events);
        let click_batch = is_click_batch(events);
        let takes_keys = msgs
            .iter()
            .any(|m| matches!(m, Msg::Key { .. } | Msg::Char { .. }));

        let com_guard = if takes_keys {
            // SAFETY: COM MTA initialization for thread-local UIA readback queries.
            let ok = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.is_ok();
            Some(ComGuard(ok))
        } else {
            None
        };
        let uia = if takes_keys { create_uia() } else { None };
        let mut focus: Option<HWND> = None;
        let mut readback: Option<Readback> = None;
        let mut clicked_now: Option<isize> = None;
        let mut posted = 0usize;

        if has_unicode && expected.is_some() {
            let h = resolve_key_target(uia.as_ref(), target, session.last_clicked, true)?;
            focus = Some(h);
            readback = begin_readback(uia.as_ref(), h, target);
        }

        for m in msgs {
            match m {
                Msg::Mouse { msg, x, y, wparam } => {
                    let screen = POINT {
                        x: x.floor() as i32,
                        y: y.floor() as i32,
                    };
                    // SAFETY: read-only point hit-test, immediately verified via owned_by.
                    let h = unsafe { WindowFromPoint(screen) };
                    if !owned_by(h, target) {
                        return Err(WinError::PrivacyBlocked("off_target_window".into()));
                    }
                    if matches!(msg, WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN) {
                        if click_batch {
                            clicked_now = Some(h.0 as isize);
                        }
                        focus = None;
                    }
                    let mut client = screen;
                    // SAFETY: `h` is a valid live window and `client` is valid stack memory.
                    unsafe {
                        let _ = ScreenToClient(h, &mut client);
                    }
                    post_msg(h, msg, wparam, point_lparam(client.x, client.y))?;
                    posted += 1;
                }
                Msg::Wheel { msg, x, y, delta } => {
                    let screen = POINT {
                        x: x.floor() as i32,
                        y: y.floor() as i32,
                    };
                    // SAFETY: read-only point hit-test, immediately verified via owned_by.
                    let h = unsafe { WindowFromPoint(screen) };
                    if !owned_by(h, target) {
                        return Err(WinError::PrivacyBlocked("off_target_window".into()));
                    }
                    post_msg(
                        h,
                        msg,
                        ((delta as u16) as usize) << 16,
                        point_lparam(screen.x, screen.y),
                    )?;
                    posted += 1;
                }
                Msg::Key { msg, vk } => {
                    let h = match focus {
                        Some(h) if owned_by(h, target) => h,
                        _ => {
                            let resolved = resolve_key_target(
                                uia.as_ref(),
                                target,
                                session.last_clicked,
                                has_unicode,
                            )?;
                            focus = Some(resolved);
                            resolved
                        }
                    };
                    // SAFETY: pure virtual-key to scan-code lookup.
                    let scan = unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC) };
                    let extended = is_extended_vk(vk);
                    post_msg(h, msg, usize::from(vk), key_lparam(msg, scan, extended))?;
                    posted += 1;
                }
                Msg::Char { unit } => {
                    let h = match focus {
                        Some(h) if owned_by(h, target) => h,
                        _ => {
                            let resolved = resolve_key_target(
                                uia.as_ref(),
                                target,
                                session.last_clicked,
                                true,
                            )?;
                            focus = Some(resolved);
                            resolved
                        }
                    };
                    post_msg(h, WM_CHAR, usize::from(unit), 1)?;
                    posted += 1;
                }
                Msg::Sleep { ms } => std::thread::sleep(Duration::from_millis(ms)),
            }
        }

        if let Some(h) = clicked_now {
            session.commit_click_target(target, h);
        }

        let mut readback_verified = false;
        if let (Some(expected_text), Some(rb), Some(uia_client)) =
            (expected.as_deref(), readback, uia.as_ref())
        {
            verify_typed(
                &rb.before,
                expected_text,
                &mut || rb.read_after(uia_client, target),
                &mut || rb.thread_answers(),
                &mut |ms| std::thread::sleep(Duration::from_millis(ms)),
            )
            .map_err(WinError::Os)?;
            readback_verified = true;
        }

        drop(uia);
        drop(com_guard);

        Ok(BackgroundDispatchReceipt {
            kind: "pid-events",
            messages_posted: posted,
            key_target_hwnd: focus.map(|h| h.0 as isize),
            readback_verified,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_click_is_down_and_up_at_the_planned_point() {
        let ev = [
            PlannedEvent::MouseMove { x: 120.5, y: 40.5 },
            PlannedEvent::MouseDown {
                button: Button::Left,
            },
            PlannedEvent::MouseUp {
                button: Button::Left,
            },
        ];
        assert_eq!(
            messages(&ev).unwrap(),
            vec![
                Msg::Mouse {
                    msg: WM_LBUTTONDOWN,
                    x: 120.5,
                    y: 40.5,
                    wparam: MK_LBUTTON,
                },
                Msg::Mouse {
                    msg: WM_LBUTTONUP,
                    x: 120.5,
                    y: 40.5,
                    wparam: 0,
                },
            ]
        );
        assert!(
            messages(&[PlannedEvent::MouseDown {
                button: Button::Left
            }])
            .is_err(),
            "no point"
        );
    }

    #[test]
    fn text_is_chars_and_named_keys_are_key_messages() {
        let ev = [
            PlannedEvent::Unicode {
                text: "é😀".into()
            },
            PlannedEvent::KeyDown {
                key: "return".into(),
            },
            PlannedEvent::KeyUp {
                key: "return".into(),
            },
            PlannedEvent::KeyDown { key: ";".into() },
            PlannedEvent::KeyUp { key: ";".into() },
        ];
        let m = messages(&ev).unwrap();
        assert_eq!(m.len(), 3 + 2 + 1);
        assert_eq!(
            m[3],
            Msg::Key {
                msg: WM_KEYDOWN,
                vk: 0x0D,
            }
        );
        assert_eq!(m[5], Msg::Char { unit: ';' as u16 });
        for alias in ["rightwin", "rightctrl", "rightalt"] {
            assert!(
                messages(&[PlannedEvent::KeyDown { key: alias.into() }]).is_err(),
                "{alias}"
            );
        }
    }

    #[test]
    fn modifier_shortcuts_are_refused_in_background() {
        let ev = [
            PlannedEvent::KeyDown {
                key: "control".into(),
            },
            PlannedEvent::KeyDown { key: "s".into() },
        ];
        assert!(messages(&ev).unwrap_err().contains("drive mode"));
    }

    #[test]
    fn modifier_aliases_are_refused_and_plain_aliases_map_to_vks() {
        for combo in [
            "⌘+a",
            "⌃+a",
            "⌥+a",
            "⇧+a",
            "command+a",
            "meta+a",
            "super+a",
            "ctl+a",
            "opt+a",
            "rightctrl+a",
            "rightalt+a",
            "rightwin+a",
            "fn",
        ] {
            let cmd = ActionCommand::Press {
                combo: combo.into(),
            };
            let refused = planned_events_from_command(&cmd).expect_err(combo);
            assert!(
                refused.contains("modifiers need drive mode"),
                "{combo}: {refused}"
            );
        }

        let events = planned_events_from_command(&ActionCommand::Press {
            combo: "pgdn".into(),
        })
        .unwrap();
        let key = |msg| Msg::Key { msg, vk: 0x22 };
        assert_eq!(messages(&events), Ok(vec![key(WM_KEYDOWN), key(WM_KEYUP)]));

        for bad in ["nope", "pgdown"] {
            let cmd = ActionCommand::Press { combo: bad.into() };
            assert!(planned_events_from_command(&cmd).is_err(), "{bad}");
        }
    }

    #[test]
    fn wheel_deltas_match_windows_notches_and_overflow_is_refused() {
        let ev = [
            PlannedEvent::MouseMove { x: 1.0, y: 2.0 },
            PlannedEvent::Scroll { dx: -1, dy: -2 },
        ];
        assert_eq!(
            messages(&ev).unwrap(),
            vec![
                Msg::Wheel {
                    msg: WM_MOUSEWHEEL,
                    x: 1.0,
                    y: 2.0,
                    delta: -80,
                },
                Msg::Wheel {
                    msg: WM_MOUSEHWHEEL,
                    x: 1.0,
                    y: 2.0,
                    delta: 40,
                },
            ]
        );
        let overflow = [
            PlannedEvent::MouseMove { x: 1.0, y: 2.0 },
            PlannedEvent::Scroll { dx: 1000, dy: 0 },
        ];
        assert!(messages(&overflow).is_err());
    }

    #[test]
    fn lparams_pack_like_win32() {
        assert_eq!(point_lparam(10, 20), 0x0014_000A);
        assert_eq!(point_lparam(-1, 0), 0x0000_FFFF);
        assert_eq!(key_lparam(WM_KEYDOWN, 0x1C, false), 0x001C_0001);
        assert_eq!(key_lparam(WM_KEYUP, 0x1C, false) as u32, 0xC01C_0001);
        assert_eq!(key_lparam(WM_KEYDOWN, 0x48, true), 0x0148_0001);
    }

    #[test]
    fn unicode_newlines_and_tabs_emit_key_messages() {
        let got = messages(&[PlannedEvent::Unicode {
            text: "a\r\nb\tc".into(),
        }])
        .unwrap();
        let key = |msg, vk| Msg::Key { msg, vk };
        assert_eq!(
            got,
            vec![
                Msg::Char { unit: b'a' as u16 },
                key(WM_KEYDOWN, VK_RETURN),
                key(WM_KEYUP, VK_RETURN),
                Msg::Char { unit: b'b' as u16 },
                key(WM_KEYDOWN, VK_TAB),
                key(WM_KEYUP, VK_TAB),
                Msg::Char { unit: b'c' as u16 },
            ]
        );
    }

    #[test]
    fn readback_target_filters_pure_text_batches() {
        assert_eq!(
            readback_target(&[PlannedEvent::Unicode {
                text: "Hello".into()
            }])
            .as_deref(),
            Some("Hello")
        );
        assert_eq!(
            readback_target(&[
                PlannedEvent::Unicode { text: "ab".into() },
                PlannedEvent::Sleep { ms: 5 },
                PlannedEvent::Unicode { text: "cd".into() },
            ])
            .as_deref(),
            Some("abcd")
        );
        assert!(has_unicode_text(&[PlannedEvent::Unicode {
            text: "hi\n".into()
        }]));
        assert!(!has_unicode_text(&[PlannedEvent::KeyDown {
            key: "a".into()
        }]));
        assert_eq!(
            readback_target(&[PlannedEvent::Unicode {
                text: "hi\n".into()
            }]),
            None
        );
        assert_eq!(
            readback_target(&[
                PlannedEvent::MouseMove { x: 1.0, y: 2.0 },
                PlannedEvent::Unicode { text: "hi".into() },
            ]),
            None
        );
        assert_eq!(
            readback_target(&[PlannedEvent::Unicode {
                text: "x".repeat(MAX_READBACK_CHARS + 1),
            }]),
            None
        );
        assert!(reads_back_control(control::EDIT));
        assert!(reads_back_control(control::COMBO_BOX));
        assert!(reads_back_control(control::DOCUMENT));
        assert!(!reads_back_control(control::WINDOW));
    }

    fn snap(text: &str, sel: Option<&str>) -> FieldSnapshot {
        FieldSnapshot {
            text: text.into(),
            selection: sel.map(str::to_string),
        }
    }

    fn verify(
        before: &FieldSnapshot,
        expected: &str,
        reads: &[Option<&str>],
    ) -> (Result<(), String>, u64) {
        verify_settling(before, expected, reads, true)
    }

    fn verify_settling(
        before: &FieldSnapshot,
        expected: &str,
        reads: &[Option<&str>],
        answers: bool,
    ) -> (Result<(), String>, u64) {
        let mut i = 0;
        let mut waited = 0;
        let r = verify_typed(
            before,
            expected,
            &mut || {
                let r = reads[i.min(reads.len() - 1)].map(str::to_string);
                i += 1;
                r
            },
            &mut || answers,
            &mut |ms| waited += ms,
        );
        (r, waited)
    }

    #[test]
    fn verify_typed_catches_silent_drops_without_leaking_text() {
        let (r, waited) = verify(&snap("", None), "secret-text", &[Some("")]);
        let err = r.unwrap_err();
        assert_eq!(waited, READBACK_WAIT_MS + READBACK_SETTLE_MS);
        assert!(err.starts_with("type_not_delivered: "), "{err}");
        assert!(!err.contains("secret-text"), "never leak typed text: {err}");
        let same_newlines = verify(&snap("a\r\nb", Some("")), "x", &[Some("a\nb")]);
        assert!(same_newlines.0.is_err());

        let (r, waited) = verify(&snap("", None), "Hello", &[Some(""), Some("Hello")]);
        assert!(r.is_ok());
        assert_eq!(waited, READBACK_STEP_MS);

        assert!(verify(&snap("", None), "Hello", &[None]).0.is_ok());
    }

    #[test]
    fn verify_typed_accepts_changed_text_and_slow_threads() {
        let autocomplete = verify(&snap("", Some("")), "new y", &[Some("new york")]);
        assert!(autocomplete.0.is_ok());
        let autocorrect = verify(&snap("I ", Some("")), "teh", &[Some("I the")]);
        assert!(autocorrect.0.is_ok());
        let limit_text = verify(&snap("", Some("")), "123456", &[Some("123")]);
        assert!(limit_text.0.is_ok());

        let mut reads = vec![Some(""); 24];
        reads.push(Some("Hello"));
        let (r, waited) = verify(&snap("", None), "Hello", &reads);
        assert!(r.is_ok());
        assert_eq!(waited, 24 * READBACK_STEP_MS);

        let same_sel = verify(&snap("abc", Some("abc")), "abc", &[Some("abc")]);
        assert!(same_sel.0.is_ok());
        let already_held = verify(&snap("banana", None), "nan", &[Some("banana")]);
        assert!(already_held.0.is_ok());
        assert_eq!(
            verify(&snap("abc", None), "x", &[Some("abc")]).1,
            READBACK_WAIT_MS + READBACK_SETTLE_MS
        );
    }

    #[test]
    fn verify_typed_waits_for_a_busy_ui_thread_before_failing() {
        let polls = (READBACK_WAIT_MS / READBACK_STEP_MS) as usize + 1;
        let mut reads = vec![Some(""); polls + 2];
        reads.push(Some("Hello"));
        let (r, waited) = verify(&snap("", None), "Hello", &reads);
        assert!(r.is_ok());
        assert_eq!(waited, READBACK_WAIT_MS + 2 * READBACK_STEP_MS);

        let (r, waited) = verify_settling(&snap("", None), "Hello", &[Some("")], false);
        assert!(r.is_ok());
        assert_eq!(waited, READBACK_WAIT_MS);

        let mut reads = vec![Some(""); polls + 1];
        reads.push(None);
        assert!(verify(&snap("", None), "Hello", &reads).0.is_ok());
    }

    #[test]
    fn verify_typed_never_panics_on_non_ascii_text() {
        assert!(
            verify(&snap("für test", Some("test")), "best", &[Some("für best")])
                .0
                .is_ok()
        );
        assert!(
            verify(&snap("für test", Some("test")), "best", &[Some("für test")])
                .0
                .is_err()
        );
        let samples = ["", "ü", "für", "日本語", "a😀b", "é\r\nü", "𝔘𝔫𝔦", "ab"];
        for before in samples {
            for after in samples {
                for typed in ["ü", "😀", "x", "日本", "\u{301}"] {
                    for sel in [None, Some(""), Some("ü"), Some(before)] {
                        let _ = verify(&snap(before, sel), typed, &[Some(after)]);
                    }
                }
            }
        }
    }

    #[test]
    fn only_click_and_double_batches_count_as_clicks() {
        assert!(is_click_batch(
            &planned_events_from_command(&ActionCommand::Click {
                x: 5,
                y: 5,
                button: Button::Left,
                count: 1,
            })
            .unwrap()
        ));
        assert!(is_click_batch(
            &planned_events_from_command(&ActionCommand::Click {
                x: 5,
                y: 5,
                button: Button::Right,
                count: 3,
            })
            .unwrap()
        ));
        assert!(is_click_batch(
            &planned_events_from_command(&ActionCommand::DoubleClick { x: 5, y: 5 }).unwrap()
        ));
        assert!(!is_click_batch(
            &planned_events_from_command(&ActionCommand::Drag {
                x1: 1,
                y1: 1,
                x2: 9,
                y2: 9,
            })
            .unwrap()
        ));
        assert!(!is_click_batch(
            &planned_events_from_command(&ActionCommand::Scroll {
                x: Some(5),
                y: Some(5),
                dx: 0,
                dy: 3,
            })
            .unwrap()
        ));
        assert!(!is_click_batch(
            &planned_events_from_command(&ActionCommand::Move { x: 5, y: 5 }).unwrap()
        ));
        assert!(!is_click_batch(&[
            PlannedEvent::MouseMove { x: 1.0, y: 1.0 },
            PlannedEvent::MouseDown {
                button: Button::Left
            },
            PlannedEvent::MouseUp {
                button: Button::Right
            },
        ]));
        assert!(!is_click_batch(&[
            PlannedEvent::MouseMove { x: 1.0, y: 1.0 },
            PlannedEvent::MouseDown {
                button: Button::Left
            },
        ]));
        assert!(!is_click_batch(&[]));
    }

    fn child(hwnd: isize, class: &str) -> ChildWindowInfo {
        ChildWindowInfo {
            hwnd,
            text_control: is_text_control_class(class),
            visible: true,
            enabled: true,
            has_area: true,
            password: false,
            read_only: false,
            under_clicked: false,
        }
    }

    #[test]
    fn background_key_target_selects_writable_child_and_refuses_passwords() {
        let idle = ThreadFocusInfo {
            focus: (0, false),
            caret: (0, false),
            active: (1, true),
        };
        let focus = ThreadFocusInfo {
            focus: (7, true),
            caret: (0, false),
            active: (1, true),
        };
        assert_eq!(
            select_background_key_target(
                focus,
                LastClickState::Window(9),
                &[child(10, "RichEditD2DPT")],
                1
            ),
            Ok(BackgroundKeyTarget::Focus(7))
        );

        let notepad = [child(11, "NotepadTextBox"), child(12, "RichEditD2DPT")];
        assert_eq!(
            select_background_key_target(idle, LastClickState::None, &notepad, 1),
            Ok(BackgroundKeyTarget::UniqueText(12))
        );

        let two_fields = [child(20, "Edit"), child(21, "Edit")];
        assert_eq!(
            select_background_key_target(idle, LastClickState::None, &two_fields, 1),
            Ok(BackgroundKeyTarget::AmbiguousText(1))
        );

        let mut pw = child(50, "Edit");
        pw.password = true;
        assert_eq!(
            select_background_key_target(idle, LastClickState::Window(50), &[pw], 1),
            Err(MAY_BE_PASSWORD)
        );
    }

    #[test]
    fn background_key_target_refuses_foreign_focus_or_caret() {
        let foreign_focus = ThreadFocusInfo {
            focus: (99, false),
            caret: (0, false),
            active: (1, true),
        };
        assert_eq!(
            select_background_key_target(
                foreign_focus,
                LastClickState::None,
                &[child(12, "RichEditD2DPT")],
                1
            ),
            Err("off_target_window")
        );
    }

    #[test]
    fn background_session_tracks_last_clicked_identity() {
        let mut session = BackgroundSession::new();
        assert_eq!(session.last_clicked(), None);
        let bound = BoundPrivateWindow {
            hwnd: 100,
            pid: 42,
            creation_time_100ns: 123456,
            process_name: "notepad.exe".into(),
        };
        session.commit_click_target(&bound, 101);
        assert_eq!(session.last_clicked(), Some((bound.identity(), 101)));
        session.clear_last_clicked();
        assert_eq!(session.last_clicked(), None);
    }
}
