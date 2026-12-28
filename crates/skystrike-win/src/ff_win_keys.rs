//! Key names to Windows virtual-key codes, and planned events to `SendInput`
//! records. Pure core logic has no Win32 calls, so it runs and is tested on
//! any OS; Win32 `INPUT` / `SendInput` / layout / scan-code dispatch lives
//! behind `#[cfg(windows)]`.
//!
//! Ported from Freefall's `clients/windows/src/keys.rs` and integrated with
//! `skystrike_core` (`MouseButton`, `ActionCommand`, `parser`) and
//! `crate::hooks::SKYSTRIKE_EXTRA_INFO`.
//!
//! `SendInput` posts system input: it moves the user's pointer and goes to the
//! foreground window, so Drive mode uses it while Background mode routes through
//! UI Automation patterns instead.

use std::fmt;

use skystrike_core::parser::normalize_combo;
use skystrike_core::{ActionCommand, MouseButton, SnapDirection};

pub const KEYEVENTF_EXTENDEDKEY: u32 = 0x0001;
pub const KEYEVENTF_KEYUP: u32 = 0x0002;
pub const KEYEVENTF_UNICODE: u32 = 0x0004;
pub const KEYEVENTF_SCANCODE: u32 = 0x0008;

pub const VK_TAB: u16 = 0x09;
pub const VK_RETURN: u16 = 0x0D;

pub const MOUSEEVENTF_MOVE: u32 = 0x0001;
pub const MOUSEEVENTF_LEFTDOWN: u32 = 0x0002;
pub const MOUSEEVENTF_LEFTUP: u32 = 0x0004;
pub const MOUSEEVENTF_RIGHTDOWN: u32 = 0x0008;
pub const MOUSEEVENTF_RIGHTUP: u32 = 0x0010;
pub const MOUSEEVENTF_MIDDLEDOWN: u32 = 0x0020;
pub const MOUSEEVENTF_MIDDLEUP: u32 = 0x0040;
pub const MOUSEEVENTF_WHEEL: u32 = 0x0800;
pub const MOUSEEVENTF_HWHEEL: u32 = 0x1000;
pub const MOUSEEVENTF_VIRTUALDESK: u32 = 0x4000;
pub const MOUSEEVENTF_ABSOLUTE: u32 = 0x8000;

pub const WHEEL_DELTA: i64 = 120;
/// Screenshot pixels per scroll line (`SCROLL_PX_PER_LINE`).
pub const SCROLL_PX_PER_LINE: i64 = 40;
/// Windows default wheel scroll lines per detent (`WHEEL_DELTA / LINES_PER_NOTCH = 40`).
pub const LINES_PER_NOTCH: i64 = 3;

/// `dwExtraInfo` of every `INPUT` record SkyStrike sends: the low-level hooks
/// inspect it and ignore the agent's own synthetic input.
pub const EXTRA_INFO: usize = crate::hooks::SKYSTRIKE_EXTRA_INFO;

/// Drive mode's pause between typed characters, in milliseconds.
///
/// One `SendInput` burst of `KEYEVENTF_UNICODE` records can drop or repeat
/// characters in `RichEditD2DPT` (Windows 11 Notepad); sending 1 character per
/// call with a 15 ms pause preserves ordering across lengths.
pub const TYPE_GAP_MS: u64 = 15;

/// Left and right Shift, Ctrl, Alt and Windows keys: input must not start
/// while the user holds one, or plain input would combine into another
/// shortcut. Side-specific codes let the agent distinguish its own held
/// left Ctrl (`0xA2`) from the user's right Ctrl (`0xA3`).
pub const MODIFIER_VKS: [u16; 8] = [0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0x5B, 0x5C];

/// Virtual keys that require [`KEYEVENTF_EXTENDEDKEY`].
pub const EXTENDED_VKS: [u16; 16] = [
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2E, 0x5B, 0x5C, 0xA3, 0xA5, 0xAD, 0xAE, 0xAF,
];

/// The virtual desktop: `[x, y, width, height]` in physical pixels.
pub type VirtualScreen = [i32; 4];

const NAMED: &[(&str, u16)] = &[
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
    ("pagedown", 0x22),
    ("end", 0x23),
    ("home", 0x24),
    ("left", 0x25),
    ("up", 0x26),
    ("right", 0x27),
    ("down", 0x28),
    ("forwarddelete", 0x2E),
    ("help", 0x2F),
    ("cmd", 0x5B),
    ("win", 0x5B),
    ("rightcmd", 0x5C),
    ("rightwin", 0x5C),
    ("shift", 0xA0),
    ("rightshift", 0xA1),
    ("control", 0xA2),
    ("ctrl", 0xA2),
    ("rightcontrol", 0xA3),
    ("rightctrl", 0xA3),
    ("option", 0xA4),
    ("alt", 0xA4),
    ("rightoption", 0xA5),
    ("rightalt", 0xA5),
    ("mute", 0xAD),
    ("volumedown", 0xAE),
    ("volumeup", 0xAF),
];

const EXTENDED: &[&str] = &[
    "pageup",
    "pagedown",
    "end",
    "home",
    "left",
    "up",
    "right",
    "down",
    "forwarddelete",
    "cmd",
    "win",
    "rightcmd",
    "rightwin",
    "rightcontrol",
    "rightctrl",
    "rightoption",
    "rightalt",
    "mute",
    "volumedown",
    "volumeup",
];

const KEY_ALIASES: &[(&str, &str)] = &[
    ("command", "cmd"),
    ("meta", "cmd"),
    ("super", "cmd"),
    ("win", "cmd"),
    ("⌘", "cmd"),
    ("rightwin", "rightcmd"),
    ("rightalt", "rightoption"),
    ("rightctrl", "rightcontrol"),
    ("alt", "option"),
    ("opt", "option"),
    ("menu", "option"),
    ("⌥", "option"),
    ("ctrl", "control"),
    ("ctl", "control"),
    ("⌃", "control"),
    ("⇧", "shift"),
    ("enter", "return"),
    ("ret", "return"),
    ("↩", "return"),
    ("esc", "escape"),
    ("bksp", "backspace"),
    ("del", "forwarddelete"),
    ("pgup", "pageup"),
    ("pgdn", "pagedown"),
    ("page_up", "pageup"),
    ("page_down", "pagedown"),
    ("arrowleft", "left"),
    ("arrowright", "right"),
    ("arrowup", "up"),
    ("arrowdown", "down"),
    ("spacebar", "space"),
    ("volume_up", "volumeup"),
    ("volume_down", "volumedown"),
    ("volume_mute", "mute"),
    ("minus", "-"),
    ("hyphen", "-"),
    ("equal", "="),
    ("equals", "="),
    ("comma", ","),
    ("period", "."),
    ("dot", "."),
    ("slash", "/"),
    ("backslash", "\\"),
    ("semicolon", ";"),
    ("quote", "'"),
    ("backtick", "`"),
    ("grave", "`"),
    ("plus", "+"),
];

/// Canonicalizes planner key aliases (`pgup`, `command`, `del`, `minus`, ...)
/// into the key names expected by [`virtual_key`].
pub fn normalize_key_alias(key: &str) -> String {
    let trimmed = key.trim();
    match KEY_ALIASES
        .iter()
        .find(|(alias, _)| trimmed.eq_ignore_ascii_case(alias))
    {
        Some((_, canonical)) => (*canonical).into(),
        None => trimmed.to_lowercase(),
    }
}

/// Wheel lines for a scroll of `pixels` screenshot pixels: `-round_ties_even(pixels / 40)`,
/// or 1 line in the requested direction for any small non-zero distance.
/// Positive lines move up or left.
pub fn scroll_lines(pixels: i64) -> i64 {
    let lines = (pixels as f64 / SCROLL_PX_PER_LINE as f64).round_ties_even() as i64;
    if lines == 0 { -pixels.signum() } else { -lines }
}

/// Wheel units for a count of scroll lines (positive up or left, matching
/// [`PlannedEvent::Scroll`]): a notch of `WHEEL_DELTA` is `LINES_PER_NOTCH`
/// lines, so one line is 40 units. Returns `None` past the signed 16-bit
/// range a Win32 wheel message carries.
pub fn wheel_units(lines: i64) -> Option<i16> {
    lines
        .checked_mul(WHEEL_DELTA / LINES_PER_NOTCH)
        .and_then(|units| i16::try_from(units).ok())
}

/// Resolved Windows virtual key or layout-dependent punctuation character.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Vk {
    Code(u16),
    /// Punctuation: the virtual key depends on the target window's keyboard
    /// layout (`VkKeyScanExW`). The backend resolves it and refuses keys that
    /// would need extra modifiers.
    NeedsLayout(char),
}

/// Resolves a key name into a Windows virtual-key code or layout-dependent character.
pub fn virtual_key(key: &str) -> Result<Vk, String> {
    if let Some((_, vk)) = NAMED.iter().find(|(n, _)| key.eq_ignore_ascii_case(n)) {
        return Ok(Vk::Code(*vk));
    }
    if let Some(n) = key
        .strip_prefix(['f', 'F'])
        .and_then(|n| n.parse::<u16>().ok())
        && (1..=12).contains(&n)
    {
        return Ok(Vk::Code(0x70 + n - 1));
    }
    let mut chars = key.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) if c.is_ascii_alphanumeric() => Ok(Vk::Code(c.to_ascii_uppercase() as u16)),
        (Some(c), None) => Ok(Vk::NeedsLayout(c.to_ascii_lowercase())),
        _ => Err(format!("unsupported Windows key: {key}")),
    }
}

/// Returns `true` when `key` requires [`KEYEVENTF_EXTENDEDKEY`].
pub fn is_extended(key: &str) -> bool {
    EXTENDED.iter().any(|n| key.eq_ignore_ascii_case(n))
}

/// Maps a global pixel coordinate into `SendInput`'s `0..=65535` absolute space
/// over the virtual desktop (`origin`, `size` from `SM_X/YVIRTUALSCREEN` and
/// `SM_CX/CYVIRTUALSCREEN`), aiming inside the target pixel.
pub fn absolute(point: f64, origin: i32, size: i32) -> Result<i32, String> {
    let pixel = point.floor() as i64 - origin as i64;
    if !(0 < size && size <= 65536 && 0 <= pixel && pixel < size as i64) {
        return Err("pointer outside the addressable Windows desktop".into());
    }
    Ok((((pixel as f64 + 0.5) * 65536.0 / size as f64) - 0.5).ceil() as i32)
}

/// Encodes `text` into UTF-16 code units.
pub fn utf16_units(text: &str) -> Vec<u16> {
    text.encode_utf16().collect()
}

/// One piece of typed text: a virtual key, or a UTF-16 unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Typed {
    Key(u16),
    Unit(u16),
}

fn for_each_typed(text: &str, mut f: impl FnMut(Typed)) {
    let mut buf = [0u16; 2];
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                chars.next_if_eq(&'\n');
                f(Typed::Key(VK_RETURN));
            }
            '\n' => f(Typed::Key(VK_RETURN)),
            '\t' => f(Typed::Key(VK_TAB)),
            _ => {
                for u in ch.encode_utf16(&mut buf) {
                    f(Typed::Unit(*u));
                }
            }
        }
    }
}

/// Typed text as Windows should receive it: line breaks as `VK_RETURN` (CRLF
/// collapses to one) and tabs as `VK_TAB`, since most controls ignore raw LF or
/// TAB Unicode packets; every other character becomes its UTF-16 units
/// (including surrogate pairs).
pub fn typed(text: &str) -> Vec<Typed> {
    let mut out = Vec::with_capacity(text.len());
    for_each_typed(text, |piece| out.push(piece));
    out
}

/// OS-neutral planned input event consumed by [`drive`] and [`records_with`].
#[derive(Debug, Clone, PartialEq)]
pub enum PlannedEvent {
    MouseMove {
        x: f64,
        y: f64,
    },
    MouseDown {
        button: MouseButton,
    },
    MouseUp {
        button: MouseButton,
    },
    /// Wheel lines, positive up and left.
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
    /// Text typed via `KEYEVENTF_UNICODE` (no clipboard, no layout dependence).
    Unicode {
        text: String,
    },
    Sleep {
        ms: u64,
    },
}

impl fmt::Display for PlannedEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let button_str = |b: &MouseButton| match b {
            MouseButton::Left => "left",
            MouseButton::Right => "right",
            MouseButton::Middle => "middle",
        };
        match self {
            PlannedEvent::MouseMove { x, y } => write!(f, "mouse_move {x:.1} {y:.1}"),
            PlannedEvent::MouseDown { button } => write!(f, "mouse_down {}", button_str(button)),
            PlannedEvent::MouseUp { button } => write!(f, "mouse_up {}", button_str(button)),
            PlannedEvent::Scroll { dx, dy } => write!(f, "scroll {dx} {dy}"),
            PlannedEvent::KeyDown { key } => write!(f, "key_down {key}"),
            PlannedEvent::KeyUp { key } => write!(f, "key_up {key}"),
            PlannedEvent::Unicode { text } => write!(f, "unicode {} chars", text.chars().count()),
            PlannedEvent::Sleep { ms } => write!(f, "sleep {ms}"),
        }
    }
}

/// Parses `mouse_left` / `mouse_right` / `mouse_middle` into [`MouseButton`].
pub fn mouse_button_from_key(key: &str) -> Option<MouseButton> {
    match key {
        "mouse_left" => Some(MouseButton::Left),
        "mouse_right" => Some(MouseButton::Right),
        "mouse_middle" => Some(MouseButton::Middle),
        _ => None,
    }
}

fn button_name(b: MouseButton) -> &'static str {
    match b {
        MouseButton::Left => "mouse_left",
        MouseButton::Right => "mouse_right",
        MouseButton::Middle => "mouse_middle",
    }
}

/// Tracks keys and mouse buttons held down by the agent across `SendInput`
/// batches so [`modifier_guard`] ignores them and failures/stops release them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Held {
    keys: Vec<String>,
    buttons: Vec<MouseButton>,
    pointer: Option<(f64, f64)>,
    pressed_at: Option<(f64, f64)>,
}

impl Held {
    /// Applies one event whose OS records were all accepted.
    pub fn apply(&mut self, e: &PlannedEvent) {
        match e {
            PlannedEvent::KeyDown { key } if !self.keys.contains(key) => {
                self.keys.push(key.clone())
            }
            PlannedEvent::KeyUp { key } => self.keys.retain(|k| k != key),
            PlannedEvent::MouseMove { x, y } => self.pointer = Some((*x, *y)),
            PlannedEvent::MouseDown { button } if !self.buttons.contains(button) => {
                if self.buttons.is_empty() {
                    self.pressed_at = self.pointer;
                }
                self.buttons.push(*button);
            }
            PlannedEvent::MouseUp { button } => {
                self.buttons.retain(|b| b != button);
                if self.buttons.is_empty() {
                    self.pressed_at = None;
                }
            }
            _ => {}
        }
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty() && self.buttons.is_empty()
    }

    pub fn keys(&self) -> &[String] {
        &self.keys
    }

    pub fn buttons(&self) -> &[MouseButton] {
        &self.buttons
    }

    /// Names of held keys followed by held mouse buttons.
    pub fn names(&self) -> Vec<String> {
        self.keys
            .iter()
            .cloned()
            .chain(self.buttons.iter().map(|b| button_name(*b).to_string()))
            .collect()
    }

    /// Events that release everything held: mouse buttons up first, then keys
    /// up in reverse press order.
    pub fn release_events(&self) -> Vec<PlannedEvent> {
        self.buttons
            .iter()
            .map(|b| PlannedEvent::MouseUp { button: *b })
            .chain(
                self.keys
                    .iter()
                    .rev()
                    .map(|k| PlannedEvent::KeyUp { key: k.clone() }),
            )
            .collect()
    }

    /// Events for an emergency stop: moves the pointer back to where a held
    /// button went down before releasing, so an interrupted drag does not drop
    /// or fire on the destination.
    pub fn let_go_events(&self) -> Vec<PlannedEvent> {
        let back = match self.pressed_at {
            Some((x, y)) if !self.buttons.is_empty() => Some(PlannedEvent::MouseMove { x, y }),
            _ => None,
        };
        back.into_iter().chain(self.release_events()).collect()
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.buttons.clear();
        self.pressed_at = None;
    }
}

/// Splits `Unicode` events into one character per `SendInput` call with
/// [`TYPE_GAP_MS`] pauses between characters. Returns `(paced_events, is_gap)`.
/// Surrogate pairs stay in one character event and `\r\n` collapses to `\n`.
pub fn pace_typing(events: &[PlannedEvent]) -> (Vec<PlannedEvent>, Vec<bool>) {
    let cap: usize = events
        .iter()
        .map(|e| match e {
            PlannedEvent::Unicode { text } => text.len().saturating_mul(2),
            _ => 1,
        })
        .sum();
    let mut out = Vec::with_capacity(cap);
    let mut gap = Vec::with_capacity(cap);
    for e in events {
        let PlannedEvent::Unicode { text } = e else {
            out.push(e.clone());
            gap.push(false);
            continue;
        };
        let mut chars = text.chars().peekable();
        let mut first = true;
        while let Some(mut ch) = chars.next() {
            if ch == '\r' && chars.next_if_eq(&'\n').is_some() {
                ch = '\n';
            }
            if !first {
                out.push(PlannedEvent::Sleep { ms: TYPE_GAP_MS });
                gap.push(true);
            }
            first = false;
            out.push(PlannedEvent::Unicode {
                text: ch.to_string(),
            });
            gap.push(false);
        }
    }
    (out, gap)
}

/// Start-key chords as sorted virtual-key lists: `win`, `win+s`, `ctrl+esc`.
const START_CHORDS: [&[u16]; 3] = [&[0x5B], &[0x53, 0x5B], &[0x1B, 0xA2]];

/// Returns `true` if `events` represents a single balanced Start-key chord
/// (`win`, `win+s`, or `ctrl+esc`) where every pressed key is also released.
pub fn is_start_key(events: &[PlannedEvent]) -> bool {
    let mut down = [0u16; 2];
    let mut up = [0u16; 2];
    let (mut down_len, mut up_len) = (0usize, 0usize);
    for e in events {
        let (buf, len, key) = match e {
            PlannedEvent::KeyDown { key } => (&mut down, &mut down_len, key),
            PlannedEvent::KeyUp { key } => (&mut up, &mut up_len, key),
            PlannedEvent::Sleep { .. } => continue,
            _ => return false,
        };
        if *len == 2 {
            return false;
        }
        match virtual_key(key) {
            Ok(Vk::Code(vk)) => {
                buf[*len] = vk;
                *len += 1;
            }
            _ => return false,
        }
    }
    if down_len != up_len {
        return false;
    }
    let down = &mut down[..down_len];
    let up = &mut up[..up_len];
    down.sort_unstable();
    up.sort_unstable();
    let down: &[u16] = down;
    let up: &[u16] = up;
    down == up && START_CHORDS.contains(&down)
}

/// Returns `true` if `events` contains only [`PlannedEvent::Sleep`] items.
pub fn only_pauses(events: &[PlannedEvent]) -> bool {
    events
        .iter()
        .all(|e| matches!(e, PlannedEvent::Sleep { .. }))
}

/// Returns `true` when `path` is Windows Start menu or Start search under
/// `Windows\SystemApps\<package>\(SearchHost|SearchApp|StartMenuExperienceHost).exe`.
pub fn is_start_image(path: &str) -> bool {
    let mut parts = path.rsplit(['\\', '/']);
    let (Some(name), Some(_package), Some(system_apps), Some(windows)) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    windows.eq_ignore_ascii_case("windows")
        && system_apps.eq_ignore_ascii_case("systemapps")
        && (name.eq_ignore_ascii_case("searchhost.exe")
            || name.eq_ignore_ascii_case("searchapp.exe")
            || name.eq_ignore_ascii_case("startmenuexperiencehost.exe"))
}

/// Per-character guard checked between typed characters in Drive mode.
///
/// Aborts typing immediately if user input hooks report new activity (or hook
/// loss via `u64::MAX`), if a user-held modifier appears, if the foreground
/// window leaves the bound target, or if another window comes to the front
/// (except Start/Search right after a Start-key line when enabled).
pub struct TypingWatch<'a> {
    pub user_input: &'a dyn Fn() -> u64,
    pub modifiers: &'a dyn Fn(&Held) -> Result<(), String>,
    pub front: &'a dyn Fn() -> isize,
    pub on_target: &'a dyn Fn(isize) -> bool,
    input_at_start: u64,
    window: Option<isize>,
    start_window: Option<&'a dyn Fn(isize) -> bool>,
}

impl<'a> TypingWatch<'a> {
    /// Captures the current user-input hook counter before a batch is sent.
    pub fn new(
        user_input: &'a dyn Fn() -> u64,
        modifiers: &'a dyn Fn(&Held) -> Result<(), String>,
        front: &'a dyn Fn() -> isize,
        on_target: &'a dyn Fn(isize) -> bool,
    ) -> Self {
        TypingWatch {
            user_input,
            modifiers,
            front,
            on_target,
            input_at_start: user_input(),
            window: None,
            start_window: None,
        }
    }

    /// Permits Start menu / Search windows to take focus while typing after a Start chord.
    pub fn after_start_key(mut self, is_start: &'a dyn Fn(isize) -> bool) -> Self {
        self.start_window = Some(is_start);
        self
    }

    /// Validates that typing may continue before the next character is sent.
    pub fn check(&mut self, held: &Held) -> Result<(), String> {
        let input = (self.user_input)();
        if input == u64::MAX {
            return Err("interrupted: the input hooks are lost".into());
        }
        if input != self.input_at_start {
            return Err("interrupted: user input while typing".into());
        }
        (self.modifiers)(held)?;
        let now = (self.front)();
        if !(self.on_target)(now) {
            return Err("off_target_window: the target app is no longer in front".into());
        }
        match self.window {
            None => self.window = Some(now),
            Some(w) if w != now => {
                if self.start_window.is_some_and(|is_start| is_start(now)) {
                    self.window = Some(now);
                    return Ok(());
                }
                return Err(
                    "off_target_window: another window came to the front while typing".into(),
                );
            }
            Some(_) => {}
        }
        Ok(())
    }
}

/// One synthesized `SendInput` record (or inter-batch sleep), before conversion
/// to Win32 `INPUT`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Record {
    Mouse {
        dx: i32,
        dy: i32,
        data: i32,
        flags: u32,
    },
    Key {
        vk: u16,
        scan: u16,
        flags: u32,
    },
    Sleep {
        ms: u64,
    },
}

fn buttons(b: MouseButton) -> (u32, u32) {
    match b {
        MouseButton::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        MouseButton::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
        MouseButton::Middle => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
    }
}

/// Refuses Drive-mode input while the user holds Shift, Ctrl, Alt, or Win,
/// ignoring side-specific modifier codes held by the agent (`agent_holds`).
pub fn modifier_guard(is_down: &dyn Fn(u16) -> bool, agent_holds: &[u16]) -> Result<(), String> {
    if MODIFIER_VKS
        .iter()
        .any(|vk| !agent_holds.contains(vk) && is_down(*vk))
    {
        return Err("bad_command: release Shift, Ctrl, Alt and Win before SkyStrike types".into());
    }
    Ok(())
}

/// Returns the virtual-key codes of the keys currently held by the agent.
pub fn held_vks(held: &Held) -> Vec<u16> {
    held.keys()
        .iter()
        .filter_map(|k| match virtual_key(k) {
            Ok(Vk::Code(vk)) => Some(vk),
            _ => None,
        })
        .collect()
}

/// Private-mode Drive guard: every pointer move, button press, or scroll must
/// land on the bound window (`on_target`), and key-down / Unicode typing may
/// only execute when `keys_on_target` is true. Releases are always permitted.
pub fn require_on_target(
    events: &[PlannedEvent],
    cursor: (f64, f64),
    on_target: &dyn Fn(f64, f64) -> bool,
    keys_on_target: bool,
) -> Result<(), String> {
    let mut at = cursor;
    for e in events {
        match e {
            PlannedEvent::MouseMove { x, y } => {
                at = (*x, *y);
                if !on_target(*x, *y) {
                    return Err("off_target_window".into());
                }
            }
            PlannedEvent::MouseDown { .. } | PlannedEvent::Scroll { .. }
                if !on_target(at.0, at.1) =>
            {
                return Err("off_target_window".into());
            }
            PlannedEvent::KeyDown { .. } | PlannedEvent::Unicode { .. } if !keys_on_target => {
                return Err("off_target_window: the target app is not in front".into());
            }
            _ => {}
        }
    }
    Ok(())
}

/// Executes `events` in `SendInput` batches split at sleeps, pacing Unicode
/// typing one character at a time. On partial `SendInput` failure (e.g. UIPI or
/// secure desktop) or typing interruption, releases all dangling and held inputs
/// before returning the error.
pub fn drive(
    events: &[PlannedEvent],
    screen: VirtualScreen,
    layout: &dyn Fn(char) -> Option<i16>,
    held: &mut Held,
    send: &mut dyn FnMut(&[Record]) -> usize,
    sleep: &mut dyn FnMut(u64),
    pause: &mut dyn FnMut(u64, &Held) -> Result<(), String>,
) -> Result<(), String> {
    let (paced, gaps) = pace_typing(events);
    let events = &paced[..];
    let mut all_records = Vec::with_capacity(events.len());
    let mut offsets = Vec::with_capacity(events.len() + 1);
    offsets.push(0);
    for e in events {
        push_event_records(e, screen, layout, &mut all_records)?;
        offsets.push(all_records.len());
    }
    let mut i = 0;
    while i < events.len() {
        if let PlannedEvent::Sleep { ms } = events[i] {
            if !gaps[i] {
                sleep(ms);
            } else if let Err(e) = pause(ms, held) {
                let release = release_records(held, screen, layout);
                held.clear();
                if !release.is_empty() {
                    send(&release);
                }
                return Err(e);
            }
            i += 1;
            continue;
        }
        let end = (i..events.len())
            .find(|&k| matches!(events[k], PlannedEvent::Sleep { .. }))
            .unwrap_or(events.len());
        let batch = &all_records[offsets[i]..offsets[end]];
        let sent = if batch.is_empty() {
            0
        } else {
            send(batch).min(batch.len())
        };
        let mut left = sent;
        let mut dangling = Vec::new();
        for k in i..end {
            let ev_records = &all_records[offsets[k]..offsets[k + 1]];
            let n = ev_records.len();
            if left >= n {
                held.apply(&events[k]);
                left -= n;
            } else {
                dangling = ups_for(&ev_records[..left]);
                break;
            }
        }
        if sent < batch.len() {
            let mut release = dangling;
            release.extend(release_records(held, screen, layout));
            held.clear();
            if !release.is_empty() {
                send(&release);
            }
            return Err(
                "input: SendInput was blocked part way (UIPI or a secure desktop); held keys released"
                    .into(),
            );
        }
        i = end;
    }
    Ok(())
}

/// Pins the keyboard layout handle (`HKL`) that held keys went down with so
/// key-up events use the same layout even if focus switches mid-hold.
#[derive(Debug, Default)]
pub struct HeldLayout<L>(Option<L>);

impl<L: Copy> HeldLayout<L> {
    /// Returns the held keys' layout while any keys are held, otherwise `front`.
    pub fn for_batch(&self, front: L) -> L {
        self.0.unwrap_or(front)
    }

    /// Updates the pinned layout after a batch based on whether keys remain held.
    pub fn after_batch(&mut self, held: &Held, used: L) {
        self.0 = (!held.is_empty()).then_some(used);
    }

    /// Returns and clears the layout to use when releasing all held keys.
    pub fn for_release(&mut self, front: L) -> L {
        self.0.take().unwrap_or(front)
    }
}

/// Synthesizes release records for everything in `held`.
pub fn release_records(
    held: &Held,
    screen: VirtualScreen,
    layout: &dyn Fn(char) -> Option<i16>,
) -> Vec<Record> {
    records_each(&held.release_events(), screen, layout)
}

/// Synthesizes emergency-stop release records: moves back to drag origin first
/// if a mouse button is held.
pub fn let_go_records(
    held: &Held,
    screen: VirtualScreen,
    layout: &dyn Fn(char) -> Option<i16>,
) -> Vec<Record> {
    records_each(&held.let_go_events(), screen, layout)
}

fn records_each(
    events: &[PlannedEvent],
    screen: VirtualScreen,
    layout: &dyn Fn(char) -> Option<i16>,
) -> Vec<Record> {
    let mut out = Vec::with_capacity(events.len());
    for e in events {
        let start = out.len();
        if push_event_records(e, screen, layout, &mut out).is_err() {
            out.truncate(start);
        }
    }
    out
}

/// Synthesizes key-up and mouse-button-up records for a partially sent prefix.
fn ups_for(prefix: &[Record]) -> Vec<Record> {
    let mut down: Vec<Record> = Vec::new();
    for r in prefix {
        match *r {
            Record::Key { vk, scan, flags } if flags & KEYEVENTF_KEYUP == 0 => {
                down.push(Record::Key { vk, scan, flags });
            }
            Record::Key { vk, scan, .. } => {
                down.retain(
                    |d| !matches!(*d, Record::Key { vk: v, scan: s, .. } if v == vk && s == scan),
                );
            }
            Record::Mouse { flags, .. } => {
                for (dn, up) in [
                    (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
                    (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
                    (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
                ] {
                    if flags & dn != 0 {
                        down.push(Record::Mouse {
                            dx: 0,
                            dy: 0,
                            data: 0,
                            flags: up,
                        });
                    }
                    if flags & up != 0 {
                        down.retain(|d| !matches!(*d, Record::Mouse { flags: f, .. } if f == up));
                    }
                }
            }
            Record::Sleep { .. } => {}
        }
    }
    down.into_iter()
        .rev()
        .map(|r| match r {
            Record::Key { vk, scan, flags } => Record::Key {
                vk,
                scan,
                flags: flags | KEYEVENTF_KEYUP,
            },
            other => other,
        })
        .collect()
}

/// Validates a `VkKeyScanExW` return value for `c`. Refuses keys absent from
/// the layout (`-1`) or requiring Shift/Ctrl/Alt modifiers (`shift & 0x07 != 0`).
pub fn layout_vk(c: char, scan: i16) -> Result<u16, String> {
    if scan == -1 {
        return Err(format!("key {c:?} is not on the target's keyboard layout"));
    }
    let [vk, shift] = (scan as u16).to_le_bytes();
    if shift & 0x07 != 0 {
        return Err(format!(
            "key {c:?} needs a modifier on the target's keyboard layout; use type \"{c}\""
        ));
    }
    Ok(u16::from(vk))
}

/// Converts planned events into [`Record`]s without a layout resolver (refuses
/// layout-dependent punctuation keys).
pub fn records(events: &[PlannedEvent], screen: VirtualScreen) -> Result<Vec<Record>, String> {
    records_with(events, screen, &|_| None)
}

/// Converts planned events into [`Record`]s using `layout` to resolve
/// layout-dependent punctuation keys via `VkKeyScanExW`-style lookups.
pub fn records_with(
    events: &[PlannedEvent],
    screen: VirtualScreen,
    layout: &dyn Fn(char) -> Option<i16>,
) -> Result<Vec<Record>, String> {
    let mut out = Vec::with_capacity(events.len());
    for e in events {
        push_event_records(e, screen, layout, &mut out)?;
    }
    Ok(out)
}

fn push_event_records(
    e: &PlannedEvent,
    screen: VirtualScreen,
    layout: &dyn Fn(char) -> Option<i16>,
    out: &mut Vec<Record>,
) -> Result<(), String> {
    match e {
        PlannedEvent::MouseMove { x, y } => out.push(Record::Mouse {
            dx: absolute(*x, screen[0], screen[2])?,
            dy: absolute(*y, screen[1], screen[3])?,
            data: 0,
            flags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        }),
        PlannedEvent::MouseDown { button } => out.push(Record::Mouse {
            dx: 0,
            dy: 0,
            data: 0,
            flags: buttons(*button).0,
        }),
        PlannedEvent::MouseUp { button } => out.push(Record::Mouse {
            dx: 0,
            dy: 0,
            data: 0,
            flags: buttons(*button).1,
        }),
        PlannedEvent::Scroll { dx, dy } => {
            // Lines are positive up or left; Win32 wheel deltas are positive up or right.
            let (Some(up), Some(left)) = (wheel_units(*dy), wheel_units(*dx)) else {
                return Err("scroll distance exceeds the Windows wheel range".into());
            };
            for (flags, data) in [
                (MOUSEEVENTF_WHEEL, i32::from(up)),
                (MOUSEEVENTF_HWHEEL, -i32::from(left)),
            ] {
                if data != 0 {
                    out.push(Record::Mouse {
                        dx: 0,
                        dy: 0,
                        data,
                        flags,
                    });
                }
            }
        }
        PlannedEvent::KeyDown { key } | PlannedEvent::KeyUp { key } => {
            let vk = match virtual_key(key)? {
                Vk::Code(vk) => vk,
                Vk::NeedsLayout(c) => match layout(c) {
                    Some(scan) => layout_vk(c, scan)?,
                    None => {
                        return Err(format!("key {c:?} needs the target's keyboard layout"));
                    }
                },
            };
            let mut flags = if is_extended(key) {
                KEYEVENTF_EXTENDEDKEY
            } else {
                0
            };
            if matches!(e, PlannedEvent::KeyUp { .. }) {
                flags |= KEYEVENTF_KEYUP;
            }
            out.push(Record::Key { vk, scan: 0, flags });
        }
        PlannedEvent::Unicode { text } => {
            out.reserve(text.len().saturating_mul(2));
            for_each_typed(text, |piece| {
                let (vk, scan, flags) = match piece {
                    Typed::Key(vk) => (vk, 0, 0),
                    Typed::Unit(unit) => (0, unit, KEYEVENTF_UNICODE),
                };
                out.push(Record::Key { vk, scan, flags });
                out.push(Record::Key {
                    vk,
                    scan,
                    flags: flags | KEYEVENTF_KEYUP,
                });
            });
        }
        PlannedEvent::Sleep { ms } => out.push(Record::Sleep { ms: *ms }),
    }
    Ok(())
}

/// Builds a hardware scan-code keyboard [`Record`] (`KEYEVENTF_SCANCODE`).
pub fn scancode_record(scan: u16, extended: bool, key_up: bool) -> Record {
    let mut flags = KEYEVENTF_SCANCODE;
    if extended {
        flags |= KEYEVENTF_EXTENDEDKEY;
    }
    if key_up {
        flags |= KEYEVENTF_KEYUP;
    }
    Record::Key { vk: 0, scan, flags }
}

/// Builds a `[down, up]` scan-code record pair for hardware scan code `scan`.
pub fn scancode_press_records(scan: u16, extended: bool) -> [Record; 2] {
    [
        scancode_record(scan, extended, false),
        scancode_record(scan, extended, true),
    ]
}

/// Populates `scan` on a virtual-key [`Record::Key`] using `map_vk_to_scan`
/// while leaving `KEYEVENTF_UNICODE`, `KEYEVENTF_SCANCODE`, mouse, and sleep
/// records untouched.
pub fn attach_scancode(record: Record, map_vk_to_scan: &dyn Fn(u16) -> u16) -> Record {
    match record {
        Record::Key { vk, scan, flags }
            if vk != 0 && flags & (KEYEVENTF_UNICODE | KEYEVENTF_SCANCODE) == 0 =>
        {
            Record::Key {
                vk,
                scan: if scan == 0 { map_vk_to_scan(vk) } else { scan },
                flags,
            }
        }
        other => other,
    }
}

/// Parses a `+`-separated key chord (e.g. `"ctrl+shift+del"`, `"ctrl++"`)
/// into canonical Freefall key tokens suitable for [`virtual_key`].
pub fn parse_combo_tokens(combo: &str) -> Result<Vec<String>, String> {
    let normalized = normalize_combo(combo).map_err(|e| e.to_string())?;
    Ok(normalized.split('+').map(normalize_key_alias).collect())
}

/// Converts a coordinate/keyboard [`ActionCommand`] into [`PlannedEvent`]s for
/// Drive-mode [`records_with`] or [`drive`].
pub fn action_to_planned_events(cmd: &ActionCommand) -> Result<Vec<PlannedEvent>, String> {
    let click_seq = |x: i32, y: i32, button: MouseButton, count: u8| -> Vec<PlannedEvent> {
        let mut out = Vec::with_capacity(1 + usize::from(count) * 2);
        out.push(PlannedEvent::MouseMove {
            x: f64::from(x),
            y: f64::from(y),
        });
        for _ in 0..count {
            out.push(PlannedEvent::MouseDown { button });
            out.push(PlannedEvent::MouseUp { button });
        }
        out
    };

    match cmd {
        ActionCommand::Click {
            x,
            y,
            button,
            count,
        } => Ok(click_seq(*x, *y, *button, *count)),
        ActionCommand::DoubleClick { x, y } => Ok(click_seq(*x, *y, MouseButton::Left, 2)),
        ActionCommand::RightClick { x, y } => Ok(click_seq(*x, *y, MouseButton::Right, 1)),
        ActionCommand::Drag { x1, y1, x2, y2 } => Ok(vec![
            PlannedEvent::MouseMove {
                x: f64::from(*x1),
                y: f64::from(*y1),
            },
            PlannedEvent::MouseDown {
                button: MouseButton::Left,
            },
            PlannedEvent::MouseMove {
                x: f64::from(*x2),
                y: f64::from(*y2),
            },
            PlannedEvent::MouseUp {
                button: MouseButton::Left,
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
                button: MouseButton::Left,
            });
            for &(px, py) in &points[1..] {
                events.push(PlannedEvent::MouseMove {
                    x: f64::from(px),
                    y: f64::from(py),
                });
            }
            events.push(PlannedEvent::MouseUp {
                button: MouseButton::Left,
            });
            Ok(events)
        }
        ActionCommand::Move { x, y } => Ok(vec![PlannedEvent::MouseMove {
            x: f64::from(*x),
            y: f64::from(*y),
        }]),
        ActionCommand::Scroll { x, y, dx, dy } => {
            if x.is_some() != y.is_some() {
                return Err("incomplete scroll coordinates".into());
            }
            let mut out = Vec::new();
            if let (Some(px), Some(py)) = (*x, *y) {
                out.push(PlannedEvent::MouseMove {
                    x: f64::from(px),
                    y: f64::from(py),
                });
            }
            out.push(PlannedEvent::Scroll {
                dx: scroll_lines(i64::from(*dx)),
                dy: scroll_lines(i64::from(*dy)),
            });
            Ok(out)
        }
        ActionCommand::Type { text } => Ok(vec![PlannedEvent::Unicode { text: text.clone() }]),
        ActionCommand::Press { combo } => {
            let tokens = parse_combo_tokens(combo)?;
            Ok(tokens
                .iter()
                .map(|k| PlannedEvent::KeyDown { key: k.clone() })
                .chain(
                    tokens
                        .iter()
                        .rev()
                        .map(|k| PlannedEvent::KeyUp { key: k.clone() }),
                )
                .collect())
        }
        ActionCommand::ToggleMute => Ok(vec![
            PlannedEvent::KeyDown { key: "mute".into() },
            PlannedEvent::KeyUp { key: "mute".into() },
        ]),
        ActionCommand::WindowSnap { direction } => {
            let dir = match direction {
                SnapDirection::Left => "left",
                SnapDirection::Right => "right",
                SnapDirection::Maximize => "up",
                SnapDirection::Minimize => "down",
            };
            Ok(vec![
                PlannedEvent::KeyDown { key: "cmd".into() },
                PlannedEvent::KeyDown { key: dir.into() },
                PlannedEvent::KeyUp { key: dir.into() },
                PlannedEvent::KeyUp { key: "cmd".into() },
            ])
        }
        ActionCommand::Wait { ms } => Ok(vec![PlannedEvent::Sleep { ms: *ms }]),
        other => Err(format!(
            "ActionCommand is not a Drive SendInput sequence: {other:?}"
        )),
    }
}

/// Maps a virtual-key code to its hardware scan code via `MapVirtualKeyW`.
#[cfg(windows)]
pub fn vk_to_scancode(vk: u16) -> u16 {
    use windows::Win32::UI::Input::KeyboardAndMouse::{MAPVK_VK_TO_VSC, MapVirtualKeyW};
    // SAFETY: pure Win32 mapping lookup with no pointers.
    unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC) as u16 }
}

/// Converts a synthesized [`Record`] into a Win32 `INPUT` struct tagged with
/// [`EXTRA_INFO`]. Returns `None` for [`Record::Sleep`].
#[cfg(windows)]
pub fn record_to_win32_input(
    record: &Record,
) -> Option<windows::Win32::UI::Input::KeyboardAndMouse::INPUT> {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBD_EVENT_FLAGS, KEYBDINPUT,
        MOUSE_EVENT_FLAGS, MOUSEINPUT, VIRTUAL_KEY,
    };
    Some(match *record {
        Record::Mouse {
            dx,
            dy,
            data,
            flags,
        } => INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx,
                    dy,
                    mouseData: data as u32,
                    dwFlags: MOUSE_EVENT_FLAGS(flags),
                    time: 0,
                    dwExtraInfo: EXTRA_INFO,
                },
            },
        },
        Record::Key { vk, scan, flags } => INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: VIRTUAL_KEY(vk),
                    wScan: scan,
                    dwFlags: KEYBD_EVENT_FLAGS(flags),
                    time: 0,
                    dwExtraInfo: EXTRA_INFO,
                },
            },
        },
        Record::Sleep { .. } => return None,
    })
}

/// Sends a slice of [`Record`]s via `SendInput`, returning how many records
/// Windows accepted. Non-OS records (such as pure sleeps) count as accepted.
#[cfg(windows)]
pub fn send_input_records(records: &[Record]) -> usize {
    use windows::Win32::UI::Input::KeyboardAndMouse::{INPUT, SendInput};
    let mut inputs = Vec::with_capacity(records.len());
    inputs.extend(records.iter().filter_map(record_to_win32_input));
    if inputs.is_empty() {
        return records.len();
    }
    // SAFETY: `inputs` is a valid, contiguous slice of initialized `INPUT` structs.
    unsafe { SendInput(&inputs, size_of::<INPUT>() as i32) as usize }
}

/// Queries the current virtual desktop bounds and the foreground thread's
/// keyboard layout (`HKL`).
#[cfg(windows)]
pub fn foreground_screen_and_layout() -> (
    VirtualScreen,
    windows::Win32::UI::Input::KeyboardAndMouse::HKL,
) {
    use windows::Win32::UI::Input::KeyboardAndMouse::GetKeyboardLayout;
    use windows::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetSystemMetrics, GetWindowThreadProcessId, SM_CXVIRTUALSCREEN,
        SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
    };
    // SAFETY: plain Win32 read-only queries with no borrowed buffers.
    unsafe {
        let screen = [
            GetSystemMetrics(SM_XVIRTUALSCREEN),
            GetSystemMetrics(SM_YVIRTUALSCREEN),
            GetSystemMetrics(SM_CXVIRTUALSCREEN),
            GetSystemMetrics(SM_CYVIRTUALSCREEN),
        ];
        let thread = GetWindowThreadProcessId(GetForegroundWindow(), None);
        (screen, GetKeyboardLayout(thread))
    }
}

/// Looks up a single-UTF-16-unit character on `layout` using `VkKeyScanExW`.
/// Returns `None` for non-BMP characters (which require `KEYEVENTF_UNICODE`).
#[cfg(windows)]
pub fn vk_key_scan_ex(
    c: char,
    layout: windows::Win32::UI::Input::KeyboardAndMouse::HKL,
) -> Option<i16> {
    use windows::Win32::UI::Input::KeyboardAndMouse::VkKeyScanExW;
    let mut units = [0u16; 2];
    (c.encode_utf16(&mut units).len() == 1).then(|| {
        // SAFETY: `VkKeyScanExW` performs a read-only lookup against `layout`.
        unsafe { VkKeyScanExW(units[0], layout) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use skystrike_core::parser::MAX_TYPE_CHARS;

    const SCREEN: VirtualScreen = [0, 0, 1920, 1080];

    fn no_layout(_: char) -> Option<i16> {
        None
    }

    #[test]
    fn named_letters_function_and_layout_keys() {
        assert_eq!(virtual_key("return").unwrap(), Vk::Code(0x0D));
        assert_eq!(virtual_key("cmd").unwrap(), Vk::Code(0x5B));
        assert_eq!(virtual_key("rightwin").unwrap(), Vk::Code(0x5C));
        assert_eq!(virtual_key("rightctrl").unwrap(), Vk::Code(0xA3));
        assert_eq!(virtual_key("rightalt").unwrap(), Vk::Code(0xA5));
        assert!(is_extended("rightwin") && is_extended("rightctrl") && is_extended("rightalt"));
        assert_eq!(virtual_key("a").unwrap(), Vk::Code(0x41));
        assert_eq!(virtual_key("7").unwrap(), Vk::Code(0x37));
        assert_eq!(virtual_key("F12").unwrap(), Vk::Code(0x7B));
        assert_eq!(virtual_key(";").unwrap(), Vk::NeedsLayout(';'));
        assert!(virtual_key("f13").is_err());
        assert!(virtual_key("hyper").is_err());
        assert!(is_extended("left") && !is_extended("a"));
        for k in EXTENDED {
            let Vk::Code(vk) = virtual_key(k).unwrap() else {
                panic!("{k}")
            };
            assert!(EXTENDED_VKS.contains(&vk), "{k} {vk:#x}");
        }
    }

    #[test]
    fn absolute_mapping_hits_the_pixel_and_refuses_outside() {
        assert_eq!(absolute(0.0, 0, 1920).unwrap(), 17);
        assert_eq!(absolute(1919.9, 0, 1920).unwrap(), 65519);
        assert_eq!(absolute(-1920.0, -1920, 3840).unwrap(), 9);
        assert!(absolute(1920.0, 0, 1920).is_err());
        assert!(absolute(-1.0, 0, 1920).is_err());
        assert!(absolute(0.0, 0, 70000).is_err());
    }

    #[test]
    fn records_for_a_click_a_combo_text_and_scroll() {
        let ev = |e| vec![e];
        let r = records(&ev(PlannedEvent::MouseMove { x: 960.0, y: 540.0 }), SCREEN).unwrap();
        assert_eq!(
            r,
            vec![Record::Mouse {
                dx: 32785,
                dy: 32798,
                data: 0,
                flags: 0xC001
            }]
        );
        let r = records(
            &[
                PlannedEvent::KeyDown {
                    key: "control".into(),
                },
                PlannedEvent::KeyUp {
                    key: "right".into(),
                },
            ],
            SCREEN,
        )
        .unwrap();
        assert_eq!(
            r,
            vec![
                Record::Key {
                    vk: 0xA2,
                    scan: 0,
                    flags: 0
                },
                Record::Key {
                    vk: 0x27,
                    scan: 0,
                    flags: 3
                }
            ]
        );
        let r = records(
            &ev(PlannedEvent::Unicode {
                text: "é😀".into()
            }),
            SCREEN,
        )
        .unwrap();
        assert_eq!(
            r.len(),
            6,
            "one BMP unit plus a surrogate pair, down and up each"
        );
        // Lines, positive up and left: 2 lines down, 1 line right.
        let r = records(&ev(PlannedEvent::Scroll { dx: -1, dy: -2 }), SCREEN).unwrap();
        assert_eq!(
            r,
            vec![
                Record::Mouse {
                    dx: 0,
                    dy: 0,
                    data: -80,
                    flags: MOUSEEVENTF_WHEEL
                },
                Record::Mouse {
                    dx: 0,
                    dy: 0,
                    data: 40,
                    flags: MOUSEEVENTF_HWHEEL
                },
            ]
        );
        assert!(records(&ev(PlannedEvent::Scroll { dx: 0, dy: 820 }), SCREEN).is_err());
        for (dx, dy) in [
            (i64::MAX, 0),
            (0, i64::MIN),
            (i64::MIN, i64::MIN),
            (i64::MAX / 100, 1),
        ] {
            assert!(
                records(&ev(PlannedEvent::Scroll { dx, dy }), SCREEN).is_err(),
                "{dx} {dy}"
            );
        }
        assert_eq!(
            records(&ev(PlannedEvent::Scroll { dx: 0, dy: 819 }), SCREEN)
                .unwrap()
                .len(),
            1
        );
        assert!(records(&ev(PlannedEvent::KeyDown { key: ";".into() }), SCREEN).is_err());
    }

    #[test]
    fn scroll_commands_scroll_the_pixels_asked_the_way_asked() {
        let wheel = |dx: i32, dy: i32| -> Vec<(u32, i32)> {
            let planned = action_to_planned_events(&ActionCommand::Scroll {
                x: Some(10),
                y: Some(10),
                dx,
                dy,
            })
            .unwrap();
            records(&planned, SCREEN)
                .unwrap()
                .into_iter()
                .filter_map(|r| match r {
                    Record::Mouse { data, flags, .. }
                        if flags & (MOUSEEVENTF_WHEEL | MOUSEEVENTF_HWHEEL) != 0 =>
                    {
                        Some((flags, data))
                    }
                    _ => None,
                })
                .collect()
        };
        assert_eq!(wheel(0, 360), [(MOUSEEVENTF_WHEEL, -360)]);
        assert_eq!(wheel(0, -360), [(MOUSEEVENTF_WHEEL, 360)]);
        assert_eq!(wheel(0, 120), [(MOUSEEVENTF_WHEEL, -(WHEEL_DELTA as i32))]);
        assert_eq!(wheel(0, 918), [(MOUSEEVENTF_WHEEL, -920)]);
        assert_eq!(wheel(0, 3), [(MOUSEEVENTF_WHEEL, -40)]);
        assert_eq!(wheel(0, -59), [(MOUSEEVENTF_WHEEL, 40)]);
        assert_eq!(wheel(120, 0), [(MOUSEEVENTF_HWHEEL, 120)]);
        assert_eq!(wheel(-120, 0), [(MOUSEEVENTF_HWHEEL, -120)]);
        assert_eq!(
            wheel(80, -120),
            [(MOUSEEVENTF_WHEEL, 120), (MOUSEEVENTF_HWHEEL, 80)]
        );
        assert_eq!(wheel(0, 32760), [(MOUSEEVENTF_WHEEL, -32_760)]);
        let too_far = action_to_planned_events(&ActionCommand::Scroll {
            x: Some(10),
            y: Some(10),
            dx: 0,
            dy: 32800,
        })
        .unwrap();
        assert!(records(&too_far, SCREEN).is_err());
    }

    #[test]
    fn layout_keys_resolve_without_extra_modifiers() {
        assert_eq!(layout_vk(';', 0x00BA).unwrap(), 0xBA);
        assert!(layout_vk(':', 0x01BA).is_err());
        assert!(layout_vk('@', 0x0632).is_err(), "AltGr (ctrl+alt) refused");
        assert!(layout_vk('§', -1).is_err());
        let us = |c: char| Some(if c == ';' { 0x00BA } else { 0x01BA });
        let r = records_with(&[PlannedEvent::KeyDown { key: ";".into() }], SCREEN, &us).unwrap();
        assert_eq!(
            r,
            vec![Record::Key {
                vk: 0xBA,
                scan: 0,
                flags: 0
            }]
        );
        assert!(records_with(&[PlannedEvent::KeyDown { key: ":".into() }], SCREEN, &us).is_err());
    }

    #[test]
    fn modifier_guard_refuses_while_the_user_holds_one() {
        assert!(modifier_guard(&|_| false, &[]).is_ok());
        assert!(
            modifier_guard(&|vk| vk == 0xA2, &[]).is_err(),
            "left ctrl held"
        );
        assert!(
            modifier_guard(&|vk| vk == 0xA3, &[]).is_err(),
            "right ctrl held"
        );
        assert!(
            modifier_guard(&|vk| vk == 0x5C, &[]).is_err(),
            "right win held"
        );
        assert!(
            modifier_guard(&|vk| vk == 0x41, &[]).is_ok(),
            "a letter is not a modifier"
        );
        assert_eq!(EXTRA_INFO, crate::hooks::SKYSTRIKE_EXTRA_INFO);
    }

    #[test]
    fn keys_the_agent_holds_are_left_out_of_the_guard() {
        let mut held = Held::default();
        held.apply(&PlannedEvent::KeyDown {
            key: "control".into(),
        });
        let agent = held_vks(&held);
        assert_eq!(agent, vec![0xA2]);
        let left_ctrl_down = |vk: u16| vk == 0xA2;
        assert!(
            modifier_guard(&left_ctrl_down, &agent).is_ok(),
            "the agent's own hold does not block it"
        );
        assert!(modifier_guard(&|vk| vk == 0xA2 || vk == 0xA3, &agent).is_err());
        assert!(modifier_guard(&|vk| vk == 0xA2 || vk == 0xA0, &agent).is_err());
    }

    #[test]
    fn a_held_punctuation_key_goes_up_as_it_went_down_only_with_the_same_layout() {
        let us = |c: char| (c == ';').then_some(0x00BA);
        let other = |c: char| (c == ';').then_some(0x005A);
        let shifted = |c: char| (c == ';').then_some(0x01BC);
        let mut held = Held::default();
        let mut down = Vec::new();
        drive(
            &[PlannedEvent::KeyDown { key: ";".into() }],
            SCREEN,
            &us,
            &mut held,
            &mut |b| {
                down.extend_from_slice(b);
                b.len()
            },
            &mut |_| {},
            &mut |_, _| Ok(()),
        )
        .unwrap();
        let vk = |r: &[Record]| match r {
            [Record::Key { vk, .. }] => Some(*vk),
            _ => None,
        };
        assert_eq!(vk(&down), Some(0xBA));
        assert_eq!(vk(&release_records(&held, SCREEN, &us)), Some(0xBA));
        assert_eq!(
            vk(&release_records(&held, SCREEN, &other)),
            Some(0x5A),
            "another key goes up"
        );
        assert!(
            release_records(&held, SCREEN, &shifted).is_empty(),
            "no key goes up"
        );
    }

    fn layout_of(id: u8) -> impl Fn(char) -> Option<i16> {
        move |c| (c == ';').then_some(if id == 1 { 0x00BA } else { 0x005A })
    }

    fn batch(
        events: &[PlannedEvent],
        front: u8,
        held: &mut Held,
        pin: &mut HeldLayout<u8>,
    ) -> Vec<Record> {
        let layout = pin.for_batch(front);
        let mut sent = Vec::new();
        drive(
            events,
            SCREEN,
            &layout_of(layout),
            held,
            &mut |b| {
                sent.extend_from_slice(b);
                b.len()
            },
            &mut |_| {},
            &mut |_, _| Ok(()),
        )
        .unwrap();
        pin.after_batch(held, layout);
        sent
    }

    #[test]
    fn held_keys_go_up_with_the_layout_they_went_down_with() {
        let vk = |r: &[Record]| match r {
            [Record::Key { vk, .. }] => Some(*vk),
            _ => None,
        };
        let (mut held, mut pin) = (Held::default(), HeldLayout::default());
        let down = batch(
            &[PlannedEvent::KeyDown { key: ";".into() }],
            1,
            &mut held,
            &mut pin,
        );
        assert_eq!(vk(&down), Some(0xBA));
        let up = batch(
            &[PlannedEvent::KeyUp { key: ";".into() }],
            2,
            &mut held,
            &mut pin,
        );
        assert_eq!(vk(&up), Some(0xBA), "the key that went down goes up");
        assert!(held.is_empty());
        let press = batch(
            &[PlannedEvent::KeyDown { key: ";".into() }],
            2,
            &mut held,
            &mut pin,
        );
        assert_eq!(vk(&press), Some(0x5A));

        let layout = pin.for_release(1);
        assert_eq!(
            vk(&release_records(&held, SCREEN, &layout_of(layout))),
            Some(0x5A)
        );
        held.clear();
        assert_eq!(pin.for_batch(1), 1, "forgotten after the release");
    }

    #[test]
    fn drive_tracks_holds_and_sleeps_between_batches() {
        let mut held = Held::default();
        let mut sent: Vec<Vec<Record>> = Vec::new();
        let mut slept = Vec::new();
        let events = [
            PlannedEvent::KeyDown {
                key: "control".into(),
            },
            PlannedEvent::Sleep { ms: 5 },
            PlannedEvent::MouseMove { x: 10.0, y: 10.0 },
            PlannedEvent::MouseDown {
                button: MouseButton::Left,
            },
        ];
        drive(
            &events,
            SCREEN,
            &no_layout,
            &mut held,
            &mut |b| {
                sent.push(b.to_vec());
                b.len()
            },
            &mut |ms| slept.push(ms),
            &mut |_, _| panic!("no typed text, so no typing pause"),
        )
        .unwrap();
        assert_eq!(sent.len(), 2, "split at the sleep");
        assert_eq!(slept, vec![5]);
        assert_eq!(held.names(), ["control", "mouse_left"]);
        let release = release_records(&held, SCREEN, &no_layout);
        assert_eq!(
            release,
            vec![
                Record::Mouse {
                    dx: 0,
                    dy: 0,
                    data: 0,
                    flags: MOUSEEVENTF_LEFTUP
                },
                Record::Key {
                    vk: 0xA2,
                    scan: 0,
                    flags: KEYEVENTF_KEYUP
                },
            ]
        );
        let let_go = let_go_records(&held, SCREEN, &no_layout);
        assert_eq!(
            let_go.len(),
            3,
            "move back to press point, button up, key up"
        );
    }

    #[test]
    fn typing_is_split_into_one_character_per_event() {
        let events = [
            PlannedEvent::KeyDown {
                key: "shift".into(),
            },
            PlannedEvent::Unicode {
                text: "a😀\r\nb".into(),
            },
            PlannedEvent::Unicode {
                text: String::new(),
            },
            PlannedEvent::Sleep { ms: 5 },
        ];
        let gap = PlannedEvent::Sleep { ms: TYPE_GAP_MS };
        let ch = |s: &str| PlannedEvent::Unicode { text: s.into() };
        let (paced, gaps) = pace_typing(&events);
        assert_eq!(
            gaps,
            [false, false, true, false, true, false, true, false, false],
            "only the pauses between characters are typing pauses, not the plan's own sleep"
        );
        assert_eq!(
            paced,
            vec![
                PlannedEvent::KeyDown {
                    key: "shift".into()
                },
                ch("a"),
                gap.clone(),
                ch("😀"),
                gap.clone(),
                ch("\n"),
                gap.clone(),
                ch("b"),
                PlannedEvent::Sleep { ms: 5 },
            ]
        );
    }

    #[test]
    fn drive_types_one_character_per_sendinput_call() {
        let mut held = Held::default();
        let mut sent: Vec<Vec<Record>> = Vec::new();
        let mut paused = Vec::new();
        drive(
            &[PlannedEvent::Unicode {
                text: "hi😀\r\n".into(),
            }],
            SCREEN,
            &no_layout,
            &mut held,
            &mut |b| {
                sent.push(b.to_vec());
                b.len()
            },
            &mut |_| panic!("typing pauses go through pause"),
            &mut |ms, _| {
                paused.push(ms);
                Ok(())
            },
        )
        .unwrap();
        let sizes: Vec<usize> = sent.iter().map(Vec::len).collect();
        assert_eq!(
            sizes,
            vec![2, 2, 4, 2],
            "h, i, the surrogate pair, one Return"
        );
        assert_eq!(paused, vec![TYPE_GAP_MS; 3]);
        assert_eq!(
            sent[3],
            vec![
                Record::Key {
                    vk: VK_RETURN,
                    scan: 0,
                    flags: 0
                },
                Record::Key {
                    vk: VK_RETURN,
                    scan: 0,
                    flags: KEYEVENTF_KEYUP
                },
            ]
        );
        assert!(held.is_empty());
    }

    #[test]
    fn a_stop_mid_line_ends_typing_within_one_pause_and_releases_held_keys() {
        let mut held = Held::default();
        let mut sent: Vec<Vec<Record>> = Vec::new();
        let stop = std::cell::Cell::new(false);
        let mut pauses = 0;
        let r = drive(
            &[
                PlannedEvent::KeyDown {
                    key: "shift".into(),
                },
                PlannedEvent::Unicode {
                    text: "abcdef".into(),
                },
            ],
            SCREEN,
            &no_layout,
            &mut held,
            &mut |b| {
                sent.push(b.to_vec());
                if sent.len() == 2 {
                    stop.set(true);
                }
                b.len()
            },
            &mut |_| {},
            &mut |_, h| {
                pauses += 1;
                assert_eq!(h.names(), ["shift"]);
                if stop.get() {
                    Err("interrupted: user input while typing".into())
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(r.unwrap_err(), "interrupted: user input while typing");
        assert_eq!(pauses, 2);
        assert_eq!(sent.len(), 3);
        assert_eq!(
            sent[2],
            vec![Record::Key {
                vk: 0xA0,
                scan: 0,
                flags: KEYEVENTF_KEYUP
            }]
        );
        assert!(held.is_empty());
    }

    #[test]
    fn typing_watch_stops_on_input_modifiers_hooks_lost_and_window_changes() {
        use std::cell::Cell;
        let input = Cell::new(7u64);
        let modifier_down = Cell::new(false);
        let front = Cell::new(100isize);
        let target_windows = [100isize, 101];
        let user_input = || input.get();
        let modifiers = |_: &Held| {
            if modifier_down.get() {
                Err("bad_command: release Shift".to_string())
            } else {
                Ok(())
            }
        };
        let front_now = || front.get();
        let on_target = |w: isize| target_windows.contains(&w);
        let held = Held::default();
        let reset = || {
            input.set(7);
            modifier_down.set(false);
            front.set(100);
        };
        let watch = || TypingWatch::new(&user_input, &modifiers, &front_now, &on_target);

        let mut w = watch();
        assert!(w.check(&held).is_ok());
        assert!(w.check(&held).is_ok(), "nothing changed");
        input.set(8);
        assert!(w.check(&held).unwrap_err().starts_with("interrupted"));

        reset();
        let mut w = watch();
        input.set(u64::MAX);
        assert!(w.check(&held).unwrap_err().contains("hooks are lost"));

        reset();
        let mut w = watch();
        assert!(w.check(&held).is_ok());
        modifier_down.set(true);
        assert!(w.check(&held).unwrap_err().contains("Shift"));

        reset();
        let mut w = watch();
        assert!(w.check(&held).is_ok());
        front.set(200);
        assert!(w.check(&held).unwrap_err().contains("no longer in front"));

        reset();
        let mut w = watch();
        assert!(w.check(&held).is_ok());
        front.set(101);
        assert!(w.check(&held).unwrap_err().contains("another window"));
    }

    fn key(down: bool, k: &str) -> PlannedEvent {
        if down {
            PlannedEvent::KeyDown { key: k.into() }
        } else {
            PlannedEvent::KeyUp { key: k.into() }
        }
    }

    #[test]
    fn start_key_lines_are_win_win_s_and_ctrl_esc_only() {
        let press = |keys: &[&str]| -> Vec<PlannedEvent> {
            let mut out: Vec<PlannedEvent> = keys.iter().map(|k| key(true, k)).collect();
            out.push(PlannedEvent::Sleep { ms: 10 });
            out.extend(keys.iter().rev().map(|k| key(false, k)));
            out
        };
        assert!(is_start_key(&press(&["cmd"])));
        assert!(is_start_key(&press(&["win"])));
        assert!(is_start_key(&press(&["cmd", "s"])));
        assert!(is_start_key(&press(&["control", "escape"])));
        assert!(is_start_key(&press(&["ctrl", "esc"])));
        for other in [
            &["cmd", "r"][..],
            &["cmd", "e"],
            &["return"],
            &["s"],
            &["escape"],
            &["control", "s"],
        ] {
            assert!(!is_start_key(&press(other)), "{other:?} is no Start key");
        }
        assert!(!is_start_key(&[key(true, "cmd")]));
        let mut typed = press(&["cmd"]);
        typed.push(PlannedEvent::Unicode {
            text: "Notepad".into(),
        });
        assert!(!is_start_key(&typed));
        let mut clicked = vec![PlannedEvent::MouseMove { x: 1.0, y: 1.0 }];
        clicked.extend(press(&["cmd"]));
        assert!(!is_start_key(&clicked));
        assert!(!is_start_key(&[]));
        assert!(!is_start_key(&[PlannedEvent::Sleep { ms: 600 }]));
        assert!(only_pauses(&[PlannedEvent::Sleep { ms: 600 }]));
        assert!(!only_pauses(&press(&["cmd"])));
    }

    #[test]
    fn start_windows_are_searchhost_start_menu_and_searchapp() {
        assert!(is_start_image(
            r"C:\Windows\SystemApps\MicrosoftWindows.Client.CBS_cw5n1h2txyewy\SearchHost.exe"
        ));
        assert!(is_start_image(
            r"C:\Windows\SystemApps\Microsoft.Windows.StartMenuExperienceHost_cw5n1h2txyewy\StartMenuExperienceHost.exe"
        ));
        assert!(is_start_image(
            r"C:\Windows\SystemApps\Microsoft.Windows.Search_cw5n1h2txyewy\searchapp.exe"
        ));
        for other in [
            r"C:\Windows\System32\notepad.exe",
            r"C:\Windows\explorer.exe",
            "SearchHost.exe.lnk",
            r"C:\Tools\MySearchHost.exe",
            r"C:\Tools\SearchHost.exe",
            r"C:\Tools\SystemApps\Search\SearchHost.exe",
            r"C:\Windows\SystemApps\SearchHost.exe",
            "SearchHost.exe",
            "",
        ] {
            assert!(!is_start_image(other), "{other}");
        }
    }

    const OLD: isize = 100;
    const SEARCH: isize = 300;
    const START_MENU: isize = 301;
    const OTHER: isize = 200;

    #[test]
    fn right_after_a_start_key_start_may_come_forward_while_typing() {
        use std::cell::Cell;
        let front = Cell::new(OLD);
        let (user_input, modifiers) = (|| 0u64, |_: &Held| Ok(()));
        let front_now = || front.get();
        let anywhere = |_: isize| true;
        let is_start = |w: isize| w == SEARCH || w == START_MENU;
        let held = Held::default();

        let mut w = TypingWatch::new(&user_input, &modifiers, &front_now, &anywhere)
            .after_start_key(&is_start);
        assert!(w.check(&held).is_ok());
        front.set(START_MENU);
        assert!(w.check(&held).is_ok());
        front.set(SEARCH);
        assert!(w.check(&held).is_ok());
        assert!(w.check(&held).is_ok());

        front.set(SEARCH);
        let mut w = TypingWatch::new(&user_input, &modifiers, &front_now, &anywhere)
            .after_start_key(&is_start);
        assert!(w.check(&held).is_ok());
        assert!(w.check(&held).is_ok());
    }

    #[test]
    fn right_after_a_start_key_any_other_window_still_stops_the_line() {
        use std::cell::Cell;
        let front = Cell::new(OLD);
        let (user_input, modifiers) = (|| 0u64, |_: &Held| Ok(()));
        let front_now = || front.get();
        let anywhere = |_: isize| true;
        let is_start = |w: isize| w == SEARCH || w == START_MENU;
        let held = Held::default();
        let watch = || {
            TypingWatch::new(&user_input, &modifiers, &front_now, &anywhere)
                .after_start_key(&is_start)
        };

        front.set(OLD);
        let mut w = watch();
        assert!(w.check(&held).is_ok());
        front.set(OTHER);
        assert!(w.check(&held).unwrap_err().contains("another window"));

        front.set(OLD);
        let mut w = watch();
        assert!(w.check(&held).is_ok());
        front.set(SEARCH);
        assert!(w.check(&held).is_ok());
        front.set(OTHER);
        assert!(w.check(&held).unwrap_err().contains("another window"));

        front.set(SEARCH);
        let mut w = watch();
        assert!(w.check(&held).is_ok());
        front.set(OLD);
        assert!(w.check(&held).unwrap_err().contains("another window"));

        let on_target = |w: isize| w == OLD;
        front.set(OLD);
        let mut w = TypingWatch::new(&user_input, &modifiers, &front_now, &on_target)
            .after_start_key(&is_start);
        assert!(w.check(&held).is_ok());
        front.set(SEARCH);
        assert!(w.check(&held).unwrap_err().contains("no longer in front"));

        let input = Cell::new(1u64);
        let counted = || input.get();
        front.set(OLD);
        let mut w = TypingWatch::new(&counted, &modifiers, &front_now, &anywhere)
            .after_start_key(&is_start);
        assert!(w.check(&held).is_ok());
        input.set(2);
        front.set(SEARCH);
        assert!(w.check(&held).unwrap_err().starts_with("interrupted"));
    }

    #[test]
    fn without_a_start_key_line_start_coming_forward_still_stops_the_line() {
        use std::cell::Cell;
        let front = Cell::new(OLD);
        let (user_input, modifiers) = (|| 0u64, |_: &Held| Ok(()));
        let front_now = || front.get();
        let anywhere = |_: isize| true;
        let held = Held::default();
        for start in [SEARCH, START_MENU] {
            front.set(OLD);
            let mut w = TypingWatch::new(&user_input, &modifiers, &front_now, &anywhere);
            assert!(w.check(&held).is_ok());
            front.set(start);
            assert!(
                w.check(&held).unwrap_err().contains("another window"),
                "{start}"
            );
        }
    }

    #[test]
    fn typing_through_start_opening_in_drive() {
        use std::cell::Cell;
        let run = |after_start: bool| -> (Result<(), String>, usize) {
            let front = Cell::new(OLD);
            let (user_input, modifiers) = (|| 0u64, |_: &Held| Ok(()));
            let front_now = || front.get();
            let anywhere = |_: isize| true;
            let is_start = |w: isize| w == SEARCH;
            let mut watch = TypingWatch::new(&user_input, &modifiers, &front_now, &anywhere);
            if after_start {
                watch = watch.after_start_key(&is_start);
            }
            let mut held = Held::default();
            let mut typed = 0;
            let r = drive(
                &[PlannedEvent::Unicode {
                    text: "Notepad".into(),
                }],
                SCREEN,
                &no_layout,
                &mut held,
                &mut |b| {
                    typed += 1;
                    if typed == 2 {
                        front.set(SEARCH);
                    }
                    b.len()
                },
                &mut |_| {},
                &mut |_, h| watch.check(h),
            );
            (r, typed)
        };
        let (r, typed) = run(true);
        assert!(r.is_ok(), "{r:?}");
        assert_eq!(typed, 7);
        let (r, typed) = run(false);
        assert!(r.unwrap_err().starts_with("off_target_window"));
        assert_eq!(typed, 2);
    }

    #[test]
    fn a_target_change_mid_line_stops_typing_in_drive() {
        use std::cell::Cell;
        let front = Cell::new(1isize);
        let (user_input, modifiers) = (|| 0u64, |_: &Held| Ok(()));
        let front_now = || front.get();
        let on_target = |w: isize| w == 1;
        let mut watch = TypingWatch::new(&user_input, &modifiers, &front_now, &on_target);
        let mut held = Held::default();
        let mut typed = 0;
        let r = drive(
            &[PlannedEvent::Unicode {
                text: "hello".into(),
            }],
            SCREEN,
            &no_layout,
            &mut held,
            &mut |b| {
                typed += 1;
                if typed == 3 {
                    front.set(2);
                }
                b.len()
            },
            &mut |_| {},
            &mut |_, h| watch.check(h),
        );
        assert!(r.unwrap_err().starts_with("off_target_window"));
        assert_eq!(typed, 3);
    }

    #[test]
    fn long_lines_keep_the_measured_typing_pause() {
        let pause_list = |text: String| -> Vec<u64> {
            let (paced, gaps) = pace_typing(&[PlannedEvent::Unicode { text }]);
            paced
                .iter()
                .zip(gaps)
                .filter_map(|(e, g)| match e {
                    PlannedEvent::Sleep { ms } if g => Some(*ms),
                    _ => None,
                })
                .collect()
        };
        assert!(pause_list(String::new()).is_empty());
        assert!(pause_list("a".into()).is_empty());
        for n in [2, 100, 801, 802, 1000, 1500, MAX_TYPE_CHARS] {
            let pauses = pause_list("a".repeat(n));
            assert_eq!(pauses.len(), n - 1, "{n} characters");
            assert!(
                pauses.iter().all(|&ms| ms == TYPE_GAP_MS),
                "{n} characters must keep TYPE_GAP_MS"
            );
        }
        let crlf_pauses = pause_list("\r\n".repeat(1000));
        assert_eq!(crlf_pauses.len(), 999);
        assert!(crlf_pauses.iter().all(|&ms| ms == TYPE_GAP_MS));
        let max_pauses_ms: u64 = pause_list("a".repeat(1_000)).into_iter().sum();
        assert_eq!(max_pauses_ms, 999 * TYPE_GAP_MS);
        assert!(max_pauses_ms <= 15_000);

        let mut held = Held::default();
        let sent = std::cell::Cell::new(0usize);
        let err = drive(
            &[PlannedEvent::Unicode {
                text: "a".repeat(MAX_TYPE_CHARS),
            }],
            SCREEN,
            &no_layout,
            &mut held,
            &mut |b| {
                sent.set(sent.get() + 1);
                b.len()
            },
            &mut |_| panic!("typing pauses go through pause"),
            &mut |ms, _| {
                assert_eq!(ms, TYPE_GAP_MS);
                if sent.get() == 5 {
                    Err("interrupted: user input while typing".into())
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err();
        assert_eq!(err, "interrupted: user input while typing");
        assert_eq!(sent.get(), 5);
    }

    #[test]
    fn a_cut_short_batch_releases_everything_held_and_the_half_typed_key() {
        let mut held = Held::default();
        held.apply(&PlannedEvent::KeyDown {
            key: "shift".into(),
        });
        let events = [
            PlannedEvent::KeyDown {
                key: "control".into(),
            },
            PlannedEvent::Unicode { text: "ab".into() },
        ];
        let mut sent: Vec<Vec<Record>> = Vec::new();
        let mut first = true;
        let r = drive(
            &events,
            SCREEN,
            &no_layout,
            &mut held,
            &mut |b| {
                sent.push(b.to_vec());
                if std::mem::take(&mut first) {
                    2
                } else {
                    b.len()
                }
            },
            &mut |_| {},
            &mut |_, _| Ok(()),
        );
        assert!(r.unwrap_err().contains("released"));
        assert!(held.is_empty());
        let release = &sent[1];
        assert_eq!(
            release,
            &vec![
                Record::Key {
                    vk: 0,
                    scan: 'a' as u16,
                    flags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP
                },
                Record::Key {
                    vk: 0xA2,
                    scan: 0,
                    flags: KEYEVENTF_KEYUP
                },
                Record::Key {
                    vk: 0xA0,
                    scan: 0,
                    flags: KEYEVENTF_KEYUP
                },
            ]
        );
        let mut calls = 0;
        assert!(
            drive(
                &[PlannedEvent::KeyDown {
                    key: "hyper".into()
                }],
                SCREEN,
                &no_layout,
                &mut held,
                &mut |_| {
                    calls += 1;
                    0
                },
                &mut |_| {},
                &mut |_, _| Ok(())
            )
            .is_err()
        );
        assert_eq!(calls, 0);
    }

    #[test]
    fn private_mode_drive_stays_on_the_target() {
        let on = |x: f64, _y: f64| x < 500.0;
        let click = |x| {
            [
                PlannedEvent::MouseMove { x, y: 10.0 },
                PlannedEvent::MouseDown {
                    button: MouseButton::Left,
                },
                PlannedEvent::MouseUp {
                    button: MouseButton::Left,
                },
            ]
        };
        assert!(require_on_target(&click(100.0), (900.0, 0.0), &on, true).is_ok());
        assert_eq!(
            require_on_target(&click(800.0), (100.0, 0.0), &on, true),
            Err("off_target_window".into())
        );
        assert!(
            require_on_target(
                &[PlannedEvent::MouseDown {
                    button: MouseButton::Left
                }],
                (900.0, 0.0),
                &on,
                true
            )
            .is_err()
        );
        assert!(
            require_on_target(
                &[PlannedEvent::Scroll { dx: 0, dy: 1 }],
                (100.0, 0.0),
                &on,
                true
            )
            .is_ok()
        );
        let drag = [
            PlannedEvent::MouseMove { x: 100.0, y: 10.0 },
            PlannedEvent::MouseDown {
                button: MouseButton::Left,
            },
            PlannedEvent::MouseMove { x: 700.0, y: 10.0 },
            PlannedEvent::MouseUp {
                button: MouseButton::Left,
            },
        ];
        assert!(require_on_target(&drag, (0.0, 0.0), &on, true).is_err());
        let typing = [PlannedEvent::Unicode { text: "hi".into() }];
        assert!(require_on_target(&typing, (0.0, 0.0), &on, false).is_err());
        assert!(
            require_on_target(
                &[
                    PlannedEvent::KeyUp {
                        key: "control".into()
                    },
                    PlannedEvent::MouseUp {
                        button: MouseButton::Left
                    }
                ],
                (900.0, 0.0),
                &on,
                false
            )
            .is_ok()
        );
    }

    #[test]
    fn unicode_newlines_and_tabs_emit_virtual_keys() {
        let got = records(
            &[PlannedEvent::Unicode {
                text: "a\r\nb\tc".into(),
            }],
            SCREEN,
        )
        .unwrap();
        let key = |vk, flags| Record::Key { vk, scan: 0, flags };
        let unit = |c: u8, flags| Record::Key {
            vk: 0,
            scan: u16::from(c),
            flags: KEYEVENTF_UNICODE | flags,
        };
        assert_eq!(
            got,
            vec![
                unit(b'a', 0),
                unit(b'a', KEYEVENTF_KEYUP),
                key(VK_RETURN, 0),
                key(VK_RETURN, KEYEVENTF_KEYUP),
                unit(b'b', 0),
                unit(b'b', KEYEVENTF_KEYUP),
                key(VK_TAB, 0),
                key(VK_TAB, KEYEVENTF_KEYUP),
                unit(b'c', 0),
                unit(b'c', KEYEVENTF_KEYUP),
            ]
        );
    }

    #[test]
    fn key_aliases_and_action_commands_synthesize_expected_records() {
        const EXT: u32 = KEYEVENTF_EXTENDEDKEY;
        for (name, vk, extended) in [
            ("pgup", 0x21, EXT),
            ("page_up", 0x21, EXT),
            ("pgdn", 0x22, EXT),
            ("page_down", 0x22, EXT),
            ("del", 0x2E, EXT),
            ("bksp", 0x08, 0),
            ("ret", 0x0D, 0),
            ("spacebar", 0x20, 0),
            ("arrowleft", 0x25, EXT),
            ("arrowup", 0x26, EXT),
            ("arrowright", 0x27, EXT),
            ("arrowdown", 0x28, EXT),
            ("enter", 0x0D, 0),
            ("esc", 0x1B, 0),
            ("command", 0x5B, EXT),
            ("meta", 0x5B, EXT),
            ("super", 0x5B, EXT),
            ("win", 0x5B, EXT),
            ("alt", 0xA4, 0),
            ("opt", 0xA4, 0),
            ("ctrl", 0xA2, 0),
            ("ctl", 0xA2, 0),
            ("rightctrl", 0xA3, EXT),
            ("rightalt", 0xA5, EXT),
            ("rightwin", 0x5C, EXT),
            ("⌘", 0x5B, EXT),
            ("⌥", 0xA4, 0),
            ("⌃", 0xA2, 0),
            ("⇧", 0xA0, 0),
            ("↩", 0x0D, 0),
        ] {
            let mapped = normalize_key_alias(name);
            let events = vec![
                PlannedEvent::KeyDown {
                    key: mapped.clone(),
                },
                PlannedEvent::KeyUp { key: mapped },
            ];
            let key = |flags| Record::Key { vk, scan: 0, flags };
            assert_eq!(
                records(&events, SCREEN),
                Ok(vec![key(extended), key(extended | KEYEVENTF_KEYUP)]),
                "press {name}"
            );
        }

        for (name, c) in [
            ("minus", '-'),
            ("plus", '+'),
            ("equal", '='),
            ("equals", '='),
            ("comma", ','),
            ("period", '.'),
            ("slash", '/'),
            ("backslash", '\\'),
            ("semicolon", ';'),
            ("quote", '\''),
            ("backtick", '`'),
            ("grave", '`'),
        ] {
            let mapped = normalize_key_alias(name);
            assert_eq!(virtual_key(&mapped), Ok(Vk::NeedsLayout(c)), "{name}");
        }

        let combo_events = action_to_planned_events(&ActionCommand::Press {
            combo: "ctrl+shift+del".into(),
        })
        .unwrap();
        let combo_records = records(&combo_events, SCREEN).unwrap();
        assert_eq!(
            combo_records,
            vec![
                Record::Key {
                    vk: 0xA2,
                    scan: 0,
                    flags: 0
                },
                Record::Key {
                    vk: 0xA0,
                    scan: 0,
                    flags: 0
                },
                Record::Key {
                    vk: 0x2E,
                    scan: 0,
                    flags: KEYEVENTF_EXTENDEDKEY
                },
                Record::Key {
                    vk: 0x2E,
                    scan: 0,
                    flags: KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP
                },
                Record::Key {
                    vk: 0xA0,
                    scan: 0,
                    flags: KEYEVENTF_KEYUP
                },
                Record::Key {
                    vk: 0xA2,
                    scan: 0,
                    flags: KEYEVENTF_KEYUP
                },
            ]
        );

        let snap_events = action_to_planned_events(&ActionCommand::WindowSnap {
            direction: SnapDirection::Left,
        })
        .unwrap();
        assert_eq!(records(&snap_events, SCREEN).unwrap().len(), 4);
    }

    #[test]
    fn scancode_synthesis_and_enrichment() {
        assert_eq!(
            scancode_press_records(0x1E, false),
            [
                Record::Key {
                    vk: 0,
                    scan: 0x1E,
                    flags: KEYEVENTF_SCANCODE
                },
                Record::Key {
                    vk: 0,
                    scan: 0x1E,
                    flags: KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP
                },
            ]
        );
        assert_eq!(
            scancode_record(0x48, true, true),
            Record::Key {
                vk: 0,
                scan: 0x48,
                flags: KEYEVENTF_SCANCODE | KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP
            }
        );
        let enriched = attach_scancode(
            Record::Key {
                vk: 0x41,
                scan: 0,
                flags: 0,
            },
            &|vk| if vk == 0x41 { 0x1E } else { 0 },
        );
        assert_eq!(
            enriched,
            Record::Key {
                vk: 0x41,
                scan: 0x1E,
                flags: 0
            }
        );
        let unicode = Record::Key {
            vk: 0,
            scan: b'a' as u16,
            flags: KEYEVENTF_UNICODE,
        };
        assert_eq!(attach_scancode(unicode.clone(), &|_| 0x99), unicode);
    }
}
