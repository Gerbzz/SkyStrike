//! Pure-Rust `egui` push-to-talk and global hotkey recorder widget.
//!
//! Clean-room Rust rewrite of Freefall's `ShortcutRecorder.swift` (plus its
//! companion `Keycap` pill from `Components.swift` and `Shortcut`/`ShortcutRules`
//! validation contract from `Shortcuts.swift`), styled for SkyStrike's PWDS 2026
//! Dark-Studio & Light [`Palette`](crate::theme::Palette).
//!
//! # Interaction model
//!
//! 1. Displays the current binding inside a monospace [`Keycap`] (or `"None"`
//!    when unset) beside a `"Change"` button and, when clearable and set, a
//!    `"Remove"` button.
//! 2. Pressing `"Change"` arms recording: the keycap lights up with `"Press keys"`
//!    and the action button switches to `"Cancel"`.
//! 3. While armed, bare modifier presses (`Ctrl`, `Alt`/`Option`, `Shift`,
//!    `Cmd`/`Win`) are tracked without terminating capture; the first non-modifier
//!    key-down completes capture and consumes all keyboard/text events for that
//!    frame so the recorded keystroke never leaks to other widgets.
//! 4. Plain `Esc` (with no modifiers) cancels recording without changing the
//!    binding.
//! 5. A blocking conflict (OS-reserved shortcut, modified `Esc`, typing key
//!    without a strong modifier, or collision with another Freefall shortcut) is
//!    refused with an error caption; a soft conflict (e.g. `⌃Space` / `⌃⌥Space`
//!    input-source switching) is kept with a warning caption.
//! 6. Only one recorder per [`egui::Context`] may record at once, and hiding the
//!    widget across frames or losing window focus stops recording cleanly.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::hash::Hash;
use std::str::FromStr;
use std::sync::OnceLock;

use egui::{
    Align, CornerRadius, Event, Id, Key, KeyboardShortcut, Layout, Margin, Modifiers, RichText,
    Stroke, Vec2, Widget,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::theme::{font_body, font_mono, palette};

/// macOS ANSI virtual key code for Escape (`Esc`).
pub const ESCAPE_KEY_CODE: u16 = 53;

/// macOS ANSI virtual key code for Space.
pub const SPACE_KEY_CODE: u16 = 49;

/// Keycap pill height in logical points (matches Freefall `Keycap`: `20 pt`).
pub const KEYCAP_HEIGHT: f32 = 20.0;

/// Maximum text width in logical points for the conflict/warning caption
/// (matches Freefall `ShortcutRecorder`: `maxWidth: 280`).
pub const CONFLICT_MAX_WIDTH: f32 = 280.0;

/// Horizontal spacing between keycap and action buttons (`6 pt`).
pub const ROW_SPACING: f32 = 6.0;

/// Vertical spacing between the controls row and the conflict caption (`4 pt`).
pub const STACK_SPACING: f32 = 4.0;

const ACTIVE_RECORDER_KEY: &str = "skystrike::ff_shortcut_rec::active_recorder";

/// Errors returned when parsing a shortcut combo string such as `"ctrl+space"`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ShortcutParseError {
    /// The combo string was empty, contained an empty segment, or named an unknown key.
    #[error("invalid shortcut combo: {0:?}")]
    InvalidCombo(String),
    /// The combo contained more than one non-modifier key.
    #[error("shortcut combo contains multiple non-modifier keys: {0:?}")]
    MultiplePrimaryKeys(String),
    /// The combo contained an unsupported modifier key (such as `fn`).
    #[error("shortcut combo contains unsupported modifier key {key:?} in {combo:?}")]
    UnsupportedModifier { key: &'static str, combo: String },
    /// The combo contained only modifiers and no primary key.
    #[error("shortcut combo has no primary key: {0:?}")]
    MissingPrimaryKey(String),
}

/// Modifier keys supported by global shortcuts, ordered in canonical display
/// order: Control (`⌃`), Option/Alt (`⌥`), Shift (`⇧`), Command/Win (`⌘`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShortcutModifier {
    Control,
    Option,
    Shift,
    Cmd,
}

impl ShortcutModifier {
    /// All modifiers in canonical display order.
    pub const ALL: [Self; 4] = [Self::Control, Self::Option, Self::Shift, Self::Cmd];

    /// Compact symbolic glyph (`"⌃"`, `"⌥"`, `"⇧"`, `"⌘"`).
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Control => "⌃",
            Self::Option => "⌥",
            Self::Shift => "⇧",
            Self::Cmd => "⌘",
        }
    }

    /// Windows/Linux-friendly modifier label (`"Ctrl"`, `"Alt"`, `"Shift"`, `"Win"`).
    pub const fn windows_label(self) -> &'static str {
        match self {
            Self::Control => "Ctrl",
            Self::Option => "Alt",
            Self::Shift => "Shift",
            Self::Cmd => "Win",
        }
    }

    /// Spoken word for screen readers / VoiceOver.
    pub const fn word(self) -> &'static str {
        match self {
            Self::Control => "Control",
            Self::Option => "Option",
            Self::Shift => "Shift",
            Self::Cmd => "Command",
        }
    }

    /// Carbon `RegisterEventHotKey` modifier bit (`cmdKey`, `shiftKey`,
    /// `optionKey`, `controlKey`).
    pub const fn carbon_bit(self) -> u32 {
        match self {
            Self::Cmd => 0x0100,
            Self::Shift => 0x0200,
            Self::Option => 0x0800,
            Self::Control => 0x1000,
        }
    }

    /// `NSEvent.ModifierFlags` / `CGEventFlags` raw bitmask for this modifier.
    pub const fn event_flag_bit(self) -> u64 {
        match self {
            Self::Shift => 0x0002_0000,
            Self::Control => 0x0004_0000,
            Self::Option => 0x0008_0000,
            Self::Cmd => 0x0010_0000,
        }
    }

    /// Win32 `RegisterHotKey` modifier bit (`MOD_ALT`, `MOD_CONTROL`,
    /// `MOD_SHIFT`, `MOD_WIN`).
    pub const fn win32_mod_bit(self) -> u32 {
        match self {
            Self::Option => 0x0001,
            Self::Control => 0x0002,
            Self::Shift => 0x0004,
            Self::Cmd => 0x0008,
        }
    }
}

/// Visual formatting style for rendered shortcuts inside keycaps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisplayStyle {
    /// Freefall compact symbols: `"⌃Space"`, `"⇧⌘Space"`, `"⌥⌘K"`.
    #[default]
    Symbols,
    /// Cross-platform / Windows words joined with `+`: `"Ctrl+Space"`, `"Ctrl+Shift+Space"`.
    PlatformWords,
}

/// Canonical ANSI virtual key code lookup (mirrors Freefall's `Keys.codes`).
const KEY_CODES: &[(&str, u16)] = &[
    // Letters
    ("a", 0),
    ("s", 1),
    ("d", 2),
    ("f", 3),
    ("h", 4),
    ("g", 5),
    ("z", 6),
    ("x", 7),
    ("c", 8),
    ("v", 9),
    ("b", 11),
    ("q", 12),
    ("w", 13),
    ("e", 14),
    ("r", 15),
    ("y", 16),
    ("t", 17),
    ("o", 31),
    ("u", 32),
    ("i", 34),
    ("p", 35),
    ("l", 37),
    ("j", 38),
    ("k", 40),
    ("n", 45),
    ("m", 46),
    // Digits
    ("1", 18),
    ("2", 19),
    ("3", 20),
    ("4", 21),
    ("6", 22),
    ("5", 23),
    ("9", 25),
    ("7", 26),
    ("8", 28),
    ("0", 29),
    // Punctuation
    ("=", 24),
    ("+", 24),
    ("-", 27),
    ("]", 30),
    ("[", 33),
    ("'", 39),
    (";", 41),
    ("\\", 42),
    (",", 43),
    ("/", 44),
    (".", 47),
    ("`", 50),
    // Named keys
    ("return", 36),
    ("tab", 48),
    ("space", 49),
    ("delete", 51),
    ("escape", 53),
    ("forwarddelete", 117),
    ("home", 115),
    ("end", 119),
    ("pageup", 116),
    ("pagedown", 121),
    ("left", 123),
    ("right", 124),
    ("down", 125),
    ("up", 126),
    ("help", 114),
    ("capslock", 57),
    ("f1", 122),
    ("f2", 120),
    ("f3", 99),
    ("f4", 118),
    ("f5", 96),
    ("f6", 97),
    ("f7", 98),
    ("f8", 100),
    ("f9", 101),
    ("f10", 109),
    ("f11", 103),
    ("f12", 111),
    ("f13", 105),
    ("f14", 107),
    ("f15", 113),
    ("f16", 106),
    ("f17", 64),
    ("f18", 79),
    ("f19", 80),
    ("f20", 90),
    ("volumeup", 72),
    ("volumedown", 73),
    ("mute", 74),
    // Modifiers
    ("cmd", 55),
    ("shift", 56),
    ("option", 58),
    ("control", 59),
    ("fn", 63),
    ("rightcmd", 54),
    ("rightshift", 60),
    ("rightoption", 61),
    ("rightcontrol", 62),
];

/// Aliases normalized into canonical key names (mirrors Freefall's `Keys.aliases`).
const KEY_ALIASES: &[(&str, &str)] = &[
    ("command", "cmd"),
    ("meta", "cmd"),
    ("super", "cmd"),
    ("win", "cmd"),
    ("⌘", "cmd"),
    ("alt", "option"),
    ("opt", "option"),
    ("⌥", "option"),
    ("ctrl", "control"),
    ("ctl", "control"),
    ("⌃", "control"),
    ("⇧", "shift"),
    ("enter", "return"),
    ("ret", "return"),
    ("↩", "return"),
    ("esc", "escape"),
    ("backspace", "delete"),
    ("bksp", "delete"),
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
    ("minus", "-"),
    ("equal", "="),
    ("equals", "="),
    ("comma", ","),
    ("period", "."),
    ("slash", "/"),
    ("backslash", "\\"),
    ("semicolon", ";"),
    ("quote", "'"),
    ("backtick", "`"),
    ("grave", "`"),
    ("plus", "+"),
];

/// Display names for special virtual key codes (mirrors `Shortcut.named`).
const NAMED_KEYS: &[(u16, &str)] = &[
    (49, "Space"),
    (36, "Return"),
    (48, "Tab"),
    (51, "Delete"),
    (53, "Esc"),
    (117, "Fwd Delete"),
    (115, "Home"),
    (119, "End"),
    (116, "Page Up"),
    (121, "Page Down"),
    (123, "←"),
    (124, "→"),
    (125, "↓"),
    (126, "↑"),
    (122, "F1"),
    (120, "F2"),
    (99, "F3"),
    (118, "F4"),
    (96, "F5"),
    (97, "F6"),
    (98, "F7"),
    (100, "F8"),
    (101, "F9"),
    (109, "F10"),
    (103, "F11"),
    (111, "F12"),
    (105, "F13"),
    (107, "F14"),
    (113, "F15"),
    (106, "F16"),
    (64, "F17"),
    (79, "F18"),
    (80, "F19"),
    (90, "F20"),
];

/// Virtual key codes for `F1`..`F20` (mirrors `Shortcut.functionKeys`).
const FUNCTION_KEY_CODES: &[u16] = &[
    122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111, 105, 107, 113, 106, 64, 79, 80, 90,
];

fn lookup_key_code(canonical_name: &str) -> Option<u16> {
    KEY_CODES
        .iter()
        .find_map(|&(name, code)| (name == canonical_name).then_some(code))
}

fn is_modifier_name(canonical_name: &str) -> bool {
    matches!(
        canonical_name,
        "shift"
            | "control"
            | "option"
            | "cmd"
            | "fn"
            | "rightshift"
            | "rightcontrol"
            | "rightoption"
            | "rightcmd"
    )
}

fn normalize_key_name(name: &str) -> Option<&'static str> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() == 1
        && let Some(&(canon, _)) = KEY_CODES
            .iter()
            .find(|&&(k, _)| k.eq_ignore_ascii_case(trimmed))
    {
        return Some(canon);
    }
    if let Some(&(_, target)) = KEY_ALIASES
        .iter()
        .find(|&&(alias, _)| alias.eq_ignore_ascii_case(trimmed))
    {
        return KEY_CODES
            .iter()
            .find_map(|&(canon, _)| (canon == target).then_some(canon));
    }
    KEY_CODES
        .iter()
        .find_map(|&(canon, _)| canon.eq_ignore_ascii_case(trimmed).then_some(canon))
}

fn parse_combo_tokens(combo: &str) -> Option<Vec<&'static str>> {
    let text = combo.trim();
    if text.is_empty() || text == "+" {
        return None;
    }
    let compact: Cow<'_, str> = if text.contains(' ') {
        Cow::Owned(text.replace(' ', ""))
    } else {
        Cow::Borrowed(text)
    };
    let mut parts: Vec<&str> = compact.split('+').collect();
    if parts.len() >= 2 && parts.last() == Some(&"") && text.ends_with("++") {
        let new_len = parts.len() - 2;
        parts.truncate(new_len);
        parts.push("+");
    }
    let mut keys = Vec::with_capacity(parts.len());
    for part in parts {
        if part.is_empty() {
            return None;
        }
        keys.push(normalize_key_name(part)?);
    }
    (!keys.is_empty()).then_some(keys)
}

fn fmt_key_name(code: u16, f: &mut impl fmt::Write) -> fmt::Result {
    if let Some(&(_, name)) = NAMED_KEYS.iter().find(|&&(c, _)| c == code) {
        return f.write_str(name);
    }
    if let Some(&(k, _)) = KEY_CODES
        .iter()
        .find(|&&(k, c)| c == code && k.len() == 1 && k != "+")
        && let Some(&b) = k.as_bytes().first()
    {
        return f.write_char(b.to_ascii_uppercase() as char);
    }
    write!(f, "Key {code}")
}

/// Returns `true` if `key` is a physical modifier key emitted by `egui` as an
/// `Event::Key` (which must not complete shortcut recording on its own).
pub const fn is_egui_modifier_key(key: Key) -> bool {
    matches!(
        key,
        Key::ShiftLeft
            | Key::ShiftRight
            | Key::ControlLeft
            | Key::ControlRight
            | Key::AltLeft
            | Key::AltRight
            | Key::SuperLeft
            | Key::SuperRight
    )
}

/// Converts an [`egui::Key`] into its canonical macOS ANSI virtual key code.
///
/// Returns `None` for bare modifier keys (`ShiftLeft`, `ControlLeft`, etc.) and
/// keys without a canonical shortcut code.
pub const fn egui_key_to_code(key: Key) -> Option<u16> {
    let code = match key {
        // Letters
        Key::A => 0,
        Key::S => 1,
        Key::D => 2,
        Key::F => 3,
        Key::H => 4,
        Key::G => 5,
        Key::Z => 6,
        Key::X => 7,
        Key::C => 8,
        Key::V => 9,
        Key::B => 11,
        Key::Q => 12,
        Key::W => 13,
        Key::E => 14,
        Key::R => 15,
        Key::Y => 16,
        Key::T => 17,
        Key::O => 31,
        Key::U => 32,
        Key::I => 34,
        Key::P => 35,
        Key::L => 37,
        Key::J => 38,
        Key::K => 40,
        Key::N => 45,
        Key::M => 46,
        // Digits
        Key::Num1 | Key::Exclamationmark => 18,
        Key::Num2 => 19,
        Key::Num3 => 20,
        Key::Num4 => 21,
        Key::Num6 => 22,
        Key::Num5 => 23,
        Key::Num9 => 25,
        Key::Num7 => 26,
        Key::Num8 => 28,
        Key::Num0 => 29,
        // Punctuation
        Key::Equals | Key::Plus => 24,
        Key::Minus => 27,
        Key::CloseBracket | Key::CloseCurlyBracket => 30,
        Key::OpenBracket | Key::OpenCurlyBracket => 33,
        Key::Quote => 39,
        Key::Semicolon | Key::Colon => 41,
        Key::Backslash | Key::Pipe => 42,
        Key::Comma => 43,
        Key::Slash | Key::Questionmark => 44,
        Key::Period => 47,
        Key::Backtick => 50,
        // Commands & navigation
        Key::Enter => 36,
        Key::Tab => 48,
        Key::Space => 49,
        Key::Backspace => 51,
        Key::Escape => 53,
        Key::Delete => 117,
        Key::Home => 115,
        Key::PageUp => 116,
        Key::End => 119,
        Key::PageDown => 121,
        Key::ArrowLeft => 123,
        Key::ArrowRight => 124,
        Key::ArrowDown => 125,
        Key::ArrowUp => 126,
        // Function keys
        Key::F1 => 122,
        Key::F2 => 120,
        Key::F3 => 99,
        Key::F4 => 118,
        Key::F5 => 96,
        Key::F6 => 97,
        Key::F7 => 98,
        Key::F8 => 100,
        Key::F9 => 101,
        Key::F10 => 109,
        Key::F11 => 103,
        Key::F12 => 111,
        Key::F13 => 105,
        Key::F14 => 107,
        Key::F15 => 113,
        Key::F16 => 106,
        Key::F17 => 64,
        Key::F18 => 79,
        Key::F19 => 80,
        Key::F20 => 90,
        _ => return None,
    };
    Some(code)
}

/// Converts a canonical macOS ANSI virtual key code back into an [`egui::Key`].
pub const fn code_to_egui_key(code: u16) -> Option<Key> {
    let key = match code {
        0 => Key::A,
        1 => Key::S,
        2 => Key::D,
        3 => Key::F,
        4 => Key::H,
        5 => Key::G,
        6 => Key::Z,
        7 => Key::X,
        8 => Key::C,
        9 => Key::V,
        11 => Key::B,
        12 => Key::Q,
        13 => Key::W,
        14 => Key::E,
        15 => Key::R,
        16 => Key::Y,
        17 => Key::T,
        18 => Key::Num1,
        19 => Key::Num2,
        20 => Key::Num3,
        21 => Key::Num4,
        22 => Key::Num6,
        23 => Key::Num5,
        24 => Key::Equals,
        25 => Key::Num9,
        26 => Key::Num7,
        27 => Key::Minus,
        28 => Key::Num8,
        29 => Key::Num0,
        30 => Key::CloseBracket,
        31 => Key::O,
        32 => Key::U,
        33 => Key::OpenBracket,
        34 => Key::I,
        35 => Key::P,
        36 => Key::Enter,
        37 => Key::L,
        38 => Key::J,
        39 => Key::Quote,
        40 => Key::K,
        41 => Key::Semicolon,
        42 => Key::Backslash,
        43 => Key::Comma,
        44 => Key::Slash,
        45 => Key::N,
        46 => Key::M,
        47 => Key::Period,
        48 => Key::Tab,
        49 => Key::Space,
        50 => Key::Backtick,
        51 => Key::Backspace,
        53 => Key::Escape,
        64 => Key::F17,
        79 => Key::F18,
        80 => Key::F19,
        90 => Key::F20,
        96 => Key::F5,
        97 => Key::F6,
        98 => Key::F7,
        99 => Key::F3,
        100 => Key::F8,
        101 => Key::F9,
        103 => Key::F11,
        105 => Key::F13,
        106 => Key::F16,
        107 => Key::F14,
        109 => Key::F10,
        111 => Key::F12,
        113 => Key::F15,
        115 => Key::Home,
        116 => Key::PageUp,
        117 => Key::Delete,
        118 => Key::F4,
        119 => Key::End,
        120 => Key::F2,
        121 => Key::PageDown,
        122 => Key::F1,
        123 => Key::ArrowLeft,
        124 => Key::ArrowRight,
        125 => Key::ArrowDown,
        126 => Key::ArrowUp,
        _ => return None,
    };
    Some(key)
}

/// A global keyboard shortcut: one primary virtual key code plus a canonical set
/// of modifiers.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Shortcut {
    pub key_code: u16,
    pub modifiers: BTreeSet<ShortcutModifier>,
}

impl Shortcut {
    /// Virtual key code for Escape (`53`).
    pub const ESCAPE_KEY_CODE: u16 = ESCAPE_KEY_CODE;

    /// Creates a shortcut from a virtual key code and modifier collection.
    pub fn new(key_code: u16, modifiers: impl IntoIterator<Item = ShortcutModifier>) -> Self {
        Self {
            key_code,
            modifiers: modifiers.into_iter().collect(),
        }
    }

    /// Parses a combo string like `"ctrl+space"` or `"shift+cmd+space"`.
    pub fn parse(combo: &str) -> Option<Self> {
        combo.parse().ok()
    }

    /// Default push-to-talk shortcut: hold `⌃Space`.
    pub fn default_talk() -> Self {
        Self::new(SPACE_KEY_CODE, [ShortcutModifier::Control])
    }

    /// Fallback push-to-talk shortcut when the OS holds `⌃Space`: `⌃⇧Space`.
    pub fn fallback_talk() -> Self {
        Self::new(
            SPACE_KEY_CODE,
            [ShortcutModifier::Control, ShortcutModifier::Shift],
        )
    }

    /// Default open-command-box shortcut: `⇧⌘Space`.
    pub fn default_open() -> Self {
        Self::new(
            SPACE_KEY_CODE,
            [ShortcutModifier::Shift, ShortcutModifier::Cmd],
        )
    }

    /// Constructs a shortcut from an [`egui::Key`] and [`egui::Modifiers`].
    ///
    /// Returns `None` if `key` is a bare modifier key or unmapped.
    pub fn from_egui(key: Key, modifiers: Modifiers) -> Option<Self> {
        if is_egui_modifier_key(key) {
            return None;
        }
        let code = egui_key_to_code(key)?;
        Some(Self {
            key_code: code,
            modifiers: Self::modifiers_from_egui(modifiers),
        })
    }

    /// Converts this shortcut into an [`egui::KeyboardShortcut`], if its key code
    /// maps to an [`egui::Key`].
    pub fn to_egui(&self) -> Option<KeyboardShortcut> {
        let key = code_to_egui_key(self.key_code)?;
        let mut mods = Modifiers::NONE;
        for modifier in &self.modifiers {
            match modifier {
                ShortcutModifier::Control => mods.ctrl = true,
                ShortcutModifier::Option => mods.alt = true,
                ShortcutModifier::Shift => mods.shift = true,
                ShortcutModifier::Cmd => mods.mac_cmd = true,
            }
        }
        #[cfg(target_os = "macos")]
        {
            mods.command = mods.mac_cmd;
        }
        #[cfg(not(target_os = "macos"))]
        {
            mods.command = mods.ctrl;
        }
        Some(KeyboardShortcut::new(mods, key))
    }

    /// Converts [`egui::Modifiers`] into canonical [`ShortcutModifier`]s without
    /// spuriously duplicating `Ctrl` as `Cmd` on Windows/Linux.
    pub fn modifiers_from_egui(modifiers: Modifiers) -> BTreeSet<ShortcutModifier> {
        let mut out = BTreeSet::new();
        if modifiers.ctrl {
            out.insert(ShortcutModifier::Control);
        }
        if modifiers.alt {
            out.insert(ShortcutModifier::Option);
        }
        if modifiers.shift {
            out.insert(ShortcutModifier::Shift);
        }
        if modifiers.mac_cmd {
            out.insert(ShortcutModifier::Cmd);
        } else if modifiers.command && !modifiers.ctrl {
            #[cfg(target_os = "macos")]
            out.insert(ShortcutModifier::Cmd);
            #[cfg(not(target_os = "macos"))]
            out.insert(ShortcutModifier::Control);
        }
        out
    }

    /// Extracts modifiers from `NSEvent.ModifierFlags` / `CGEventFlags` raw bits.
    pub fn modifiers_from_flags(raw: u64) -> BTreeSet<ShortcutModifier> {
        let mut out = BTreeSet::new();
        for modifier in ShortcutModifier::ALL {
            if raw & modifier.event_flag_bit() != 0 {
                out.insert(modifier);
            }
        }
        out
    }

    /// Combined Carbon `RegisterEventHotKey` modifier bitmask.
    pub fn carbon_modifiers(&self) -> u32 {
        self.modifiers
            .iter()
            .fold(0u32, |acc, m| acc | m.carbon_bit())
    }

    /// Combined Win32 `RegisterHotKey` modifier bitmask.
    pub fn win32_modifiers(&self) -> u32 {
        self.modifiers
            .iter()
            .fold(0u32, |acc, m| acc | m.win32_mod_bit())
    }

    /// Returns `true` when this shortcut is plain `Esc` with no modifiers.
    pub fn is_plain_escape(&self) -> bool {
        self.key_code == ESCAPE_KEY_CODE && self.modifiers.is_empty()
    }

    /// Returns `true` when `self.key_code` is a function key (`F1`..`F20`).
    pub fn is_function_key(&self) -> bool {
        FUNCTION_KEY_CODES.contains(&self.key_code)
    }

    /// Human-readable label for a virtual key code.
    pub fn key_name(code: u16) -> String {
        if let Some(&(_, name)) = NAMED_KEYS.iter().find(|&&(c, _)| c == code) {
            return name.to_owned();
        }
        if let Some(&(k, _)) = KEY_CODES
            .iter()
            .find(|&&(k, c)| c == code && k.len() == 1 && k != "+")
        {
            return k.to_ascii_uppercase();
        }
        format!("Key {code}")
    }

    /// Compact symbolic display string, e.g. `"⌃Space"`, `"⌥⌘K"`.
    pub fn display(&self) -> String {
        self.display_styled(DisplayStyle::Symbols)
    }

    /// Formats the shortcut according to `style`.
    pub fn display_styled(&self, style: DisplayStyle) -> String {
        match style {
            DisplayStyle::Symbols => {
                let mut out = String::with_capacity(self.modifiers.len() * 3 + 10);
                for modifier in &self.modifiers {
                    out.push_str(modifier.symbol());
                }
                let _ = fmt_key_name(self.key_code, &mut out);
                out
            }
            DisplayStyle::PlatformWords => {
                let mut out = String::with_capacity(self.modifiers.len() * 6 + 10);
                for modifier in &self.modifiers {
                    out.push_str(modifier.windows_label());
                    out.push('+');
                }
                let _ = fmt_key_name(self.key_code, &mut out);
                out
            }
        }
    }

    /// Spoken description for screen readers / VoiceOver, e.g.
    /// `"Control and Space"` or `"Option, Command and K"`.
    pub fn words(&self) -> String {
        if self.modifiers.is_empty() {
            return Self::key_name(self.key_code);
        }
        let mut out = String::with_capacity(self.modifiers.len() * 9 + 15);
        for (i, modifier) in self.modifiers.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(modifier.word());
        }
        out.push_str(" and ");
        let _ = fmt_key_name(self.key_code, &mut out);
        out
    }
}

impl fmt::Display for Shortcut {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for modifier in &self.modifiers {
            f.write_str(modifier.symbol())?;
        }
        fmt_key_name(self.key_code, f)
    }
}

impl FromStr for Shortcut {
    type Err = ShortcutParseError;

    fn from_str(combo: &str) -> Result<Self, Self::Err> {
        let Some(keys) = parse_combo_tokens(combo) else {
            return Err(ShortcutParseError::InvalidCombo(combo.to_owned()));
        };
        let mut modifiers = BTreeSet::new();
        let mut primary: Option<u16> = None;
        for token in keys {
            match token {
                "control" | "rightcontrol" => {
                    modifiers.insert(ShortcutModifier::Control);
                }
                "option" | "rightoption" => {
                    modifiers.insert(ShortcutModifier::Option);
                }
                "shift" | "rightshift" => {
                    modifiers.insert(ShortcutModifier::Shift);
                }
                "cmd" | "rightcmd" => {
                    modifiers.insert(ShortcutModifier::Cmd);
                }
                _ => {
                    if is_modifier_name(token) {
                        return Err(ShortcutParseError::UnsupportedModifier {
                            key: token,
                            combo: combo.to_owned(),
                        });
                    }
                    if primary.is_some() {
                        return Err(ShortcutParseError::MultiplePrimaryKeys(combo.to_owned()));
                    }
                    let Some(code) = lookup_key_code(token) else {
                        return Err(ShortcutParseError::InvalidCombo(combo.to_owned()));
                    };
                    primary = Some(code);
                }
            }
        }
        let Some(key_code) = primary else {
            return Err(ShortcutParseError::MissingPrimaryKey(combo.to_owned()));
        };
        Ok(Self {
            key_code,
            modifiers,
        })
    }
}

/// Conflict reported when validating a candidate shortcut.
///
/// A `blocking` conflict is refused by [`ShortcutRecorder`]; a non-blocking
/// conflict is displayed as a warning while keeping the shortcut.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShortcutConflict {
    pub message: String,
    pub blocking: bool,
}

#[derive(Debug, Clone, Copy)]
struct KnownShortcut {
    combo: &'static str,
    name: &'static str,
    blocking: bool,
}

const KNOWN_SHORTCUTS: &[KnownShortcut] = &[
    KnownShortcut {
        combo: "cmd+space",
        name: "Spotlight",
        blocking: true,
    },
    KnownShortcut {
        combo: "option+cmd+space",
        name: "Finder search",
        blocking: true,
    },
    KnownShortcut {
        combo: "control+cmd+space",
        name: "Emoji & Symbols",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+tab",
        name: "the app switcher",
        blocking: true,
    },
    KnownShortcut {
        combo: "shift+cmd+tab",
        name: "the app switcher",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+`",
        name: "switching windows",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+q",
        name: "Quit",
        blocking: true,
    },
    KnownShortcut {
        combo: "shift+cmd+q",
        name: "Log Out",
        blocking: true,
    },
    KnownShortcut {
        combo: "control+cmd+q",
        name: "Lock Screen",
        blocking: true,
    },
    KnownShortcut {
        combo: "option+cmd+escape",
        name: "Force Quit",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+w",
        name: "Close Window",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+h",
        name: "Hide",
        blocking: true,
    },
    KnownShortcut {
        combo: "option+cmd+h",
        name: "Hide Others",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+m",
        name: "Minimize",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+,",
        name: "Settings in every app",
        blocking: true,
    },
    KnownShortcut {
        combo: "control+cmd+f",
        name: "Full Screen",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+c",
        name: "Copy",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+v",
        name: "Paste",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+x",
        name: "Cut",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+z",
        name: "Undo",
        blocking: true,
    },
    KnownShortcut {
        combo: "shift+cmd+z",
        name: "Redo",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+a",
        name: "Select All",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+s",
        name: "Save",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+p",
        name: "Print",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+n",
        name: "New",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+o",
        name: "Open",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+f",
        name: "Find",
        blocking: true,
    },
    KnownShortcut {
        combo: "cmd+t",
        name: "New Tab",
        blocking: true,
    },
    KnownShortcut {
        combo: "shift+cmd+3",
        name: "Screenshot",
        blocking: true,
    },
    KnownShortcut {
        combo: "shift+cmd+4",
        name: "Screenshot",
        blocking: true,
    },
    KnownShortcut {
        combo: "shift+cmd+5",
        name: "Screenshot",
        blocking: true,
    },
    KnownShortcut {
        combo: "shift+cmd+/",
        name: "Help",
        blocking: true,
    },
    KnownShortcut {
        combo: "control+up",
        name: "Mission Control",
        blocking: true,
    },
    KnownShortcut {
        combo: "control+down",
        name: "App Exposé",
        blocking: true,
    },
    KnownShortcut {
        combo: "control+left",
        name: "switching Spaces",
        blocking: true,
    },
    KnownShortcut {
        combo: "control+right",
        name: "switching Spaces",
        blocking: true,
    },
    KnownShortcut {
        combo: "control+space",
        name: "Select the previous input source (only with more than one keyboard input source)",
        blocking: false,
    },
    KnownShortcut {
        combo: "control+option+space",
        name: "Select the next input source (only with more than one keyboard input source)",
        blocking: false,
    },
];

fn known_shortcut_table() -> &'static HashMap<Shortcut, KnownShortcut> {
    static TABLE: OnceLock<HashMap<Shortcut, KnownShortcut>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut map = HashMap::with_capacity(KNOWN_SHORTCUTS.len());
        for &known in KNOWN_SHORTCUTS {
            if let Some(shortcut) = Shortcut::parse(known.combo) {
                map.insert(shortcut, known);
            }
        }
        map
    })
}

/// Validates which talk, open, and stop shortcuts are safe to use.
pub struct ShortcutRules;

impl ShortcutRules {
    /// Returns `None` when `shortcut` has no conflicts. `other` is the paired
    /// shortcut (e.g. talk vs. stop).
    pub fn conflict(shortcut: &Shortcut, other: Option<&Shortcut>) -> Option<ShortcutConflict> {
        if shortcut.key_code == ESCAPE_KEY_CODE {
            return Some(ShortcutConflict {
                message: "Esc is kept for stopping: Esc twice always stops everything.".to_owned(),
                blocking: true,
            });
        }
        if other == Some(shortcut) {
            return Some(ShortcutConflict {
                message: "Talk and stop need different shortcuts.".to_owned(),
                blocking: true,
            });
        }
        let has_strong_modifier = shortcut
            .modifiers
            .iter()
            .any(|&m| m != ShortcutModifier::Shift);
        if !has_strong_modifier && !shortcut.is_function_key() {
            return Some(ShortcutConflict {
                message: "Add ⌃, ⌥ or ⌘ so normal typing never triggers it.".to_owned(),
                blocking: true,
            });
        }
        if let Some(known) = known_shortcut_table().get(shortcut) {
            return Some(ShortcutConflict {
                message: format!("{shortcut} is used by macOS for {}.", known.name),
                blocking: known.blocking,
            });
        }
        None
    }

    /// Returns `true` when Settings may save `shortcut` (no blocking conflict).
    pub fn allowed(shortcut: &Shortcut, other: Option<&Shortcut>) -> bool {
        !matches!(
            Self::conflict(shortcut, other),
            Some(ShortcutConflict { blocking: true, .. })
        )
    }

    /// Validates `shortcut` against every other registered Freefall shortcut
    /// (talk, stop, open).
    pub fn conflict_with_others(
        shortcut: &Shortcut,
        others: &[Shortcut],
    ) -> Option<ShortcutConflict> {
        if shortcut.key_code != ESCAPE_KEY_CODE && others.contains(shortcut) {
            return Some(ShortcutConflict {
                message: format!(
                    "{shortcut} is already a Freefall shortcut. Each one needs its own keys."
                ),
                blocking: true,
            });
        }
        Self::conflict(shortcut, None)
    }

    /// Returns `true` when Settings may save `shortcut` given all `others`.
    pub fn allowed_with_others(shortcut: &Shortcut, others: &[Shortcut]) -> bool {
        !matches!(
            Self::conflict_with_others(shortcut, others),
            Some(ShortcutConflict { blocking: true, .. })
        )
    }
}

/// Complete Freefall shortcut set (push-to-talk, open command box, extra stop).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShortcutBindings {
    pub talk: Shortcut,
    pub open: Option<Shortcut>,
    pub stop: Option<Shortcut>,
}

impl Default for ShortcutBindings {
    fn default() -> Self {
        Self {
            talk: Shortcut::default_talk(),
            open: Some(Shortcut::default_open()),
            stop: None,
        }
    }
}

impl ShortcutBindings {
    /// Enforces Freefall's persistence invariants (mirrors `Companion.swift`):
    /// resets disallowed `talk` to `default_talk()`, clears disallowed `stop`,
    /// and clears disallowed `open`.
    pub fn sanitize(&mut self) {
        if !ShortcutRules::allowed(&self.talk, None) {
            self.talk = Shortcut::default_talk();
        }
        if self
            .stop
            .as_ref()
            .is_some_and(|stop| !ShortcutRules::allowed(stop, Some(&self.talk)))
        {
            self.stop = None;
        }
        if self.open.as_ref().is_some_and(|open| {
            open == &self.talk
                || self.stop.as_ref() == Some(open)
                || !ShortcutRules::allowed(open, None)
        }) {
            self.open = None;
        }
    }

    /// Returns the `others` slice to pass when recording the `talk` shortcut.
    pub fn others_for_talk(&self) -> Vec<Shortcut> {
        let mut out =
            Vec::with_capacity(usize::from(self.stop.is_some()) + usize::from(self.open.is_some()));
        if let Some(stop) = &self.stop {
            out.push(stop.clone());
        }
        if let Some(open) = &self.open {
            out.push(open.clone());
        }
        out
    }

    /// Returns the `others` slice to pass when recording the `open` shortcut.
    pub fn others_for_open(&self) -> Vec<Shortcut> {
        let mut out = Vec::with_capacity(1 + usize::from(self.stop.is_some()));
        out.push(self.talk.clone());
        if let Some(stop) = &self.stop {
            out.push(stop.clone());
        }
        out
    }

    /// Returns the `others` slice to pass when recording the `stop` shortcut.
    pub fn others_for_stop(&self) -> Vec<Shortcut> {
        let mut out = Vec::with_capacity(1 + usize::from(self.open.is_some()));
        out.push(self.talk.clone());
        if let Some(open) = &self.open {
            out.push(open.clone());
        }
        out
    }
}

/// Action emitted by a [`ShortcutRecorder`] during a frame or key event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShortcutRecorderAction {
    /// No state transition occurred on this frame.
    None,
    /// User clicked `"Change"` and the recorder is now armed for a key press.
    Started,
    /// Recording was cancelled via `"Cancel"`, plain `Esc`, focus loss, or
    /// another recorder taking over.
    Cancelled,
    /// The shortcut value changed (`Some(shortcut)` on capture, `None` on Remove).
    Changed(Option<Shortcut>),
    /// A key combination was captured but refused due to a blocking conflict.
    Rejected {
        attempted: Shortcut,
        conflict: ShortcutConflict,
    },
}

/// Pure, UI-independent state machine for [`ShortcutRecorder`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShortcutRecorderState {
    recording: bool,
    problem: Option<ShortcutConflict>,
    live_modifiers: BTreeSet<ShortcutModifier>,
    #[serde(skip)]
    last_recorded_frame: Option<u64>,
}

impl ShortcutRecorderState {
    /// Creates an idle recorder state with no problem banner.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` while armed and listening for the next key press.
    pub fn is_recording(&self) -> bool {
        self.recording
    }

    /// Most recent conflict/warning recorded during an attempted capture.
    pub fn problem(&self) -> Option<&ShortcutConflict> {
        self.problem.as_ref()
    }

    /// Modifiers currently held while recording.
    pub fn live_modifiers(&self) -> &BTreeSet<ShortcutModifier> {
        &self.live_modifiers
    }

    /// Enters recording mode, clearing any previous attempt's problem caption.
    pub fn start(&mut self) {
        self.problem = None;
        self.recording = true;
        self.live_modifiers.clear();
        self.last_recorded_frame = None;
    }

    /// Exits recording mode while preserving any recorded conflict caption.
    pub fn stop(&mut self) {
        self.recording = false;
        self.live_modifiers.clear();
        self.last_recorded_frame = None;
    }

    /// Explicitly clears any latched conflict caption.
    pub fn clear_problem(&mut self) {
        self.problem = None;
    }

    /// Updates the set of modifiers currently held during recording.
    pub fn set_live_modifiers(&mut self, modifiers: BTreeSet<ShortcutModifier>) {
        if self.recording {
            self.live_modifiers = modifiers;
        }
    }

    /// Computes the conflict/warning caption to show under the recorder row.
    ///
    /// Mirrors `ShortcutRecorder.swift`: prefers the latched `problem` from the
    /// last capture attempt, and otherwise evaluates [`ShortcutRules`] against
    /// `current` and `others` so existing soft warnings (like `⌃Space`) remain
    /// visible.
    pub fn displayed_problem(
        &self,
        current: Option<&Shortcut>,
        others: &[Shortcut],
    ) -> Option<ShortcutConflict> {
        if let Some(ref p) = self.problem {
            return Some(p.clone());
        }
        current.and_then(|s| ShortcutRules::conflict_with_others(s, others))
    }

    /// Text displayed inside the [`Keycap`] pill.
    pub fn keycap_text(
        &self,
        current: Option<&Shortcut>,
        style: DisplayStyle,
        show_live_modifiers: bool,
    ) -> String {
        if self.recording {
            if show_live_modifiers && !self.live_modifiers.is_empty() {
                return format_live_modifiers(&self.live_modifiers, style);
            }
            return "Press keys".to_owned();
        }
        current
            .map(|s| s.display_styled(style))
            .unwrap_or_else(|| "None".to_owned())
    }

    /// Processes a captured non-modifier keystroke while recording.
    ///
    /// Mirrors `ShortcutRecorder.swift`'s local `.keyDown` monitor:
    /// - Plain `Esc` cancels without mutating the shortcut or setting `problem`.
    /// - Blocking conflicts latch `self.problem`, stop recording, and return
    ///   [`ShortcutRecorderAction::Rejected`].
    /// - Non-blocking warnings latch `self.problem`, stop recording, and return
    ///   [`ShortcutRecorderAction::Changed`]`(Some(shortcut))`.
    /// - Clean shortcuts clear `self.problem`, stop recording, and return
    ///   [`ShortcutRecorderAction::Changed`]`(Some(shortcut))`.
    pub fn handle_key_event(
        &mut self,
        shortcut: Shortcut,
        others: &[Shortcut],
    ) -> ShortcutRecorderAction {
        if !self.recording {
            return ShortcutRecorderAction::None;
        }
        if shortcut.is_plain_escape() {
            self.stop();
            return ShortcutRecorderAction::Cancelled;
        }
        let conflict = ShortcutRules::conflict_with_others(&shortcut, others);
        self.stop();
        if let Some(conflict) = conflict {
            if conflict.blocking {
                self.problem = Some(conflict.clone());
                return ShortcutRecorderAction::Rejected {
                    attempted: shortcut,
                    conflict,
                };
            }
            self.problem = Some(conflict);
        } else {
            self.problem = None;
        }
        ShortcutRecorderAction::Changed(Some(shortcut))
    }

    /// Processes clicking `"Remove"` on a clearable recorder.
    pub fn handle_remove(&mut self) -> ShortcutRecorderAction {
        self.problem = None;
        self.stop();
        ShortcutRecorderAction::Changed(None)
    }
}

fn format_live_modifiers(modifiers: &BTreeSet<ShortcutModifier>, style: DisplayStyle) -> String {
    match style {
        DisplayStyle::Symbols => {
            let mut out = String::with_capacity(modifiers.len() * 3 + 3);
            for m in modifiers {
                out.push_str(m.symbol());
            }
            out.push('…');
            out
        }
        DisplayStyle::PlatformWords => {
            let mut out = String::with_capacity(modifiers.len() * 6 + 3);
            for m in modifiers {
                out.push_str(m.windows_label());
                out.push('+');
            }
            out.push('…');
            out
        }
    }
}

/// Configuration for [`ShortcutRecorder`].
#[derive(Debug, Clone, PartialEq)]
pub struct ShortcutRecorderConfig {
    /// Whether to show the `"Remove"` button when a shortcut is set and idle.
    pub clearable: bool,
    /// Display style for keycaps (`Symbols` for Freefall `"⌃Space"` parity, or
    /// `PlatformWords` for `"Ctrl+Space"`).
    pub display_style: DisplayStyle,
    /// When `true`, displays held modifiers (e.g. `"⌃…"`) inside the keycap
    /// while recording; when `false` (Freefall default), always shows `"Press keys"`.
    pub show_live_modifiers: bool,
    /// Maximum width in logical points for the conflict/warning caption.
    pub max_problem_width: f32,
    /// Aligns the row and caption to the trailing (right) edge like Freefall's
    /// Settings form rows.
    pub align_trailing: bool,
}

impl Default for ShortcutRecorderConfig {
    fn default() -> Self {
        Self {
            clearable: false,
            display_style: DisplayStyle::Symbols,
            show_live_modifiers: false,
            max_problem_width: CONFLICT_MAX_WIDTH,
            align_trailing: true,
        }
    }
}

/// Output returned by [`ShortcutRecorder::show`] on every frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShortcutRecorderResponse {
    /// State transition that occurred during this frame, if any.
    pub action: ShortcutRecorderAction,
    /// Whether the recorder is currently armed after handling this frame.
    pub recording: bool,
    /// Conflict or warning caption currently displayed, if any.
    pub problem: Option<ShortcutConflict>,
    /// Convenience field populated with `Some(new_value)` when `action` is
    /// [`ShortcutRecorderAction::Changed`]`(new_value)`.
    pub changed_to: Option<Option<Shortcut>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ActiveRecorderSlot {
    id: Id,
    last_frame: u64,
}

fn active_slot_id() -> Id {
    Id::new(ACTIVE_RECORDER_KEY)
}

fn read_active_slot(ctx: &egui::Context) -> Option<ActiveRecorderSlot> {
    ctx.data(|d| {
        d.get_temp::<Option<ActiveRecorderSlot>>(active_slot_id())
            .flatten()
    })
}

fn write_active_slot(ctx: &egui::Context, slot: Option<ActiveRecorderSlot>) {
    ctx.data_mut(|d| d.insert_temp(active_slot_id(), slot));
}

/// Returns `true` when any [`ShortcutRecorder`] in `ctx` is currently armed and
/// was rendered on the current or previous frame.
///
/// Parent windows (e.g. `SkyStrikeApp`) can consult this before dispatching
/// top-level hotkeys such as `Esc` or `Ctrl+Shift+P` so they never collide with
/// an armed shortcut capture.
pub fn is_any_recorder_active(ctx: &egui::Context) -> bool {
    let Some(slot) = read_active_slot(ctx) else {
        return false;
    };
    ctx.cumulative_frame_nr().saturating_sub(slot.last_frame) <= 1
}

/// Monospace keycap pill widget matching Freefall's `Keycap` (`Components.swift`).
///
/// Renders a subtle rounded pill (`5 pt` corner radius, `20 pt` minimum height)
/// that illuminates its border with the theme accent color when `lit` is `true`.
#[derive(Debug, Clone, Copy)]
pub struct Keycap<'a> {
    text: &'a str,
    lit: bool,
}

impl<'a> Keycap<'a> {
    /// Creates an unlit keycap pill displaying `text`.
    pub const fn new(text: &'a str) -> Self {
        Self { text, lit: false }
    }

    /// Highlights the keycap border with the active theme accent (e.g. while
    /// recording a new shortcut).
    pub const fn lit(mut self, lit: bool) -> Self {
        self.lit = lit;
        self
    }

    /// Paints the keycap pill into `ui`.
    pub fn show(self, ui: &mut egui::Ui) -> egui::Response {
        let p = palette::for_dark(ui.visuals().dark_mode);
        let stroke = if self.lit {
            Stroke::new(1.5, p.accent)
        } else {
            Stroke::new(0.75, p.border)
        };
        let text_color = if self.lit { p.text } else { p.text_secondary };

        egui::Frame::new()
            .fill(p.surface)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(5))
            .inner_margin(Margin::symmetric(6, 2))
            .show(ui, |ui| {
                ui.set_min_height((KEYCAP_HEIGHT - 4.0).max(0.0));
                ui.add(
                    egui::Label::new(
                        RichText::new(self.text)
                            .font(font_mono(12.0))
                            .color(text_color),
                    )
                    .selectable(false),
                );
            })
            .response
    }
}

impl Widget for Keycap<'_> {
    fn ui(self, ui: &mut egui::Ui) -> egui::Response {
        self.show(ui)
    }
}

/// Pure-Rust `egui` push-to-talk / global shortcut recorder widget.
///
/// # Example
///
/// ```no_run
/// # use skystrike_ui::ff_shortcut_rec::{Shortcut, ShortcutRecorder, ShortcutRecorderState};
/// # fn draw(ui: &mut egui::Ui, talk: &mut Shortcut, others: &[Shortcut], state: &mut ShortcutRecorderState) {
/// let resp = ShortcutRecorder::new("talk_shortcut", Some(talk), others)
///     .clearable(false)
///     .show(ui, state);
/// if let Some(Some(new_shortcut)) = resp.changed_to {
///     *talk = new_shortcut;
/// }
/// # }
/// ```
pub struct ShortcutRecorder<'a> {
    id: Id,
    current: Option<&'a Shortcut>,
    others: &'a [Shortcut],
    config: ShortcutRecorderConfig,
}

impl<'a> ShortcutRecorder<'a> {
    /// Creates a recorder for `current`, checking collisions against `others`.
    pub fn new(
        id_salt: impl Hash + std::fmt::Debug,
        current: Option<&'a Shortcut>,
        others: &'a [Shortcut],
    ) -> Self {
        Self {
            id: Id::new(id_salt),
            current,
            others,
            config: ShortcutRecorderConfig::default(),
        }
    }

    /// Replaces the entire configuration struct.
    pub fn config(mut self, config: ShortcutRecorderConfig) -> Self {
        self.config = config;
        self
    }

    /// Controls whether the `"Remove"` button is shown when a shortcut is set.
    pub fn clearable(mut self, clearable: bool) -> Self {
        self.config.clearable = clearable;
        self
    }

    /// Sets the shortcut display style (`Symbols` vs `PlatformWords`).
    pub fn display_style(mut self, style: DisplayStyle) -> Self {
        self.config.display_style = style;
        self
    }

    /// Enables or disables live held-modifier preview (e.g. `"⌃…"`) while armed.
    pub fn show_live_modifiers(mut self, enabled: bool) -> Self {
        self.config.show_live_modifiers = enabled;
        self
    }

    /// Sets the maximum width in logical points for conflict/warning text.
    pub fn max_problem_width(mut self, width: f32) -> Self {
        self.config.max_problem_width = width.max(60.0);
        self
    }

    /// Aligns the controls row and caption to the trailing (right) edge when
    /// `true`, or to the leading (left) edge when `false`.
    pub fn align_trailing(mut self, trailing: bool) -> Self {
        self.config.align_trailing = trailing;
        self
    }

    /// Renders the widget using caller-owned [`ShortcutRecorderState`].
    pub fn show(
        self,
        ui: &mut egui::Ui,
        state: &mut ShortcutRecorderState,
    ) -> ShortcutRecorderResponse {
        let ctx = ui.ctx().clone();
        let frame_nr = ctx.cumulative_frame_nr();
        let mut action = ShortcutRecorderAction::None;

        // 1. Reconcile active-recorder ownership and disappear detection.
        if state.recording {
            let active = read_active_slot(&ctx);
            let superseded = active.is_some_and(|slot| slot.id != self.id);
            let disappeared = state
                .last_recorded_frame
                .is_some_and(|last| frame_nr > last.saturating_add(1));
            if superseded || disappeared {
                state.stop();
                if disappeared && active.is_some_and(|slot| slot.id == self.id) {
                    write_active_slot(&ctx, None);
                }
                action = ShortcutRecorderAction::Cancelled;
            } else {
                state.last_recorded_frame = Some(frame_nr);
                write_active_slot(
                    &ctx,
                    Some(ActiveRecorderSlot {
                        id: self.id,
                        last_frame: frame_nr,
                    }),
                );
            }
        }

        // 2. Capture and swallow keyboard input when armed.
        if state.recording {
            action = self.poll_recorded_input(&ctx, state);
            if state.recording {
                ctx.request_repaint();
            } else if read_active_slot(&ctx).is_some_and(|slot| slot.id == self.id) {
                write_active_slot(&ctx, None);
            }
        }

        // 3. Render controls + optional conflict/warning caption.
        let p = palette::for_dark(ui.visuals().dark_mode);
        let pre_render_current = match &action {
            ShortcutRecorderAction::Changed(next) => next.as_ref(),
            _ => self.current,
        };
        let keycap_text = state.keycap_text(
            pre_render_current,
            self.config.display_style,
            self.config.show_live_modifiers,
        );
        let show_remove = self.config.clearable && pre_render_current.is_some() && !state.recording;

        let mut clicked_toggle = false;
        let mut clicked_remove = false;

        let outer_align = if self.config.align_trailing {
            Align::Max
        } else {
            Align::Min
        };

        let mut problem = None;

        ui.push_id(self.id, |ui| {
            ui.with_layout(Layout::top_down(outer_align), |ui| {
                ui.spacing_mut().item_spacing.y = STACK_SPACING;

                if self.config.align_trailing {
                    let row_height = ui.spacing().interact_size.y.max(KEYCAP_HEIGHT);
                    ui.allocate_ui_with_layout(
                        Vec2::new(ui.available_width(), row_height),
                        Layout::right_to_left(Align::Center),
                        |ui| {
                            ui.spacing_mut().item_spacing.x = ROW_SPACING;
                            if show_remove && ui.button("Remove").clicked() {
                                clicked_remove = true;
                            }
                            let toggle_label = if state.recording { "Cancel" } else { "Change" };
                            if ui.button(toggle_label).clicked() {
                                clicked_toggle = true;
                            }
                            Keycap::new(&keycap_text).lit(state.recording).show(ui);
                        },
                    );
                } else {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = ROW_SPACING;
                        Keycap::new(&keycap_text).lit(state.recording).show(ui);
                        let toggle_label = if state.recording { "Cancel" } else { "Change" };
                        if ui.button(toggle_label).clicked() {
                            clicked_toggle = true;
                        }
                        if show_remove && ui.button("Remove").clicked() {
                            clicked_remove = true;
                        }
                    });
                }

                // Apply button clicks before rendering the caption so feedback is immediate.
                if clicked_toggle {
                    if state.recording {
                        state.stop();
                        if read_active_slot(&ctx).is_some_and(|slot| slot.id == self.id) {
                            write_active_slot(&ctx, None);
                        }
                        action = ShortcutRecorderAction::Cancelled;
                    } else {
                        state.start();
                        state.last_recorded_frame = Some(frame_nr);
                        write_active_slot(
                            &ctx,
                            Some(ActiveRecorderSlot {
                                id: self.id,
                                last_frame: frame_nr,
                            }),
                        );
                        ctx.request_repaint();
                        action = ShortcutRecorderAction::Started;
                    }
                } else if clicked_remove {
                    action = state.handle_remove();
                    if read_active_slot(&ctx).is_some_and(|slot| slot.id == self.id) {
                        write_active_slot(&ctx, None);
                    }
                }

                // Compute displayed problem after button transitions.
                let effective_current = match &action {
                    ShortcutRecorderAction::Changed(next) => next.as_ref(),
                    _ => self.current,
                };
                problem = state.displayed_problem(effective_current, self.others);
                if let Some(problem) = &problem {
                    let color = if problem.blocking {
                        p.error_text
                    } else {
                        p.warn_text
                    };
                    let width = self
                        .config
                        .max_problem_width
                        .min(ui.available_width().max(1.0));
                    ui.allocate_ui_with_layout(
                        Vec2::new(width, 0.0),
                        Layout::top_down(outer_align),
                        |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&problem.message)
                                        .font(font_body(12.0))
                                        .color(color),
                                )
                                .wrap(),
                            );
                        },
                    );
                }
            });
        });

        let changed_to = match &action {
            ShortcutRecorderAction::Changed(next) => Some(next.clone()),
            _ => None,
        };

        ShortcutRecorderResponse {
            action,
            recording: state.recording,
            problem,
            changed_to,
        }
    }

    /// Renders the widget while automatically storing its [`ShortcutRecorderState`]
    /// in `egui::Context` memory keyed by `self.id` (mirrors SwiftUI `@ViewState`).
    pub fn show_with_memory(self, ui: &mut egui::Ui) -> ShortcutRecorderResponse {
        let state_id = self.id.with("state");
        let mut state = ui
            .ctx()
            .data(|d| d.get_temp::<ShortcutRecorderState>(state_id))
            .unwrap_or_default();
        let response = self.show(ui, &mut state);
        ui.ctx().data_mut(|d| d.insert_temp(state_id, state));
        response
    }

    fn poll_recorded_input(
        &self,
        ctx: &egui::Context,
        state: &mut ShortcutRecorderState,
    ) -> ShortcutRecorderAction {
        let mut captured: Option<Shortcut> = None;
        let mut lost_window_focus = false;
        let mut held_modifiers = BTreeSet::new();

        ctx.input_mut(|input| {
            held_modifiers = Shortcut::modifiers_from_egui(input.modifiers);
            augment_modifiers_from_keys_down(&mut held_modifiers, &input.keys_down);

            for event in &input.events {
                match event {
                    Event::WindowFocused(false) => {
                        lost_window_focus = true;
                        break;
                    }
                    Event::Key {
                        key,
                        physical_key,
                        pressed: true,
                        repeat: false,
                        modifiers,
                    } => {
                        if is_egui_modifier_key(*key) {
                            continue;
                        }
                        let code = egui_key_to_code(*key)
                            .or_else(|| physical_key.and_then(egui_key_to_code));
                        if let Some(code) = code {
                            let mut mods = Shortcut::modifiers_from_egui(*modifiers);
                            if input.keys_down.contains(&Key::SuperLeft)
                                || input.keys_down.contains(&Key::SuperRight)
                            {
                                mods.insert(ShortcutModifier::Cmd);
                            }
                            captured = Some(Shortcut {
                                key_code: code,
                                modifiers: mods,
                            });
                            break;
                        }
                    }
                    _ => {}
                }
            }

            // Swallow keyboard and clipboard/text events while armed so the
            // recorded keys go nowhere else.
            if captured.is_some() {
                input.events.retain(|event| {
                    !matches!(
                        event,
                        Event::Key { .. }
                            | Event::Text(_)
                            | Event::Copy
                            | Event::Cut
                            | Event::Paste(_)
                    )
                });
            } else if !lost_window_focus {
                input.events.retain(|event| {
                    !matches!(
                        event,
                        Event::Text(_) | Event::Copy | Event::Cut | Event::Paste(_)
                    )
                });
            }
        });

        if lost_window_focus {
            state.stop();
            return ShortcutRecorderAction::Cancelled;
        }

        if let Some(shortcut) = captured {
            state.handle_key_event(shortcut, self.others)
        } else {
            state.set_live_modifiers(held_modifiers);
            ShortcutRecorderAction::None
        }
    }
}

fn augment_modifiers_from_keys_down(
    out: &mut BTreeSet<ShortcutModifier>,
    keys_down: &std::collections::HashSet<Key>,
) {
    if keys_down.contains(&Key::ControlLeft) || keys_down.contains(&Key::ControlRight) {
        out.insert(ShortcutModifier::Control);
    }
    if keys_down.contains(&Key::AltLeft) || keys_down.contains(&Key::AltRight) {
        out.insert(ShortcutModifier::Option);
    }
    if keys_down.contains(&Key::ShiftLeft) || keys_down.contains(&Key::ShiftRight) {
        out.insert(ShortcutModifier::Shift);
    }
    if keys_down.contains(&Key::SuperLeft) || keys_down.contains(&Key::SuperRight) {
        out.insert(ShortcutModifier::Cmd);
    }
}

/// Renders a labeled Settings row with `label` on the leading edge and a
/// trailing-aligned [`ShortcutRecorder`] on the right (matching Freefall's
/// `LabeledContent(...) { ShortcutRecorder(...) }`).
pub fn show_shortcut_row(
    ui: &mut egui::Ui,
    label: &str,
    recorder: ShortcutRecorder<'_>,
    state: &mut ShortcutRecorderState,
) -> ShortcutRecorderResponse {
    let p = palette::for_dark(ui.visuals().dark_mode);
    let mut response = None;
    ui.horizontal_top(|ui| {
        ui.label(RichText::new(label).font(font_body(13.5)).color(p.text));
        ui.with_layout(Layout::top_down(Align::Max), |ui| {
            response = Some(recorder.align_trailing(true).show(ui, state));
        });
    });
    response.expect("horizontal_top always executes closure")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::apply_studio_visuals;
    use egui::{PointerButton, Pos2, RawInput, Rect};

    fn key_event(key: Key, modifiers: Modifiers) -> Event {
        Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat: false,
            modifiers,
        }
    }

    fn key_release(key: Key, modifiers: Modifiers) -> Event {
        Event::Key {
            key,
            physical_key: Some(key),
            pressed: false,
            repeat: false,
            modifiers,
        }
    }

    fn find_text_center(shapes: &[egui::epaint::ClippedShape], label: &str) -> Option<Pos2> {
        shapes.iter().find_map(|clipped| {
            let egui::Shape::Text(text) = &clipped.shape else {
                return None;
            };
            (text.galley.text() == label).then(|| text.pos + text.galley.size() * 0.5)
        })
    }

    fn collect_all_text(shapes: &[egui::epaint::ClippedShape]) -> Vec<String> {
        shapes
            .iter()
            .filter_map(|clipped| match &clipped.shape {
                egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
                _ => None,
            })
            .collect()
    }

    fn run_frame(
        ctx: &egui::Context,
        events: Vec<Event>,
        mut add_contents: impl FnMut(&mut egui::Ui),
    ) -> egui::FullOutput {
        let mut out = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 400.0))),
                events,
                ..Default::default()
            },
            |ui| {
                egui::CentralPanel::default().show(ui, |ui| add_contents(ui));
            },
        );
        out.textures_delta.clear();
        out
    }

    fn click_pos(
        ctx: &egui::Context,
        pos: Pos2,
        mut add_contents: impl FnMut(&mut egui::Ui),
    ) -> egui::FullOutput {
        let mut last_out = None;
        for pressed in [true, false] {
            last_out = Some(run_frame(
                ctx,
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
                &mut add_contents,
            ));
        }
        last_out.expect("two frames rendered")
    }

    #[test]
    fn shortcut_parse_display_words_and_serde_roundtrip() {
        let talk = Shortcut::parse("ctrl+space").expect("parse ctrl+space");
        assert_eq!(talk, Shortcut::default_talk());
        assert_eq!(talk.display(), "⌃Space");
        assert_eq!(
            talk.display_styled(DisplayStyle::PlatformWords),
            "Ctrl+Space"
        );
        assert_eq!(talk.words(), "Control and Space");
        assert_eq!(talk.carbon_modifiers(), 0x1000);
        assert_eq!(talk.win32_modifiers(), 0x0002);

        let open = Shortcut::parse("shift+cmd+space").expect("parse shift+cmd+space");
        assert_eq!(open, Shortcut::default_open());
        assert_eq!(open.display(), "⇧⌘Space");
        assert_eq!(
            open.display_styled(DisplayStyle::PlatformWords),
            "Shift+Win+Space"
        );
        assert_eq!(open.words(), "Shift, Command and Space");

        let complex = Shortcut::parse("opt+cmd+k").expect("parse opt+cmd+k");
        assert_eq!(complex.display(), "⌥⌘K");
        assert_eq!(complex.words(), "Option, Command and K");

        let plus = Shortcut::parse("cmd++").expect("parse cmd++");
        assert_eq!(plus.key_code, 24);
        assert_eq!(plus.display(), "⌘=");

        let f13 = Shortcut::new(105, []);
        assert!(f13.is_function_key());
        assert_eq!(f13.display(), "F13");
        assert_eq!(f13.words(), "F13");

        let fallback = Shortcut::new(999, []);
        assert_eq!(fallback.display(), "Key 999");

        // Error variants
        assert!(matches!(
            "".parse::<Shortcut>(),
            Err(ShortcutParseError::InvalidCombo(_))
        ));
        assert!(matches!(
            "ctrl+shift".parse::<Shortcut>(),
            Err(ShortcutParseError::MissingPrimaryKey(_))
        ));
        assert!(matches!(
            "ctrl+a+b".parse::<Shortcut>(),
            Err(ShortcutParseError::MultiplePrimaryKeys(_))
        ));
        assert!(matches!(
            "fn+space".parse::<Shortcut>(),
            Err(ShortcutParseError::UnsupportedModifier { key: "fn", .. })
        ));

        // JSON roundtrip
        let json = serde_json::to_string(&complex).expect("serialize");
        let restored: Shortcut = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored, complex);
    }

    #[test]
    fn egui_key_and_modifier_conversions_roundtrip() {
        let sample_keys = [
            Key::Space,
            Key::Escape,
            Key::Enter,
            Key::Tab,
            Key::Backspace,
            Key::Delete,
            Key::ArrowLeft,
            Key::ArrowRight,
            Key::ArrowUp,
            Key::ArrowDown,
            Key::A,
            Key::K,
            Key::Z,
            Key::Num0,
            Key::Num9,
            Key::F1,
            Key::F12,
            Key::F20,
            Key::Slash,
            Key::Period,
            Key::Backtick,
        ];
        for key in sample_keys {
            let code = egui_key_to_code(key).expect("key should map");
            assert_eq!(code_to_egui_key(code), Some(key));
        }

        // Bare modifier keys must not convert to primary shortcuts.
        for mod_key in [
            Key::ShiftLeft,
            Key::ShiftRight,
            Key::ControlLeft,
            Key::ControlRight,
            Key::AltLeft,
            Key::AltRight,
            Key::SuperLeft,
            Key::SuperRight,
        ] {
            assert!(is_egui_modifier_key(mod_key));
            assert_eq!(egui_key_to_code(mod_key), None);
            assert_eq!(Shortcut::from_egui(mod_key, Modifiers::CTRL), None);
        }

        // On Windows/Linux egui sets both `ctrl` and `command` for Ctrl presses;
        // verify it maps strictly to Control and not Cmd.
        let win_ctrl = Modifiers {
            ctrl: true,
            command: true,
            ..Modifiers::NONE
        };
        let s = Shortcut::from_egui(Key::Space, win_ctrl).expect("ctrl+space");
        assert_eq!(s, Shortcut::default_talk());

        // Roundtrip to egui KeyboardShortcut
        let egui_sc = s.to_egui().expect("to_egui");
        assert_eq!(egui_sc.logical_key, Key::Space);
        assert!(egui_sc.modifiers.ctrl);
        assert!(!egui_sc.modifiers.alt);
        assert!(!egui_sc.modifiers.shift);
    }

    #[test]
    fn shortcut_rules_match_freefall_policy() {
        // Plain and modified Esc are always blocking.
        let esc = Shortcut::parse("escape").unwrap();
        let ctrl_esc = Shortcut::parse("control+escape").unwrap();
        assert_eq!(
            ShortcutRules::conflict(&esc, None),
            Some(ShortcutConflict {
                message: "Esc is kept for stopping: Esc twice always stops everything.".to_owned(),
                blocking: true,
            })
        );
        assert!(!ShortcutRules::allowed(&esc, None));
        assert!(!ShortcutRules::allowed(&ctrl_esc, None));
        assert!(
            ShortcutRules::conflict_with_others(&ctrl_esc, std::slice::from_ref(&ctrl_esc))
                .unwrap()
                .message
                .contains("Esc")
        );

        // Bare letter or Shift+letter is blocked; bare function key is allowed.
        assert!(!ShortcutRules::allowed(
            &Shortcut::parse("k").unwrap(),
            None
        ));
        assert!(!ShortcutRules::allowed(
            &Shortcut::parse("shift+k").unwrap(),
            None
        ));
        assert!(ShortcutRules::allowed(&Shortcut::new(105, []), None)); // F13

        // Known macOS blocking shortcut (Spotlight).
        let spotlight = Shortcut::parse("cmd+space").unwrap();
        let c = ShortcutRules::conflict(&spotlight, None).expect("spotlight conflict");
        assert!(c.blocking);
        assert_eq!(c.message, "⌘Space is used by macOS for Spotlight.");
        assert!(!ShortcutRules::allowed(&spotlight, None));

        // Soft warning (Ctrl+Space input source) is allowed with warning.
        let talk = Shortcut::default_talk();
        let soft = ShortcutRules::conflict(&talk, None).expect("soft warning");
        assert!(!soft.blocking);
        assert!(soft.message.contains("input source"));
        assert!(ShortcutRules::allowed(&talk, None));

        // Paired collision (`other`) vs multi-shortcut collision (`others`).
        let k = Shortcut::parse("ctrl+alt+k").unwrap();
        assert_eq!(
            ShortcutRules::conflict(&k, Some(&k)).unwrap().message,
            "Talk and stop need different shortcuts."
        );
        let dup = ShortcutRules::conflict_with_others(&k, std::slice::from_ref(&k)).expect("dup");
        assert!(dup.blocking);
        assert_eq!(
            dup.message,
            "⌃⌥K is already a Freefall shortcut. Each one needs its own keys."
        );

        // Clean shortcuts have no conflict.
        assert_eq!(
            ShortcutRules::conflict(&Shortcut::fallback_talk(), None),
            None
        );
        assert_eq!(
            ShortcutRules::conflict(&Shortcut::default_open(), None),
            None
        );
        assert_eq!(
            ShortcutRules::conflict(&Shortcut::parse("control+option+cmd+.").unwrap(), None),
            None
        );
    }

    #[test]
    fn recorder_state_machine_handles_all_transitions() {
        let mut state = ShortcutRecorderState::new();
        let talk = Shortcut::default_talk();
        let open = Shortcut::default_open();
        let others = vec![open.clone()];

        // Idle keycap & displayed soft warning from `current`.
        assert!(!state.is_recording());
        assert_eq!(
            state.keycap_text(Some(&talk), DisplayStyle::Symbols, false),
            "⌃Space"
        );
        assert_eq!(
            state.keycap_text(None, DisplayStyle::Symbols, false),
            "None"
        );
        let existing_warn = state
            .displayed_problem(Some(&talk), &others)
            .expect("existing soft warning");
        assert!(!existing_warn.blocking);

        // Events while idle do nothing.
        assert_eq!(
            state.handle_key_event(Shortcut::fallback_talk(), &others),
            ShortcutRecorderAction::None
        );

        // Start recording -> keycap shows "Press keys" (or live modifiers when enabled).
        state.start();
        assert!(state.is_recording());
        assert_eq!(
            state.keycap_text(Some(&talk), DisplayStyle::Symbols, false),
            "Press keys"
        );
        state.set_live_modifiers(BTreeSet::from([ShortcutModifier::Control]));
        assert_eq!(
            state.keycap_text(Some(&talk), DisplayStyle::Symbols, true),
            "⌃…"
        );
        assert_eq!(
            state.keycap_text(Some(&talk), DisplayStyle::PlatformWords, true),
            "Ctrl+…"
        );

        // Plain Esc cancels without setting problem.
        assert_eq!(
            state.handle_key_event(Shortcut::parse("escape").unwrap(), &others),
            ShortcutRecorderAction::Cancelled
        );
        assert!(!state.is_recording());
        assert_eq!(state.problem(), None);

        // Blocking conflict (collision with `others`) rejects and latches problem.
        state.start();
        let rejected = state.handle_key_event(open.clone(), &others);
        assert!(matches!(
            rejected,
            ShortcutRecorderAction::Rejected {
                attempted,
                conflict: ShortcutConflict { blocking: true, .. }
            } if attempted == open
        ));
        assert!(!state.is_recording());
        assert!(state.problem().is_some_and(|p| p.blocking));

        // Soft conflict (Ctrl+Space) keeps the shortcut AND latches the warning.
        state.start();
        assert_eq!(
            state.handle_key_event(talk.clone(), &others),
            ShortcutRecorderAction::Changed(Some(talk.clone()))
        );
        assert!(!state.is_recording());
        assert!(state.problem().is_some_and(|p| !p.blocking));

        // Clean shortcut clears problem and updates.
        let clean = Shortcut::fallback_talk();
        state.start();
        assert_eq!(
            state.handle_key_event(clean.clone(), &others),
            ShortcutRecorderAction::Changed(Some(clean))
        );
        assert_eq!(state.problem(), None);

        // Remove clears problem and emits Changed(None).
        state.start();
        let _ = state.handle_key_event(Shortcut::parse("cmd+space").unwrap(), &others);
        assert!(state.problem().is_some());
        assert_eq!(state.handle_remove(), ShortcutRecorderAction::Changed(None));
        assert_eq!(state.problem(), None);
    }

    #[test]
    fn shortcut_bindings_sanitize_enforces_invariants() {
        let mut bindings = ShortcutBindings {
            talk: Shortcut::parse("cmd+space").unwrap(), // blocked Spotlight
            open: Some(Shortcut::default_talk()),        // collides with sanitized talk
            stop: Some(Shortcut::parse("escape").unwrap()), // blocked Esc
        };
        bindings.sanitize();
        assert_eq!(bindings.talk, Shortcut::default_talk());
        assert_eq!(bindings.stop, None);
        assert_eq!(bindings.open, None);
    }

    #[test]
    fn egui_recorder_captures_consumes_and_cancels_keys() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut current = Some(Shortcut::default_talk());
        let others = vec![Shortcut::default_open()];
        let mut state = ShortcutRecorderState::new();

        // Frame 1: locate "Change" button.
        let out = run_frame(&ctx, vec![], |ui| {
            ShortcutRecorder::new("talk", current.as_ref(), &others).show(ui, &mut state);
        });
        let texts = collect_all_text(&out.shapes);
        assert!(texts.iter().any(|t| t == "⌃Space"));
        assert!(texts.iter().any(|t| t == "Change"));
        assert!(!texts.iter().any(|t| t == "Remove")); // clearable = false

        let change_pos = find_text_center(&out.shapes, "Change").expect("Change button");

        // Frame 2-3: click "Change" -> armed!
        let mut last_resp = None;
        let _ = click_pos(&ctx, change_pos, |ui| {
            last_resp =
                Some(ShortcutRecorder::new("talk", current.as_ref(), &others).show(ui, &mut state));
        });
        assert_eq!(last_resp.unwrap().action, ShortcutRecorderAction::Started);
        assert!(state.is_recording());
        assert!(is_any_recorder_active(&ctx));

        // Next frame reflects armed UI ("Press keys" + "Cancel").
        let out = run_frame(&ctx, vec![], |ui| {
            ShortcutRecorder::new("talk", current.as_ref(), &others).show(ui, &mut state);
        });
        let texts = collect_all_text(&out.shapes);
        assert!(texts.iter().any(|t| t == "Press keys"));
        assert!(texts.iter().any(|t| t == "Cancel"));

        // Clicking "Cancel" stops recording without mutating the binding.
        let cancel_pos = find_text_center(&out.shapes, "Cancel").expect("Cancel button");
        let mut cancel_resp = None;
        let _ = click_pos(&ctx, cancel_pos, |ui| {
            cancel_resp =
                Some(ShortcutRecorder::new("talk", current.as_ref(), &others).show(ui, &mut state));
        });
        assert_eq!(
            cancel_resp.unwrap().action,
            ShortcutRecorderAction::Cancelled
        );
        assert!(!state.is_recording());
        assert_eq!(current, Some(Shortcut::default_talk()));

        // Arm again for key capture tests.
        state.start();
        let _ = run_frame(&ctx, vec![], |ui| {
            ShortcutRecorder::new("talk", current.as_ref(), &others).show(ui, &mut state);
        });

        // Frame 3: pressing a bare modifier key does NOT terminate recording.
        let mut leaked_ctrl = false;
        let _ = run_frame(
            &ctx,
            vec![key_event(Key::ControlLeft, Modifiers::CTRL)],
            |ui| {
                let resp =
                    ShortcutRecorder::new("talk", current.as_ref(), &others).show(ui, &mut state);
                assert_eq!(resp.action, ShortcutRecorderAction::None);
                leaked_ctrl = ui.input(|i| i.key_pressed(Key::Space));
            },
        );
        assert!(state.is_recording());
        assert!(!leaked_ctrl);

        // Frame 4: press Ctrl+Shift+Space -> accepted, stops recording, and consumes event!
        let mut leaked_space = true;
        let mut leaked_text = true;
        let _ = run_frame(
            &ctx,
            vec![
                key_event(Key::Space, Modifiers::CTRL | Modifiers::SHIFT),
                Event::Text(" ".to_owned()),
            ],
            |ui| {
                let resp =
                    ShortcutRecorder::new("talk", current.as_ref(), &others).show(ui, &mut state);
                if let Some(next) = resp.changed_to {
                    current = next;
                }
                leaked_space = ui.input(|i| i.key_pressed(Key::Space));
                leaked_text = ui.input(|i| i.events.iter().any(|e| matches!(e, Event::Text(_))));
            },
        );
        assert!(!state.is_recording());
        assert!(!is_any_recorder_active(&ctx));
        assert_eq!(current, Some(Shortcut::fallback_talk()));
        assert!(!leaked_space, "recorded key must be consumed");
        assert!(!leaked_text, "stray text event must be consumed");

        // Frame 5: arm again and press plain Esc -> cancels and consumes Esc!
        state.start();
        let mut leaked_esc = true;
        let _ = run_frame(&ctx, vec![key_event(Key::Escape, Modifiers::NONE)], |ui| {
            let resp =
                ShortcutRecorder::new("talk", current.as_ref(), &others).show(ui, &mut state);
            assert_eq!(resp.action, ShortcutRecorderAction::Cancelled);
            leaked_esc = ui.input(|i| i.key_pressed(Key::Escape));
        });
        assert!(!state.is_recording());
        assert!(!leaked_esc, "cancel Esc must be consumed");
        assert_eq!(current, Some(Shortcut::fallback_talk()));

        // Frame 6: arm and press a key-release only -> remains recording.
        state.start();
        let _ = run_frame(
            &ctx,
            vec![key_release(Key::K, Modifiers::CTRL | Modifiers::ALT)],
            |ui| {
                let resp =
                    ShortcutRecorder::new("talk", current.as_ref(), &others).show(ui, &mut state);
                assert_eq!(resp.action, ShortcutRecorderAction::None);
            },
        );
        assert!(state.is_recording());
    }

    #[test]
    fn egui_recorder_rejects_conflicts_and_supports_clearable_remove() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut open = Some(Shortcut::default_open());
        let others = vec![Shortcut::default_talk()];
        let mut state = ShortcutRecorderState::new();

        // Arm and press Spotlight (Cmd+Space) -> rejected, binding unchanged, error shown.
        state.start();
        let out = run_frame(
            &ctx,
            vec![key_event(Key::Space, Modifiers::MAC_CMD)],
            |ui| {
                let resp = ShortcutRecorder::new("open", open.as_ref(), &others)
                    .clearable(true)
                    .show(ui, &mut state);
                assert!(matches!(
                    resp.action,
                    ShortcutRecorderAction::Rejected { .. }
                ));
                assert_eq!(resp.changed_to, None);
            },
        );
        assert_eq!(open, Some(Shortcut::default_open()));
        let texts = collect_all_text(&out.shapes);
        assert!(texts.iter().any(|t| t.contains("Spotlight")));

        // Locate "Remove" button (visible because clearable && Some && !recording).
        let remove_pos = find_text_center(&out.shapes, "Remove").expect("Remove button");
        let _ = click_pos(&ctx, remove_pos, |ui| {
            let resp = ShortcutRecorder::new("open", open.as_ref(), &others)
                .clearable(true)
                .show(ui, &mut state);
            if let Some(next) = resp.changed_to {
                open = next;
            }
        });
        assert_eq!(open, None);
        assert_eq!(state.problem(), None);
        let out = run_frame(&ctx, vec![], |ui| {
            ShortcutRecorder::new("open", open.as_ref(), &others)
                .clearable(true)
                .show(ui, &mut state);
        });
        let texts = collect_all_text(&out.shapes);
        assert!(texts.iter().any(|t| t == "None"));
        assert!(!texts.iter().any(|t| t == "Remove"));
    }

    #[test]
    fn egui_recorders_enforce_single_active_disappear_and_focus_loss() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let talk = Shortcut::default_talk();
        let open = Shortcut::default_open();
        let mut state_a = ShortcutRecorderState::new();
        let mut state_b = ShortcutRecorderState::new();

        // Start recorder A on frame 1.
        state_a.start();
        let _ = run_frame(&ctx, vec![], |ui| {
            ShortcutRecorder::new("rec_a", Some(&talk), std::slice::from_ref(&open))
                .show(ui, &mut state_a);
            ShortcutRecorder::new("rec_b", Some(&open), std::slice::from_ref(&talk))
                .show(ui, &mut state_b);
        });
        assert!(state_a.is_recording());
        assert!(!state_b.is_recording());

        // Click "Change" on recorder B -> recorder A stops on next pass.
        let out = run_frame(&ctx, vec![], |ui| {
            ShortcutRecorder::new("rec_a", Some(&talk), std::slice::from_ref(&open))
                .show(ui, &mut state_a);
            ShortcutRecorder::new("rec_b", Some(&open), std::slice::from_ref(&talk))
                .show(ui, &mut state_b);
        });
        let change_b = find_text_center(&out.shapes, "Change").expect("Change button on B");
        let _ = click_pos(&ctx, change_b, |ui| {
            ShortcutRecorder::new("rec_a", Some(&talk), std::slice::from_ref(&open))
                .show(ui, &mut state_a);
            ShortcutRecorder::new("rec_b", Some(&open), std::slice::from_ref(&talk))
                .show(ui, &mut state_b);
        });
        assert!(state_b.is_recording());
        // Next frame reconciles recorder A seeing B owns the active slot.
        let _ = run_frame(&ctx, vec![], |ui| {
            ShortcutRecorder::new("rec_a", Some(&talk), std::slice::from_ref(&open))
                .show(ui, &mut state_a);
            ShortcutRecorder::new("rec_b", Some(&open), std::slice::from_ref(&talk))
                .show(ui, &mut state_b);
        });
        assert!(!state_a.is_recording());
        assert!(state_b.is_recording());

        // Window focus loss cancels active recorder B.
        let _ = run_frame(&ctx, vec![Event::WindowFocused(false)], |ui| {
            ShortcutRecorder::new("rec_b", Some(&open), std::slice::from_ref(&talk))
                .show(ui, &mut state_b);
        });
        assert!(!state_b.is_recording());
        assert!(!is_any_recorder_active(&ctx));

        // Disappearing for >1 frame stops recording on return (onDisappear parity).
        state_b.start();
        let _ = run_frame(&ctx, vec![], |ui| {
            ShortcutRecorder::new("rec_b", Some(&open), std::slice::from_ref(&talk))
                .show(ui, &mut state_b);
        });
        assert!(state_b.is_recording());
        // Render two frames without recorder B mounted.
        for _ in 0..2 {
            let _ = run_frame(&ctx, vec![], |ui| {
                ui.label("other settings pane");
            });
        }
        assert!(!is_any_recorder_active(&ctx));
        // Remount recorder B -> automatically cancelled.
        let _ = run_frame(&ctx, vec![], |ui| {
            let resp = ShortcutRecorder::new("rec_b", Some(&open), std::slice::from_ref(&talk))
                .show(ui, &mut state_b);
            assert_eq!(resp.action, ShortcutRecorderAction::Cancelled);
        });
        assert!(!state_b.is_recording());
    }

    #[test]
    fn show_with_memory_and_labeled_row_render_in_light_and_dark_themes() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut talk = Shortcut::default_talk();
        let others = vec![Shortcut::default_open()];
        let mut row_state = ShortcutRecorderState::new();

        for theme in [egui::Theme::Dark, egui::Theme::Light] {
            ctx.set_theme(theme);
            let out = run_frame(&ctx, vec![], |ui| {
                let _ = ShortcutRecorder::new("mem_rec", Some(&talk), &others)
                    .align_trailing(false)
                    .display_style(DisplayStyle::PlatformWords)
                    .show_with_memory(ui);
                let resp = show_shortcut_row(
                    ui,
                    "Push to talk (hold)",
                    ShortcutRecorder::new("row_rec", Some(&talk), &others),
                    &mut row_state,
                );
                if let Some(Some(next)) = resp.changed_to {
                    talk = next;
                }
            });
            let texts = collect_all_text(&out.shapes);
            assert!(texts.iter().any(|t| t == "Ctrl+Space"));
            assert!(texts.iter().any(|t| t == "Push to talk (hold)"));
            assert!(texts.iter().any(|t| t == "⌃Space"));
        }

        // Verify `show_with_memory` persists armed state across frames and captures a key.
        let out = run_frame(&ctx, vec![], |ui| {
            let _ = ShortcutRecorder::new("mem_capture", Some(&talk), &others).show_with_memory(ui);
        });
        let change_pos = find_text_center(&out.shapes, "Change").expect("Change button");
        let _ = click_pos(&ctx, change_pos, |ui| {
            let _ = ShortcutRecorder::new("mem_capture", Some(&talk), &others).show_with_memory(ui);
        });
        let mut captured = None;
        let _ = run_frame(
            &ctx,
            vec![key_event(Key::K, Modifiers::CTRL | Modifiers::ALT)],
            |ui| {
                let resp =
                    ShortcutRecorder::new("mem_capture", Some(&talk), &others).show_with_memory(ui);
                captured = resp.changed_to;
            },
        );
        assert_eq!(captured, Some(Shortcut::parse("ctrl+alt+k")));
    }
}
