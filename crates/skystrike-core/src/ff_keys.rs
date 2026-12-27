//! Pure-Rust key name normalization, shortcut chord parsing, Windows virtual-key
//! (`VK_*`) mapping, and macOS Quartz keycode / modifier flag tables.
//!
//! Clean-room port of Freefall's `act/keys.py`, `FreefallCore/Keys.swift`, and
//! `act/windows.py` (`VK_NAMES` + `EXTENDED_VKS`). Pure data and deterministic
//! functions with zero platform FFI dependencies so parsers, safety gates, and
//! tests can run anywhere.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Windows `VK_ESCAPE`.
pub const VK_ESCAPE: u16 = 0x1B;

/// macOS Quartz ANSI key code for Escape.
pub const MACOS_ESCAPE_KEY_CODE: u16 = 53;

/// `SendInput` `KEYBDINPUT::dwFlags` bit for extended keys (arrows, navigation,
/// Win keys, right Ctrl/Alt, Insert/Delete, NumLock/ScrollLock/PrintScreen).
pub const KEYEVENTF_EXTENDEDKEY: u32 = 0x0001;

/// `SendInput` `KEYBDINPUT::dwFlags` bit for key-up events.
pub const KEYEVENTF_KEYUP: u32 = 0x0002;

/// `SendInput` `KEYBDINPUT::dwFlags` bit for Unicode scan-code events.
pub const KEYEVENTF_UNICODE: u32 = 0x0004;

/// `CGEventFlags` bitmask for Shift (left or right).
pub const MOD_FLAG_SHIFT: u64 = 0x0002_0000;

/// `CGEventFlags` bitmask for Control (left or right).
pub const MOD_FLAG_CONTROL: u64 = 0x0004_0000;

/// `CGEventFlags` bitmask for Option / Alt (left or right).
pub const MOD_FLAG_OPTION: u64 = 0x0008_0000;

/// `CGEventFlags` bitmask for Command / Win / Super / Meta (left or right).
pub const MOD_FLAG_CMD: u64 = 0x0010_0000;

/// `CGEventFlags` bitmask for Fn.
pub const MOD_FLAG_FN: u64 = 0x0080_0000;

/// All canonical key names accepted by the shared Freefall grammar (88 keys).
pub const CANONICAL_KEYS: &[&str] = &[
    // letters
    "a",
    "s",
    "d",
    "f",
    "h",
    "g",
    "z",
    "x",
    "c",
    "v",
    "b",
    "q",
    "w",
    "e",
    "r",
    "y",
    "t",
    "o",
    "u",
    "i",
    "p",
    "l",
    "j",
    "k",
    "n",
    "m",
    // digits
    "1",
    "2",
    "3",
    "4",
    "6",
    "5",
    "9",
    "7",
    "8",
    "0",
    // punctuation
    "=",
    "+",
    "-",
    "]",
    "[",
    "'",
    ";",
    "\\",
    ",",
    "/",
    ".",
    "`",
    // named keys
    "return",
    "tab",
    "space",
    "delete",
    "escape",
    "forwarddelete",
    "home",
    "end",
    "pageup",
    "pagedown",
    "left",
    "right",
    "down",
    "up",
    "help",
    "capslock",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
    "f7",
    "f8",
    "f9",
    "f10",
    "f11",
    "f12",
    "volumeup",
    "volumedown",
    "mute",
    // modifiers
    "cmd",
    "shift",
    "option",
    "control",
    "fn",
    "rightcmd",
    "rightshift",
    "rightoption",
    "rightcontrol",
];

/// All canonical modifier key names.
pub const MODIFIERS: &[&str] = &[
    "shift",
    "control",
    "option",
    "cmd",
    "fn",
    "rightshift",
    "rightcontrol",
    "rightoption",
    "rightcmd",
];

/// Alias-to-canonical mapping table (43 entries, matching `act/keys.py`).
pub const KEY_ALIASES: &[(&str, &str)] = &[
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

/// Windows virtual-key codes that require `KEYEVENTF_EXTENDEDKEY` in `SendInput`.
pub const EXTENDED_VKS: &[u16] = &[
    0x2D, // VK_INSERT
    0x2E, // VK_DELETE (forwarddelete)
    0x24, // VK_HOME
    0x23, // VK_END
    0x21, // VK_PRIOR (pageup)
    0x22, // VK_NEXT (pagedown)
    0x25, // VK_LEFT
    0x26, // VK_UP
    0x27, // VK_RIGHT
    0x28, // VK_DOWN
    0x90, // VK_NUMLOCK
    0x2C, // VK_SNAPSHOT (PrintScreen)
    0x91, // VK_SCROLL
    0x5B, // VK_LWIN (cmd)
    0x5C, // VK_RWIN (rightcmd)
    0xA3, // VK_RCONTROL (rightcontrol)
    0xA5, // VK_RMENU (rightoption)
];

/// Target platform semantics for key normalization.
///
/// On Windows, the literal `"delete"` key refers to forward delete (`VK_DELETE`,
/// `0x2E`) while `"backspace"` / `"bksp"` normalize to `"delete"` (`VK_BACK`,
/// `0x08`). On macOS, `"delete"` stays `"delete"` (Quartz key code `51`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KeyPlatform {
    Windows,
    MacOs,
}

impl KeyPlatform {
    /// Returns the compile-time host platform (`Windows` on `cfg(windows)`,
    /// `MacOs` otherwise, matching `sys.platform == "win32"` in `keys.py`).
    #[must_use]
    pub const fn current() -> Self {
        if cfg!(windows) {
            Self::Windows
        } else {
            Self::MacOs
        }
    }
}

/// Errors produced when normalizing keys, parsing chords, or resolving Windows VKs.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum KeyError {
    #[error("unknown key: {0:?}")]
    UnknownKey(String),
    #[error("invalid shortcut combo: {0:?}")]
    InvalidCombo(String),
    #[error("unavailable key on Windows: {0:?}")]
    UnavailableOnWindows(String),
}

/// A resolved Windows virtual-key descriptor for a canonical key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WindowsVk {
    /// Canonical key name from the shared Freefall grammar.
    pub canonical: &'static str,
    /// Windows `VK_*` virtual-key code (`wVk` in `KEYBDINPUT`).
    pub vk: u16,
    /// Whether `KEYEVENTF_EXTENDEDKEY` must be set when injecting via `SendInput`.
    pub extended: bool,
}

impl WindowsVk {
    /// Returns `KEYBDINPUT::dwFlags` for a key-down (`up == false`) or key-up (`up == true`) event.
    #[must_use]
    pub const fn keybd_flags(self, up: bool) -> u32 {
        let mut flags = if up { KEYEVENTF_KEYUP } else { 0 };
        if self.extended {
            flags |= KEYEVENTF_EXTENDEDKEY;
        }
        flags
    }
}

/// A parsed and normalized shortcut chord (e.g. `"cmd+shift+t"`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ShortcutChord {
    /// Canonical key names in chord order.
    pub keys: Vec<&'static str>,
    /// Bitwise OR of `MOD_FLAG_*` values for all modifiers in `keys`.
    pub modifier_flags: u64,
}

impl ShortcutChord {
    /// Parses a shortcut combo using the current platform's normalization rules.
    pub fn parse(combo: &str) -> Result<Self, KeyError> {
        Self::parse_for_platform(combo, KeyPlatform::current())
    }

    /// Parses a shortcut combo using explicit platform normalization rules.
    pub fn parse_for_platform(combo: &str, platform: KeyPlatform) -> Result<Self, KeyError> {
        let keys = parse_combo_for_platform(combo, platform)
            .ok_or_else(|| KeyError::InvalidCombo(combo.to_string()))?;
        let modifier_flags = flags_for(&keys);
        Ok(Self {
            keys,
            modifier_flags,
        })
    }

    /// Iterates over the modifier keys present in this chord.
    pub fn modifiers(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.keys.iter().copied().filter(|k| is_modifier(k))
    }

    /// Iterates over the non-modifier keys present in this chord.
    pub fn non_modifiers(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.keys.iter().copied().filter(|k| !is_modifier(k))
    }

    /// Resolves every key in the chord to its Windows virtual-key descriptor.
    pub fn to_windows_vks(&self) -> Result<Vec<WindowsVk>, KeyError> {
        self.keys
            .iter()
            .map(|&canonical| resolve_windows_vk(canonical))
            .collect()
    }

    /// Formats the normalized chord back into canonical `a+b+c` notation.
    ///
    /// Note that `["cmd", "+"]` naturally formats as `"cmd++"`.
    #[must_use]
    pub fn canonical_string(&self) -> String {
        self.keys.join("+")
    }
}

/// Returns the static canonical key string if `key` is already a known canonical key.
#[must_use]
pub fn canonical_key(key: &str) -> Option<&'static str> {
    match key {
        // letters
        "a" => Some("a"),
        "s" => Some("s"),
        "d" => Some("d"),
        "f" => Some("f"),
        "h" => Some("h"),
        "g" => Some("g"),
        "z" => Some("z"),
        "x" => Some("x"),
        "c" => Some("c"),
        "v" => Some("v"),
        "b" => Some("b"),
        "q" => Some("q"),
        "w" => Some("w"),
        "e" => Some("e"),
        "r" => Some("r"),
        "y" => Some("y"),
        "t" => Some("t"),
        "o" => Some("o"),
        "u" => Some("u"),
        "i" => Some("i"),
        "p" => Some("p"),
        "l" => Some("l"),
        "j" => Some("j"),
        "k" => Some("k"),
        "n" => Some("n"),
        "m" => Some("m"),
        // digits
        "1" => Some("1"),
        "2" => Some("2"),
        "3" => Some("3"),
        "4" => Some("4"),
        "6" => Some("6"),
        "5" => Some("5"),
        "9" => Some("9"),
        "7" => Some("7"),
        "8" => Some("8"),
        "0" => Some("0"),
        // punctuation
        "=" => Some("="),
        "+" => Some("+"),
        "-" => Some("-"),
        "]" => Some("]"),
        "[" => Some("["),
        "'" => Some("'"),
        ";" => Some(";"),
        "\\" => Some("\\"),
        "," => Some(","),
        "/" => Some("/"),
        "." => Some("."),
        "`" => Some("`"),
        // named keys
        "return" => Some("return"),
        "tab" => Some("tab"),
        "space" => Some("space"),
        "delete" => Some("delete"),
        "escape" => Some("escape"),
        "forwarddelete" => Some("forwarddelete"),
        "home" => Some("home"),
        "end" => Some("end"),
        "pageup" => Some("pageup"),
        "pagedown" => Some("pagedown"),
        "left" => Some("left"),
        "right" => Some("right"),
        "down" => Some("down"),
        "up" => Some("up"),
        "help" => Some("help"),
        "capslock" => Some("capslock"),
        "f1" => Some("f1"),
        "f2" => Some("f2"),
        "f3" => Some("f3"),
        "f4" => Some("f4"),
        "f5" => Some("f5"),
        "f6" => Some("f6"),
        "f7" => Some("f7"),
        "f8" => Some("f8"),
        "f9" => Some("f9"),
        "f10" => Some("f10"),
        "f11" => Some("f11"),
        "f12" => Some("f12"),
        "volumeup" => Some("volumeup"),
        "volumedown" => Some("volumedown"),
        "mute" => Some("mute"),
        // modifiers
        "cmd" => Some("cmd"),
        "shift" => Some("shift"),
        "option" => Some("option"),
        "control" => Some("control"),
        "fn" => Some("fn"),
        "rightcmd" => Some("rightcmd"),
        "rightshift" => Some("rightshift"),
        "rightoption" => Some("rightoption"),
        "rightcontrol" => Some("rightcontrol"),
        _ => None,
    }
}

/// Resolves a lowercase alias to its canonical key name, if it is an alias.
#[must_use]
pub fn resolve_alias(alias: &str) -> Option<&'static str> {
    match alias {
        "command" | "meta" | "super" | "win" | "⌘" => Some("cmd"),
        "rightwin" => Some("rightcmd"),
        "rightalt" => Some("rightoption"),
        "rightctrl" => Some("rightcontrol"),
        "alt" | "opt" | "⌥" => Some("option"),
        "ctrl" | "ctl" | "⌃" => Some("control"),
        "⇧" => Some("shift"),
        "enter" | "ret" | "↩" => Some("return"),
        "esc" => Some("escape"),
        "backspace" | "bksp" => Some("delete"),
        "del" => Some("forwarddelete"),
        "pgup" | "page_up" => Some("pageup"),
        "pgdn" | "page_down" => Some("pagedown"),
        "arrowleft" => Some("left"),
        "arrowright" => Some("right"),
        "arrowup" => Some("up"),
        "arrowdown" => Some("down"),
        "spacebar" => Some("space"),
        "minus" => Some("-"),
        "equal" | "equals" => Some("="),
        "comma" => Some(","),
        "period" => Some("."),
        "slash" => Some("/"),
        "backslash" => Some("\\"),
        "semicolon" => Some(";"),
        "quote" => Some("'"),
        "backtick" | "grave" => Some("`"),
        "plus" => Some("+"),
        _ => None,
    }
}

/// Returns the macOS Quartz ANSI virtual key code for a canonical key name.
#[must_use]
pub fn macos_keycode(canonical: &str) -> Option<u16> {
    let code = match canonical {
        // letters
        "a" => 0,
        "s" => 1,
        "d" => 2,
        "f" => 3,
        "h" => 4,
        "g" => 5,
        "z" => 6,
        "x" => 7,
        "c" => 8,
        "v" => 9,
        "b" => 11,
        "q" => 12,
        "w" => 13,
        "e" => 14,
        "r" => 15,
        "y" => 16,
        "t" => 17,
        "o" => 31,
        "u" => 32,
        "i" => 34,
        "p" => 35,
        "l" => 37,
        "j" => 38,
        "k" => 40,
        "n" => 45,
        "m" => 46,
        // digits
        "1" => 18,
        "2" => 19,
        "3" => 20,
        "4" => 21,
        "6" => 22,
        "5" => 23,
        "9" => 25,
        "7" => 26,
        "8" => 28,
        "0" => 29,
        // punctuation
        "=" | "+" => 24,
        "-" => 27,
        "]" => 30,
        "[" => 33,
        "'" => 39,
        ";" => 41,
        "\\" => 42,
        "," => 43,
        "/" => 44,
        "." => 47,
        "`" => 50,
        // named keys
        "return" => 36,
        "tab" => 48,
        "space" => 49,
        "delete" => 51,
        "escape" => 53,
        "forwarddelete" => 117,
        "home" => 115,
        "end" => 119,
        "pageup" => 116,
        "pagedown" => 121,
        "left" => 123,
        "right" => 124,
        "down" => 125,
        "up" => 126,
        "help" => 114,
        "capslock" => 57,
        "f1" => 122,
        "f2" => 120,
        "f3" => 99,
        "f4" => 118,
        "f5" => 96,
        "f6" => 97,
        "f7" => 98,
        "f8" => 100,
        "f9" => 101,
        "f10" => 109,
        "f11" => 103,
        "f12" => 111,
        "volumeup" => 72,
        "volumedown" => 73,
        "mute" => 74,
        // modifiers
        "cmd" => 55,
        "shift" => 56,
        "option" => 58,
        "control" => 59,
        "fn" => 63,
        "rightcmd" => 54,
        "rightshift" => 60,
        "rightoption" => 61,
        "rightcontrol" => 62,
        _ => return None,
    };
    Some(code)
}

/// Returns the Windows virtual-key code (`VK_*`) for a canonical key name.
///
/// Returns `None` for keys that have no Windows virtual-key equivalent (such as
/// `"fn"`) or for unknown key names.
#[must_use]
pub fn windows_vk(canonical: &str) -> Option<u16> {
    if canonical.len() == 1 {
        let byte = canonical.as_bytes()[0];
        if byte.is_ascii_lowercase() {
            return Some(u16::from(byte.to_ascii_uppercase()));
        }
        if byte.is_ascii_digit() {
            return Some(u16::from(byte));
        }
    }

    let vk = match canonical {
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
        "delete" => 0x08, // VK_BACK (Backspace)
        "escape" => 0x1B,
        "forwarddelete" => 0x2E, // VK_DELETE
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
        _ => return None,
    };
    Some(vk)
}

/// Returns `true` if the given Windows virtual-key code requires
/// `KEYEVENTF_EXTENDEDKEY` when injected via `SendInput`.
#[must_use]
pub const fn is_extended_vk(vk: u16) -> bool {
    matches!(
        vk,
        0x2D | 0x2E
            | 0x24
            | 0x23
            | 0x21
            | 0x22
            | 0x25
            | 0x26
            | 0x27
            | 0x28
            | 0x90
            | 0x2C
            | 0x91
            | 0x5B
            | 0x5C
            | 0xA3
            | 0xA5
    )
}

/// Resolves a canonical key name to a `WindowsVk` descriptor, returning
/// `KeyError::UnavailableOnWindows` if the key cannot be represented on Windows.
pub fn resolve_windows_vk(canonical: &str) -> Result<WindowsVk, KeyError> {
    let canonical_static = canonical_key(canonical)
        .ok_or_else(|| KeyError::UnavailableOnWindows(canonical.to_string()))?;
    let vk = windows_vk(canonical_static)
        .ok_or_else(|| KeyError::UnavailableOnWindows(canonical.to_string()))?;
    Ok(WindowsVk {
        canonical: canonical_static,
        vk,
        extended: is_extended_vk(vk),
    })
}

/// Normalizes any user/model key name using Windows semantics and resolves it
/// directly to a `WindowsVk` descriptor.
pub fn normalize_to_windows_vk(name: &str) -> Result<WindowsVk, KeyError> {
    let canonical = normalize_key_for_platform(name, KeyPlatform::Windows)
        .ok_or_else(|| KeyError::UnknownKey(name.to_string()))?;
    resolve_windows_vk(canonical)
}

/// Returns the `CGEventFlags` bitmask for a canonical modifier key, or `None`
/// if the key is not a modifier.
#[must_use]
pub fn modifier_flag(canonical: &str) -> Option<u64> {
    match canonical {
        "shift" | "rightshift" => Some(MOD_FLAG_SHIFT),
        "control" | "rightcontrol" => Some(MOD_FLAG_CONTROL),
        "option" | "rightoption" => Some(MOD_FLAG_OPTION),
        "cmd" | "rightcmd" => Some(MOD_FLAG_CMD),
        "fn" => Some(MOD_FLAG_FN),
        _ => None,
    }
}

/// Returns `true` if `canonical` is a canonical modifier key name.
#[must_use]
pub fn is_modifier(canonical: &str) -> bool {
    modifier_flag(canonical).is_some()
}

/// Returns the canonical key name for `name` using the current platform's rules,
/// or `None` if unknown.
#[must_use]
pub fn normalize_key(name: &str) -> Option<&'static str> {
    normalize_key_for_platform(name, KeyPlatform::current())
}

/// Returns the canonical key name for `name` under explicit platform rules, or
/// `None` if unknown.
#[must_use]
pub fn normalize_key_for_platform(name: &str, platform: KeyPlatform) -> Option<&'static str> {
    let k = name.trim().to_lowercase();
    if k.is_empty() {
        return None;
    }
    if k.chars().count() == 1
        && let Some(canon) = canonical_key(&k)
    {
        return Some(canon);
    }
    // Keep the internal Quartz names stable across platforms. On Windows the
    // literal Delete key is forward delete (0x2E), while Backspace remains 0x08.
    if platform == KeyPlatform::Windows && k == "delete" {
        return Some("forwarddelete");
    }
    if let Some(aliased) = resolve_alias(&k) {
        return canonical_key(aliased);
    }
    canonical_key(&k)
}

/// Parses a shortcut combo like `"cmd+shift+t"` into canonical key names using
/// the current platform's rules. Returns `None` if empty or any key is unknown.
#[must_use]
pub fn parse_combo(combo: &str) -> Option<Vec<&'static str>> {
    parse_combo_for_platform(combo, KeyPlatform::current())
}

/// Parses a shortcut combo like `"cmd+shift+t"` into canonical key names under
/// explicit platform rules. Returns `None` if empty or any key is unknown.
///
/// Edge cases handled identically to `act/keys.py` and `Keys.swift`:
/// - `"+"` alone returns `None`.
/// - `"cmd++"` parses as `["cmd", "+"]`.
/// - `"cmd + shift + t"` strips internal spaces and parses as `["cmd", "shift", "t"]`.
/// - Trailing single `"+"`, leading `"+"`, or `"++"` alone returns `None`.
#[must_use]
pub fn parse_combo_for_platform(combo: &str, platform: KeyPlatform) -> Option<Vec<&'static str>> {
    let text = combo.trim();
    if text == "+" {
        return None;
    }
    let stripped = text.replace(' ', "");
    let mut parts: Vec<&str> = stripped.split('+').collect();
    // "cmd++" means cmd and "+"; treat empty trailing pair as "+"
    if parts.len() >= 2 && parts.last() == Some(&"") && text.ends_with("++") {
        let keep = parts.len() - 2;
        parts.truncate(keep);
        parts.push("+");
    }
    let mut keys = Vec::with_capacity(parts.len());
    for part in parts {
        if part.is_empty() {
            return None;
        }
        let normalized = normalize_key_for_platform(part, platform)?;
        keys.push(normalized);
    }
    (!keys.is_empty()).then_some(keys)
}

/// Computes the combined `CGEventFlags` bitmask for any iterable of canonical key names.
#[must_use]
pub fn flags_for<I, S>(keys: I) -> u64
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    keys.into_iter().fold(0u64, |acc, key| {
        acc | modifier_flag(key.as_ref()).unwrap_or(0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn canonical_table_integrity() {
        assert_eq!(CANONICAL_KEYS.len(), 88);
        let unique: HashSet<&str> = CANONICAL_KEYS.iter().copied().collect();
        assert_eq!(unique.len(), CANONICAL_KEYS.len());

        for &key in CANONICAL_KEYS {
            assert_eq!(canonical_key(key), Some(key), "missing canonical: {key}");
            assert!(
                macos_keycode(key).is_some(),
                "missing macOS keycode for {key}"
            );
            if key == "fn" {
                assert_eq!(windows_vk(key), None);
            } else {
                assert!(windows_vk(key).is_some(), "missing Windows VK for {key}");
            }
        }
    }

    #[test]
    fn alias_table_integrity() {
        assert_eq!(KEY_ALIASES.len(), 43);
        let mut seen = HashSet::new();
        for &(alias, target) in KEY_ALIASES {
            assert!(seen.insert(alias), "duplicate alias: {alias}");
            assert_eq!(resolve_alias(alias), Some(target));
            assert_eq!(
                canonical_key(target),
                Some(target),
                "alias target not canonical: {target}"
            );
        }
    }

    #[test]
    fn normalize_letters_digits_punctuation_and_case() {
        assert_eq!(
            normalize_key_for_platform("A", KeyPlatform::Windows),
            Some("a")
        );
        assert_eq!(
            normalize_key_for_platform("  Z  ", KeyPlatform::Windows),
            Some("z")
        );
        assert_eq!(
            normalize_key_for_platform("0", KeyPlatform::Windows),
            Some("0")
        );
        assert_eq!(
            normalize_key_for_platform("9", KeyPlatform::Windows),
            Some("9")
        );
        assert_eq!(
            normalize_key_for_platform("+", KeyPlatform::Windows),
            Some("+")
        );
        assert_eq!(
            normalize_key_for_platform("=", KeyPlatform::Windows),
            Some("=")
        );
        assert_eq!(
            normalize_key_for_platform("\\", KeyPlatform::Windows),
            Some("\\")
        );
        assert_eq!(
            normalize_key_for_platform("`", KeyPlatform::Windows),
            Some("`")
        );
        assert_eq!(normalize_key_for_platform("", KeyPlatform::Windows), None);
        assert_eq!(
            normalize_key_for_platform("   ", KeyPlatform::Windows),
            None
        );
        assert_eq!(
            normalize_key_for_platform("nonexistent", KeyPlatform::Windows),
            None
        );
    }

    #[test]
    fn normalize_unicode_and_named_aliases() {
        assert_eq!(
            normalize_key_for_platform("⌘", KeyPlatform::Windows),
            Some("cmd")
        );
        assert_eq!(
            normalize_key_for_platform("⌥", KeyPlatform::Windows),
            Some("option")
        );
        assert_eq!(
            normalize_key_for_platform("⌃", KeyPlatform::Windows),
            Some("control")
        );
        assert_eq!(
            normalize_key_for_platform("⇧", KeyPlatform::Windows),
            Some("shift")
        );
        assert_eq!(
            normalize_key_for_platform("↩", KeyPlatform::Windows),
            Some("return")
        );
        assert_eq!(
            normalize_key_for_platform("RightWin", KeyPlatform::Windows),
            Some("rightcmd")
        );
        assert_eq!(
            normalize_key_for_platform("RightAlt", KeyPlatform::Windows),
            Some("rightoption")
        );
        assert_eq!(
            normalize_key_for_platform("RightCtrl", KeyPlatform::Windows),
            Some("rightcontrol")
        );
        assert_eq!(
            normalize_key_for_platform("Spacebar", KeyPlatform::Windows),
            Some("space")
        );
        assert_eq!(
            normalize_key_for_platform("Page_Up", KeyPlatform::Windows),
            Some("pageup")
        );
        assert_eq!(
            normalize_key_for_platform("PgDn", KeyPlatform::Windows),
            Some("pagedown")
        );
        assert_eq!(
            normalize_key_for_platform("ArrowLeft", KeyPlatform::Windows),
            Some("left")
        );
        assert_eq!(
            normalize_key_for_platform("Plus", KeyPlatform::Windows),
            Some("+")
        );
        assert_eq!(
            normalize_key_for_platform("Grave", KeyPlatform::Windows),
            Some("`")
        );
    }

    #[test]
    fn delete_vs_backspace_platform_semantics() {
        // Windows: literal "delete" is forward delete (0x2E); backspace is "delete" (0x08).
        assert_eq!(
            normalize_key_for_platform("delete", KeyPlatform::Windows),
            Some("forwarddelete")
        );
        assert_eq!(
            normalize_key_for_platform("DELETE", KeyPlatform::Windows),
            Some("forwarddelete")
        );
        assert_eq!(
            normalize_key_for_platform("del", KeyPlatform::Windows),
            Some("forwarddelete")
        );
        assert_eq!(
            normalize_key_for_platform("backspace", KeyPlatform::Windows),
            Some("delete")
        );
        assert_eq!(
            normalize_key_for_platform("bksp", KeyPlatform::Windows),
            Some("delete")
        );

        let win_del = normalize_to_windows_vk("delete").unwrap();
        assert_eq!(win_del.vk, 0x2E);
        assert!(win_del.extended);

        let win_bksp = normalize_to_windows_vk("backspace").unwrap();
        assert_eq!(win_bksp.vk, 0x08);
        assert!(!win_bksp.extended);

        // macOS: literal "delete" remains "delete" (Quartz 51).
        assert_eq!(
            normalize_key_for_platform("delete", KeyPlatform::MacOs),
            Some("delete")
        );
        assert_eq!(
            normalize_key_for_platform("backspace", KeyPlatform::MacOs),
            Some("delete")
        );
        assert_eq!(
            normalize_key_for_platform("del", KeyPlatform::MacOs),
            Some("forwarddelete")
        );
    }

    #[test]
    fn parse_combo_standard_and_edge_cases() {
        assert_eq!(
            parse_combo_for_platform("cmd+shift+t", KeyPlatform::Windows),
            Some(vec!["cmd", "shift", "t"])
        );
        assert_eq!(
            parse_combo_for_platform("  Ctrl + Alt + Del  ", KeyPlatform::Windows),
            Some(vec!["control", "option", "forwarddelete"])
        );
        assert_eq!(
            parse_combo_for_platform("Ctrl+Alt+Delete", KeyPlatform::Windows),
            Some(vec!["control", "option", "forwarddelete"])
        );
        assert_eq!(
            parse_combo_for_platform("Ctrl+Alt+Delete", KeyPlatform::MacOs),
            Some(vec!["control", "option", "delete"])
        );
        assert_eq!(
            parse_combo_for_platform("⌘+⇧+↩", KeyPlatform::Windows),
            Some(vec!["cmd", "shift", "return"])
        );
        // Trailing "++" means "+" key
        assert_eq!(
            parse_combo_for_platform("cmd++", KeyPlatform::Windows),
            Some(vec!["cmd", "+"])
        );
        assert_eq!(
            parse_combo_for_platform("ctrl+shift++", KeyPlatform::Windows),
            Some(vec!["control", "shift", "+"])
        );
        assert_eq!(
            parse_combo_for_platform("cmd+plus", KeyPlatform::Windows),
            Some(vec!["cmd", "+"])
        );
        // Invalid combos
        assert_eq!(parse_combo_for_platform("", KeyPlatform::Windows), None);
        assert_eq!(parse_combo_for_platform("   ", KeyPlatform::Windows), None);
        assert_eq!(parse_combo_for_platform("+", KeyPlatform::Windows), None);
        assert_eq!(parse_combo_for_platform(" + ", KeyPlatform::Windows), None);
        assert_eq!(parse_combo_for_platform("++", KeyPlatform::Windows), None);
        assert_eq!(parse_combo_for_platform("cmd+", KeyPlatform::Windows), None);
        assert_eq!(parse_combo_for_platform("+cmd", KeyPlatform::Windows), None);
        assert_eq!(
            parse_combo_for_platform("cmd + +", KeyPlatform::Windows),
            None
        );
        assert_eq!(
            parse_combo_for_platform("cmd+bogus", KeyPlatform::Windows),
            None
        );
    }

    #[test]
    fn modifier_flags_and_helpers() {
        assert_eq!(MODIFIERS.len(), 9);
        for &m in MODIFIERS {
            assert!(is_modifier(m));
            assert!(modifier_flag(m).is_some());
        }
        assert!(!is_modifier("a"));
        assert!(!is_modifier("return"));

        assert_eq!(
            flags_for(["cmd", "shift", "t"]),
            MOD_FLAG_CMD | MOD_FLAG_SHIFT
        );
        assert_eq!(
            flags_for(["rightcontrol", "rightoption", "fn"]),
            MOD_FLAG_CONTROL | MOD_FLAG_OPTION | MOD_FLAG_FN
        );
        assert_eq!(flags_for(["a", "return"]), 0);
    }

    #[test]
    fn windows_vk_and_extended_flags() {
        assert_eq!(windows_vk("a"), Some(0x41));
        assert_eq!(windows_vk("z"), Some(0x5A));
        assert_eq!(windows_vk("0"), Some(0x30));
        assert_eq!(windows_vk("9"), Some(0x39));
        assert_eq!(windows_vk("escape"), Some(VK_ESCAPE));
        assert_eq!(windows_vk("f1"), Some(0x70));
        assert_eq!(windows_vk("f12"), Some(0x7B));
        assert_eq!(windows_vk("cmd"), Some(0x5B));
        assert_eq!(windows_vk("rightcmd"), Some(0x5C));
        assert_eq!(windows_vk("control"), Some(0xA2));
        assert_eq!(windows_vk("rightcontrol"), Some(0xA3));
        assert_eq!(windows_vk("option"), Some(0xA4));
        assert_eq!(windows_vk("rightoption"), Some(0xA5));
        assert_eq!(windows_vk("fn"), None);

        assert_eq!(
            resolve_windows_vk("fn"),
            Err(KeyError::UnavailableOnWindows("fn".to_string()))
        );

        for &vk in EXTENDED_VKS {
            assert!(is_extended_vk(vk), "expected extended VK: {vk:#04x}");
        }
        assert!(!is_extended_vk(0x41)); // 'A'
        assert!(!is_extended_vk(0xA0)); // VK_LSHIFT
        assert!(!is_extended_vk(0xA2)); // VK_LCONTROL
        assert!(is_extended_vk(0xA3)); // VK_RCONTROL
        assert!(is_extended_vk(0x5B)); // VK_LWIN

        let right_ctrl = resolve_windows_vk("rightcontrol").unwrap();
        assert_eq!(right_ctrl.keybd_flags(false), KEYEVENTF_EXTENDEDKEY);
        assert_eq!(
            right_ctrl.keybd_flags(true),
            KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP
        );

        let key_c = resolve_windows_vk("c").unwrap();
        assert_eq!(key_c.keybd_flags(false), 0);
        assert_eq!(key_c.keybd_flags(true), KEYEVENTF_KEYUP);
    }

    #[test]
    fn shortcut_chord_roundtrip_and_windows_resolution() {
        let chord = ShortcutChord::parse_for_platform("Win + Shift + S", KeyPlatform::Windows)
            .expect("valid chord");
        assert_eq!(chord.keys, vec!["cmd", "shift", "s"]);
        assert_eq!(chord.modifier_flags, MOD_FLAG_CMD | MOD_FLAG_SHIFT);
        assert_eq!(chord.canonical_string(), "cmd+shift+s");
        assert_eq!(chord.modifiers().collect::<Vec<_>>(), vec!["cmd", "shift"]);
        assert_eq!(chord.non_modifiers().collect::<Vec<_>>(), vec!["s"]);

        let vks = chord.to_windows_vks().expect("all keys valid on Windows");
        assert_eq!(vks.len(), 3);
        assert_eq!(vks[0].vk, 0x5B);
        assert!(vks[0].extended);
        assert_eq!(vks[1].vk, 0xA0);
        assert!(!vks[1].extended);
        assert_eq!(vks[2].vk, 0x53);
        assert!(!vks[2].extended);

        let zoom_in =
            ShortcutChord::parse_for_platform("ctrl++", KeyPlatform::Windows).expect("valid chord");
        assert_eq!(zoom_in.keys, vec!["control", "+"]);
        assert_eq!(zoom_in.canonical_string(), "control++");

        let fn_chord =
            ShortcutChord::parse_for_platform("fn+f1", KeyPlatform::Windows).expect("valid chord");
        assert_eq!(
            fn_chord.to_windows_vks(),
            Err(KeyError::UnavailableOnWindows("fn".to_string()))
        );
    }

    #[test]
    fn macos_keycodes_match_reference() {
        assert_eq!(macos_keycode("a"), Some(0));
        assert_eq!(macos_keycode("escape"), Some(MACOS_ESCAPE_KEY_CODE));
        assert_eq!(macos_keycode("return"), Some(36));
        assert_eq!(macos_keycode("delete"), Some(51));
        assert_eq!(macos_keycode("forwarddelete"), Some(117));
        assert_eq!(macos_keycode("f1"), Some(122));
        assert_eq!(macos_keycode("f12"), Some(111));
        assert_eq!(macos_keycode("cmd"), Some(55));
        assert_eq!(macos_keycode("fn"), Some(63));
        assert_eq!(macos_keycode("unknown"), None);
    }
}
