//! Freefall global hotkey, shortcut conflict validation, macOS input-source
//! detection, TTL key-presence cache, and double-Esc kill-switch state machine.
//!
//! Pure-Rust clean-room rewrite of Freefall's `Shortcuts.swift`, `Keys.swift`
//! combo parsing helpers, and `KillSwitch` from `Safety.swift`.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// macOS ANSI virtual key code for Escape.
pub const ESCAPE_KEY_CODE: u16 = 53;

/// macOS ANSI virtual key code for Space.
pub const SPACE_KEY_CODE: u16 = 49;

/// Default time window (in seconds) within which two Escape key-downs trigger
/// the global kill switch.
pub const DEFAULT_KILL_SWITCH_WINDOW_SECS: f64 = 1.0;

/// Default trigger reason recorded when the user presses Escape twice.
pub const DOUBLE_ESC_REASON: &str = "Esc pressed twice";

/// `InputSourceKind` value for non-keyboard input methods (e.g. Emoji & Symbols
/// palette, press-and-hold) that do not count as keyboard input sources.
pub const NON_KEYBOARD_INPUT_METHOD: &str = "Non Keyboard Input Method";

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
/// order: Control (`⌃`), Option (`⌥`), Shift (`⇧`), Command (`⌘`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Modifier {
    Control,
    Option,
    Shift,
    Cmd,
}

impl Modifier {
    /// All modifiers in canonical display order.
    pub const ALL: [Self; 4] = [Self::Control, Self::Option, Self::Shift, Self::Cmd];

    /// Symbolic glyph for compact display (`"⌃"`, `"⌥"`, `"⇧"`, `"⌘"`).
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Control => "⌃",
            Self::Option => "⌥",
            Self::Shift => "⇧",
            Self::Cmd => "⌘",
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

/// Canonical ANSI virtual key code lookup (mirrors Freefall's `Keys.codes`).
const KEY_CODES: &[(&str, u16)] = &[
    // letters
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
    // digits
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
    // punctuation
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
    // named keys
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
    ("volumeup", 72),
    ("volumedown", 73),
    ("mute", 74),
    // modifiers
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

/// Aliases normalized into canonical key names (mirrors `Keys.aliases`).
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

/// Virtual key codes for F1..F20 (mirrors `Shortcut.functionKeys`).
const FUNCTION_KEY_CODES: &[u16] = &[
    122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111, 105, 107, 113, 106, 64, 79, 80, 90,
];

/// Returns the macOS ANSI virtual key code for a canonical key name.
pub fn key_code(canonical_name: &str) -> Option<u16> {
    KEY_CODES
        .iter()
        .find_map(|&(name, code)| (name == canonical_name).then_some(code))
}

/// Returns `true` if `canonical_name` is a modifier key (including `fn` and
/// right-side modifiers).
pub fn is_modifier_key(canonical_name: &str) -> bool {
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

/// Normalizes a user-supplied key token (case-insensitive, alias-aware) into
/// its canonical key name.
pub fn normalize_key_name(name: &str) -> Option<&'static str> {
    let trimmed = name.trim().to_lowercase();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.chars().count() == 1
        && let Some(&(canon, _)) = KEY_CODES.iter().find(|&&(k, _)| k == trimmed)
    {
        return Some(canon);
    }
    let resolved = KEY_ALIASES
        .iter()
        .find_map(|&(alias, target)| (alias == trimmed).then_some(target))
        .unwrap_or(trimmed.as_str());
    KEY_CODES
        .iter()
        .find_map(|&(canon, _)| (canon == resolved).then_some(canon))
}

/// Parses a key combination such as `"cmd+shift+t"` or `"cmd++"` into
/// canonical key names. Returns `None` if any segment is empty or unknown.
pub fn parse_combo(combo: &str) -> Option<Vec<&'static str>> {
    let text = combo.trim();
    if text.is_empty() || text == "+" {
        return None;
    }
    let compact = text.replace(' ', "");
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

/// A global keyboard shortcut: one primary virtual key code plus a set of
/// modifiers. Pure data so defaults, display formatting, and conflict rules
/// can be verified without registering OS hotkeys.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Shortcut {
    pub key_code: u16,
    pub modifiers: BTreeSet<Modifier>,
}

impl Shortcut {
    /// Virtual key code for Escape (`53`).
    pub const ESCAPE_KEY_CODE: u16 = ESCAPE_KEY_CODE;

    /// Creates a shortcut from a virtual key code and modifier collection.
    pub fn new(key_code: u16, modifiers: impl IntoIterator<Item = Modifier>) -> Self {
        Self {
            key_code,
            modifiers: modifiers.into_iter().collect(),
        }
    }

    /// Parses a combo string like `"ctrl+space"` or `"shift+cmd+space"`.
    /// Returns `None` if any key is unknown or there is not exactly one
    /// non-modifier key.
    pub fn parse(combo: &str) -> Option<Self> {
        combo.parse().ok()
    }

    /// Push-to-talk default: hold `⌃Space`.
    pub fn default_talk() -> Self {
        Self::new(SPACE_KEY_CODE, [Modifier::Control])
    }

    /// Open-command-box default from any app: `⇧⌘Space`.
    pub fn default_open() -> Self {
        Self::new(SPACE_KEY_CODE, [Modifier::Shift, Modifier::Cmd])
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

    /// Extracts modifiers from `NSEvent.ModifierFlags` / `CGEventFlags` raw bits.
    pub fn modifiers_from_flags(raw: u64) -> BTreeSet<Modifier> {
        let mut out = BTreeSet::new();
        for m in Modifier::ALL {
            if raw & m.event_flag_bit() != 0 {
                out.insert(m);
            }
        }
        out
    }

    /// Compact symbolic display string, e.g. `"⌃Space"`, `"⌥⌘K"`.
    pub fn display(&self) -> String {
        let mut s = String::new();
        for m in &self.modifiers {
            s.push_str(m.symbol());
        }
        s.push_str(&Self::key_name(self.key_code));
        s
    }

    /// Spoken description for accessibility / VoiceOver, e.g.
    /// `"Control and Space"`, `"Option, Command and K"`.
    pub fn words(&self) -> String {
        let mut parts: Vec<String> = self.modifiers.iter().map(|m| m.word().to_owned()).collect();
        parts.push(Self::key_name(self.key_code));
        if parts.len() == 1 {
            parts.remove(0)
        } else {
            let last = parts.pop().unwrap_or_default();
            format!("{} and {}", parts.join(", "), last)
        }
    }

    /// Human-readable label for a virtual key code.
    pub fn key_name(code: u16) -> String {
        if let Some(&(_, name)) = NAMED_KEYS.iter().find(|&&(c, _)| c == code) {
            return name.to_owned();
        }
        if let Some(&(k, _)) = KEY_CODES
            .iter()
            .find(|&&(k, c)| c == code && k.chars().count() == 1 && k != "+")
        {
            return k.to_uppercase();
        }
        format!("Key {code}")
    }

    /// Returns `true` if `self.key_code` is a function key (`F1`..`F20`).
    pub fn is_function_key(&self) -> bool {
        FUNCTION_KEY_CODES.contains(&self.key_code)
    }
}

impl fmt::Display for Shortcut {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.display())
    }
}

impl FromStr for Shortcut {
    type Err = ShortcutParseError;

    fn from_str(combo: &str) -> Result<Self, Self::Err> {
        let Some(keys) = parse_combo(combo) else {
            return Err(ShortcutParseError::InvalidCombo(combo.to_owned()));
        };
        let mut modifiers = BTreeSet::new();
        let mut primary: Option<u16> = None;
        for k in keys {
            match k {
                "control" | "rightcontrol" => {
                    modifiers.insert(Modifier::Control);
                }
                "option" | "rightoption" => {
                    modifiers.insert(Modifier::Option);
                }
                "shift" | "rightshift" => {
                    modifiers.insert(Modifier::Shift);
                }
                "cmd" | "rightcmd" => {
                    modifiers.insert(Modifier::Cmd);
                }
                _ => {
                    if is_modifier_key(k) {
                        return Err(ShortcutParseError::UnsupportedModifier {
                            key: k,
                            combo: combo.to_owned(),
                        });
                    }
                    if primary.is_some() {
                        return Err(ShortcutParseError::MultiplePrimaryKeys(combo.to_owned()));
                    }
                    let Some(code) = key_code(k) else {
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

/// Representation of a single `AppleSymbolicHotKeys` preference dictionary entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolicHotKeyEntry {
    pub enabled: bool,
    /// `value.parameters` triple `[ascii, keyCode, modifierFlags]`.
    pub parameters: Option<Vec<i64>>,
}

impl SymbolicHotKeyEntry {
    /// Creates a standard symbolic hotkey entry with `[ascii, key_code, flags]`.
    pub fn standard(enabled: bool, key_code: i64, flags: i64) -> Self {
        Self {
            enabled,
            parameters: Some(vec![32, key_code, flags]),
        }
    }
}

/// Representation of a single `AppleEnabledInputSources` entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputSourceEntry {
    pub kind: Option<String>,
}

impl InputSourceEntry {
    pub fn new(kind: impl Into<String>) -> Self {
        Self {
            kind: Some(kind.into()),
        }
    }
}

/// Pure logic for detecting shortcuts reserved by macOS for keyboard input
/// source switching (`com.apple.symbolichotkeys` IDs 60 and 61).
pub struct SystemShortcuts;

impl SystemShortcuts {
    /// Talk shortcut fallback when macOS holds `⌃Space`: `⌃⇧Space`.
    pub fn fallback_talk() -> Shortcut {
        Shortcut::new(SPACE_KEY_CODE, [Modifier::Control, Modifier::Shift])
    }

    /// Returns the enabled input-source switching shortcuts from
    /// `AppleSymbolicHotKeys` (60 = previous source, 61 = next source).
    /// Missing entries fall back to the macOS defaults (`⌃Space`, `⌃⌥Space`).
    pub fn input_source_shortcuts(
        symbolic_hot_keys: Option<&HashMap<String, SymbolicHotKeyEntry>>,
    ) -> Vec<Shortcut> {
        let defaults = [
            ("60", Shortcut::new(SPACE_KEY_CODE, [Modifier::Control])),
            (
                "61",
                Shortcut::new(SPACE_KEY_CODE, [Modifier::Control, Modifier::Option]),
            ),
        ];
        let mut out = Vec::with_capacity(defaults.len());
        for (id, default_shortcut) in defaults {
            let Some(entry) = symbolic_hot_keys.and_then(|map| map.get(id)) else {
                out.push(default_shortcut);
                continue;
            };
            if !entry.enabled {
                continue;
            }
            let Some(params) = entry.parameters.as_deref() else {
                out.push(default_shortcut);
                continue;
            };
            if params.len() < 3 {
                out.push(default_shortcut);
                continue;
            }
            let Ok(key) = u16::try_from(params[1]) else {
                out.push(default_shortcut);
                continue;
            };
            let modifiers = Shortcut::modifiers_from_flags(params[2] as u64);
            out.push(Shortcut {
                key_code: key,
                modifiers,
            });
        }
        out
    }

    /// Counts keyboard layouts and keyboard input methods in
    /// `AppleEnabledInputSources`, excluding non-keyboard input methods (such
    /// as the Emoji palette).
    pub fn keyboard_sources(enabled: Option<&[InputSourceEntry]>) -> usize {
        enabled
            .unwrap_or(&[])
            .iter()
            .filter(|entry| entry.kind.as_deref() != Some(NON_KEYBOARD_INPUT_METHOD))
            .count()
    }

    /// Returns `true` when the OS intercepts `shortcut` to switch keyboard
    /// input sources.
    pub fn holds(
        shortcut: &Shortcut,
        symbolic_hot_keys: Option<&HashMap<String, SymbolicHotKeyEntry>>,
        keyboard_sources: usize,
    ) -> bool {
        keyboard_sources > 1 && Self::input_source_shortcuts(symbolic_hot_keys).contains(shortcut)
    }

    /// Default talk shortcut for a user who never chose one: `⌃Space`, or
    /// `⌃⇧Space` when macOS holds `⌃Space`.
    pub fn default_talk(
        symbolic_hot_keys: Option<&HashMap<String, SymbolicHotKeyEntry>>,
        keyboard_sources: usize,
    ) -> Shortcut {
        let default_talk = Shortcut::default_talk();
        if Self::holds(&default_talk, symbolic_hot_keys, keyboard_sources) {
            Self::fallback_talk()
        } else {
            default_talk
        }
    }

    /// Notice shown when a saved talk shortcut was migrated to avoid an OS
    /// input-source conflict.
    pub fn moved_note(from: &Shortcut, to: &Shortcut) -> String {
        format!(
            "Your talk shortcut is now {}. macOS uses {} to switch the keyboard input source on this Mac. Change it in Settings > Shortcuts.",
            to.display(),
            from.display()
        )
    }

    /// Default migration notice from `⌃Space` to `⌃⇧Space`.
    pub fn default_moved_note() -> String {
        Self::moved_note(&Shortcut::default_talk(), &Self::fallback_talk())
    }

    /// Warning shown in Settings / popover when a chosen shortcut is held by
    /// the OS for input-source switching.
    pub fn note(shortcut: &Shortcut) -> String {
        format!(
            "{} also switches the keyboard input source on this Mac. Pick another shortcut, for example {}.",
            shortcut.display(),
            Self::fallback_talk().display()
        )
    }
}

/// Short-lived TTL cache for "is a credential/API key saved?" queries, avoiding
/// repeated keychain lookups on every UI redraw. Call [`KeyPresence::clear`]
/// after saving or removing a key.
pub struct KeyPresence<C, L> {
    seen: HashMap<String, (bool, f64)>,
    lookup: L,
    now: C,
    ttl_secs: f64,
}

impl<C, L> KeyPresence<C, L>
where
    C: FnMut() -> f64,
    L: FnMut(&str) -> bool,
{
    /// Creates a cache with a custom TTL (in seconds), clock closure, and
    /// lookup closure.
    pub fn new(ttl_secs: f64, now: C, lookup: L) -> Self {
        Self {
            seen: HashMap::new(),
            lookup,
            now,
            ttl_secs,
        }
    }

    /// Configured cache TTL in seconds.
    pub fn ttl_secs(&self) -> f64 {
        self.ttl_secs
    }

    /// Returns whether `account` has a saved key, serving from cache if the
    /// recorded timestamp is within `[0, ttl_secs)` of `now()`.
    pub fn has(&mut self, account: &str) -> bool {
        let t = (self.now)();
        if let Some(&(saved, at)) = self.seen.get(account) {
            let elapsed = t - at;
            if elapsed >= 0.0 && elapsed < self.ttl_secs {
                return saved;
            }
        }
        let saved = (self.lookup)(account);
        self.seen.insert(account.to_owned(), (saved, t));
        saved
    }

    /// Clears all cached entries.
    pub fn clear(&mut self) {
        self.seen.clear();
    }
}

/// Convenience constructor using `SystemTime::now()` in UNIX seconds.
pub fn system_key_presence<L>(ttl_secs: f64, lookup: L) -> KeyPresence<fn() -> f64, L>
where
    L: FnMut(&str) -> bool,
{
    fn unix_now_secs() -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64())
    }
    KeyPresence::new(ttl_secs, unix_now_secs, lookup)
}

/// Conflict reported when validating a candidate shortcut.
/// A `blocking` conflict is refused in Settings; a non-blocking conflict is
/// shown as a warning while allowing the shortcut to be kept.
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

/// Validates which talk, stop, and open shortcuts are safe to register.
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
        let has_strong_modifier = shortcut.modifiers.iter().any(|&m| m != Modifier::Shift);
        if !has_strong_modifier && !shortcut.is_function_key() {
            return Some(ShortcutConflict {
                message: "Add ⌃, ⌥ or ⌘ so normal typing never triggers it.".to_owned(),
                blocking: true,
            });
        }
        if let Some(known) = known_shortcut_table().get(shortcut) {
            return Some(ShortcutConflict {
                message: format!(
                    "{} is used by macOS for {}.",
                    shortcut.display(),
                    known.name
                ),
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

    /// Validates `shortcut` against a slice of other registered Freefall
    /// shortcuts (e.g. talk, stop, open).
    pub fn conflict_with_others(
        shortcut: &Shortcut,
        others: &[Shortcut],
    ) -> Option<ShortcutConflict> {
        if shortcut.key_code != ESCAPE_KEY_CODE && others.contains(shortcut) {
            return Some(ShortcutConflict {
                message: format!(
                    "{} is already a Freefall shortcut. Each one needs its own keys.",
                    shortcut.display()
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

/// Pure double-Esc kill-switch state machine (mirrors Freefall's `KillSwitch`
/// in `Safety.swift`): pressing Escape twice within `window_secs` stops
/// everything immediately.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KillSwitch {
    /// Maximum allowed interval in seconds between two Escape presses.
    pub window_secs: f64,
    last_escape: Option<f64>,
    reason: Option<String>,
}

impl Default for KillSwitch {
    fn default() -> Self {
        Self::new(DEFAULT_KILL_SWITCH_WINDOW_SECS)
    }
}

impl KillSwitch {
    /// Creates a new armed (not stopped) kill switch with the given double-tap
    /// window in seconds.
    pub fn new(window_secs: f64) -> Self {
        Self {
            window_secs,
            last_escape: None,
            reason: None,
        }
    }

    /// Timestamp (in seconds) of the most recent unmatched Escape key-down.
    pub fn last_escape(&self) -> Option<f64> {
        self.last_escape
    }

    /// Reason recorded when the kill switch fired, if stopped.
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    /// Returns `true` once the kill switch has been triggered and not yet reset.
    pub fn is_stopped(&self) -> bool {
        self.reason.is_some()
    }

    /// Feeds an Escape key-down at monotonic time `time_secs`.
    /// Returns `true` if this Escape completes a double-Esc within
    /// `[0, window_secs]` and triggers the kill switch.
    pub fn on_escape(&mut self, time_secs: f64) -> bool {
        if let Some(last) = self.last_escape {
            let delta = time_secs - last;
            if delta >= 0.0 && delta <= self.window_secs {
                self.trigger(DOUBLE_ESC_REASON);
                self.last_escape = None;
                return true;
            }
        }
        self.last_escape = Some(time_secs);
        false
    }

    /// Feeds any key-down event `(key_code, time_secs)` into the kill switch.
    /// Non-Escape keys are ignored and do not disturb a pending first Escape.
    pub fn on_key_down(&mut self, key_code: u16, time_secs: f64) -> bool {
        if key_code == ESCAPE_KEY_CODE {
            self.on_escape(time_secs)
        } else {
            false
        }
    }

    /// Explicitly triggers the kill switch with `why`. Preserves the first
    /// trigger reason if already stopped.
    pub fn trigger(&mut self, why: impl Into<String>) {
        if self.reason.is_none() {
            self.reason = Some(why.into());
        }
    }

    /// Resets the kill switch back to the armed state.
    pub fn reset(&mut self) {
        self.reason = None;
        self.last_escape = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_combo_handles_aliases_spaces_and_double_plus() {
        assert_eq!(parse_combo("ctrl+space"), Some(vec!["control", "space"]));
        assert_eq!(
            parse_combo("  Cmd + Shift + T "),
            Some(vec!["cmd", "shift", "t"])
        );
        assert_eq!(parse_combo("cmd++"), Some(vec!["cmd", "+"]));
        assert_eq!(parse_combo("⌥⌘k"), None); // no '+' separator
        assert_eq!(parse_combo("⌥+⌘+k"), Some(vec!["option", "cmd", "k"]));
        assert_eq!(parse_combo("+"), None);
        assert_eq!(parse_combo(""), None);
        assert_eq!(parse_combo("cmd+"), None);
        assert_eq!(parse_combo("cmd+unknownkey"), None);
    }

    #[test]
    fn shortcut_parsing_display_words_and_flags() {
        let talk = Shortcut::parse("ctrl+space").expect("valid ctrl+space");
        assert_eq!(talk, Shortcut::default_talk());
        assert_eq!(talk.display(), "⌃Space");
        assert_eq!(talk.words(), "Control and Space");
        assert_eq!(talk.carbon_modifiers(), 0x1000);
        assert_eq!(talk.win32_modifiers(), 0x0002);

        let open = Shortcut::parse("shift+cmd+space").expect("valid shift+cmd+space");
        assert_eq!(open, Shortcut::default_open());
        assert_eq!(open.display(), "⇧⌘Space");
        assert_eq!(open.words(), "Shift, Command and Space");
        assert_eq!(open.carbon_modifiers(), 0x0300);

        let opt_cmd_k = Shortcut::parse("command+alt+k").expect("valid opt+cmd+k");
        assert_eq!(opt_cmd_k.display(), "⌥⌘K");
        assert_eq!(opt_cmd_k.words(), "Option, Command and K");

        let bare_f8 = Shortcut::parse("f8").expect("valid f8");
        assert!(bare_f8.is_function_key());
        assert_eq!(bare_f8.display(), "F8");
        assert_eq!(bare_f8.words(), "F8");

        // Modifiers only, multiple keys, or unsupported `fn` modifier fail.
        assert_eq!(
            "ctrl+shift".parse::<Shortcut>(),
            Err(ShortcutParseError::MissingPrimaryKey("ctrl+shift".into()))
        );
        assert_eq!(
            "cmd+a+b".parse::<Shortcut>(),
            Err(ShortcutParseError::MultiplePrimaryKeys("cmd+a+b".into()))
        );
        assert_eq!(
            "fn+space".parse::<Shortcut>(),
            Err(ShortcutParseError::UnsupportedModifier {
                key: "fn",
                combo: "fn+space".into()
            })
        );

        // `=` and `+` share key code 24; key_name must return `=` (not `+`).
        assert_eq!(Shortcut::key_name(24), "=");
        assert_eq!(Shortcut::key_name(999), "Key 999");

        // Raw CGEventFlags / NSEvent.ModifierFlags extraction.
        let mods = Shortcut::modifiers_from_flags(0x0004_0000 | 0x0008_0000);
        assert_eq!(mods, BTreeSet::from([Modifier::Control, Modifier::Option]));
    }

    #[test]
    fn system_shortcuts_input_source_detection() {
        let control_space = Shortcut::default_talk();
        let control_opt_space =
            Shortcut::new(SPACE_KEY_CODE, [Modifier::Control, Modifier::Option]);

        let mut table = HashMap::new();
        table.insert(
            "60".to_owned(),
            SymbolicHotKeyEntry::standard(true, 49, 262_144),
        );
        table.insert(
            "61".to_owned(),
            SymbolicHotKeyEntry::standard(true, 49, 786_432),
        );
        assert_eq!(
            SystemShortcuts::input_source_shortcuts(Some(&table)),
            vec![control_space.clone(), control_opt_space]
        );

        // Nil or empty dictionary uses macOS defaults.
        assert!(SystemShortcuts::input_source_shortcuts(None).contains(&control_space));
        assert!(
            SystemShortcuts::input_source_shortcuts(Some(&HashMap::new())).contains(&control_space)
        );

        // Disabled or remapped shortcut is no longer held.
        let mut off = HashMap::new();
        off.insert(
            "60".to_owned(),
            SymbolicHotKeyEntry::standard(false, 49, 262_144),
        );
        assert!(!SystemShortcuts::holds(&control_space, Some(&off), 3));

        let mut moved = HashMap::new();
        moved.insert(
            "60".to_owned(),
            SymbolicHotKeyEntry::standard(true, 49, 1_048_576),
        );
        assert!(!SystemShortcuts::holds(&control_space, Some(&moved), 3));

        // Only keyboard layouts count toward keyboard_sources.
        let layouts = vec![
            InputSourceEntry::new("Keyboard Layout"),
            InputSourceEntry::new("Keyboard Layout"),
            InputSourceEntry::new(NON_KEYBOARD_INPUT_METHOD),
        ];
        assert_eq!(SystemShortcuts::keyboard_sources(Some(&layouts)), 2);
        assert_eq!(SystemShortcuts::keyboard_sources(None), 0);

        // Single keyboard keeps Control+Space; multiple keyboards fall back to Control+Shift+Space.
        assert_eq!(
            SystemShortcuts::default_talk(None, 1),
            Shortcut::default_talk()
        );
        assert!(!SystemShortcuts::holds(&control_space, None, 1));

        let fallback = SystemShortcuts::default_talk(None, 2);
        assert_eq!(fallback, SystemShortcuts::fallback_talk());
        assert_eq!(fallback.display(), "⌃⇧Space");
        assert!(ShortcutRules::allowed(&fallback, None));
        assert_eq!(ShortcutRules::conflict(&fallback, None), None);
        assert!(!SystemShortcuts::holds(&fallback, None, 2));
        assert!(SystemShortcuts::default_moved_note().contains("⌃⇧Space"));
        assert!(
            SystemShortcuts::note(&control_space).contains("switches the keyboard input source")
        );
    }

    #[test]
    fn key_presence_caches_within_ttl_and_clears() {
        let calls = std::cell::Cell::new(0usize);
        let clock = std::cell::Cell::new(1000.0_f64);
        let saved = std::cell::Cell::new(false);

        let mut cache = KeyPresence::new(
            5.0,
            || clock.get(),
            |_| {
                calls.set(calls.get() + 1);
                saved.get()
            },
        );

        assert!(!cache.has("OPENAI_API_KEY"));
        assert!(!cache.has("OPENAI_API_KEY"));
        assert_eq!(calls.get(), 1);

        saved.set(true);
        assert!(!cache.has("OPENAI_API_KEY")); // still cached
        cache.clear();
        assert!(cache.has("OPENAI_API_KEY"));
        assert_eq!(calls.get(), 2);

        // Advance past TTL.
        clock.set(1006.0);
        assert!(cache.has("OPENAI_API_KEY"));
        assert_eq!(calls.get(), 3);

        // Clock moving backwards invalidates cache hit.
        clock.set(1005.0);
        assert!(cache.has("OPENAI_API_KEY"));
        assert_eq!(calls.get(), 4);
    }

    #[test]
    fn shortcut_rules_conflicts_and_warnings() {
        // Escape is always blocked (even with modifiers).
        let esc = Shortcut::parse("cmd+escape").unwrap();
        let c = ShortcutRules::conflict(&esc, None).unwrap();
        assert!(c.blocking);
        assert!(c.message.contains("Esc twice"));
        assert!(!ShortcutRules::allowed(&esc, None));

        // Duplicate with paired shortcut.
        let talk = Shortcut::default_talk();
        let dup = ShortcutRules::conflict(&talk, Some(&talk)).unwrap();
        assert!(dup.blocking);
        assert_eq!(dup.message, "Talk and stop need different shortcuts.");

        // Shift-only or unmodified non-function key is blocked.
        let shift_a = Shortcut::parse("shift+a").unwrap();
        assert!(!ShortcutRules::allowed(&shift_a, None));

        // Bare function key is allowed.
        let f8 = Shortcut::parse("f8").unwrap();
        assert_eq!(ShortcutRules::conflict(&f8, None), None);
        assert!(ShortcutRules::allowed(&f8, None));

        // Known macOS blocking shortcut (Spotlight).
        let spotlight = Shortcut::parse("cmd+space").unwrap();
        let sc = ShortcutRules::conflict(&spotlight, None).unwrap();
        assert!(sc.blocking);
        assert!(sc.message.contains("Spotlight"));
        assert!(!ShortcutRules::allowed(&spotlight, None));

        // Known non-blocking warning (⌃Space).
        let warn = ShortcutRules::conflict(&talk, None).unwrap();
        assert!(!warn.blocking);
        assert!(ShortcutRules::allowed(&talk, None));

        // Default open has no conflict and is allowed alongside default talk.
        let open = Shortcut::default_open();
        assert_eq!(ShortcutRules::conflict(&open, None), None);
        assert!(ShortcutRules::allowed_with_others(
            &open,
            std::slice::from_ref(&talk)
        ));
        assert!(!ShortcutRules::allowed_with_others(
            &open,
            &[talk, open.clone()]
        ));
    }

    #[test]
    fn kill_switch_double_esc_state_machine() {
        let mut ks = KillSwitch::default();
        assert!(!ks.is_stopped());
        assert_eq!(ks.reason(), None);
        assert_eq!(ks.last_escape(), None);

        // Single Esc arms but does not stop.
        assert!(!ks.on_escape(10.0));
        assert!(!ks.is_stopped());
        assert_eq!(ks.last_escape(), Some(10.0));

        // Non-Esc key does not clear pending first Esc.
        assert!(!ks.on_key_down(SPACE_KEY_CODE, 10.2));
        assert_eq!(ks.last_escape(), Some(10.0));

        // Second Esc outside window (> 1.0 s) does not trigger; updates last_escape.
        assert!(!ks.on_escape(11.1));
        assert!(!ks.is_stopped());
        assert_eq!(ks.last_escape(), Some(11.1));

        // Second Esc at exact boundary (<= 1.0 s) triggers kill switch.
        assert!(ks.on_key_down(ESCAPE_KEY_CODE, 12.1));
        assert!(ks.is_stopped());
        assert_eq!(ks.reason(), Some(DOUBLE_ESC_REASON));
        assert_eq!(ks.last_escape(), None);

        // First trigger reason is preserved.
        ks.trigger("another reason");
        assert_eq!(ks.reason(), Some(DOUBLE_ESC_REASON));

        // Reset restores clean state.
        ks.reset();
        assert!(!ks.is_stopped());
        assert_eq!(ks.reason(), None);
        assert_eq!(ks.last_escape(), None);

        // Negative delta (clock jump backwards) does not falsely trigger.
        assert!(!ks.on_escape(5.0));
        assert!(!ks.on_escape(4.5));
        assert!(!ks.is_stopped());
        assert_eq!(ks.last_escape(), Some(4.5));
    }
}
