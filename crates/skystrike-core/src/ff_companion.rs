//! Freefall's living Companion state machine, notices, captions, dwell timers,
//! flight physics, answer-text sanitization, microphone resolution, and
//! shortcut/companion settings in pure Rust.
//!
//! Clean-room port of Freefall's `Companion.swift`, `CompanionNotice.swift`,
//! `Shortcuts.swift`, `BuddyModel.swift`, `Flight.swift`, `Theme.swift`, and
//! `ActivityIndicator.swift`.
//!
//! All time-dependent behaviors take explicit `now: f64` timestamps (seconds)
//! and emit deterministic [`CompanionEvent`] values instead of mutating global
//! OS state, making every state transition, caption fade, dwell timer, and
//! confirmation guard 100% unit-testable headless.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::fmt;
use std::sync::OnceLock;

use serde::de::{self, MapAccess, Visitor};
use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

// ============================================================================
// Geometry Primitives
// ============================================================================

/// 2D point in global display coordinates (points, Y increasing downward).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Point2D {
    pub x: f64,
    pub y: f64,
}

impl Point2D {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    pub fn distance_to(self, other: Self) -> f64 {
        (other.x - self.x).hypot(other.y - self.y)
    }
}

/// 2D axis-aligned rectangle in global display coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Rect2D {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Rect2D {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn max_x(self) -> f64 {
        self.x + self.width
    }

    pub fn max_y(self) -> f64 {
        self.y + self.height
    }

    pub fn is_empty(self) -> bool {
        self.width <= 0.0 || self.height <= 0.0
    }

    pub fn contains_point(self, p: Point2D) -> bool {
        p.x >= self.x && p.x <= self.max_x() && p.y >= self.y && p.y <= self.max_y()
    }
}

/// Evaluates polyline arc-length interpolation (`Polyline.point` in Freefall).
fn polyline_point(points: &[Point2D], fraction: f64) -> Option<Point2D> {
    let first = *points.first()?;
    let total: f64 = points.windows(2).map(|w| w[0].distance_to(w[1])).sum();
    if total <= 0.0 {
        return Some(first);
    }
    let mut left = fraction.clamp(0.0, 1.0) * total;
    for w in points.windows(2) {
        let a = w[0];
        let b = w[1];
        let d = a.distance_to(b);
        if left <= d {
            let k = if d == 0.0 { 0.0 } else { left / d };
            return Some(Point2D::new(a.x + (b.x - a.x) * k, a.y + (b.y - a.y) * k));
        }
        left -= d;
    }
    points.last().copied()
}

// ============================================================================
// Wire Limits, Unicode Scalar Truncation & AnswerText (Companion.swift)
// ============================================================================

/// Wire limits shared with the brain, measured in Unicode scalar values.
pub struct WireLimits;

impl WireLimits {
    /// Maximum Unicode scalar values for `memory.set` text.
    pub const MEMORY_CHARS: usize = 2_000;
    /// Maximum Unicode scalar values for `answer.insert` and one `type` line.
    pub const TYPE_CHARS: usize = 2_000;
}

/// Truncates `text` to at most `max_scalars` Unicode scalar values.
///
/// Rust `char` values are Unicode scalar values (matching Python code points
/// and Swift's `unicodeScalars`), avoiding grapheme-cluster miscounts on
/// emoji-heavy strings.
pub fn prefix_scalars(text: &str, max_scalars: usize) -> String {
    match text.char_indices().nth(max_scalars) {
        Some((byte_idx, _)) => text[..byte_idx].to_string(),
        None => text.to_string(),
    }
}

/// Returns `true` if `c` belongs to Unicode General Category `Cc` (Control)
/// or `Cf` (Format — bidi overrides, zero-width marks, joiners, tags, etc.).
pub fn is_control_or_format(c: char) -> bool {
    if c.is_control() {
        return true;
    }
    matches!(
        c as u32,
        0x00AD
            | 0x0600..=0x0605
            | 0x061C
            | 0x06DD
            | 0x070F
            | 0x0890..=0x0891
            | 0x08E2
            | 0x180E
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x206F
            | 0xFEFF
            | 0xFFF9..=0xFFFB
            | 0x110BD
            | 0x110CD
            | 0x13430..=0x1343F
            | 0x1BCA0..=0x1BCA3
            | 0x1D173..=0x1D17A
            | 0xE0001
            | 0xE0020..=0xE007F
    )
}

/// Prepares the companion's spoken/written answer for clipboard copy or
/// safe single-line keyboard insertion.
pub struct AnswerText;

impl AnswerText {
    /// Sanitizes `text` for typing into an arbitrary focused field:
    /// - Collapses all whitespace and newlines into single ASCII spaces so
    ///   typing never presses Return (which submits in chat apps).
    /// - Strips Unicode control (`Cc`) and format (`Cf`) characters (bidi
    ///   overrides, zero-width marks, escape sequences).
    /// - Truncates to [`WireLimits::TYPE_CHARS`] Unicode scalars.
    /// - Returns `None` if nothing remains.
    pub fn for_insert(text: &str) -> Option<String> {
        let mut out = String::with_capacity(text.len().min(WireLimits::TYPE_CHARS * 4));
        let mut scalars = 0usize;
        let mut pending_space = false;
        'outer: for raw_word in text.split(char::is_whitespace) {
            for c in raw_word.chars() {
                if is_control_or_format(c) {
                    continue;
                }
                if pending_space {
                    out.push(' ');
                    scalars += 1;
                    pending_space = false;
                    if scalars == WireLimits::TYPE_CHARS {
                        break 'outer;
                    }
                }
                out.push(c);
                scalars += 1;
                if scalars == WireLimits::TYPE_CHARS {
                    break 'outer;
                }
            }
            if !out.is_empty() {
                pending_space = true;
            }
        }
        if out.is_empty() { None } else { Some(out) }
    }

    /// Formats the sanitized answer as a quoted DSL `type "..."` command line,
    /// escaping `\` and `"`.
    pub fn type_line(text: &str) -> Option<String> {
        let sanitized = Self::for_insert(text)?;
        let mut out = String::with_capacity(sanitized.len() + 7);
        out.push_str("type \"");
        for c in sanitized.chars() {
            match c {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                _ => out.push(c),
            }
        }
        out.push('"');
        Some(out)
    }

    /// Prepares text for clipboard Copy: trims surrounding whitespace while
    /// preserving internal line breaks exactly as said.
    pub fn for_copy(text: &str) -> Option<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }
}

// ============================================================================
// Audio Input Devices & Microphone Choice (Companion.swift)
// ============================================================================

/// One audio input device reported by the host audio subsystem.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioInputDevice {
    pub id: u32,
    pub uid: String,
    pub name: String,
}

impl AudioInputDevice {
    pub fn new(id: u32, uid: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            id,
            uid: uid.into(),
            name: name.into(),
        }
    }
}

/// Resolves a saved microphone UID against the currently connected input list.
pub struct MicrophoneChoice;

impl MicrophoneChoice {
    /// Returns the matching connected device, or `None` to fall back to the
    /// system default microphone.
    pub fn resolve<'a>(
        uid: Option<&str>,
        devices: &'a [AudioInputDevice],
    ) -> Option<&'a AudioInputDevice> {
        let uid = uid?;
        devices.iter().find(|d| d.uid == uid)
    }

    /// Returns the human-readable Settings label for the saved microphone UID.
    pub fn label(uid: Option<&str>, devices: &[AudioInputDevice]) -> String {
        let Some(uid) = uid else {
            return "System default".to_string();
        };
        Self::resolve(Some(uid), devices)
            .map(|d| d.name.clone())
            .unwrap_or_else(|| "Not connected, using the system default".to_string())
    }
}

// ============================================================================
// Shortcuts, Conflict Rules, System Shortcuts & CompanionSettings
// ============================================================================

/// Keyboard modifier ordered canonically (`Control < Option < Shift < Cmd`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Modifier {
    Control,
    Option,
    Shift,
    Cmd,
}

impl Modifier {
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Control => "⌃",
            Self::Option => "⌥",
            Self::Shift => "⇧",
            Self::Cmd => "⌘",
        }
    }

    pub const fn word(self) -> &'static str {
        match self {
            Self::Control => "Control",
            Self::Option => "Option",
            Self::Shift => "Shift",
            Self::Cmd => "Command",
        }
    }

    /// Carbon `RegisterEventHotKey` modifier bitmask.
    pub const fn carbon_bit(self) -> u32 {
        match self {
            Self::Cmd => 0x0100,
            Self::Shift => 0x0200,
            Self::Option => 0x0800,
            Self::Control => 0x1000,
        }
    }
}

/// Global keyboard shortcut: one virtual key code plus a canonical modifier set.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Shortcut {
    #[serde(rename = "keyCode")]
    pub key_code: u16,
    pub modifiers: BTreeSet<Modifier>,
}

impl Shortcut {
    /// Virtual key code for Escape (ANSI layout).
    pub const ESCAPE_KEY_CODE: u16 = 53;
    /// Virtual key code for Space (ANSI layout).
    pub const SPACE_KEY_CODE: u16 = 49;

    pub fn new(key_code: u16, modifiers: impl IntoIterator<Item = Modifier>) -> Self {
        Self {
            key_code,
            modifiers: modifiers.into_iter().collect(),
        }
    }

    /// Default push-to-talk shortcut: hold `⌃Space`.
    pub fn default_talk() -> Self {
        Self::new(Self::SPACE_KEY_CODE, [Modifier::Control])
    }

    /// Default command-box shortcut: `⇧⌘Space`.
    pub fn default_open() -> Self {
        Self::new(Self::SPACE_KEY_CODE, [Modifier::Shift, Modifier::Cmd])
    }

    /// Parses a combo string like `"ctrl+space"` or `"shift+cmd+space"`.
    pub fn parse_combo(combo: &str) -> Option<Self> {
        let text = combo.trim();
        if text.is_empty() || text == "+" {
            return None;
        }
        let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        let mut parts: Vec<&str> = compact.split('+').collect();
        if parts.len() >= 2 && parts.last() == Some(&"") && compact.ends_with("++") {
            parts.truncate(parts.len() - 2);
            parts.push("+");
        }
        let mut mods = BTreeSet::new();
        let mut key: Option<u16> = None;
        for part in parts {
            if part.is_empty() {
                return None;
            }
            let norm = normalize_key_name(part)?;
            match norm {
                "control" | "rightcontrol" => {
                    mods.insert(Modifier::Control);
                }
                "option" | "rightoption" => {
                    mods.insert(Modifier::Option);
                }
                "shift" | "rightshift" => {
                    mods.insert(Modifier::Shift);
                }
                "cmd" | "rightcmd" => {
                    mods.insert(Modifier::Cmd);
                }
                "fn" => return None,
                other => {
                    if key.is_some() {
                        return None;
                    }
                    key = key_code_for_normalized(other);
                    key?;
                }
            }
        }
        let key_code = key?;
        Some(Self {
            key_code,
            modifiers: mods,
        })
    }

    /// Extracts modifiers from raw `CGEventFlags` / `NSEvent.ModifierFlags` bits.
    pub fn modifiers_from_flags(raw: u64) -> BTreeSet<Modifier> {
        let mut m = BTreeSet::new();
        if raw & 0x0004_0000 != 0 {
            m.insert(Modifier::Control);
        }
        if raw & 0x0008_0000 != 0 {
            m.insert(Modifier::Option);
        }
        if raw & 0x0002_0000 != 0 {
            m.insert(Modifier::Shift);
        }
        if raw & 0x0010_0000 != 0 {
            m.insert(Modifier::Cmd);
        }
        m
    }

    pub fn carbon_modifiers(&self) -> u32 {
        self.modifiers
            .iter()
            .fold(0u32, |acc, m| acc | m.carbon_bit())
    }

    pub fn is_function_key(&self) -> bool {
        matches!(
            self.key_code,
            122 | 120
                | 99
                | 118
                | 96
                | 97
                | 98
                | 100
                | 101
                | 109
                | 103
                | 111
                | 105
                | 107
                | 113
                | 106
                | 64
                | 79
                | 80
                | 90
        )
    }

    /// Compact glyph display, e.g. `"⌃Space"` or `"⌥⌘K"`.
    pub fn display(&self) -> String {
        let mut out = String::with_capacity(self.modifiers.len() * 3 + 12);
        for m in &self.modifiers {
            out.push_str(m.symbol());
        }
        out.push_str(&Self::key_name(self.key_code));
        out
    }

    /// Screen-reader friendly wording, e.g. `"Option, Command and K"`.
    pub fn words(&self) -> String {
        let mut parts: Vec<String> = self
            .modifiers
            .iter()
            .map(|m| m.word().to_string())
            .collect();
        parts.push(Self::key_name(self.key_code));
        if parts.len() == 1 {
            return parts.into_iter().next().unwrap_or_default();
        }
        let last = parts.pop().unwrap_or_default();
        format!("{} and {last}", parts.join(", "))
    }

    pub fn key_name(code: u16) -> String {
        match code {
            49 => "Space".into(),
            36 => "Return".into(),
            48 => "Tab".into(),
            51 => "Delete".into(),
            53 => "Esc".into(),
            117 => "Fwd Delete".into(),
            115 => "Home".into(),
            119 => "End".into(),
            116 => "Page Up".into(),
            121 => "Page Down".into(),
            123 => "←".into(),
            124 => "→".into(),
            125 => "↓".into(),
            126 => "↑".into(),
            122 => "F1".into(),
            120 => "F2".into(),
            99 => "F3".into(),
            118 => "F4".into(),
            96 => "F5".into(),
            97 => "F6".into(),
            98 => "F7".into(),
            100 => "F8".into(),
            101 => "F9".into(),
            109 => "F10".into(),
            103 => "F11".into(),
            111 => "F12".into(),
            105 => "F13".into(),
            107 => "F14".into(),
            113 => "F15".into(),
            106 => "F16".into(),
            64 => "F17".into(),
            79 => "F18".into(),
            80 => "F19".into(),
            90 => "F20".into(),
            other => single_char_for_key_code(other)
                .map(|c| c.to_ascii_uppercase().to_string())
                .unwrap_or_else(|| format!("Key {other}")),
        }
    }
}

fn normalize_key_name(raw: &str) -> Option<&'static str> {
    let lower = raw.trim().to_lowercase();
    let canonical = match lower.as_str() {
        "command" | "meta" | "super" | "win" | "⌘" => "cmd",
        "alt" | "opt" | "⌥" => "option",
        "ctrl" | "ctl" | "⌃" => "control",
        "⇧" => "shift",
        "enter" | "ret" | "↩" => "return",
        "esc" => "escape",
        "backspace" | "bksp" => "delete",
        "del" => "forwarddelete",
        "pgup" | "page_up" => "pageup",
        "pgdn" | "page_down" => "pagedown",
        "arrowleft" => "left",
        "arrowright" => "right",
        "arrowup" => "up",
        "arrowdown" => "down",
        "spacebar" => "space",
        "minus" => "-",
        "equal" | "equals" => "=",
        "comma" => ",",
        "period" => ".",
        "slash" => "/",
        "backslash" => "\\",
        "semicolon" => ";",
        "quote" => "'",
        "backtick" | "grave" => "`",
        "plus" => "+",
        other => other,
    };
    KNOWN_KEY_TABLE
        .iter()
        .find(|(name, _)| *name == canonical)
        .map(|(name, _)| *name)
}

fn key_code_for_normalized(name: &str) -> Option<u16> {
    KNOWN_KEY_TABLE
        .iter()
        .find(|(k, _)| *k == name)
        .map(|(_, code)| *code)
}

fn single_char_for_key_code(code: u16) -> Option<char> {
    KNOWN_KEY_TABLE.iter().find_map(|(k, c)| {
        if *c == code && k.len() == 1 && *k != "+" {
            k.chars().next()
        } else {
            None
        }
    })
}

const KNOWN_KEY_TABLE: &[(&str, u16)] = &[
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

/// A shortcut conflict: `blocking` conflicts are refused; non-blocking ones warn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShortcutConflict {
    pub message: String,
    pub blocking: bool,
}

/// Rules governing which talk/stop/open shortcuts are safe to save.
pub struct ShortcutRules;

const KNOWN_SYSTEM_SHORTCUTS: &[(&str, &str, bool)] = &[
    ("cmd+space", "Spotlight", true),
    ("option+cmd+space", "Finder search", true),
    ("control+cmd+space", "Emoji & Symbols", true),
    ("cmd+tab", "the app switcher", true),
    ("shift+cmd+tab", "the app switcher", true),
    ("cmd+`", "switching windows", true),
    ("cmd+q", "Quit", true),
    ("shift+cmd+q", "Log Out", true),
    ("control+cmd+q", "Lock Screen", true),
    ("option+cmd+escape", "Force Quit", true),
    ("cmd+w", "Close Window", true),
    ("cmd+h", "Hide", true),
    ("option+cmd+h", "Hide Others", true),
    ("cmd+m", "Minimize", true),
    ("cmd+,", "Settings in every app", true),
    ("control+cmd+f", "Full Screen", true),
    ("cmd+c", "Copy", true),
    ("cmd+v", "Paste", true),
    ("cmd+x", "Cut", true),
    ("cmd+z", "Undo", true),
    ("shift+cmd+z", "Redo", true),
    ("cmd+a", "Select All", true),
    ("cmd+s", "Save", true),
    ("cmd+p", "Print", true),
    ("cmd+n", "New", true),
    ("cmd+o", "Open", true),
    ("cmd+f", "Find", true),
    ("cmd+t", "New Tab", true),
    ("shift+cmd+3", "Screenshot", true),
    ("shift+cmd+4", "Screenshot", true),
    ("shift+cmd+5", "Screenshot", true),
    ("shift+cmd+/", "Help", true),
    ("control+up", "Mission Control", true),
    ("control+down", "App Exposé", true),
    ("control+left", "switching Spaces", true),
    ("control+right", "switching Spaces", true),
    (
        "control+space",
        "Select the previous input source (only with more than one keyboard input source)",
        false,
    ),
    (
        "control+option+space",
        "Select the next input source (only with more than one keyboard input source)",
        false,
    ),
];

impl ShortcutRules {
    /// Checks `shortcut` against Esc reservation, an optional `other` shortcut,
    /// modifier requirements, and the known OS shortcut table.
    pub fn conflict(shortcut: &Shortcut, other: Option<&Shortcut>) -> Option<ShortcutConflict> {
        if shortcut.key_code == Shortcut::ESCAPE_KEY_CODE {
            return Some(ShortcutConflict {
                message: "Esc is kept for stopping: Esc twice always stops everything.".into(),
                blocking: true,
            });
        }
        if let Some(other) = other
            && other == shortcut
        {
            return Some(ShortcutConflict {
                message: "Talk and stop need different shortcuts.".into(),
                blocking: true,
            });
        }
        let has_strong_modifier = shortcut.modifiers.iter().any(|m| *m != Modifier::Shift);
        if !has_strong_modifier && !shortcut.is_function_key() {
            return Some(ShortcutConflict {
                message: "Add ⌃, ⌥ or ⌘ so normal typing never triggers it.".into(),
                blocking: true,
            });
        }
        static PARSED_SYSTEM_SHORTCUTS: OnceLock<Vec<(Shortcut, &'static str, bool)>> =
            OnceLock::new();
        let known_shortcuts = PARSED_SYSTEM_SHORTCUTS.get_or_init(|| {
            KNOWN_SYSTEM_SHORTCUTS
                .iter()
                .filter_map(|&(combo, name, blocking)| {
                    Shortcut::parse_combo(combo).map(|known| (known, name, blocking))
                })
                .collect()
        });
        for (known, name, blocking) in known_shortcuts {
            if known == shortcut {
                return Some(ShortcutConflict {
                    message: format!("{} is used by macOS for {name}.", shortcut.display()),
                    blocking: *blocking,
                });
            }
        }
        None
    }

    /// Returns `true` when Settings may save `shortcut`.
    pub fn allowed(shortcut: &Shortcut, other: Option<&Shortcut>) -> bool {
        !Self::conflict(shortcut, other).is_some_and(|c| c.blocking)
    }

    /// Checks `shortcut` against multiple existing Freefall shortcuts.
    pub fn conflict_many(shortcut: &Shortcut, others: &[Shortcut]) -> Option<ShortcutConflict> {
        if shortcut.key_code != Shortcut::ESCAPE_KEY_CODE && others.contains(shortcut) {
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

    /// Returns `true` when Settings may save `shortcut` alongside `others`.
    pub fn allowed_many(shortcut: &Shortcut, others: &[Shortcut]) -> bool {
        !Self::conflict_many(shortcut, others).is_some_and(|c| c.blocking)
    }
}

/// Parsed entry from the OS symbolic hotkey table (e.g. `AppleSymbolicHotKeys`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolicHotKeyEntry {
    pub enabled: bool,
    pub key_code: Option<u16>,
    pub flags: Option<u64>,
}

/// Detects OS-held input-source shortcuts that collide with `⌃Space`.
pub struct SystemShortcuts;

impl SystemShortcuts {
    /// Fallback push-to-talk shortcut when the OS holds `⌃Space`: `⌃⇧Space`.
    pub fn fallback_talk() -> Shortcut {
        Shortcut::new(
            Shortcut::SPACE_KEY_CODE,
            [Modifier::Control, Modifier::Shift],
        )
    }

    /// Enabled input-source shortcuts (entries `"60"` and `"61"`).
    /// Missing entries fall back to OS defaults (`⌃Space`, `⌃⌥Space`).
    pub fn input_source_shortcuts(
        symbolic_hot_keys: Option<&BTreeMap<String, SymbolicHotKeyEntry>>,
    ) -> Vec<Shortcut> {
        let defaults = [
            (
                "60",
                Shortcut::new(Shortcut::SPACE_KEY_CODE, [Modifier::Control]),
            ),
            (
                "61",
                Shortcut::new(
                    Shortcut::SPACE_KEY_CODE,
                    [Modifier::Control, Modifier::Option],
                ),
            ),
        ];
        let mut out = Vec::new();
        for (id, default_shortcut) in defaults {
            let Some(entry) = symbolic_hot_keys.and_then(|m| m.get(id)) else {
                out.push(default_shortcut);
                continue;
            };
            if !entry.enabled {
                continue;
            }
            match (entry.key_code, entry.flags) {
                (Some(key), Some(flags)) => {
                    out.push(Shortcut::new(key, Shortcut::modifiers_from_flags(flags)));
                }
                _ => out.push(default_shortcut),
            }
        }
        out
    }

    /// Returns `true` when the OS intercepts `shortcut` to switch keyboard layouts.
    pub fn holds(
        shortcut: &Shortcut,
        symbolic_hot_keys: Option<&BTreeMap<String, SymbolicHotKeyEntry>>,
        keyboard_sources: usize,
    ) -> bool {
        keyboard_sources > 1 && Self::input_source_shortcuts(symbolic_hot_keys).contains(shortcut)
    }

    /// Default talk shortcut for a fresh install on this machine.
    pub fn default_talk(
        symbolic_hot_keys: Option<&BTreeMap<String, SymbolicHotKeyEntry>>,
        keyboard_sources: usize,
    ) -> Shortcut {
        let default = Shortcut::default_talk();
        if Self::holds(&default, symbolic_hot_keys, keyboard_sources) {
            Self::fallback_talk()
        } else {
            default
        }
    }

    pub fn moved_note(old: &Shortcut, new: &Shortcut) -> String {
        format!(
            "Your talk shortcut is now {}. macOS uses {} to switch the keyboard input source on this Mac. Change it in Settings > Shortcuts.",
            new.display(),
            old.display()
        )
    }

    pub fn note(shortcut: &Shortcut) -> String {
        format!(
            "{} also switches the keyboard input source on this Mac. Pick another shortcut, for example {}.",
            shortcut.display(),
            Self::fallback_talk().display()
        )
    }
}

/// Companion settings: shortcuts, microphone UID, and memory toggle.
///
/// Custom `Serialize` / `Deserialize` preserves Freefall's backwards-compatible
/// JSON schema:
/// - Missing `open` key deserializes to `Some(Shortcut::default_open())`.
/// - Explicit `"open": null` deserializes to `None` and stays disabled.
/// - Unsafe saved shortcuts (if rules tightened) automatically fall back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompanionSettings {
    /// Hold to talk.
    pub talk: Shortcut,
    /// Optional extra stop shortcut (Esc twice always stops and cannot be disabled).
    pub stop: Option<Shortcut>,
    /// Opens the command box from any app (`None` = disabled).
    pub open: Option<Shortcut>,
    /// OS audio input device UID; `None` = system default.
    pub microphone_uid: Option<String>,
    /// Remember recent tasks and stated preferences.
    pub memory_enabled: bool,
}

impl Default for CompanionSettings {
    fn default() -> Self {
        Self {
            talk: Shortcut::default_talk(),
            stop: None,
            open: Some(Shortcut::default_open()),
            microphone_uid: None,
            memory_enabled: true,
        }
    }
}

/// Outcome of resolving `CompanionSettings` against host keyboard input sources.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompanionSettingsResolution {
    pub settings: CompanionSettings,
    /// `true` when a previously saved `⌃Space` was migrated to `⌃⇧Space`.
    pub moved: bool,
    /// `true` when the caller should persist `settings` and mark `TALK_MOVED_KEY`.
    pub should_persist: bool,
}

impl CompanionSettings {
    pub const DEFAULTS_KEY: &'static str = "companion";
    pub const TALK_MOVED_KEY: &'static str = "talkMovedOffControlSpace";

    /// Enforces [`ShortcutRules`] after decoding or external mutation.
    pub fn sanitize(&mut self) {
        if !ShortcutRules::allowed(&self.talk, None) {
            self.talk = Shortcut::default_talk();
        }
        if let Some(ref stop) = self.stop
            && !ShortcutRules::allowed(stop, Some(&self.talk))
        {
            self.stop = None;
        }
        if let Some(ref open) = self.open {
            let mut others = vec![self.talk.clone()];
            if let Some(ref stop) = self.stop {
                others.push(stop.clone());
            }
            if !ShortcutRules::allowed_many(open, &others) {
                self.open = None;
            }
        }
    }

    /// Resolves settings for the host machine, migrating `⌃Space` to `⌃⇧Space`
    /// once when the OS holds `⌃Space` for switching keyboard input sources.
    pub fn resolve_for_host(
        stored: Option<CompanionSettings>,
        talk_already_moved: bool,
        symbolic_hot_keys: Option<&BTreeMap<String, SymbolicHotKeyEntry>>,
        keyboard_sources: usize,
    ) -> CompanionSettingsResolution {
        match stored {
            None => {
                let mut s = Self::default();
                if SystemShortcuts::holds(&s.talk, symbolic_hot_keys, keyboard_sources) {
                    s.talk = SystemShortcuts::fallback_talk();
                    if s.stop.as_ref() == Some(&s.talk) {
                        s.stop = None;
                    }
                }
                CompanionSettingsResolution {
                    settings: s,
                    moved: false,
                    should_persist: false,
                }
            }
            Some(mut s) => {
                s.sanitize();
                if talk_already_moved
                    || s.talk != Shortcut::default_talk()
                    || !SystemShortcuts::holds(&s.talk, symbolic_hot_keys, keyboard_sources)
                {
                    return CompanionSettingsResolution {
                        settings: s,
                        moved: false,
                        should_persist: false,
                    };
                }
                s.talk = SystemShortcuts::fallback_talk();
                if s.stop.as_ref() == Some(&s.talk) {
                    s.stop = None;
                }
                CompanionSettingsResolution {
                    settings: s,
                    moved: true,
                    should_persist: true,
                }
            }
        }
    }
}

impl Serialize for CompanionSettings {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut field_count = 3; // talk, open (always emitted, including null), memoryEnabled
        if self.stop.is_some() {
            field_count += 1;
        }
        if self.microphone_uid.is_some() {
            field_count += 1;
        }
        let mut st = serializer.serialize_struct("CompanionSettings", field_count)?;
        st.serialize_field("talk", &self.talk)?;
        if let Some(ref stop) = self.stop {
            st.serialize_field("stop", stop)?;
        }
        st.serialize_field("open", &self.open)?;
        if let Some(ref mic) = self.microphone_uid {
            st.serialize_field("microphoneUID", mic)?;
        }
        st.serialize_field("memoryEnabled", &self.memory_enabled)?;
        st.end()
    }
}

struct NullableBool(Option<bool>);

impl<'de> Deserialize<'de> for NullableBool {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct NullableBoolVisitor;

        impl<'de> Visitor<'de> for NullableBoolVisitor {
            type Value = NullableBool;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a boolean or null")
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(NullableBool(None))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(NullableBool(None))
            }

            fn visit_some<D: Deserializer<'de>>(
                self,
                deserializer: D,
            ) -> Result<Self::Value, D::Error> {
                Ok(NullableBool(Some(bool::deserialize(deserializer)?)))
            }

            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(NullableBool(Some(v)))
            }
        }

        deserializer.deserialize_option(NullableBoolVisitor)
    }
}

struct NullableString(Option<String>);

impl<'de> Deserialize<'de> for NullableString {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct NullableStringVisitor;

        impl<'de> Visitor<'de> for NullableStringVisitor {
            type Value = NullableString;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string or null")
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(NullableString(None))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(NullableString(None))
            }

            fn visit_some<D: Deserializer<'de>>(
                self,
                deserializer: D,
            ) -> Result<Self::Value, D::Error> {
                Ok(NullableString(Some(String::deserialize(deserializer)?)))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(NullableString(Some(v.to_owned())))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(NullableString(Some(v)))
            }
        }

        deserializer.deserialize_option(NullableStringVisitor)
    }
}

struct NullableShortcut(Option<Shortcut>);

impl<'de> Deserialize<'de> for NullableShortcut {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct NullableShortcutVisitor;

        impl<'de> Visitor<'de> for NullableShortcutVisitor {
            type Value = NullableShortcut;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a Shortcut or null")
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(NullableShortcut(None))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(NullableShortcut(None))
            }

            fn visit_some<D: Deserializer<'de>>(
                self,
                deserializer: D,
            ) -> Result<Self::Value, D::Error> {
                Ok(NullableShortcut(Some(Shortcut::deserialize(deserializer)?)))
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                Ok(NullableShortcut(Some(Shortcut::deserialize(
                    de::value::MapAccessDeserializer::new(map),
                )?)))
            }
        }

        deserializer.deserialize_option(NullableShortcutVisitor)
    }
}

impl<'de> Deserialize<'de> for CompanionSettings {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SettingsVisitor;

        impl<'de> Visitor<'de> for SettingsVisitor {
            type Value = CompanionSettings;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a CompanionSettings map")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut talk: Option<Shortcut> = None;
                let mut stop: Option<Option<Shortcut>> = None;
                let mut open: Option<Option<Shortcut>> = None;
                let mut microphone_uid: Option<Option<String>> = None;
                let mut memory_enabled: Option<bool> = None;

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "talk" => {
                            talk = map.next_value::<NullableShortcut>()?.0;
                        }
                        "stop" => {
                            stop = Some(map.next_value::<NullableShortcut>()?.0);
                        }
                        "open" => {
                            open = Some(map.next_value::<NullableShortcut>()?.0);
                        }
                        "microphoneUID" | "microphone_uid" => {
                            microphone_uid = Some(map.next_value::<NullableString>()?.0);
                        }
                        "memoryEnabled" | "memory_enabled" => {
                            memory_enabled = map.next_value::<NullableBool>()?.0;
                        }
                        _ => {
                            let _ = map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }

                let mut settings = CompanionSettings {
                    talk: talk.unwrap_or_else(Shortcut::default_talk),
                    stop: stop.flatten(),
                    open: open.unwrap_or_else(|| Some(Shortcut::default_open())),
                    microphone_uid: microphone_uid.flatten(),
                    memory_enabled: memory_enabled.unwrap_or(true),
                };
                settings.sanitize();
                Ok(settings)
            }
        }

        deserializer.deserialize_map(SettingsVisitor)
    }
}

// ============================================================================
// CompanionNotice & ReconnectPolicy (CompanionNotice.swift)
// ============================================================================

/// What the companion says when something goes wrong, in two sizes:
/// a plain line fitted to the 40-character overlay pill, and the full reason
/// for the speech bubble and answer card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompanionNotice {
    /// At most [`CompanionNotice::LIMIT`] characters, plain words, never cut mid-word.
    pub short: String,
    /// Full explanation (plus actionable next step for model failures).
    pub full: String,
}

impl CompanionNotice {
    /// Maximum character length for the overlay pill label.
    pub const LIMIT: usize = 40;

    const KEY_STEP: &'static str = "Re-enter the key in Settings > Models.";
    const QUOTA_STEP: &'static str = "Wait a minute or pick another model.";
    const SLOW_STEP: &'static str = "Try again, or pick a faster model.";
    const NETWORK_STEP: &'static str = "Check your connection or proxy, then try again.";

    pub fn new(short: impl AsRef<str>, full: impl Into<String>) -> Self {
        Self {
            short: Self::fit(short.as_ref(), Self::LIMIT),
            full: full.into(),
        }
    }

    /// Fits `text` onto a single line within `limit` characters: collapses
    /// whitespace/newlines, preserves whole words, trims trailing `,;:-`, and
    /// appends `"…"` when truncated.
    pub fn fit(text: &str, limit: usize) -> String {
        if limit == 0 {
            return String::new();
        }
        let mut one = String::with_capacity(text.len());
        let mut total_chars = 0usize;
        for word in text.split_whitespace() {
            if !one.is_empty() {
                one.push(' ');
                total_chars += 1;
            }
            one.push_str(word);
            total_chars += word.chars().count();
        }
        if total_chars <= limit {
            return one;
        }
        if limit == 1 {
            return "…".to_string();
        }
        let max_prefix = limit - 1;
        let mut out = String::with_capacity(max_prefix + 3);
        let mut out_chars = 0usize;
        for word in one.split(' ') {
            let word_chars = word.chars().count();
            let needed = if out.is_empty() {
                word_chars
            } else {
                out_chars + 1 + word_chars
            };
            if needed > max_prefix {
                break;
            }
            if !out.is_empty() {
                out.push(' ');
                out_chars += 1;
            }
            out.push_str(word);
            out_chars += word_chars;
        }
        if out.is_empty() {
            out = one.chars().take(max_prefix).collect();
        }
        while let Some(last) = out.chars().last() {
            if ",;:-".contains(last) {
                out.pop();
            } else {
                break;
            }
        }
        out.push('…');
        out
    }

    /// Builds a notice for a brain `error` event. Short messages pass through
    /// as-is; longer messages get a plain summary by `code` while the card
    /// retains the full message (plus next-step guidance for model errors).
    pub fn error(code: &str, message: &str) -> Self {
        let msg = message.trim();
        if !msg.is_empty() && msg.chars().nth(Self::LIMIT).is_none() {
            return Self::new(msg, Self::with_next_step(msg, code, None));
        }
        let mut lower_cache: Option<String> = None;
        let short = match code {
            "timeout" => "Took too long, so I stopped",
            "stuck" => {
                let lower = lower_cache.get_or_insert_with(|| msg.to_lowercase());
                if lower.contains("same text was typed") {
                    "Typed the same text again, so I stopped"
                } else {
                    "Stuck on the same step, so I stopped"
                }
            }
            "max_turns" => "Ran out of steps before finishing",
            "unverified" => "Done, but I could not confirm it",
            "instant" => "That command did not run",
            "insert" => "Insert did not run",
            "agent_acting" => "Another agent is acting",
            "acting_lock" => "Cannot create the acting lock",
            "audio" | "audio_busy" | "audio_empty" => "I could not hear that",
            "capture_start" => "Screen capture stopped",
            _ => {
                let lower = lower_cache.get_or_insert_with(|| msg.to_lowercase());
                Self::model_problem(lower)
                    .map(|(s, _)| s)
                    .unwrap_or("That did not work")
            }
        };
        let (full_src, cached_lower) = if msg.is_empty() {
            (short, None)
        } else {
            (msg, lower_cache.as_deref())
        };
        Self::new(short, Self::with_next_step(full_src, code, cached_lower))
    }

    fn model_problem(lower: &str) -> Option<(&'static str, &'static str)> {
        if lower.contains("401")
            || lower.contains("403")
            || lower.contains("api key")
            || lower.contains("unauthorized")
        {
            Some(("The model refused the key", Self::KEY_STEP))
        } else if lower.contains("429") || lower.contains("quota") || lower.contains("rate limit") {
            Some(("The model is busy or out of quota", Self::QUOTA_STEP))
        } else if lower.contains("timed out")
            || lower.contains("took longer")
            || lower.contains("timeout")
        {
            Some(("The model took too long", Self::SLOW_STEP))
        } else if lower.contains("connect")
            || lower.contains("network")
            || lower.contains("offline")
        {
            Some(("Could not reach the model", Self::NETWORK_STEP))
        } else {
            None
        }
    }

    fn with_next_step(full: &str, code: &str, cached_lower: Option<&str>) -> String {
        const NAMED: &[&str] = &[
            "timeout",
            "stuck",
            "max_turns",
            "unverified",
            "instant",
            "insert",
            "agent_acting",
            "acting_lock",
            "audio",
            "audio_busy",
            "audio_empty",
            "capture_start",
        ];
        if NAMED.contains(&code) {
            return full.to_string();
        }
        let owned_lower;
        let lower = match cached_lower {
            Some(l) => l,
            None => {
                owned_lower = full.to_lowercase();
                owned_lower.as_str()
            }
        };
        let Some((_, step)) = Self::model_problem(lower) else {
            return full.to_string();
        };
        const KNOWN: &[&str] = &[
            CompanionNotice::KEY_STEP,
            CompanionNotice::QUOTA_STEP,
            CompanionNotice::SLOW_STEP,
            CompanionNotice::NETWORK_STEP,
            "Re-enter the key",
            "Wait a minute",
            "Try again in a minute",
            "Check your connection",
        ];
        if KNOWN.iter().any(|k| full.contains(k)) {
            return full.to_string();
        }
        let sep = if full.ends_with('.') { " " } else { ". " };
        format!("{full}{sep}{step}")
    }

    /// Lost connection to the brain; automatically reconnecting.
    pub fn reconnecting(reason: &str, attempt: usize, total: usize) -> Self {
        let why = reason.trim();
        let why_part = if why.is_empty() {
            String::new()
        } else {
            format!(" ({why})")
        };
        Self::new(
            "Lost the brain. Reconnecting",
            format!(
                "Freefall lost its connection to the brain{why_part}. It is reconnecting by itself (try {attempt} of {total}). Nothing runs until it is back."
            ),
        )
    }

    /// Back online after a dropped brain connection.
    pub fn reconnected() -> Self {
        Self::new(
            "Back online",
            "Freefall is connected to the brain again. A task that was running when the connection dropped was stopped; ask again to run it.",
        )
    }

    /// Reconnect attempts exhausted; user chooses what to do next.
    pub fn gave_up(reason: &str, tries: usize) -> Self {
        let why = reason.trim();
        let why_part = if why.is_empty() {
            String::new()
        } else {
            format!(" ({why})")
        };
        Self::new(
            "Can't reach the brain",
            format!(
                "Freefall could not reach the brain after {tries} tries{why_part}. Check Settings > Brain, or ask again to try once more."
            ),
        )
    }

    /// Live mode was refused because voice stays local on this device.
    pub fn live_refused(local_model_name: Option<&str>, whisper_server: bool) -> Self {
        const WHY: &str = " Live streams your voice to its model.";
        if let Some(model_name) = local_model_name {
            let guidance = if whisper_server {
                "To use Live, in Settings > Voice choose Cloud for Speech recognition and turn off Voice stays on this Mac.".to_string()
            } else {
                format!(
                    "To use Live, choose Cloud instead of {model_name} in Settings > Voice > Speech recognition."
                )
            };
            return Self::new(
                format!("{model_name} is picked: Live is off"),
                format!("{guidance}{WHY}"),
            );
        }
        if whisper_server {
            return Self::new(
                "Voice stays on this Mac: Live is off",
                format!("To use Live, turn off Voice stays on this Mac in Settings > Voice.{WHY}"),
            );
        }
        Self::new(
            "The brain keeps voice local: Live is off",
            "To use Live, start the brain with a cloud --stt, or set stt in ~/.config/freefall/config.toml. If you just changed Settings > Voice, try again in a moment.",
        )
    }
}

/// Exponential backoff schedule for automatic brain reconnection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReconnectPolicy {
    pub delays: Vec<f64>,
}

impl Default for ReconnectPolicy {
    fn default() -> Self {
        Self {
            delays: vec![0.5, 1.0, 2.0, 4.0, 8.0],
        }
    }
}

impl ReconnectPolicy {
    pub fn new(delays: Vec<f64>) -> Self {
        Self { delays }
    }

    pub fn tries(&self) -> usize {
        self.delays.len()
    }

    /// Seconds to wait before 1-based `attempt`, or `None` once all tries are spent.
    pub fn delay_before(&self, attempt: usize) -> Option<f64> {
        if attempt >= 1 && attempt <= self.delays.len() {
            Some(self.delays[attempt - 1])
        } else {
            None
        }
    }
}

// ============================================================================
// Living Companion State Machine, Captions, Timers & Flight Physics
// ============================================================================

/// The companion's living state (`BuddyState` in Freefall).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompanionState {
    #[default]
    Idle,
    Listening,
    Thinking,
    Working,
    Waiting,
    Paused,
    Error,
    Done,
}

impl CompanionState {
    /// Maps protocol status labels into a [`CompanionState`].
    pub fn from_label(label: &str) -> Self {
        match label {
            "Listening" => Self::Listening,
            "Thinking" => Self::Thinking,
            "Working" => Self::Working,
            "Paused" => Self::Paused,
            "Waiting for you" => Self::Waiting,
            "Error" => Self::Error,
            "Done" => Self::Done,
            _ => Self::Idle,
        }
    }

    /// Canonical display word for the state pill.
    pub const fn word(self) -> &'static str {
        match self {
            Self::Idle => "",
            Self::Listening => "Listening",
            Self::Thinking => "Thinking",
            Self::Working => "Working",
            Self::Waiting => "Waiting for you",
            Self::Paused => "Paused",
            Self::Error => "Error",
            Self::Done => "Done",
        }
    }

    /// `true` while a task is actively in progress (`Thinking`, `Working`,
    /// `Waiting`, or `Paused`).
    pub const fn is_acting(self) -> bool {
        matches!(
            self,
            Self::Thinking | Self::Working | Self::Waiting | Self::Paused
        )
    }

    /// `true` when the state warrants displaying a status pill word.
    pub const fn has_word(self) -> bool {
        self.is_acting() || matches!(self, Self::Done | Self::Error)
    }

    /// `true` for terminal states (`Done`, `Error`) that dwell briefly and
    /// auto-reset to [`CompanionState::Idle`].
    pub const fn is_terminal_dwell(self) -> bool {
        matches!(self, Self::Done | Self::Error)
    }
}

/// Which on-screen activity indicator is shown for the current state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndicatorKind {
    None,
    /// Label pill under the floating buddy (companion enabled).
    Pill,
    /// Fixed capsule outside the target window (companion disabled).
    Capsule,
}

impl IndicatorKind {
    pub const fn resolve(state: CompanionState, companion_on: bool, confirm_pending: bool) -> Self {
        if confirm_pending || state.has_word() {
            if companion_on {
                Self::Pill
            } else {
                Self::Capsule
            }
        } else {
            Self::None
        }
    }
}

/// Speech bubble rendering style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BubbleStyle {
    /// Live speech-to-text transcript (shown immediately, never auto-expires).
    Transcript,
    /// Companion reply caption (typed on smoothly, dwells by word count, fades out).
    Say,
}

/// Live caption or transcript bubble attached to the companion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompanionBubble {
    pub text: String,
    pub style: BubbleStyle,
    pub start: f64,
    /// `true` while words are still streaming (`say.partial`); suppresses fade
    /// until the complete line arrives or [`Self::PARTIAL_LIMIT`] elapses.
    pub partial: bool,
}

impl CompanionBubble {
    /// Streamed words with no complete line after 30 s expire (lost connection).
    pub const PARTIAL_LIMIT: f64 = 30.0;
    /// Slow fade-out duration (`Theme.Duration.slow`).
    pub const FADE_DURATION: f64 = 0.40;
    /// Base dwell time in seconds after typing finishes.
    pub const BASE_DWELL: f64 = 3.0;
    /// Additional dwell seconds per word.
    pub const PER_WORD_DWELL: f64 = 0.04;
    /// Seconds per typed-on character (22 ms, capped at 0.9 s total).
    pub const BASE_CHAR_INTERVAL: f64 = 0.022;
    /// Maximum total type-on duration (seconds).
    pub const MAX_TYPE_ON: f64 = 0.9;

    pub fn new(text: impl Into<String>, style: BubbleStyle, start: f64, partial: bool) -> Self {
        Self {
            text: text.into(),
            style,
            start,
            partial,
        }
    }

    /// Seconds per typed-on character for a caption of `char_count` characters.
    pub fn per_char(char_count: usize) -> f64 {
        let denom = char_count.max(1) as f64;
        Self::BASE_CHAR_INTERVAL.min(Self::MAX_TYPE_ON / denom)
    }

    /// Number of visible characters at `time`.
    pub fn visible_chars(&self, time: f64) -> usize {
        let total = self.text.chars().count();
        if self.style != BubbleStyle::Say {
            return total;
        }
        let elapsed = (time - self.start).max(0.0);
        let n = (elapsed / Self::per_char(total)).floor() as usize;
        n.min(total)
    }

    /// Slice of `text` visible at `time` (safe on UTF-8 boundaries).
    pub fn visible_text(&self, time: f64) -> &str {
        if self.style != BubbleStyle::Say {
            return &self.text;
        }
        let count = self.visible_chars(time);
        match self.text.char_indices().nth(count) {
            Some((byte_idx, _)) => &self.text[..byte_idx],
            None => &self.text,
        }
    }

    fn fade_start(&self) -> f64 {
        let char_count = self.text.chars().count();
        let typed = Self::MAX_TYPE_ON.min(Self::BASE_CHAR_INTERVAL * (char_count as f64));
        let words = self.text.split(' ').filter(|w| !w.is_empty()).count() as f64;
        self.start + typed + Self::BASE_DWELL + Self::PER_WORD_DWELL * words
    }

    /// `true` once the bubble has finished dwelling and fading out.
    pub fn expired(&self, time: f64) -> bool {
        if self.style != BubbleStyle::Say {
            return false;
        }
        if self.partial {
            return time > self.start + Self::PARTIAL_LIMIT;
        }
        time > self.fade_start() + Self::FADE_DURATION
    }

    /// Current opacity in `[0.0, 1.0]`.
    pub fn opacity(&self, time: f64) -> f64 {
        if self.style != BubbleStyle::Say || self.partial {
            return 1.0;
        }
        let fade_start = self.fade_start();
        if time < fade_start {
            1.0
        } else {
            (1.0 - (time - fade_start) / Self::FADE_DURATION).clamp(0.0, 1.0)
        }
    }
}

/// Origin of a confirmation approval/denial.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmSource {
    Click,
    Key,
    Accessibility,
    /// Freefall itself (timeout, state transition, demo).
    Program,
}

impl ConfirmSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Click => "click",
            Self::Key => "key",
            Self::Accessibility => "accessibility action",
            Self::Program => "program",
        }
    }
}

/// Pending confirmation pill with hover-pause and pointer-rest safety guards.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfirmPrompt {
    pub id: String,
    pub summary: String,
    pub total: f64,
    pub start: f64,
    pub paused_for: f64,
    pub hover_start: Option<f64>,
    /// Timestamp when the user's own pointer came to rest on the pill.
    pub rest_start: Option<f64>,
}

impl ConfirmPrompt {
    /// No approval counts during the first 1.0 s after the pill appears.
    pub const APPROVE_SETTLE: f64 = 1.0;
    /// Click/key approvals also require 0.8 s of non-injected pointer rest on the pill.
    pub const POINTER_REST: f64 = 0.8;

    pub fn new(id: impl Into<String>, summary: impl Into<String>, total: f64, start: f64) -> Self {
        Self {
            id: id.into(),
            summary: summary.into(),
            total: total.max(1.0),
            start,
            paused_for: 0.0,
            hover_start: None,
            rest_start: None,
        }
    }

    /// Seconds remaining before automatic denial timeout.
    pub fn remaining(&self, time: f64) -> f64 {
        let active_pause = self.hover_start.map(|h| (time - h).max(0.0)).unwrap_or(0.0);
        let paused = self.paused_for + active_pause;
        (self.total - (time - self.start - paused)).max(0.0)
    }

    /// `true` once the settle period has elapsed AND the user's pointer has
    /// rested on the pill for [`Self::POINTER_REST`].
    pub fn armed(&self, time: f64) -> bool {
        (time - self.start) >= Self::APPROVE_SETTLE
            && self
                .rest_start
                .is_some_and(|r| (time - r) >= Self::POINTER_REST)
    }

    /// Explains why an approval does not count, or `None` when allowed.
    pub fn approval_refusal(
        since_shown: f64,
        injected_reason: Option<&str>,
        source: ConfirmSource,
        rested: Option<f64>,
    ) -> Option<String> {
        if since_shown < Self::APPROVE_SETTLE {
            return Some(format!(
                "it came less than {} s after the pill appeared",
                Self::APPROVE_SETTLE
            ));
        }
        if let Some(reason) = injected_reason {
            return Some(reason.to_string());
        }
        if !matches!(source, ConfirmSource::Click | ConfirmSource::Key) {
            return None;
        }
        let Some(rested) = rested else {
            return Some("the pointer was not resting on the pill".to_string());
        };
        if rested < Self::POINTER_REST {
            return Some(format!(
                "the pointer rested on the pill less than {} s",
                Self::POINTER_REST
            ));
        }
        None
    }
}

/// Overlay ink annotation tracked by the companion with trailing fade-out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompanionInk {
    pub id: u64,
    pub shape: String,
    pub rect: Rect2D,
    pub color_hex: u32,
    pub until: f64,
    pub text: Option<String>,
    pub end: Option<Point2D>,
    pub clip: Option<Vec<Rect2D>>,
    pub fade: f64,
}

impl CompanionInk {
    pub fn opacity(&self, time: f64) -> f64 {
        if self.fade <= 0.0 {
            if time < self.until { 1.0 } else { 0.0 }
        } else {
            ((self.until - time) / self.fade).clamp(0.0, 1.0)
        }
    }
}

/// Glide speed setting for companion flights (`Theme.Buddy.Speed`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FlightSpeed {
    Slow,
    #[default]
    Normal,
    Fast,
}

impl FlightSpeed {
    pub const fn factor(self) -> f64 {
        match self {
            Self::Slow => 0.65,
            Self::Normal => 1.0,
            Self::Fast => 1.6,
        }
    }
}

/// One trail dot emitted behind the companion during flight.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrailDot {
    pub id: usize,
    pub point: Point2D,
    pub size: f64,
    pub alpha: f64,
}

/// Upward-arcing quadratic Bezier flight plan (`Flight.swift`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlightPlan {
    pub start: Point2D,
    pub control: Point2D,
    pub end: Point2D,
    pub duration: f64,
    pub start_time: f64,
}

impl FlightPlan {
    pub const TRAIL_SAMPLES: usize = 12;
    pub const TRAIL_STEP: f64 = 0.022;
    pub const MAX_TILT: f64 = 40.0;

    pub fn plan(from: Point2D, to: Point2D, at_time: f64, speed: FlightSpeed) -> Self {
        let dx = to.x - from.x;
        let dy = to.y - from.y;
        let d = dx.hypot(dy).max(0.001);
        let mid = Point2D::new((from.x + to.x) * 0.5, (from.y + to.y) * 0.5);
        // Pick the unit normal pointing up the screen (negative Y).
        let mut nx = -dy / d;
        let mut ny = dx / d;
        if ny > 0.0 || (ny == 0.0 && nx > 0.0) {
            nx = -nx;
            ny = -ny;
        }
        let lift = (d * 0.22).min(110.0);
        let control = Point2D::new(mid.x + nx * lift, mid.y + ny * lift);
        let duration = (d / 900.0).clamp(0.55, 1.2) / speed.factor();
        Self {
            start: from,
            control,
            end: to,
            duration,
            start_time: at_time,
        }
    }

    pub fn ease_in_out_cubic(u: f64) -> f64 {
        if u < 0.5 {
            4.0 * u * u * u
        } else {
            1.0 - (-2.0 * u + 2.0).powi(3) / 2.0
        }
    }

    pub fn progress(&self, time: f64) -> f64 {
        ((time - self.start_time) / self.duration).clamp(0.0, 1.0)
    }

    pub fn finished(&self, time: f64) -> bool {
        time >= self.start_time + self.duration
    }

    pub fn point(&self, e: f64) -> Point2D {
        let omt = 1.0 - e;
        let a = omt * omt;
        let b = 2.0 * omt * e;
        let c = e * e;
        Point2D::new(
            a * self.start.x + b * self.control.x + c * self.end.x,
            a * self.start.y + b * self.control.y + c * self.end.y,
        )
    }

    pub fn tangent(&self, e: f64) -> Point2D {
        let omt = 1.0 - e;
        Point2D::new(
            2.0 * omt * (self.control.x - self.start.x) + 2.0 * e * (self.end.x - self.control.x),
            2.0 * omt * (self.control.y - self.start.y) + 2.0 * e * (self.end.y - self.control.y),
        )
    }

    /// Returns `(position, tilt_degrees, scale)` at `time`.
    pub fn pose(&self, time: f64) -> (Point2D, f64, f64) {
        let u = self.progress(time);
        let e = Self::ease_in_out_cubic(u);
        let tan = self.tangent(e);
        // The Drop's tip points up-left (-135 deg) at rest.
        let mut angle = tan.y.atan2(tan.x) * 180.0 / PI + 135.0;
        while angle > 180.0 {
            angle -= 360.0;
        }
        while angle < -180.0 {
            angle += 360.0;
        }
        let w = (PI * u).sin();
        let tilt = (angle * w).clamp(-Self::MAX_TILT, Self::MAX_TILT);
        (self.point(e), tilt, 1.0 + 0.12 * w)
    }

    /// Trail samples behind the companion, newest first.
    pub fn trail(&self, time: f64) -> Vec<TrailDot> {
        if self.finished(time) {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(Self::TRAIL_SAMPLES);
        let n = Self::TRAIL_SAMPLES;
        for i in 1..=n {
            let t = time - (i as f64) * Self::TRAIL_STEP;
            if t <= self.start_time {
                break;
            }
            let k = ((i - 1) as f64) / ((n - 1) as f64);
            let pt = self.point(Self::ease_in_out_cubic(self.progress(t)));
            out.push(TrailDot {
                id: i - 1,
                point: pt,
                size: 7.0 - 6.0 * k,
                alpha: 0.45 * (1.0 - k),
            });
        }
        out
    }
}

/// Visual pose read by the overlay renderer on each tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompanionPose {
    pub tip: Point2D,
    pub tilt: f64,
    pub scale: f64,
    /// Idle breathing phase in `[0.0, 1.0]`.
    pub breath: f64,
    pub trail: Vec<TrailDot>,
    /// Horizontal error shake displacement in points.
    pub shake: f64,
    pub time: f64,
}

impl Default for CompanionPose {
    fn default() -> Self {
        Self {
            tip: Point2D::ZERO,
            tilt: 0.0,
            scale: 1.0,
            breath: 0.0,
            trail: Vec::new(),
            shake: 0.0,
            time: 0.0,
        }
    }
}

/// Screen-reader announcement throttle (`Announcer` in `BuddyModel.swift`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnnounceThrottle {
    last: Option<f64>,
}

impl AnnounceThrottle {
    pub const MIN_INTERVAL: f64 = 1.5;

    pub fn should_announce(&mut self, now: f64, high_priority: bool) -> bool {
        let allowed = match self.last {
            None => true,
            Some(prev) => high_priority || (now - prev) > Self::MIN_INTERVAL,
        };
        if allowed {
            self.last = Some(now);
        }
        allowed
    }
}

/// Deterministic events emitted by [`CompanionMachine`] transitions and ticks.
#[derive(Debug, Clone, PartialEq)]
pub enum CompanionEvent {
    StateChanged {
        from: CompanionState,
        to: CompanionState,
        label: String,
    },
    Announce {
        text: String,
        high_priority: bool,
    },
    ConfirmResolved {
        id: String,
        approved: bool,
        source: ConfirmSource,
    },
    ConfirmApprovalIgnored {
        id: String,
        source: ConfirmSource,
        reason: String,
    },
    LandingReady {
        token: u64,
    },
    ClickRipple {
        at: Point2D,
    },
    AnimationStarted,
    NoticeShown {
        notice: CompanionNotice,
        state: CompanionState,
    },
}

#[derive(Debug, Clone, PartialEq)]
struct TracePath {
    points: Vec<Point2D>,
    start: f64,
    duration: f64,
}

/// Complete pure-Rust living Companion state machine (`BuddyModel.swift`).
///
/// Manages states (`Idle`, `Listening`, `Thinking`, `Working`, `Waiting`,
/// `Paused`, `Error`, `Done`), transitions, streaming captions, confirmation
/// dwell/rest guards, notice formatting, flight/spring pose, mic level envelope,
/// and 60 Hz vs 12 Hz wake scheduling.
#[derive(Debug, Clone)]
pub struct CompanionMachine {
    pub state: CompanionState,
    pub label_text: String,
    pub pose: CompanionPose,
    pub bubble: Option<CompanionBubble>,
    pub confirm: Option<ConfirmPrompt>,
    pub mic_level: f64,
    pub ink: Vec<CompanionInk>,
    pub visible: bool,
    pub follow_pointer: bool,
    pub reduce_motion: bool,
    pub flight_speed: FlightSpeed,
    pub burst_start: Option<f64>,
    pub ripple: Option<(Point2D, f64)>,
    pub hold_until: Option<f64>,
    pub previewing: bool,
    pub active_notice: Option<CompanionNotice>,

    flight: Option<FlightPlan>,
    flight_ripples: bool,
    trace_path: Option<TracePath>,
    landing: Vec<(f64, u64)>,
    velocity: Point2D,
    last_pointer: Point2D,
    last_advance: Option<f64>,
    last_state_change: f64,
    error_start: Option<f64>,
    state_reset: Option<f64>,
    raw_level: f64,
    announcer: AnnounceThrottle,
}

impl CompanionMachine {
    /// Offset from the real pointer where the companion rests (`Theme.Buddy.restOffset`).
    pub const REST_OFFSET: Point2D = Point2D::new(24.0, 20.0);
    /// Seconds per idle breath cycle (`Theme.Buddy.breathPeriod`).
    pub const BREATH_PERIOD: f64 = 3.6;
    /// Idle delay after the last state change before breathing starts.
    pub const BREATH_DELAY: f64 = 2.0;
    /// Dwell time (seconds) for `Done` and `Error` before returning to `Idle`.
    pub const STATE_RESET_DWELL: f64 = 4.0;
    /// Duration of the horizontal error shake (3 cycles, 6 pt).
    pub const ERROR_SHAKE_DURATION: f64 = 0.4;
    /// Lifetime of a landing click ripple (seconds).
    pub const RIPPLE_DURATION: f64 = 0.6;
    /// Lifetime of a `Done` celebration burst (seconds).
    pub const BURST_DURATION: f64 = 0.7;
    /// Default dwell time for Guide ink and points (seconds).
    pub const GUIDE_INK_SECONDS: f64 = 6.0;
    /// Maximum number of concurrent ink items retained.
    pub const MAX_INK_ITEMS: usize = 24;
    /// Silence floor for the mic meter.
    pub const QUIET_LEVEL: f64 = 0.001;
    /// Mic meter attack time constant (40 ms).
    pub const MIC_ATTACK_TAU: f64 = 0.04;
    /// Mic meter release time constant (180 ms).
    pub const MIC_RELEASE_TAU: f64 = 0.18;
    /// Maximum length of a `Working` detail label.
    pub const MAX_WORKING_DETAIL: usize = 28;

    pub fn new(initial_pointer: Point2D, now: f64) -> Self {
        let pose = CompanionPose {
            tip: Self::home_for(initial_pointer),
            time: now,
            ..CompanionPose::default()
        };
        Self {
            state: CompanionState::Idle,
            label_text: String::new(),
            pose,
            bubble: None,
            confirm: None,
            mic_level: 0.0,
            ink: Vec::new(),
            visible: true,
            follow_pointer: true,
            reduce_motion: false,
            flight_speed: FlightSpeed::Normal,
            burst_start: None,
            ripple: None,
            hold_until: None,
            previewing: false,
            active_notice: None,
            flight: None,
            flight_ripples: true,
            trace_path: None,
            landing: Vec::new(),
            velocity: Point2D::ZERO,
            last_pointer: initial_pointer,
            last_advance: None,
            last_state_change: now,
            error_start: None,
            state_reset: None,
            raw_level: 0.0,
            announcer: AnnounceThrottle::default(),
        }
    }

    fn home_for(pointer: Point2D) -> Point2D {
        Point2D::new(
            pointer.x + Self::REST_OFFSET.x,
            pointer.y + Self::REST_OFFSET.y,
        )
    }

    /// Which activity indicator is active right now (`None`, `Pill`, `Capsule`).
    pub fn indicator_kind(&self) -> IndicatorKind {
        IndicatorKind::resolve(self.state, self.visible, self.confirm.is_some())
    }

    /// `true` while something beyond idle breathing is animating (60 Hz step
    /// rate vs 12 Hz idle breathing).
    pub fn wants_fast_steps(&self) -> bool {
        if self.flight.is_some()
            || self.trace_path.is_some()
            || !self.landing.is_empty()
            || self.error_start.is_some()
        {
            return true;
        }
        if self.raw_level > 0.0 || self.ripple.is_some() {
            return true;
        }
        if let Some(end) = self.hold_until
            && self.visible
            && self.follow_pointer
            && (end - self.pose.time) <= 0.1
        {
            return true;
        }
        if !matches!(
            self.state,
            CompanionState::Idle | CompanionState::Listening | CompanionState::Paused
        ) {
            return true;
        }
        self.mic_level > Self::QUIET_LEVEL
            || self.bubble.is_some()
            || self.confirm.is_some()
            || self.burst_start.is_some()
            || !self.ink.is_empty()
    }

    /// Applies a protocol label (`"Listening"`, `"Thinking"`, `"Working"`,
    /// `"Paused"`, `"Waiting for you"`, etc.) and optional step detail.
    pub fn set_label(
        &mut self,
        label: &str,
        detail: Option<&str>,
        now: f64,
    ) -> Vec<CompanionEvent> {
        let state = CompanionState::from_label(label);
        let text = match state {
            CompanionState::Working => {
                let src = detail.unwrap_or(label);
                prefix_scalars(src, Self::MAX_WORKING_DETAIL)
            }
            CompanionState::Idle => String::new(),
            _ => label.to_string(),
        };
        self.set_state(state, Some(&text), now)
    }

    /// Transitions the companion to `next` with an optional custom pill text.
    ///
    /// - Sets a 4.0 s dwell timer (`state_reset`) on `Done` and `Error`.
    /// - Starts the error shake timer on `Error` and celebration burst on `Done`.
    /// - Leaving `Waiting` while a confirmation is pending declines it cleanly
    ///   (never silently dropping a blocked confirmation) and cancels previews.
    pub fn set_state(
        &mut self,
        next: CompanionState,
        text: Option<&str>,
        now: f64,
    ) -> Vec<CompanionEvent> {
        let mut events = Vec::new();
        let prev = self.state;
        let changed = next != prev;
        self.state = next;
        self.label_text = text.unwrap_or_else(|| next.word()).to_string();

        if changed {
            self.last_state_change = now;
            events.push(CompanionEvent::StateChanged {
                from: prev,
                to: next,
                label: self.label_text.clone(),
            });
            let spoken = if self.label_text.is_empty() {
                "idle"
            } else {
                &self.label_text
            };
            if self.announcer.should_announce(now, false) {
                events.push(CompanionEvent::Announce {
                    text: format!("Freefall is {spoken}"),
                    high_priority: false,
                });
            }
        }

        self.error_start = if next == CompanionState::Error {
            Some(now)
        } else {
            None
        };
        if next == CompanionState::Done {
            self.burst_start = Some(now);
        }
        self.state_reset = if next.is_terminal_dwell() {
            Some(now + Self::STATE_RESET_DWELL)
        } else {
            None
        };

        if next != CompanionState::Waiting
            && let Some(c) = self.confirm.take()
        {
            self.cancel_preview(self.last_pointer, now);
            events.push(CompanionEvent::ConfirmResolved {
                id: c.id,
                approved: false,
                source: ConfirmSource::Program,
            });
        }

        events
    }

    /// Transitions to [`CompanionState::Error`] with a fitted 40-char pill message.
    pub fn show_error(&mut self, text: &str, now: f64) -> Vec<CompanionEvent> {
        let fitted = CompanionNotice::fit(text, CompanionNotice::LIMIT);
        self.set_state(CompanionState::Error, Some(&fitted), now)
    }

    /// Displays a structured [`CompanionNotice`]: sets the pill to `notice.short`,
    /// speaks `notice.full` in the bubble, and records `active_notice` for the card.
    pub fn notify(
        &mut self,
        notice: CompanionNotice,
        state: CompanionState,
        now: f64,
    ) -> Vec<CompanionEvent> {
        let mut events = self.set_state(state, Some(&notice.short), now);
        self.say(&notice.full, now);
        self.active_notice = Some(notice.clone());
        events.push(CompanionEvent::NoticeShown { notice, state });
        events
    }

    /// Displays a complete `say` caption bubble, seamlessly continuing the
    /// type-on cursor if it extends an active streaming partial bubble.
    pub fn say(&mut self, text: &str, now: f64) {
        let start = self.continued_start(text, now).unwrap_or(now);
        self.bubble = Some(CompanionBubble::new(text, BubbleStyle::Say, start, false));
    }

    /// Displays or extends a streaming `say.partial` caption bubble.
    pub fn say_partial(&mut self, text: &str, now: f64) {
        let start = self.continued_start(text, now).unwrap_or(now);
        self.bubble = Some(CompanionBubble::new(text, BubbleStyle::Say, start, true));
    }

    /// Withdraws a streaming partial caption whose line did not execute.
    pub fn withdraw_partial_say(&mut self) {
        if self.bubble.as_ref().is_some_and(|b| b.partial) {
            self.bubble = None;
        }
    }

    fn continued_start(&self, text: &str, now: f64) -> Option<f64> {
        let b = self.bubble.as_ref()?;
        if !b.partial || b.style != BubbleStyle::Say || !text.starts_with(&b.text) {
            return None;
        }
        let next_chars = text.chars().count();
        Some(now - (b.visible_chars(now) as f64 + 0.5) * CompanionBubble::per_char(next_chars))
    }

    /// Displays a live user speech transcript bubble.
    pub fn transcript(&mut self, text: &str, now: f64) {
        self.bubble = Some(CompanionBubble::new(
            text,
            BubbleStyle::Transcript,
            now,
            false,
        ));
    }

    /// Opens a confirmation prompt and transitions into [`CompanionState::Waiting`].
    pub fn request_confirm(
        &mut self,
        id: impl Into<String>,
        summary: impl Into<String>,
        countdown: f64,
        now: f64,
    ) -> Vec<CompanionEvent> {
        let summary_str = summary.into();
        self.confirm = Some(ConfirmPrompt::new(id, summary_str.clone(), countdown, now));
        let mut events = self.set_state(CompanionState::Waiting, Some("Waiting for you"), now);
        if self.announcer.should_announce(now, true) {
            events.push(CompanionEvent::Announce {
                text: format!(
                    "Freefall wants to {} in {} seconds",
                    summary_str.to_lowercase(),
                    countdown.max(1.0) as i64
                ),
                high_priority: true,
            });
        }
        events
    }

    /// Answers the active confirmation prompt.
    ///
    /// - Denials (`approved == false`) always take effect immediately.
    /// - Approvals (`approved == true`) enforce the settle window, injected-input
    ///   rejection, and pointer-rest requirement for clicks/keys.
    pub fn answer_confirm(
        &mut self,
        approved: bool,
        source: ConfirmSource,
        injected_reason: Option<&str>,
        now: f64,
    ) -> Vec<CompanionEvent> {
        let Some(c) = self.confirm.as_ref() else {
            return Vec::new();
        };
        if approved {
            let rested = c.rest_start.map(|r| now - r);
            if let Some(reason) =
                ConfirmPrompt::approval_refusal(now - c.start, injected_reason, source, rested)
            {
                return vec![CompanionEvent::ConfirmApprovalIgnored {
                    id: c.id.clone(),
                    source,
                    reason,
                }];
            }
        }
        let Some(c) = self.confirm.take() else {
            return Vec::new();
        };
        if !approved {
            self.cancel_preview(self.last_pointer, now);
        }
        let mut events = vec![CompanionEvent::ConfirmResolved {
            id: c.id,
            approved,
            source,
        }];
        let next_state = if approved {
            CompanionState::Working
        } else {
            CompanionState::Idle
        };
        events.extend(self.set_state(next_state, None, now));
        events
    }

    /// Updates hover/pointer-rest state on the active confirmation pill.
    pub fn hover_confirm(&mut self, inside: bool, injected_reason: Option<&str>, now: f64) {
        let Some(c) = self.confirm.as_mut() else {
            return;
        };
        if inside {
            if c.hover_start.is_none() {
                c.hover_start = Some(now);
            }
            if injected_reason.is_some() {
                c.rest_start = None;
            } else if c.rest_start.is_none() {
                c.rest_start = Some(now);
            }
        } else {
            if let Some(h) = c.hover_start.take() {
                c.paused_for += (now - h).max(0.0);
            }
            c.rest_start = None;
        }
    }

    /// 60 Hz pointer poll hook so fast exits off the pill always clear rest state.
    pub fn pointer_polled(&mut self, over_pill: bool, now: f64) {
        if !over_pill {
            self.hover_confirm(false, None, now);
        }
    }

    /// Feeds a raw microphone RMS/peak level in `[0.0, 1.0]`.
    /// Returns `true` if this woke the meter from silence.
    pub fn set_mic_level(&mut self, level: f64) -> bool {
        let was_quiet = self.raw_level == 0.0;
        self.raw_level = if level > Self::QUIET_LEVEL {
            level.min(1.0)
        } else {
            0.0
        };
        was_quiet && self.raw_level > 0.0
    }

    /// Appends an overlay ink shape, capping the list at [`Self::MAX_INK_ITEMS`].
    pub fn draw_ink(&mut self, item: CompanionInk) {
        self.ink.push(item);
        if self.ink.len() > Self::MAX_INK_ITEMS {
            let excess = self.ink.len() - Self::MAX_INK_ITEMS;
            self.ink.drain(0..excess);
        }
    }

    /// Clears all ink drawings, Guide holds, and active pen traces immediately.
    pub fn clear_ink(&mut self) {
        self.ink.clear();
        self.hold_until = None;
        self.trace_path = None;
    }

    /// Guide mode: flies to `target` and holds position for `hold` seconds.
    pub fn point_to(&mut self, target: Point2D, hold: f64, now: f64) -> Vec<CompanionEvent> {
        let events = self.fly_to(target, None, now);
        let flight_dur = self.flight.map(|f| f.duration).unwrap_or(0.0);
        self.hold_until = Some(now + hold + flight_dur);
        events
    }

    /// Gate preview: flies to `target` without a landing click ripple.
    pub fn preview_to(&mut self, target: Point2D, now: f64) -> Vec<CompanionEvent> {
        let events = self.fly_to(target, None, now);
        self.flight_ripples = false;
        self.previewing = true;
        events
    }

    /// Cancels an active preview flight and glides back to the user's pointer.
    pub fn cancel_preview(&mut self, pointer: Point2D, now: f64) {
        if !self.previewing {
            return;
        }
        self.previewing = false;
        self.hold_until = None;
        let home = Self::home_for(pointer);
        self.pose.trail.clear();
        self.pose.tilt = 0.0;
        self.pose.scale = 1.0;
        if self.reduce_motion {
            self.pose.tip = home;
            self.flight = None;
        } else {
            self.flight = Some(FlightPlan::plan(
                self.pose.tip,
                home,
                now,
                self.flight_speed,
            ));
        }
        self.flight_ripples = false;
    }

    /// Flies the companion tip to `target`. If `landing_token` is provided, a
    /// [`CompanionEvent::LandingReady`] event fires 50 ms after landing (or
    /// 150 ms in Reduce Motion mode).
    pub fn fly_to(
        &mut self,
        target: Point2D,
        landing_token: Option<u64>,
        now: f64,
    ) -> Vec<CompanionEvent> {
        self.hold_until = None;
        self.previewing = false;
        self.flight_ripples = true;
        if self.reduce_motion {
            self.pose.tip = target;
            self.flight = None;
            if let Some(tok) = landing_token {
                self.landing.push((now + 0.15, tok));
            }
            return vec![CompanionEvent::AnimationStarted];
        }
        let plan = FlightPlan::plan(self.pose.tip, target, now, self.flight_speed);
        if let Some(tok) = landing_token {
            self.landing
                .push((plan.start_time + plan.duration + 0.05, tok));
        }
        self.flight = Some(plan);
        vec![CompanionEvent::AnimationStarted]
    }

    /// Flies to the start of `points` and traces along them for `duration`
    /// seconds like a pen. Returns the delay until ink tracing begins.
    pub fn trace(&mut self, points: Vec<Point2D>, duration: f64, now: f64) -> f64 {
        let Some(&first) = points.first() else {
            return 0.0;
        };
        if self.reduce_motion {
            return 0.0;
        }
        let _ = self.fly_to(first, None, now);
        let begin = self
            .flight
            .map(|f| f.start_time + f.duration)
            .unwrap_or(now)
            + 0.05;
        self.trace_path = Some(TracePath {
            points,
            start: begin,
            duration,
        });
        self.hold_until = Some(begin + duration + 1.5);
        begin - now
    }

    pub fn click_ripple(&mut self, at: Point2D, now: f64) {
        self.ripple = Some((at, now));
    }

    /// Advances physics, mic smoothing, captions, dwell timers, confirmation
    /// countdown, ink expiration, breathing, and error shake to `now`.
    pub fn advance(&mut self, pointer: Point2D, now: f64) -> Vec<CompanionEvent> {
        let mut events = Vec::new();
        self.last_pointer = pointer;
        let dt = match self.last_advance {
            None => 1.0 / 60.0,
            Some(prev) => (now - prev).clamp(0.0, 0.05),
        };
        self.last_advance = Some(now);
        self.pose.time = now;

        // Mic level envelope: 40 ms attack, 180 ms release.
        let tau = if self.raw_level > self.mic_level {
            Self::MIC_ATTACK_TAU
        } else {
            Self::MIC_RELEASE_TAU
        };
        let lv = self.mic_level + (self.raw_level - self.mic_level) * (1.0 - (-dt / tau).exp());
        if (lv - self.mic_level).abs() > 0.002 {
            self.mic_level = lv;
        } else if self.raw_level == 0.0 && self.mic_level != 0.0 {
            self.mic_level = 0.0;
        }

        // Motion: pen trace > flight > damped spring toward pointer.
        let flight_done = self.flight.map(|f| f.finished(now)).unwrap_or(true);
        if let Some(ref tr) = self.trace_path
            && now >= tr.start
            && flight_done
        {
            self.flight = None;
            let done = now >= tr.start + tr.duration;
            let next_tip = if done {
                tr.points.last().copied()
            } else {
                polyline_point(&tr.points, (now - tr.start) / tr.duration.max(0.01))
            };
            if let Some(pt) = next_tip {
                self.pose.tip = pt;
            }
            self.pose.trail.clear();
            self.pose.tilt = 0.0;
            self.pose.scale = 1.0;
            if done {
                self.trace_path = None;
            }
        } else if let Some(f) = self.flight {
            let (pt, tilt, scale) = f.pose(now);
            self.pose.tip = pt;
            self.pose.tilt = tilt;
            self.pose.scale = scale;
            self.pose.trail = f.trail(now);
            if f.finished(now) {
                self.flight = None;
                self.pose.trail.clear();
                self.pose.tilt = 0.0;
                self.pose.scale = 1.0;
                if self.flight_ripples {
                    self.click_ripple(f.end, now);
                    events.push(CompanionEvent::ClickRipple { at: f.end });
                }
            }
        } else if self.follow_pointer
            && !matches!(
                self.state,
                CompanionState::Working | CompanionState::Waiting
            )
            && !self.hold_until.is_some_and(|h| now < h)
        {
            let target = Self::home_for(pointer);
            let k = 120.0_f64;
            let damp = 2.0 * k.sqrt() * 0.72;
            let ax = k * (target.x - self.pose.tip.x) - damp * self.velocity.x;
            let ay = k * (target.y - self.pose.tip.y) - damp * self.velocity.y;
            self.velocity.x += ax * dt;
            self.velocity.y += ay * dt;
            self.pose.tip.x += self.velocity.x * dt;
            self.pose.tip.y += self.velocity.y * dt;
            self.pose.trail.clear();
        }

        // Landing callbacks due at `now`.
        if !self.landing.is_empty() {
            self.landing.retain(|&(due_at, token)| {
                if due_at <= now {
                    events.push(CompanionEvent::LandingReady { token });
                    false
                } else {
                    true
                }
            });
        }

        // Idle breathing starts 2 s after the last state change.
        if !self.reduce_motion
            && self.flight.is_none()
            && (now - self.last_state_change) > Self::BREATH_DELAY
        {
            let phase = now - self.last_state_change - Self::BREATH_DELAY;
            self.pose.breath = (1.0 - (2.0 * PI * phase / Self::BREATH_PERIOD).cos()) * 0.5;
        } else {
            self.pose.breath = 0.0;
        }

        // Error shake: 3 cycles, 6 pt amplitude, damped over 0.4 s.
        if let Some(e) = self.error_start
            && !self.reduce_motion
            && (now - e) >= 0.0
            && (now - e) < Self::ERROR_SHAKE_DURATION
        {
            let frac = (now - e) / Self::ERROR_SHAKE_DURATION;
            self.pose.shake = 6.0 * (frac * 3.0 * 2.0 * PI).sin() * (1.0 - frac);
        } else {
            self.pose.shake = 0.0;
        }

        // Terminal state dwell timer (4 s -> Idle).
        if let Some(reset_at) = self.state_reset
            && now > reset_at
        {
            self.state_reset = None;
            events.extend(self.set_state(CompanionState::Idle, Some(""), now));
        }

        // Caption expiration.
        if self.bubble.as_ref().is_some_and(|b| b.expired(now)) {
            self.bubble = None;
        }

        // Confirmation countdown expiration -> automatic denial.
        if self
            .confirm
            .as_ref()
            .is_some_and(|c| c.remaining(now) <= 0.0)
        {
            events.extend(self.answer_confirm(false, ConfirmSource::Program, None, now));
        }

        // Ink expiration.
        self.ink.retain(|i| i.until >= now);

        // Hold release resets spring velocity so it returns smoothly.
        if let Some(h) = self.hold_until
            && now >= h
        {
            self.hold_until = None;
            self.velocity = Point2D::ZERO;
        }

        // Ripple & Done-burst cleanup.
        if let Some((_, t)) = self.ripple
            && (now - t) > Self::RIPPLE_DURATION
        {
            self.ripple = None;
        }
        if let Some(b) = self.burst_start
            && (now - b) > Self::BURST_DURATION
        {
            self.burst_start = None;
        }

        events
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_scalars_counts_unicode_code_points() {
        let s = "a🚀b👨‍👩‍👧‍👦c";
        // 'a' (1), '🚀' (2), 'b' (3)
        assert_eq!(prefix_scalars(s, 3), "a🚀b");
        assert_eq!(prefix_scalars(s, 100), s);
        assert_eq!(prefix_scalars(s, 0), "");
    }

    #[test]
    fn answer_text_sanitizes_control_format_and_newlines() {
        let raw = "  Hello\u{202E}world\n\nline\t2\u{200B}!\u{0007}  ";
        assert_eq!(
            AnswerText::for_insert(raw).as_deref(),
            Some("Helloworld line 2!")
        );
        assert_eq!(
            AnswerText::type_line("say \"hi\" \\ now").as_deref(),
            Some(r#"type "say \"hi\" \\ now""#)
        );
        assert_eq!(AnswerText::for_insert(" \n\t\u{200B}\u{202E} "), None);
        assert_eq!(
            AnswerText::for_copy("  keep\nnewlines  ").as_deref(),
            Some("keep\nnewlines")
        );
    }

    #[test]
    fn answer_text_truncates_at_wire_limit() {
        let huge = "x".repeat(WireLimits::TYPE_CHARS + 50);
        let out = AnswerText::for_insert(&huge).unwrap();
        assert_eq!(out.chars().count(), WireLimits::TYPE_CHARS);
    }

    #[test]
    fn microphone_choice_resolves_and_labels() {
        let devices = vec![
            AudioInputDevice::new(1, "mic-usb", "Shure MV7"),
            AudioInputDevice::new(2, "mic-builtin", "Built-in Mic"),
        ];
        assert_eq!(MicrophoneChoice::resolve(None, &devices), None);
        assert_eq!(MicrophoneChoice::label(None, &devices), "System default");
        assert_eq!(
            MicrophoneChoice::resolve(Some("mic-usb"), &devices),
            Some(&devices[0])
        );
        assert_eq!(
            MicrophoneChoice::label(Some("mic-usb"), &devices),
            "Shure MV7"
        );
        assert_eq!(
            MicrophoneChoice::label(Some("missing"), &devices),
            "Not connected, using the system default"
        );
    }

    #[test]
    fn shortcut_parsing_display_and_rules() {
        let talk = Shortcut::parse_combo("ctrl+space").unwrap();
        assert_eq!(talk, Shortcut::default_talk());
        assert_eq!(talk.display(), "⌃Space");
        assert_eq!(talk.words(), "Control and Space");

        let open = Shortcut::parse_combo("shift+cmd+space").unwrap();
        assert_eq!(open, Shortcut::default_open());
        assert_eq!(open.display(), "⇧⌘Space");

        // Escape is always blocked.
        let esc = Shortcut::parse_combo("cmd+esc").unwrap();
        assert!(!ShortcutRules::allowed(&esc, None));

        // Spotlight is blocked.
        let spotlight = Shortcut::parse_combo("cmd+space").unwrap();
        assert!(!ShortcutRules::allowed(&spotlight, None));

        // Ctrl+Space is a non-blocking warning, so still allowed.
        let c = ShortcutRules::conflict(&talk, None).unwrap();
        assert!(!c.blocking);
        assert!(ShortcutRules::allowed(&talk, None));

        // Plain typing key without strong modifier is blocked, function key is allowed.
        let plain_a = Shortcut::parse_combo("shift+a").unwrap();
        assert!(!ShortcutRules::allowed(&plain_a, None));
        let f5 = Shortcut::parse_combo("f5").unwrap();
        assert!(ShortcutRules::allowed(&f5, None));
    }

    #[test]
    fn companion_settings_migration_on_multi_keyboard_host() {
        // Fresh install on multi-layout host gets fallback talk without `moved` banner.
        let fresh = CompanionSettings::resolve_for_host(None, false, None, 2);
        assert_eq!(fresh.settings.talk, SystemShortcuts::fallback_talk());
        assert!(!fresh.moved);
        assert!(!fresh.should_persist);

        // Saved default Ctrl+Space migrates once and asks caller to persist.
        let saved = CompanionSettings {
            stop: Some(SystemShortcuts::fallback_talk()),
            ..CompanionSettings::default()
        };
        let migrated = CompanionSettings::resolve_for_host(Some(saved), false, None, 2);
        assert_eq!(migrated.settings.talk, SystemShortcuts::fallback_talk());
        assert_eq!(migrated.settings.stop, None);
        assert!(migrated.moved);
        assert!(migrated.should_persist);

        // Once already moved, user re-picking Ctrl+Space keeps it.
        let intentional = CompanionSettings::default();
        let kept = CompanionSettings::resolve_for_host(Some(intentional), true, None, 2);
        assert_eq!(kept.settings.talk, Shortcut::default_talk());
        assert!(!kept.moved);
    }

    #[test]
    fn companion_settings_sanitize_drops_unsafe_shortcuts() {
        let mut s = CompanionSettings {
            talk: Shortcut::parse_combo("cmd+q").unwrap(),
            stop: Some(Shortcut::default_talk()),
            open: Some(Shortcut::default_talk()),
            microphone_uid: None,
            memory_enabled: true,
        };
        s.sanitize();
        assert_eq!(s.talk, Shortcut::default_talk());
        assert_eq!(s.stop, None);
        assert_eq!(s.open, None);
    }

    #[test]
    fn companion_notice_fit_and_error_classification() {
        // Fits on whole words and strips trailing punctuation.
        let fitted = CompanionNotice::fit("One two three four, five six seven eight nine ten", 22);
        assert!(fitted.chars().count() <= 22);
        assert!(fitted.ends_with('…'));
        assert!(!fitted.ends_with(",…"));

        // Single huge word still fits cleanly.
        let long_word = CompanionNotice::fit("supercalifragilisticexpialidocious", 10);
        assert_eq!(long_word.chars().count(), 10);
        assert!(long_word.ends_with('…'));

        // Long error classified by code and stuck subtype.
        let stuck = CompanionNotice::error(
            "stuck",
            "Stopped after repeated retries because the same text was typed over and over again",
        );
        assert_eq!(stuck.short, "Typed the same text again, so I stopped");

        // Model 429 appends quota next step once.
        let quota = CompanionNotice::error(
            "provider",
            "HTTP 429 rate limit exceeded while calling the remote inference endpoint",
        );
        assert_eq!(quota.short, "The model is busy or out of quota");
        assert!(quota.full.ends_with(CompanionNotice::QUOTA_STEP));

        // Already-guided error does not duplicate next step.
        let already = CompanionNotice::error(
            "provider",
            "Wait a minute or pick another model. HTTP 429 rate limit exceeded on upstream server",
        );
        assert_eq!(already.full.matches("Wait a minute").count(), 1);

        // Live refused matrix.
        let both = CompanionNotice::live_refused(Some("Parakeet v3"), true);
        assert!(both.full.contains("Cloud") && both.full.contains("Voice stays on this Mac"));
        let server_only = CompanionNotice::live_refused(None, true);
        assert_eq!(server_only.short, "Voice stays on this Mac: Live is off");
        let brain_only = CompanionNotice::live_refused(None, false);
        assert!(brain_only.full.contains("--stt"));
    }

    #[test]
    fn reconnect_policy_schedule() {
        let p = ReconnectPolicy::default();
        assert_eq!(p.tries(), 5);
        assert_eq!(p.delay_before(0), None);
        assert_eq!(p.delay_before(1), Some(0.5));
        assert_eq!(p.delay_before(5), Some(8.0));
        assert_eq!(p.delay_before(6), None);
    }

    #[test]
    fn state_transitions_dwell_reset_and_captions() {
        let mut m = CompanionMachine::new(Point2D::new(100.0, 100.0), 10.0);
        assert_eq!(m.state, CompanionState::Idle);
        assert_eq!(m.indicator_kind(), IndicatorKind::None);

        let ev = m.set_label(
            "Working",
            Some("Clicking the giant submit button on page"),
            11.0,
        );
        assert_eq!(m.state, CompanionState::Working);
        assert_eq!(
            m.label_text.chars().count(),
            CompanionMachine::MAX_WORKING_DETAIL
        );
        assert_eq!(m.indicator_kind(), IndicatorKind::Pill);
        assert!(ev.iter().any(|e| matches!(
            e,
            CompanionEvent::StateChanged {
                from: CompanionState::Idle,
                to: CompanionState::Working,
                ..
            }
        )));

        // Streaming partial caption smoothly continues when completed.
        m.say_partial("Opening", 12.0);
        let partial_vis = m.bubble.as_ref().unwrap().visible_chars(12.1);
        m.say("Opening Safari now", 12.1);
        assert!(!m.bubble.as_ref().unwrap().partial);
        assert!(m.bubble.as_ref().unwrap().visible_chars(12.1) >= partial_vis);

        // Done dwells for 4.0 s then auto-resets to Idle.
        let _ = m.set_state(CompanionState::Done, None, 20.0);
        assert!(m.burst_start.is_some());
        let _ = m.advance(Point2D::new(100.0, 100.0), 23.9);
        assert_eq!(m.state, CompanionState::Done);
        assert!(m.burst_start.is_none()); // burst cleared after 0.7 s
        let _ = m.advance(Point2D::new(100.0, 100.0), 24.1);
        assert_eq!(m.state, CompanionState::Idle);
        assert_eq!(m.label_text, "");
    }

    #[test]
    fn confirm_settle_pointer_rest_hover_pause_and_timeout() {
        let mut m = CompanionMachine::new(Point2D::ZERO, 0.0);
        let _ = m.request_confirm("c1", "Send email", 5.0, 10.0);
        assert_eq!(m.state, CompanionState::Waiting);

        // Too early (< 1.0 s settle): approval ignored.
        let ev = m.answer_confirm(true, ConfirmSource::Click, None, 10.5);
        assert!(matches!(
            ev.as_slice(),
            [CompanionEvent::ConfirmApprovalIgnored { .. }]
        ));
        assert!(m.confirm.is_some());

        // Hover pauses countdown and starts pointer rest.
        m.hover_confirm(true, None, 11.0);
        assert!(!m.confirm.as_ref().unwrap().armed(11.5));
        assert!(m.confirm.as_ref().unwrap().armed(11.9));
        // Remaining time stayed frozen at 4.0 s while hovering.
        assert!((m.confirm.as_ref().unwrap().remaining(13.0) - 4.0).abs() < 1e-6);

        // Injected input during hover resets rest timer.
        m.hover_confirm(true, Some("posted by agent"), 13.0);
        assert!(!m.confirm.as_ref().unwrap().armed(13.0));

        // Leaving hover resumes countdown; timeout automatically declines.
        m.hover_confirm(false, None, 13.0);
        let ev = m.advance(Point2D::ZERO, 17.1);
        assert!(m.confirm.is_none());
        assert_eq!(m.state, CompanionState::Idle);
        assert!(ev.iter().any(|e| matches!(
            e,
            CompanionEvent::ConfirmResolved {
                approved: false,
                source: ConfirmSource::Program,
                ..
            }
        )));
    }

    #[test]
    fn flight_physics_landing_ripple_and_preview_cancel() {
        let mut m = CompanionMachine::new(Point2D::new(0.0, 0.0), 0.0);
        let _ = m.fly_to(Point2D::new(400.0, 300.0), Some(42), 1.0);
        assert!(m.wants_fast_steps());

        // Mid-flight produces trail dots and upward arc.
        let _ = m.advance(Point2D::ZERO, 1.3);
        assert!(!m.pose.trail.is_empty());

        // After flight completes + 50 ms landing delay, emits ripple & LandingReady.
        let ev1 = m.advance(Point2D::ZERO, 2.5);
        assert!(
            ev1.iter()
                .any(|e| matches!(e, CompanionEvent::ClickRipple { .. }))
        );
        assert!(
            ev1.iter()
                .any(|e| matches!(e, CompanionEvent::LandingReady { token: 42 }))
        );
        assert!((m.pose.tip.x - 400.0).abs() < 1e-6);

        // Preview has no ripple and cancels back home cleanly.
        let _ = m.preview_to(Point2D::new(800.0, 200.0), 3.0);
        assert!(m.previewing);
        m.cancel_preview(Point2D::new(50.0, 60.0), 3.1);
        assert!(!m.previewing);
        let ev2 = m.advance(Point2D::new(50.0, 60.0), 5.0);
        assert!(
            !ev2.iter()
                .any(|e| matches!(e, CompanionEvent::ClickRipple { .. }))
        );
    }

    #[test]
    fn error_shake_idle_breathing_and_mic_envelope() {
        let mut m = CompanionMachine::new(Point2D::ZERO, 0.0);
        let _ = m.show_error("Something went wrong", 1.0);
        let _ = m.advance(Point2D::ZERO, 1.05);
        assert!(m.pose.shake.abs() > 0.0);
        let _ = m.advance(Point2D::ZERO, 1.5);
        assert_eq!(m.pose.shake, 0.0);

        // Idle breathing starts 2 s after returning to Idle (at t = 5.0 -> t > 7.0).
        let _ = m.advance(Point2D::ZERO, 5.1);
        assert_eq!(m.state, CompanionState::Idle);
        let _ = m.advance(Point2D::ZERO, 8.0);
        assert!(m.pose.breath > 0.0);

        // Mic level wakes above quiet floor and decays back to zero.
        assert!(!m.set_mic_level(0.0005));
        assert!(m.set_mic_level(0.8));
        let _ = m.advance(Point2D::ZERO, 8.05);
        assert!(m.mic_level > 0.4);
        assert!(!m.set_mic_level(0.0));
        for step in 1..=40 {
            let _ = m.advance(Point2D::ZERO, 8.05 + (step as f64) * 0.05);
        }
        assert_eq!(m.mic_level, 0.0);
    }

    #[test]
    fn notice_integration_and_bubble_fade_lifecycle() {
        let mut m = CompanionMachine::new(Point2D::ZERO, 0.0);
        let notice = CompanionNotice::reconnecting("EOF", 1, 5);
        let ev = m.notify(notice.clone(), CompanionState::Error, 10.0);
        assert_eq!(m.state, CompanionState::Error);
        assert_eq!(m.label_text, "Lost the brain. Reconnecting");
        assert_eq!(m.active_notice.as_ref(), Some(&notice));
        assert!(
            ev.iter()
                .any(|e| matches!(e, CompanionEvent::NoticeShown { .. }))
        );

        // Bubble is fully opaque while typing/dwelling, then fades and expires.
        assert_eq!(m.bubble.as_ref().unwrap().opacity(11.0), 1.0);
        let _ = m.advance(Point2D::ZERO, 20.0);
        assert!(m.bubble.is_none());
    }

    #[test]
    fn trace_ink_cap_and_opacity_fade() {
        let mut m = CompanionMachine::new(Point2D::ZERO, 0.0);
        let delay = m.trace(
            vec![
                Point2D::new(100.0, 100.0),
                Point2D::new(200.0, 100.0),
                Point2D::new(200.0, 200.0),
            ],
            1.0,
            1.0,
        );
        assert!(delay > 0.0);
        assert!(m.hold_until.is_some());

        // Mid-trace positions tip along the polyline; post-trace ends at last point.
        let _ = m.advance(Point2D::ZERO, 1.0 + delay + 0.5);
        assert!((m.pose.tip.x - 200.0).abs() < 1e-6);
        assert!((m.pose.tip.y - 100.0).abs() < 1e-6);
        let _ = m.advance(Point2D::ZERO, 1.0 + delay + 1.05);
        assert!((m.pose.tip.y - 200.0).abs() < 1e-6);

        // Ink cap retains newest 24 items and fades smoothly over its last `fade` seconds.
        for i in 0..30u64 {
            m.draw_ink(CompanionInk {
                id: i,
                shape: "circle".into(),
                rect: Rect2D::new(0.0, 0.0, 40.0, 40.0),
                color_hex: 0xFF6233,
                until: 10.0,
                text: None,
                end: None,
                clip: None,
                fade: 0.8,
            });
        }
        assert_eq!(m.ink.len(), CompanionMachine::MAX_INK_ITEMS);
        assert_eq!(m.ink.first().unwrap().id, 6);
        assert!((m.ink.first().unwrap().opacity(9.6) - 0.5).abs() < 1e-6);

        let _ = m.advance(Point2D::ZERO, 10.1);
        assert!(m.ink.is_empty());
    }

    #[test]
    fn deserialize_open_shortcut_missing_vs_explicit_null() {
        use serde::de::value::{Error as ValueError, MapDeserializer};

        // Missing `open` key gets `Some(Shortcut::default_open())`.
        let empty: Vec<(&str, bool)> = vec![("memoryEnabled", false)];
        let de: MapDeserializer<_, ValueError> = MapDeserializer::new(empty.into_iter());
        let decoded = CompanionSettings::deserialize(de).unwrap();
        assert_eq!(decoded.open, Some(Shortcut::default_open()));
        assert!(!decoded.memory_enabled);

        // Explicit `open: null` (unit in serde) stays `None` (disabled).
        let explicit_null: Vec<(&str, ())> = vec![("open", ())];
        let de2: MapDeserializer<_, ValueError> = MapDeserializer::new(explicit_null.into_iter());
        let decoded2 = CompanionSettings::deserialize(de2).unwrap();
        assert_eq!(decoded2.open, None);
    }
}
