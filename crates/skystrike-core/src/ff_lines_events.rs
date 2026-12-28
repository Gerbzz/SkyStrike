//! A command as the OS input events live mode would post.
//!
//! Pure-Rust port of Freefall's `clients/brain/lines/src/events.rs` (itself a
//! line-for-line port of `freefall/act/events.py`): dry runs, unit tests, and
//! live input backends observe the exact same deterministic event stream.
//!
//! Self-contained within `skystrike-core` using only `std`, `serde`, and
//! `thiserror` (no `serde_json` or platform FFI dependencies).

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Pixels per scroll "line" in the screenshot space the model sees.
pub const SCROLL_PX_PER_LINE: f64 = 40.0;

/// UTF-16 units per `unicode` event: the most `CGEventKeyboardSetUnicodeString`
/// takes in one event.
pub const TYPE_CHUNK: usize = 20;

/// Canonical modifier key names recognized by [`HeldState`] and [`plan_events`].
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

const JOINER: char = '\u{200D}';

/// Nonzero canonical combining class (`unicodedata.combining(c) != 0` in
/// Python 3.13 / Unicode 15.1.0) as sorted inclusive code-point ranges.
const COMBINING_RANGES: &[(u32, u32)] = &[
    (0x300, 0x34E),
    (0x350, 0x36F),
    (0x483, 0x487),
    (0x591, 0x5BD),
    (0x5BF, 0x5BF),
    (0x5C1, 0x5C2),
    (0x5C4, 0x5C5),
    (0x5C7, 0x5C7),
    (0x610, 0x61A),
    (0x64B, 0x65F),
    (0x670, 0x670),
    (0x6D6, 0x6DC),
    (0x6DF, 0x6E4),
    (0x6E7, 0x6E8),
    (0x6EA, 0x6ED),
    (0x711, 0x711),
    (0x730, 0x74A),
    (0x7EB, 0x7F3),
    (0x7FD, 0x7FD),
    (0x816, 0x819),
    (0x81B, 0x823),
    (0x825, 0x827),
    (0x829, 0x82D),
    (0x859, 0x85B),
    (0x898, 0x89F),
    (0x8CA, 0x8E1),
    (0x8E3, 0x8FF),
    (0x93C, 0x93C),
    (0x94D, 0x94D),
    (0x951, 0x954),
    (0x9BC, 0x9BC),
    (0x9CD, 0x9CD),
    (0x9FE, 0x9FE),
    (0xA3C, 0xA3C),
    (0xA4D, 0xA4D),
    (0xABC, 0xABC),
    (0xACD, 0xACD),
    (0xB3C, 0xB3C),
    (0xB4D, 0xB4D),
    (0xBCD, 0xBCD),
    (0xC3C, 0xC3C),
    (0xC4D, 0xC4D),
    (0xC55, 0xC56),
    (0xCBC, 0xCBC),
    (0xCCD, 0xCCD),
    (0xD3B, 0xD3C),
    (0xD4D, 0xD4D),
    (0xDCA, 0xDCA),
    (0xE38, 0xE3A),
    (0xE48, 0xE4B),
    (0xEB8, 0xEBA),
    (0xEC8, 0xECB),
    (0xF18, 0xF19),
    (0xF35, 0xF35),
    (0xF37, 0xF37),
    (0xF39, 0xF39),
    (0xF71, 0xF72),
    (0xF74, 0xF74),
    (0xF7A, 0xF7D),
    (0xF80, 0xF80),
    (0xF82, 0xF84),
    (0xF86, 0xF87),
    (0xFC6, 0xFC6),
    (0x1037, 0x1037),
    (0x1039, 0x103A),
    (0x108D, 0x108D),
    (0x135D, 0x135F),
    (0x1714, 0x1715),
    (0x1734, 0x1734),
    (0x17D2, 0x17D2),
    (0x17DD, 0x17DD),
    (0x18A9, 0x18A9),
    (0x1939, 0x193B),
    (0x1A17, 0x1A18),
    (0x1A60, 0x1A60),
    (0x1A75, 0x1A7C),
    (0x1A7F, 0x1A7F),
    (0x1AB0, 0x1ABD),
    (0x1ABF, 0x1ACE),
    (0x1B34, 0x1B34),
    (0x1B44, 0x1B44),
    (0x1B6B, 0x1B73),
    (0x1BAA, 0x1BAB),
    (0x1BE6, 0x1BE6),
    (0x1BF2, 0x1BF3),
    (0x1C37, 0x1C37),
    (0x1CD0, 0x1CD2),
    (0x1CD4, 0x1CE0),
    (0x1CE2, 0x1CE8),
    (0x1CED, 0x1CED),
    (0x1CF4, 0x1CF4),
    (0x1CF8, 0x1CF9),
    (0x1DC0, 0x1DFF),
    (0x20D0, 0x20DC),
    (0x20E1, 0x20E1),
    (0x20E5, 0x20F0),
    (0x2CEF, 0x2CF1),
    (0x2D7F, 0x2D7F),
    (0x2DE0, 0x2DFF),
    (0x302A, 0x302F),
    (0x3099, 0x309A),
    (0xA66F, 0xA66F),
    (0xA674, 0xA67D),
    (0xA69E, 0xA69F),
    (0xA6F0, 0xA6F1),
    (0xA806, 0xA806),
    (0xA82C, 0xA82C),
    (0xA8C4, 0xA8C4),
    (0xA8E0, 0xA8F1),
    (0xA92B, 0xA92D),
    (0xA953, 0xA953),
    (0xA9B3, 0xA9B3),
    (0xA9C0, 0xA9C0),
    (0xAAB0, 0xAAB0),
    (0xAAB2, 0xAAB4),
    (0xAAB7, 0xAAB8),
    (0xAABE, 0xAABF),
    (0xAAC1, 0xAAC1),
    (0xAAF6, 0xAAF6),
    (0xABED, 0xABED),
    (0xFB1E, 0xFB1E),
    (0xFE20, 0xFE2F),
    (0x101FD, 0x101FD),
    (0x102E0, 0x102E0),
    (0x10376, 0x1037A),
    (0x10A0D, 0x10A0D),
    (0x10A0F, 0x10A0F),
    (0x10A38, 0x10A3A),
    (0x10A3F, 0x10A3F),
    (0x10AE5, 0x10AE6),
    (0x10D24, 0x10D27),
    (0x10EAB, 0x10EAC),
    (0x10EFD, 0x10EFF),
    (0x10F46, 0x10F50),
    (0x10F82, 0x10F85),
    (0x11046, 0x11046),
    (0x11070, 0x11070),
    (0x1107F, 0x1107F),
    (0x110B9, 0x110BA),
    (0x11100, 0x11102),
    (0x11133, 0x11134),
    (0x11173, 0x11173),
    (0x111C0, 0x111C0),
    (0x111CA, 0x111CA),
    (0x11235, 0x11236),
    (0x112E9, 0x112EA),
    (0x1133B, 0x1133C),
    (0x1134D, 0x1134D),
    (0x11366, 0x1136C),
    (0x11370, 0x11374),
    (0x11442, 0x11442),
    (0x11446, 0x11446),
    (0x1145E, 0x1145E),
    (0x114C2, 0x114C3),
    (0x115BF, 0x115C0),
    (0x1163F, 0x1163F),
    (0x116B6, 0x116B7),
    (0x1172B, 0x1172B),
    (0x11839, 0x1183A),
    (0x1193D, 0x1193E),
    (0x11943, 0x11943),
    (0x119E0, 0x119E0),
    (0x11A34, 0x11A34),
    (0x11A47, 0x11A47),
    (0x11A99, 0x11A99),
    (0x11C3F, 0x11C3F),
    (0x11D42, 0x11D42),
    (0x11D44, 0x11D45),
    (0x11D97, 0x11D97),
    (0x11F41, 0x11F42),
    (0x16AF0, 0x16AF4),
    (0x16B30, 0x16B36),
    (0x16FF0, 0x16FF1),
    (0x1BC9E, 0x1BC9E),
    (0x1D165, 0x1D169),
    (0x1D16D, 0x1D172),
    (0x1D17B, 0x1D182),
    (0x1D185, 0x1D18B),
    (0x1D1AA, 0x1D1AD),
    (0x1D242, 0x1D244),
    (0x1E000, 0x1E006),
    (0x1E008, 0x1E018),
    (0x1E01B, 0x1E021),
    (0x1E023, 0x1E024),
    (0x1E026, 0x1E02A),
    (0x1E08F, 0x1E08F),
    (0x1E130, 0x1E136),
    (0x1E2AE, 0x1E2AE),
    (0x1E2EC, 0x1E2EF),
    (0x1E4EC, 0x1E4EF),
    (0x1E8D0, 0x1E8D6),
    (0x1E944, 0x1E94A),
];

/// Returns `true` if `c` has a nonzero Unicode canonical combining class
/// (`unicodedata.combining(c) != 0`).
pub fn is_combining(c: char) -> bool {
    let cp = c as u32;
    COMBINING_RANGES
        .binary_search_by(|&(a, b)| {
            if cp < a {
                std::cmp::Ordering::Greater
            } else if cp > b {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Python's `round(x)`: rounds halves to the nearest even integer.
#[inline]
fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// Python's `round(x, 1)`: the decimal with one digit nearest to the exact
/// value of `x`, ties to even, as a float.
#[inline]
pub fn round1(x: f64) -> f64 {
    format!("{x:.1}").parse().unwrap_or(x)
}

/// Returns the macOS virtual key code of a canonical Freefall key name.
pub fn key_code(k: &str) -> Option<u16> {
    let code = match k {
        // Letters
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
        // Digits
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
        // Punctuation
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
        // Named keys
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
        // Modifiers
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

/// Returns the combined `CGEventFlags` modifier flag bits for `keys`
/// (non-modifier keys contribute `0`).
pub fn flags_for<'a>(keys: impl IntoIterator<Item = &'a str>) -> u64 {
    keys.into_iter().fold(0u64, |acc, k| {
        acc | match k {
            "shift" | "rightshift" => 0x0002_0000,
            "control" | "rightcontrol" => 0x0004_0000,
            "option" | "rightoption" => 0x0008_0000,
            "cmd" | "rightcmd" => 0x0010_0000,
            "fn" => 0x0080_0000,
            _ => 0,
        }
    })
}

/// Screenshot-pixel to global-display-point coordinate mapping for one frame
/// (`Mapping` in Freefall's `mapping.py` / `lines/src/mapping.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Mapping {
    pub shot_w: i64,
    pub shot_h: i64,
    pub origin_x: f64,
    pub origin_y: f64,
    pub width_pt: f64,
    pub height_pt: f64,
    pub display_id: i64,
}

impl Mapping {
    /// Mapping for a frame without display geometry: 1 point per pixel at the
    /// origin.
    pub fn for_size(width: i64, height: i64) -> Self {
        Self {
            shot_w: width,
            shot_h: height,
            origin_x: 0.0,
            origin_y: 0.0,
            width_pt: width as f64,
            height_pt: height as f64,
            display_id: 0,
        }
    }

    /// The center of screenshot pixel `(x, y)`, clamped to the screenshot, in
    /// global display points rounded to `0.1`.
    pub fn to_global(&self, x: f64, y: f64) -> (f64, f64) {
        let sw = self.shot_w.max(1);
        let sh = self.shot_h.max(1);
        let x = x.max(0.0).min((sw - 1) as f64);
        let y = y.max(0.0).min((sh - 1) as f64);
        let gx = self.origin_x + (x + 0.5) * self.width_pt / sw as f64;
        let gy = self.origin_y + (y + 0.5) * self.height_pt / sh as f64;
        (round1(gx), round1(gy))
    }

    /// Maps a global point back to a screenshot pixel, or `None` when outside
    /// this display.
    pub fn to_shot(&self, gx: f64, gy: f64) -> Option<(i64, i64)> {
        let (lx, ly) = (gx - self.origin_x, gy - self.origin_y);
        if !(0.0 <= lx && lx < self.width_pt && 0.0 <= ly && ly < self.height_pt) {
            return None;
        }
        let sw = self.shot_w.max(1);
        let sh = self.shot_h.max(1);
        Some((
            (lx * sw as f64 / self.width_pt) as i64,
            (ly * sh as f64 / self.height_pt) as i64,
        ))
    }

    /// Scales a screenshot-pixel delta `(dx, dy)` into global display points.
    pub fn scale_delta(&self, dx: f64, dy: f64) -> (f64, f64) {
        let sw = self.shot_w.max(1);
        let sh = self.shot_h.max(1);
        (
            dx * self.width_pt / sw as f64,
            dy * self.height_pt / sh as f64,
        )
    }
}

/// Argument map supplied to [`plan_events`].
pub type EventArgs = BTreeMap<String, EventArg>;

/// Self-contained dynamic argument value for [`plan_events`] (avoids requiring
/// `serde_json::Value` in `skystrike-core`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EventArg {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<EventArg>),
}

impl EventArg {
    /// Returns the numeric value as `f64` for both integer and float arguments.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(n) => Some(*n as f64),
            Self::Float(f) => Some(*f),
            _ => None,
        }
    }

    /// Returns the exact integer value for [`EventArg::Int`].
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            _ => None,
        }
    }

    /// Returns the string slice for [`EventArg::Str`].
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns the element slice for [`EventArg::Array`].
    pub fn as_array(&self) -> Option<&[EventArg]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// Returns the boolean value for [`EventArg::Bool`].
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns `true` if this argument is [`EventArg::Null`].
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }
}

impl From<bool> for EventArg {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<i64> for EventArg {
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<i32> for EventArg {
    fn from(value: i32) -> Self {
        Self::Int(i64::from(value))
    }
}

impl From<f64> for EventArg {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<&str> for EventArg {
    fn from(value: &str) -> Self {
        Self::Str(value.to_string())
    }
}

impl From<String> for EventArg {
    fn from(value: String) -> Self {
        Self::Str(value)
    }
}

impl From<Vec<EventArg>> for EventArg {
    fn from(value: Vec<EventArg>) -> Self {
        Self::Array(value)
    }
}

impl From<Vec<String>> for EventArg {
    fn from(value: Vec<String>) -> Self {
        Self::Array(value.into_iter().map(EventArg::Str).collect())
    }
}

impl From<Vec<&str>> for EventArg {
    fn from(value: Vec<&str>) -> Self {
        Self::Array(value.into_iter().map(EventArg::from).collect())
    }
}

fn joins_previous(c: char) -> bool {
    c == JOINER
        || c == '\u{FE0E}'
        || c == '\u{FE0F}'
        || ('\u{1F3FB}'..='\u{1F3FF}').contains(&c)
        || is_combining(c)
}

fn is_regional(c: char) -> bool {
    ('\u{1F1E6}'..='\u{1F1FF}').contains(&c)
}

/// `_clusters`: the glyphs the client draws. An accent stays with its base, an
/// emoji with its joiner, tone or variation selector, and two regional
/// indicators are one flag.
fn clusters(text: &[char]) -> Vec<&[char]> {
    let n = text.len();
    let mut out = vec![];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && (joins_previous(text[j]) || text[j - 1] == JOINER) {
            j += 1;
        }
        if j == i + 1 && is_regional(text[i]) && i + 1 < n && is_regional(text[i + 1]) {
            j = i + 2;
        }
        out.push(&text[i..j]);
        i = j;
    }
    out
}

/// `type_chunks`: the chunks one `type` posts, at most `limit` UTF-16 units
/// each, cut between glyphs. A single glyph longer than the limit is split at
/// the limit, since it cannot be posted whole either way.
pub fn type_chunks(text: &str, limit: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = vec![];
    let mut current = String::new();
    let mut used = 0;
    for cluster in clusters(&chars) {
        let size: usize = cluster.iter().map(|c| c.len_utf16()).sum();
        if size > limit {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
                used = 0;
            }
            for &c in cluster {
                let units = c.len_utf16();
                if used + units > limit && !current.is_empty() {
                    out.push(std::mem::take(&mut current));
                    used = 0;
                }
                current.push(c);
                used += units;
            }
            continue;
        }
        if used + size > limit && !current.is_empty() {
            out.push(std::mem::take(&mut current));
            used = 0;
        }
        current.extend(cluster);
        used += size;
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// One input event (`OSEvent` in Freefall's `events.py`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OsEvent {
    /// `mouse_move`, `mouse_down`, `mouse_up`, `mouse_drag`, `key_down`,
    /// `key_up`, `scroll`, `unicode`, or `sleep`.
    pub kind: &'static str,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub button: String,
    pub click_state: i64,
    pub keycode: Option<u16>,
    pub key: Option<String>,
    pub flags: u64,
    pub text: Option<String>,
    pub dx: i64,
    pub dy: i64,
    pub ms: i64,
}

impl OsEvent {
    /// Creates an event of `kind` with default field values.
    pub fn new(kind: &'static str) -> Self {
        Self {
            kind,
            x: None,
            y: None,
            button: "left".into(),
            click_state: 1,
            keycode: None,
            key: None,
            flags: 0,
            text: None,
            dx: 0,
            dy: 0,
            ms: 0,
        }
    }

    fn at(kind: &'static str, (x, y): (f64, f64), flags: u64) -> Self {
        Self {
            x: Some(x),
            y: Some(y),
            flags,
            ..Self::new(kind)
        }
    }

    fn key(kind: &'static str, k: &str, flags: u64) -> Result<Self, PlanError> {
        Ok(Self {
            keycode: Some(key_code(k).ok_or(PlanError::Invalid)?),
            key: Some(k.to_string()),
            flags,
            ..Self::new(kind)
        })
    }

    fn sleep(ms: i64) -> Self {
        Self {
            ms,
            ..Self::new("sleep")
        }
    }

    /// `describe`: the event as dry runs and logs print it.
    pub fn describe(&self) -> String {
        let fl = if self.flags != 0 {
            format!(" flags=0x{:x}", self.flags)
        } else {
            String::new()
        };
        match self.kind {
            "mouse_move" | "mouse_down" | "mouse_up" | "mouse_drag" => {
                let extra = if self.kind != "mouse_move" {
                    format!(" {}", self.button)
                } else {
                    String::new()
                };
                let cs = if matches!(self.kind, "mouse_down" | "mouse_up") && self.click_state > 1 {
                    format!(" n={}", self.click_state)
                } else {
                    String::new()
                };
                let place = match (self.x, self.y) {
                    (Some(x), Some(y)) => format!("{x:.1},{y:.1}"),
                    _ => "cursor".into(),
                };
                format!("{}({place}){extra}{cs}{fl}", self.kind)
            }
            "key_down" | "key_up" => format!(
                "{}({}=0x{:02x}){fl}",
                self.kind,
                self.key.as_deref().unwrap_or("None"),
                self.keycode.unwrap_or(0)
            ),
            "scroll" => format!(
                "scroll({:.1},{:.1} dx={} dy={})",
                self.x.unwrap_or(0.0),
                self.y.unwrap_or(0.0),
                self.dx,
                self.dy
            ),
            // A chunk of typed text: printed as its length only.
            "unicode" => {
                let n = self.text.as_deref().unwrap_or("").chars().count();
                format!("unicode({n} char{})", if n == 1 { "" } else { "s" })
            }
            "sleep" => format!("sleep({}ms)", self.ms),
            other => other.to_string(),
        }
    }
}

impl fmt::Display for OsEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.describe())
    }
}

/// Keys and the mouse button held by earlier lines (`HeldState`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldState {
    /// In press order.
    pub keys: Vec<String>,
    pub button: Option<String>,
}

impl HeldState {
    /// Modifier keys currently held, in press order.
    pub fn modifiers(&self) -> Vec<&str> {
        self.keys
            .iter()
            .map(String::as_str)
            .filter(|k| MODIFIERS.contains(k))
            .collect()
    }

    /// Combined modifier flag bits of all currently held modifiers.
    pub fn flags(&self) -> u64 {
        flags_for(self.modifiers())
    }

    /// The held mouse button, if any. Python tests `if held.button`, so an
    /// empty name is not a held button (and stays in place, as in Python).
    pub fn held_button(&self) -> Option<&str> {
        self.button.as_deref().filter(|b| !b.is_empty())
    }

    /// Human-readable summary of held keys and mouse button (`"none"` if empty).
    pub fn describe(&self) -> String {
        let mut parts: Vec<String> = self.keys.clone();
        if let Some(b) = self.held_button() {
            parts.push(format!("mouse:{b}"));
        }
        if parts.is_empty() {
            "none".into()
        } else {
            parts.join(", ")
        }
    }
}

/// Why a command has no plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum PlanError {
    /// A pointer command without a frame mapping (Python's `ValueError`).
    #[error("pointer command without a frame mapping")]
    NoMapping,
    /// An argument the command must carry is missing or has the wrong type, or
    /// a key has no key code (Python's `KeyError` or `TypeError`).
    #[error("invalid command argument or unknown key")]
    Invalid,
}

fn num(a: &EventArgs, k: &str) -> Result<f64, PlanError> {
    a.get(k)
        .and_then(EventArg::as_f64)
        .ok_or(PlanError::Invalid)
}

fn int(a: &EventArgs, k: &str, default: i64) -> Result<i64, PlanError> {
    match a.get(k) {
        None => Ok(default),
        Some(v) => v.as_i64().ok_or(PlanError::Invalid),
    }
}

fn button(a: &EventArgs) -> Result<String, PlanError> {
    match a.get("button") {
        None => Ok("left".into()),
        Some(v) => v.as_str().map(str::to_string).ok_or(PlanError::Invalid),
    }
}

/// Python's `-round(d / 40)` with the step to `±1` for a small non-zero delta:
/// `CGEvent` line units, negative is down.
pub fn scroll_lines(d: f64) -> i64 {
    if d == 0.0 {
        return 0;
    }
    match -py_round(d / SCROLL_PX_PER_LINE) {
        0 if d > 0.0 => -1,
        0 => 1,
        n => n,
    }
}

/// `plan_events`: translates one command into OS input events. `hold` and
/// `release` mutate `held`.
pub fn plan_events(
    verb: &str,
    a: &EventArgs,
    mapping: Option<&Mapping>,
    held: &mut HeldState,
) -> Result<Vec<OsEvent>, PlanError> {
    let f = held.flags();
    let pointer = matches!(verb, "move" | "click" | "double" | "scroll" | "drag");
    let m = match (pointer, mapping) {
        (true, None) => return Err(PlanError::NoMapping),
        (_, m) => m,
    };
    match verb {
        "move" => {
            let p = m.unwrap().to_global(num(a, "x")?, num(a, "y")?);
            Ok(vec![match held.held_button() {
                // Moving with a held button is a drag.
                Some(b) => OsEvent {
                    button: b.to_string(),
                    ..OsEvent::at("mouse_drag", p, f)
                },
                None => OsEvent::at("mouse_move", p, f),
            }])
        }
        "click" | "double" => {
            let p = m.unwrap().to_global(num(a, "x")?, num(a, "y")?);
            let b = button(a)?;
            let count = if verb == "double" {
                2
            } else {
                int(a, "count", 1)?
            };
            let mut evs = vec![OsEvent::at("mouse_move", p, f)];
            for n in 1..=count {
                for kind in ["mouse_down", "mouse_up"] {
                    evs.push(OsEvent {
                        button: b.clone(),
                        click_state: n,
                        ..OsEvent::at(kind, p, f)
                    });
                }
            }
            Ok(evs)
        }
        "drag" => {
            let m = m.unwrap();
            let (x1, y1) = m.to_global(num(a, "x1")?, num(a, "y1")?);
            let (x2, y2) = m.to_global(num(a, "x2")?, num(a, "y2")?);
            let mut evs = vec![
                OsEvent::at("mouse_move", (x1, y1), f),
                OsEvent::at("mouse_down", (x1, y1), f),
                OsEvent::sleep(50),
            ];
            let steps = 8;
            for i in 1..=steps {
                let t = i as f64;
                let p = (
                    x1 + (x2 - x1) * t / steps as f64,
                    y1 + (y2 - y1) * t / steps as f64,
                );
                evs.push(OsEvent::at("mouse_drag", p, f));
                evs.push(OsEvent::sleep(12));
            }
            evs.push(OsEvent::at("mouse_up", (x2, y2), f));
            Ok(evs)
        }
        "scroll" => {
            let p = m.unwrap().to_global(num(a, "x")?, num(a, "y")?);
            // Pixel deltas in screenshot space: positive dy moves the content
            // down the page (scroll down).
            let (dx, dy) = (num(a, "dx")?, num(a, "dy")?);
            Ok(vec![
                OsEvent::at("mouse_move", p, f),
                OsEvent {
                    dx: scroll_lines(dx),
                    dy: scroll_lines(dy),
                    ..OsEvent::at("scroll", p, f)
                },
            ])
        }
        "type" => {
            let text = a
                .get("text")
                .and_then(EventArg::as_str)
                .ok_or(PlanError::Invalid)?;
            Ok(type_chunks(text, TYPE_CHUNK)
                .into_iter()
                .map(|c| OsEvent {
                    text: Some(c),
                    flags: f,
                    ..OsEvent::new("unicode")
                })
                .collect())
        }
        "press" => {
            let keys: Vec<&str> = a
                .get("keys")
                .and_then(EventArg::as_array)
                .ok_or(PlanError::Invalid)?
                .iter()
                .map(|k| k.as_str().ok_or(PlanError::Invalid))
                .collect::<Result<_, _>>()?;
            let mods: Vec<&str> = keys
                .iter()
                .copied()
                .filter(|k| MODIFIERS.contains(k))
                .collect();
            let mains: Vec<&str> = keys
                .iter()
                .copied()
                .filter(|k| !MODIFIERS.contains(k))
                .collect();
            let flags = f | flags_for(mods.iter().copied());
            let mut evs = vec![];
            let mut acc = f;
            for m in &mods {
                acc |= flags_for([*m]);
                evs.push(OsEvent::key("key_down", m, acc)?);
            }
            for k in &mains {
                evs.push(OsEvent::key("key_down", k, flags)?);
                evs.push(OsEvent::key("key_up", k, flags)?);
            }
            for m in mods.iter().rev() {
                acc &= !flags_for([*m]) | f;
                evs.push(OsEvent::key("key_up", m, acc)?);
            }
            Ok(evs)
        }
        "hold" | "release" => {
            let k = a
                .get("key")
                .and_then(EventArg::as_str)
                .ok_or(PlanError::Invalid)?;
            match (verb, k) {
                ("hold", "mouse") => {
                    if held.held_button().is_some() {
                        return Ok(vec![]);
                    }
                    let b = button(a)?;
                    held.button = Some(b.clone());
                    Ok(vec![OsEvent {
                        button: b,
                        flags: f,
                        ..OsEvent::new("mouse_down")
                    }])
                }
                ("release", "mouse") => Ok(match held.held_button() {
                    None => vec![],
                    Some(_) => vec![OsEvent {
                        button: held.button.take().unwrap_or_default(),
                        flags: f,
                        ..OsEvent::new("mouse_up")
                    }],
                }),
                ("hold", k) => {
                    if held.keys.iter().any(|h| h == k) {
                        return Ok(vec![]);
                    }
                    // Python reads the key code after adding the key.
                    let code = key_code(k).ok_or(PlanError::Invalid);
                    held.keys.push(k.to_string());
                    code?;
                    Ok(vec![OsEvent::key("key_down", k, held.flags())?])
                }
                (_, "all") => release_all(held),
                (_, k) => {
                    let Some(i) = held.keys.iter().position(|h| h == k) else {
                        return Ok(vec![]);
                    };
                    held.keys.remove(i);
                    Ok(vec![OsEvent::key("key_up", k, held.flags())?])
                }
            }
        }
        "wait" => Ok(vec![OsEvent::sleep(
            a.get("ms")
                .and_then(EventArg::as_i64)
                .ok_or(PlanError::Invalid)?,
        )]),
        // say, done, note, task, inspect: no input.
        _ => Ok(vec![]),
    }
}

/// `release_all`: let go of the mouse button and every held key, newest key
/// first.
pub fn release_all(held: &mut HeldState) -> Result<Vec<OsEvent>, PlanError> {
    let mut evs = vec![];
    if held.held_button().is_some() {
        evs.push(OsEvent {
            button: held.button.take().unwrap_or_default(),
            ..OsEvent::new("mouse_up")
        });
    }
    while let Some(k) = held.keys.pop() {
        evs.push(OsEvent::key("key_up", &k, held.flags())?);
    }
    Ok(evs)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FAMILY: &str = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}";
    const FLAG: &str = "\u{1F1EB}\u{1F1F7}";
    const THUMB: &str = "\u{1F44D}\u{1F3FD}";
    const E_ACUTE: &str = "e\u{301}";

    fn units(s: &str) -> usize {
        s.encode_utf16().count()
    }

    fn map_args<const N: usize>(pairs: [(&str, EventArg); N]) -> EventArgs {
        pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
    }

    #[test]
    fn glyphs_are_never_split_or_dropped_at_a_boundary() {
        for g in [FAMILY, FLAG, THUMB, E_ACUTE, "\u{6F22}", "\u{2764}\u{FE0F}"] {
            for k in TYPE_CHUNK - 4..=TYPE_CHUNK {
                let text = format!("{}{g}{}", "a".repeat(k), "b".repeat(25));
                let chunks = type_chunks(&text, TYPE_CHUNK);
                assert_eq!(chunks.concat(), text, "{g:?} at {k}");
                assert!(
                    chunks.iter().all(|c| units(c) <= TYPE_CHUNK),
                    "{g:?} at {k}"
                );
                assert_eq!(
                    chunks.iter().filter(|c| c.contains(g)).count(),
                    1,
                    "{g:?} at {k}: {chunks:?}"
                );
            }
        }
    }

    #[test]
    fn twenty_emoji_fit_the_utf16_limit() {
        let text = "\u{1F600}".repeat(20);
        let chunks = type_chunks(&text, TYPE_CHUNK);
        assert_eq!(chunks, vec!["\u{1F600}".repeat(10), "\u{1F600}".repeat(10)]);
    }

    #[test]
    fn ascii_and_cjk_are_cut_every_twenty() {
        let lens = |s: &str| {
            type_chunks(s, TYPE_CHUNK)
                .iter()
                .map(|c| c.chars().count())
                .collect::<Vec<_>>()
        };
        assert_eq!(lens(&"a".repeat(45)), vec![20, 20, 5]);
        assert_eq!(lens(&"\u{6F22}".repeat(44)), vec![20, 20, 4]);
    }

    #[test]
    fn one_glyph_longer_than_the_limit_is_split_at_the_limit() {
        let text = format!("e{}", "\u{301}".repeat(40));
        let chunks = type_chunks(&text, TYPE_CHUNK);
        assert_eq!(chunks.concat(), text);
        assert!(chunks.iter().all(|c| units(c) <= TYPE_CHUNK));
    }

    #[test]
    fn empty_type_text_yields_no_chunks_or_events() {
        assert!(type_chunks("", TYPE_CHUNK).is_empty());
        let mut held = HeldState::default();
        let evs = plan_events("type", &map_args([("text", "".into())]), None, &mut held).unwrap();
        assert!(evs.is_empty());
    }

    #[test]
    fn pointer_commands_require_mapping() {
        let mut held = HeldState::default();
        let empty = EventArgs::new();
        for verb in ["move", "click", "double", "scroll", "drag"] {
            assert_eq!(
                plan_events(verb, &empty, None, &mut held),
                Err(PlanError::NoMapping),
                "verb={verb}"
            );
        }
    }

    #[test]
    fn move_and_held_button_drag() {
        let m = Mapping::for_size(100, 100);
        let mut held = HeldState::default();
        let evs = plan_events(
            "move",
            &map_args([("x", 10.into()), ("y", 20.into())]),
            Some(&m),
            &mut held,
        )
        .unwrap();
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].kind, "mouse_move");
        assert_eq!(evs[0].x, Some(10.5));
        assert_eq!(evs[0].y, Some(20.5));
        assert_eq!(evs[0].describe(), "mouse_move(10.5,20.5)");

        // Holding a button turns move into a mouse_drag.
        let down = plan_events(
            "hold",
            &map_args([("key", "mouse".into()), ("button", "right".into())]),
            None,
            &mut held,
        )
        .unwrap();
        assert_eq!(down.len(), 1);
        assert_eq!(down[0].describe(), "mouse_down(cursor) right");
        assert_eq!(held.describe(), "mouse:right");

        let drag = plan_events(
            "move",
            &map_args([("x", 30.into()), ("y", 40.into())]),
            Some(&m),
            &mut held,
        )
        .unwrap();
        assert_eq!(drag[0].kind, "mouse_drag");
        assert_eq!(drag[0].button, "right");
        assert_eq!(drag[0].describe(), "mouse_drag(30.5,40.5) right");

        // Second hold mouse is a no-op while already held.
        let dup = plan_events(
            "hold",
            &map_args([("key", "mouse".into())]),
            None,
            &mut held,
        )
        .unwrap();
        assert!(dup.is_empty());

        let up = plan_events(
            "release",
            &map_args([("key", "mouse".into())]),
            None,
            &mut held,
        )
        .unwrap();
        assert_eq!(up.len(), 1);
        assert_eq!(up[0].describe(), "mouse_up(cursor) right");
        assert_eq!(held.describe(), "none");
    }

    #[test]
    fn click_double_and_triple_click_states() {
        let m = Mapping::for_size(200, 100);
        let mut held = HeldState::default();

        let single = plan_events(
            "click",
            &map_args([("x", 5.into()), ("y", 6.into())]),
            Some(&m),
            &mut held,
        )
        .unwrap();
        let descs: Vec<_> = single.iter().map(OsEvent::describe).collect();
        assert_eq!(
            descs,
            vec![
                "mouse_move(5.5,6.5)",
                "mouse_down(5.5,6.5) left",
                "mouse_up(5.5,6.5) left",
            ]
        );

        let dbl = plan_events(
            "double",
            &map_args([
                ("x", 5.into()),
                ("y", 6.into()),
                ("button", "middle".into()),
            ]),
            Some(&m),
            &mut held,
        )
        .unwrap();
        let descs: Vec<_> = dbl.iter().map(OsEvent::describe).collect();
        assert_eq!(
            descs,
            vec![
                "mouse_move(5.5,6.5)",
                "mouse_down(5.5,6.5) middle",
                "mouse_up(5.5,6.5) middle",
                "mouse_down(5.5,6.5) middle n=2",
                "mouse_up(5.5,6.5) middle n=2",
            ]
        );

        let triple = plan_events(
            "click",
            &map_args([("x", 1.into()), ("y", 2.into()), ("count", 3.into())]),
            Some(&m),
            &mut held,
        )
        .unwrap();
        assert_eq!(triple.len(), 7);
        assert_eq!(triple[5].click_state, 3);
        assert_eq!(triple[6].describe(), "mouse_up(1.5,2.5) left n=3");
    }

    #[test]
    fn drag_emits_eight_interpolated_steps_and_sleeps() {
        let m = Mapping::for_size(100, 100);
        let mut held = HeldState::default();
        let evs = plan_events(
            "drag",
            &map_args([
                ("x1", 0.into()),
                ("y1", 0.into()),
                ("x2", 80.into()),
                ("y2", 40.into()),
            ]),
            Some(&m),
            &mut held,
        )
        .unwrap();
        // move + down + sleep(50) + 8*(drag + sleep(12)) + up = 20 events
        assert_eq!(evs.len(), 20);
        assert_eq!(evs[0].describe(), "mouse_move(0.5,0.5)");
        assert_eq!(evs[1].describe(), "mouse_down(0.5,0.5) left");
        assert_eq!(evs[2].describe(), "sleep(50ms)");
        assert_eq!(evs[3].describe(), "mouse_drag(10.5,5.5) left");
        assert_eq!(evs[4].describe(), "sleep(12ms)");
        assert_eq!(evs[17].describe(), "mouse_drag(80.5,40.5) left");
        assert_eq!(evs[18].describe(), "sleep(12ms)");
        assert_eq!(evs[19].describe(), "mouse_up(80.5,40.5) left");
    }

    #[test]
    fn scroll_lines_matches_python_ties_to_even_and_unit_step() {
        assert_eq!(scroll_lines(0.0), 0);
        assert_eq!(scroll_lines(1.0), -1);
        assert_eq!(scroll_lines(-1.0), 1);
        assert_eq!(scroll_lines(20.0), -1);
        assert_eq!(scroll_lines(-20.0), 1);
        assert_eq!(scroll_lines(60.0), -2);
        assert_eq!(scroll_lines(100.0), -2);
        assert_eq!(scroll_lines(140.0), -4);
        assert_eq!(scroll_lines(-120.0), 3);

        let m = Mapping::for_size(100, 100);
        let mut held = HeldState {
            keys: vec!["shift".into()],
            button: None,
        };
        let evs = plan_events(
            "scroll",
            &map_args([
                ("x", 10.into()),
                ("y", 20.into()),
                ("dx", 5.0.into()),
                ("dy", (-120.0).into()),
            ]),
            Some(&m),
            &mut held,
        )
        .unwrap();
        assert_eq!(evs.len(), 2);
        assert_eq!(evs[0].describe(), "mouse_move(10.5,20.5) flags=0x20000");
        assert_eq!(evs[1].dx, -1);
        assert_eq!(evs[1].dy, 3);
        assert_eq!(evs[1].flags, 0x20000);
        // scroll describe intentionally omits flags to match events.py.
        assert_eq!(evs[1].describe(), "scroll(10.5,20.5 dx=-1 dy=3)");
    }

    #[test]
    fn press_orders_modifiers_and_preserves_held_flags() {
        let mut held = HeldState {
            keys: vec!["shift".into()],
            button: None,
        };
        let evs = plan_events(
            "press",
            &map_args([("keys", vec!["cmd", "shift", "t"].into())]),
            None,
            &mut held,
        )
        .unwrap();
        let descs: Vec<_> = evs.iter().map(OsEvent::describe).collect();
        assert_eq!(
            descs,
            vec![
                "key_down(cmd=0x37) flags=0x120000",
                "key_down(shift=0x38) flags=0x120000",
                "key_down(t=0x11) flags=0x120000",
                "key_up(t=0x11) flags=0x120000",
                // Releasing shift in press keeps the already-held shift bit.
                "key_up(shift=0x38) flags=0x120000",
                "key_up(cmd=0x37) flags=0x20000",
            ]
        );
    }

    #[test]
    fn hold_release_and_release_all_lifo_order() {
        let mut held = HeldState::default();
        let e1 = plan_events("hold", &map_args([("key", "cmd".into())]), None, &mut held).unwrap();
        assert_eq!(e1[0].describe(), "key_down(cmd=0x37) flags=0x100000");

        let e2 = plan_events(
            "hold",
            &map_args([("key", "shift".into())]),
            None,
            &mut held,
        )
        .unwrap();
        assert_eq!(e2[0].describe(), "key_down(shift=0x38) flags=0x120000");

        let e3 = plan_events("hold", &map_args([("key", "a".into())]), None, &mut held).unwrap();
        assert_eq!(e3[0].describe(), "key_down(a=0x00) flags=0x120000");

        let _ = plan_events(
            "hold",
            &map_args([("key", "mouse".into())]),
            None,
            &mut held,
        )
        .unwrap();
        assert_eq!(held.describe(), "cmd, shift, a, mouse:left");

        // Duplicate hold is a no-op.
        assert!(
            plan_events("hold", &map_args([("key", "cmd".into())]), None, &mut held)
                .unwrap()
                .is_empty()
        );

        // release all releases mouse button first, then keys newest-first.
        let all = plan_events(
            "release",
            &map_args([("key", "all".into())]),
            None,
            &mut held,
        )
        .unwrap();
        let descs: Vec<_> = all.iter().map(OsEvent::describe).collect();
        assert_eq!(
            descs,
            vec![
                "mouse_up(cursor) left",
                "key_up(a=0x00) flags=0x120000",
                "key_up(shift=0x38) flags=0x100000",
                "key_up(cmd=0x37)",
            ]
        );
        assert_eq!(held.describe(), "none");
        assert!(held.keys.is_empty());
        assert!(held.button.is_none());
    }

    #[test]
    fn hold_unknown_key_records_key_before_error_matching_python() {
        let mut held = HeldState::default();
        let err = plan_events(
            "hold",
            &map_args([("key", "not_a_key".into())]),
            None,
            &mut held,
        );
        assert_eq!(err, Err(PlanError::Invalid));
        assert_eq!(held.keys, vec!["not_a_key"]);
    }

    #[test]
    fn empty_button_string_is_not_considered_held() {
        let mut held = HeldState {
            keys: vec![],
            button: Some(String::new()),
        };
        assert_eq!(held.held_button(), None);
        assert_eq!(held.describe(), "none");
        let evs = plan_events(
            "release",
            &map_args([("key", "mouse".into())]),
            None,
            &mut held,
        )
        .unwrap();
        assert!(evs.is_empty());
        assert_eq!(held.button.as_deref(), Some(""));
    }

    #[test]
    fn type_wait_and_non_input_verbs() {
        let mut held = HeldState::default();
        let typed =
            plan_events("type", &map_args([("text", "x".into())]), None, &mut held).unwrap();
        assert_eq!(typed.len(), 1);
        assert_eq!(typed[0].describe(), "unicode(1 char)");

        let typed2 = plan_events(
            "type",
            &map_args([("text", "hello".into())]),
            None,
            &mut held,
        )
        .unwrap();
        assert_eq!(typed2[0].describe(), "unicode(5 chars)");

        let wait = plan_events("wait", &map_args([("ms", 250.into())]), None, &mut held).unwrap();
        assert_eq!(wait.len(), 1);
        assert_eq!(wait[0].describe(), "sleep(250ms)");

        for verb in ["say", "done", "note", "task", "inspect"] {
            let evs = plan_events(verb, &EventArgs::new(), None, &mut held).unwrap();
            assert!(evs.is_empty(), "verb={verb}");
        }
    }

    #[test]
    fn invalid_argument_types_return_plan_error_invalid() {
        let m = Mapping::for_size(100, 100);
        let mut held = HeldState::default();
        assert_eq!(
            plan_events("wait", &map_args([("ms", 1.5.into())]), None, &mut held),
            Err(PlanError::Invalid)
        );
        assert_eq!(
            plan_events(
                "click",
                &map_args([("x", 1.into()), ("y", 2.into()), ("button", 123.into())]),
                Some(&m),
                &mut held
            ),
            Err(PlanError::Invalid)
        );
        assert_eq!(
            plan_events(
                "press",
                &map_args([("keys", vec!["bogus_key"].into())]),
                None,
                &mut held
            ),
            Err(PlanError::Invalid)
        );
    }

    #[test]
    fn mapping_parity_with_secondary_display() {
        let m = Mapping {
            shot_w: 1440,
            shot_h: 900,
            origin_x: -1440.0,
            origin_y: 0.0,
            width_pt: 1440.0,
            height_pt: 900.0,
            display_id: 2,
        };
        assert_eq!(m.to_global(0.0, 0.0), (-1439.5, 0.5));
        assert_eq!(m.to_global(5000.0, -3.0), (-0.5, 0.5));
        assert_eq!(m.to_shot(-1439.5, 0.5), Some((0, 0)));
        assert_eq!(m.to_shot(10.0, 0.5), None);
        assert_eq!(m.scale_delta(10.0, -20.0), (10.0, -20.0));
        assert_eq!(round1(0.25), 0.2);
        assert_eq!(round1(0.35), 0.3);
        assert_eq!(round1(2.675), 2.7);
    }

    #[test]
    fn key_codes_and_modifier_flags_match_freefall() {
        assert_eq!(key_code("a"), Some(0));
        assert_eq!(key_code("return"), Some(36));
        assert_eq!(key_code("escape"), Some(53));
        assert_eq!(key_code("="), Some(24));
        assert_eq!(key_code("+"), Some(24));
        assert_eq!(key_code("rightcmd"), Some(54));
        assert_eq!(key_code("fn"), Some(63));
        assert_eq!(key_code("unknown"), None);
        assert_eq!(
            flags_for(["shift", "control", "option", "cmd", "fn", "a"]),
            0x0002_0000 | 0x0004_0000 | 0x0008_0000 | 0x0010_0000 | 0x0080_0000
        );
        assert_eq!(flags_for(["rightshift"]), 0x0002_0000);
        assert_eq!(flags_for(["rightcontrol"]), 0x0004_0000);
        assert_eq!(flags_for(["rightoption"]), 0x0008_0000);
        assert_eq!(flags_for(["rightcmd"]), 0x0010_0000);
    }
}
