//! Monotonic session clock, six per-action latency clocks, terminal display-width
//! helpers, and `model.call` activity record construction.
//!
//! Clean-room Rust 2024 port of Freefall's:
//! - `freefall/src/freefall/console.py` — terminal column width, truncation, and padding
//! - `freefall/src/freefall/clock.py` — `SessionClock`, `ms`, `ActionTiming`, and timing table formatting
//! - `freefall/src/freefall/activity.py` — `model.call` records, vendor billing rules, and short-name capping
//!
//! Privacy invariants (from `activity.py`):
//! - Counts and short names only: never prompts, replies, typed text, or screen text.
//! - Every string field carried by a [`ModelCall`] is truncated to [`MAX_TEXT`] Unicode scalar values.
//! - Dollar costs come strictly from provider-reported billing (`BillingKind::Reported`),
//!   `0.0` for local/fake vendors, or `None` for subscription plans and unknown pricing —
//!   never estimates.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

// =============================================================================
// Errors
// =============================================================================

/// Errors returned by clock, console, and activity record operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ClockConsoleError {
    /// An unrecognized `model.call` source string was provided.
    #[error("unknown model call source {0:?}")]
    UnknownSource(String),
}

// =============================================================================
// Console Display Width (`console.py`)
// =============================================================================

/// Horizontal alignment used by [`pad`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
pub enum Align {
    /// Left-align text, padding spaces on the right (`"<"`).
    #[default]
    Left,
    /// Right-align text, padding spaces on the left (`">"`).
    Right,
    /// Center-align text, splitting padding with any odd column on the right (`"^"`).
    Center,
}

impl Align {
    /// Single-character format specifier matching Python's `console.pad`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Left => "<",
            Self::Right => ">",
            Self::Center => "^",
        }
    }
}

/// Inclusive Unicode scalar ranges for General Category `Mn` (Nonspacing_Mark),
/// `Me` (Enclosing_Mark), and `Cf` (Format) — zero terminal columns.
///
/// Strictly sorted and non-overlapping for binary search.
const ZERO_WIDTH_RANGES: &[(u32, u32)] = &[
    (0x00AD, 0x00AD), // SOFT HYPHEN (Cf)
    (0x0300, 0x036F), // Combining Diacritical Marks (Mn)
    (0x0483, 0x0489), // Cyrillic combining marks (Mn, Me)
    (0x0591, 0x05BD), // Hebrew accents/points (Mn)
    (0x05BF, 0x05BF),
    (0x05C1, 0x05C2),
    (0x05C4, 0x05C5),
    (0x05C7, 0x05C7),
    (0x0600, 0x0605), // Arabic format controls (Cf)
    (0x0610, 0x061A), // Arabic combining marks (Mn)
    (0x061C, 0x061C), // ARABIC LETTER MARK (Cf)
    (0x064B, 0x065F), // Arabic harakat (Mn)
    (0x0670, 0x0670),
    (0x06D6, 0x06DD), // Arabic annotation marks (Mn, Cf)
    (0x06DF, 0x06E4),
    (0x06E7, 0x06E8),
    (0x06EA, 0x06ED),
    (0x070F, 0x070F), // Syriac abbreviation mark (Cf)
    (0x0711, 0x0711),
    (0x0730, 0x074A),
    (0x07A6, 0x07B0),
    (0x07EB, 0x07F3),
    (0x07FD, 0x07FD),
    (0x0816, 0x0819),
    (0x081B, 0x0823),
    (0x0825, 0x0827),
    (0x0829, 0x082D),
    (0x0859, 0x085B),
    (0x0890, 0x0891), // Arabic pound/piastre format (Cf)
    (0x0898, 0x089F),
    (0x08CA, 0x08E2), // Arabic combining marks (Mn) + disputed end of ayah (Cf)
    (0x08E3, 0x0902), // Arabic + Devanagari combining marks (Mn)
    (0x093A, 0x093A),
    (0x093C, 0x093C),
    (0x0941, 0x0948),
    (0x094D, 0x094D),
    (0x0951, 0x0957),
    (0x0962, 0x0963),
    (0x0981, 0x0981),
    (0x09BC, 0x09BC),
    (0x09C1, 0x09C4),
    (0x09CD, 0x09CD),
    (0x09E2, 0x09E3),
    (0x09FE, 0x09FE),
    (0x0A01, 0x0A02),
    (0x0A3C, 0x0A3C),
    (0x0A41, 0x0A42),
    (0x0A47, 0x0A48),
    (0x0A4B, 0x0A4D),
    (0x0A51, 0x0A51),
    (0x0A70, 0x0A71),
    (0x0A75, 0x0A75),
    (0x0A81, 0x0A82),
    (0x0ABC, 0x0ABC),
    (0x0AC1, 0x0AC5),
    (0x0AC7, 0x0AC8),
    (0x0ACD, 0x0ACD),
    (0x0AE2, 0x0AE3),
    (0x0AFA, 0x0AFF),
    (0x0B01, 0x0B01),
    (0x0B3C, 0x0B3C),
    (0x0B3F, 0x0B3F),
    (0x0B41, 0x0B44),
    (0x0B4D, 0x0B4D),
    (0x0B55, 0x0B56),
    (0x0B62, 0x0B63),
    (0x0B82, 0x0B82),
    (0x0BC0, 0x0BC0),
    (0x0BCD, 0x0BCD),
    (0x0C00, 0x0C00),
    (0x0C04, 0x0C04),
    (0x0C3C, 0x0C3C),
    (0x0C3E, 0x0C40),
    (0x0C46, 0x0C48),
    (0x0C4A, 0x0C4D),
    (0x0C55, 0x0C56),
    (0x0C62, 0x0C63),
    (0x0C81, 0x0C81),
    (0x0CBC, 0x0CBC),
    (0x0CBF, 0x0CBF),
    (0x0CC6, 0x0CC6),
    (0x0CCC, 0x0CCD),
    (0x0CE2, 0x0CE3),
    (0x0D00, 0x0D01),
    (0x0D3B, 0x0D3C),
    (0x0D41, 0x0D44),
    (0x0D4D, 0x0D4D),
    (0x0D62, 0x0D63),
    (0x0D81, 0x0D81),
    (0x0DCA, 0x0DCA),
    (0x0DD2, 0x0DD4),
    (0x0DD6, 0x0DD6),
    (0x0E31, 0x0E31), // Thai combining marks (Mn)
    (0x0E34, 0x0E3A),
    (0x0E47, 0x0E4E),
    (0x0EB1, 0x0EB1), // Lao combining marks (Mn)
    (0x0EB4, 0x0EBC),
    (0x0EC8, 0x0ECE),
    (0x0F18, 0x0F19), // Tibetan combining marks (Mn)
    (0x0F35, 0x0F35),
    (0x0F37, 0x0F37),
    (0x0F39, 0x0F39),
    (0x0F71, 0x0F7E),
    (0x0F80, 0x0F84),
    (0x0F86, 0x0F87),
    (0x0F8D, 0x0F97),
    (0x0F99, 0x0FBC),
    (0x0FC6, 0x0FC6),
    (0x102D, 0x1030), // Myanmar combining marks (Mn)
    (0x1032, 0x1037),
    (0x1039, 0x103A),
    (0x103D, 0x103E),
    (0x1058, 0x1059),
    (0x105E, 0x1060),
    (0x1071, 0x1074),
    (0x1082, 0x1082),
    (0x1085, 0x1086),
    (0x108D, 0x108D),
    (0x109D, 0x109D),
    (0x180B, 0x180F), // Mongolian variation selectors & vowel separator (Mn, Cf)
    (0x1AB0, 0x1ACE), // Combining Diacritical Marks Extended (Mn, Me)
    (0x1DC0, 0x1DFF), // Combining Diacritical Marks Supplement (Mn)
    (0x200B, 0x200F), // ZWSP, ZWNJ, ZWJ, LRM, RLM (Cf)
    (0x202A, 0x202E), // Bidi embedding/override controls (Cf)
    (0x2060, 0x2064), // Word Joiner & invisible math operators (Cf)
    (0x2066, 0x206F), // Bidi isolates & deprecated format controls (Cf)
    (0x20D0, 0x20F0), // Combining Diacritical Marks for Symbols (Mn, Me)
    (0x2CEF, 0x2CF1), // Coptic combining marks (Mn)
    (0x2DE0, 0x2DFF), // Cyrillic Extended-A combining marks (Mn)
    (0x302A, 0x302D), // Ideographic tone marks (Mn)
    (0x3099, 0x309A), // Combining Katakana-Hiragana voiced sound marks (Mn)
    (0xA66F, 0xA672), // Cyrillic combining/enclosing marks (Mn, Me)
    (0xA674, 0xA67D),
    (0xA69E, 0xA69F),
    (0xFE00, 0xFE0F),   // Variation Selectors (Mn)
    (0xFE20, 0xFE2F),   // Combining Half Marks (Mn)
    (0xFEFF, 0xFEFF),   // ZERO WIDTH NO-BREAK SPACE / BOM (Cf)
    (0xFFF9, 0xFFFB),   // Interlinear annotation controls (Cf)
    (0x110BD, 0x110BD), // Kaithi number sign (Cf)
    (0x110CD, 0x110CD), // Kaithi number sign above (Cf)
    (0x13430, 0x1343F), // Egyptian Hieroglyph format controls (Cf)
    (0x1BCA0, 0x1BCA3), // Shorthand format controls (Cf)
    (0x1D173, 0x1D17A), // Musical symbol format controls (Cf)
    (0xE0001, 0xE0001), // Language tag (Cf)
    (0xE0020, 0xE007F), // Tag characters (Cf)
    (0xE0100, 0xE01EF), // Variation Selectors Supplement (Mn)
];

/// Inclusive Unicode scalar ranges for East Asian Width `W` (Wide) and
/// `F` (Fullwidth) — two terminal columns.
///
/// Strictly sorted and non-overlapping for binary search. Zero-width marks
/// inside CJK blocks are checked via [`ZERO_WIDTH_RANGES`] first.
const WIDE_RANGES: &[(u32, u32)] = &[
    (0x1100, 0x115F),   // Hangul Jamo initials
    (0x231A, 0x231B),   // Watch, Hourglass
    (0x2329, 0x232A),   // Angle brackets
    (0x23E9, 0x23EC),   // Media fast-forward/rewind/up/down
    (0x23F0, 0x23F0),   // Alarm clock
    (0x23F3, 0x23F3),   // Hourglass not done
    (0x25FD, 0x25FE),   // White/black medium small square
    (0x2614, 0x2615),   // Umbrella with rain drops, Hot beverage
    (0x2648, 0x2653),   // Zodiac signs
    (0x267F, 0x267F),   // Wheelchair symbol
    (0x2693, 0x2693),   // Anchor
    (0x26A1, 0x26A1),   // High voltage
    (0x26AA, 0x26AB),   // Medium white/black circle
    (0x26BD, 0x26BE),   // Soccer ball, Baseball
    (0x26C4, 0x26C5),   // Snowman without snow, Sun behind cloud
    (0x26CE, 0x26CE),   // Ophiuchus
    (0x26D4, 0x26D4),   // No entry
    (0x26EA, 0x26EA),   // Church
    (0x26F2, 0x26F3),   // Fountain, Flag in hole
    (0x26F5, 0x26F5),   // Sailboat
    (0x26FA, 0x26FA),   // Tent
    (0x26FD, 0x26FD),   // Fuel pump
    (0x2705, 0x2705),   // Check mark button
    (0x270A, 0x270B),   // Raised fist, Raised hand
    (0x2728, 0x2728),   // Sparkles
    (0x274C, 0x274C),   // Cross mark
    (0x274E, 0x274E),   // Cross mark button
    (0x2753, 0x2755),   // Question/exclamation marks
    (0x2757, 0x2757),   // Exclamation mark
    (0x2795, 0x2797),   // Plus, minus, divide
    (0x27B0, 0x27B0),   // Curly loop
    (0x27BF, 0x27BF),   // Double curly loop
    (0x2B1B, 0x2B1C),   // Black/white large square
    (0x2B50, 0x2B50),   // Star
    (0x2B55, 0x2B55),   // Hollow red circle
    (0x2E80, 0x303E),   // CJK Radicals, Kangxi, Symbols & Punctuation (F: 0x3000)
    (0x3041, 0x33FF),   // Hiragana, Katakana, Bopomofo, Hangul Compat, Kanbun, CJK Compat
    (0x3400, 0x4DBF),   // CJK Unified Ideographs Extension A
    (0x4E00, 0xA48C),   // CJK Unified Ideographs + Yi Syllables
    (0xA490, 0xA4C6),   // Yi Radicals
    (0xA960, 0xA97C),   // Hangul Jamo Extended-A
    (0xAC00, 0xD7A3),   // Hangul Syllables
    (0xF900, 0xFAFF),   // CJK Compatibility Ideographs
    (0xFE10, 0xFE19),   // Vertical Forms
    (0xFE30, 0xFE6B),   // CJK Compatibility Forms & Small Form Variants
    (0xFF01, 0xFF60),   // Fullwidth ASCII & punctuation (F)
    (0xFFE0, 0xFFE6),   // Fullwidth currency & signs (F)
    (0x16FE0, 0x16FE4), // Ideographic Symbols and Punctuation
    (0x16FF0, 0x16FF1),
    (0x17000, 0x187F7), // Tangut
    (0x18800, 0x18CD5), // Tangut Components
    (0x18D00, 0x18D08), // Tangut Supplement
    (0x1AFF0, 0x1B167), // Kana Extended/Supplement
    (0x1B170, 0x1B2FB), // Nushu
    (0x1F004, 0x1F004), // Mahjong red dragon
    (0x1F0CF, 0x1F0CF), // Joker
    (0x1F18E, 0x1F18E), // AB button
    (0x1F191, 0x1F19A), // Squared symbols
    (0x1F200, 0x1F202), // Squared kana
    (0x1F210, 0x1F23B), // Squared CJK unified ideographs
    (0x1F240, 0x1F248), // Tortoise shell bracketed CJK
    (0x1F250, 0x1F251), // Circled ideographs
    (0x1F260, 0x1F265), // Rounded symbols
    (0x1F300, 0x1F320), // Miscellaneous Symbols and Pictographs
    (0x1F32D, 0x1F335),
    (0x1F337, 0x1F37C),
    (0x1F37E, 0x1F393),
    (0x1F3A0, 0x1F3CA),
    (0x1F3CF, 0x1F3D3),
    (0x1F3E0, 0x1F3F0),
    (0x1F3F4, 0x1F3F4),
    (0x1F3F8, 0x1F43E),
    (0x1F440, 0x1F440),
    (0x1F442, 0x1F4FC),
    (0x1F4FF, 0x1F53D),
    (0x1F54B, 0x1F54E),
    (0x1F550, 0x1F567),
    (0x1F57A, 0x1F57A),
    (0x1F595, 0x1F596),
    (0x1F5A4, 0x1F5A4),
    (0x1F5FB, 0x1F64F), // Emoticons & travel symbols
    (0x1F680, 0x1F6C5), // Transport & map symbols
    (0x1F6CC, 0x1F6CC),
    (0x1F6D0, 0x1F6D2),
    (0x1F6D5, 0x1F6D7),
    (0x1F6DC, 0x1F6DF),
    (0x1F6EB, 0x1F6EC),
    (0x1F6F4, 0x1F6FC),
    (0x1F7E0, 0x1F7EB), // Geometric Shapes Extended emoji
    (0x1F7F0, 0x1F7F0),
    (0x1F90C, 0x1F93A), // Supplemental Symbols and Pictographs
    (0x1F93C, 0x1F945),
    (0x1F947, 0x1F9FF),
    (0x1FA70, 0x1FA7C), // Symbols and Pictographs Extended-A
    (0x1FA80, 0x1FA88),
    (0x1FA90, 0x1FABD),
    (0x1FABF, 0x1FAC5),
    (0x1FACE, 0x1FADB),
    (0x1FAE0, 0x1FAE8),
    (0x1FAF0, 0x1FAF8),
    (0x20000, 0x2FFFD), // Supplementary Ideographic Plane (Ext B–F)
    (0x30000, 0x3FFFD), // Tertiary Ideographic Plane (Ext G–I)
];

#[inline]
fn in_ranges(ranges: &[(u32, u32)], cp: u32) -> bool {
    ranges
        .binary_search_by(|&(start, end)| {
            if cp < start {
                std::cmp::Ordering::Greater
            } else if cp > end {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Returns `true` if `ch` belongs to a zero-width Unicode category (`Mn`, `Me`, `Cf`).
#[inline]
pub fn is_zero_width(ch: char) -> bool {
    let cp = ch as u32;
    if cp < 0x00AD {
        return false;
    }
    in_ranges(ZERO_WIDTH_RANGES, cp)
}

/// Returns `true` if `ch` has East Asian Width `W` (Wide) or `F` (Fullwidth).
#[inline]
pub fn is_wide_char(ch: char) -> bool {
    let cp = ch as u32;
    if cp < 0x1100 {
        return false;
    }
    in_ranges(WIDE_RANGES, cp)
}

/// Terminal column width of a single Unicode scalar value (`0`, `1`, or `2`).
#[inline]
pub fn char_display_width(ch: char) -> usize {
    if (ch as u32) < 0x80 {
        return 1;
    }
    if is_zero_width(ch) {
        0
    } else if is_wide_char(ch) {
        2
    } else {
        1
    }
}

/// The number of columns `text` takes on a terminal (`console.py::display_width`).
///
/// Note: A zero-width joiner sequence (family emoji, flag) counts its visible
/// parts rather than as a single grapheme cluster, matching Freefall's `console.py`.
pub fn display_width(text: &str) -> usize {
    text.chars().map(char_display_width).sum()
}

/// Truncates `text` to fit within `width` terminal columns, appending `ellipsis`
/// when text was cut (`console.py::truncate`).
///
/// If `text` already fits in `width` columns it is returned unchanged. If `width`
/// is smaller than `display_width(ellipsis)`, only `ellipsis` is returned (matching
/// Python's negative `keep` threshold).
pub fn truncate(text: &str, width: usize, ellipsis: &str) -> String {
    if display_width(text) <= width {
        return text.to_string();
    }
    let Some(keep) = width.checked_sub(display_width(ellipsis)) else {
        return ellipsis.to_string();
    };
    let mut out = String::new();
    let mut used = 0usize;
    for ch in text.chars() {
        let step = char_display_width(ch);
        if used + step > keep {
            break;
        }
        out.push(ch);
        used += step;
    }
    out.push_str(ellipsis);
    out
}

/// Convenience wrapper calling [`truncate`] with the default `"..."` ellipsis.
pub fn truncate_default(text: &str, width: usize) -> String {
    truncate(text, width, "...")
}

/// Pads `text` with ASCII spaces to at least `width` terminal columns
/// (`console.py::pad`).
pub fn pad(text: &str, width: usize, align: Align) -> String {
    let fill = width.saturating_sub(display_width(text));
    match align {
        Align::Right => {
            let mut out = String::with_capacity(fill + text.len());
            for _ in 0..fill {
                out.push(' ');
            }
            out.push_str(text);
            out
        }
        Align::Center => {
            let left = fill / 2;
            let right = fill - left;
            let mut out = String::with_capacity(fill + text.len());
            for _ in 0..left {
                out.push(' ');
            }
            out.push_str(text);
            for _ in 0..right {
                out.push(' ');
            }
            out
        }
        Align::Left => {
            let mut out = String::with_capacity(text.len() + fill);
            out.push_str(text);
            for _ in 0..fill {
                out.push(' ');
            }
            out
        }
    }
}

// =============================================================================
// Monotonic Session Clock & Per-Action Timings (`clock.py`)
// =============================================================================

/// The six canonical per-action latency clocks (all milliseconds).
pub const CLOCKS: [&str; 6] = [
    "observation",
    "transport",
    "inference",
    "dispatch",
    "app_response",
    "feedback",
];

/// Display column width for the command column in [`timing_header`] / [`ActionTiming::table_row`].
pub const COMMAND_COLUMN_WIDTH: usize = 34;

/// Display column width for the `#` (`turn.index`) column.
pub const INDEX_COLUMN_WIDTH: usize = 5;

/// Display column width for each numeric latency column.
pub const METRIC_COLUMN_WIDTH: usize = 7;

/// Ordered `(clock_key, column_heading)` pairs for the timing table.
pub const TABLE_COLUMNS: [(&str, &str); 8] = [
    ("observation", "obs"),
    ("transport", "net"),
    ("inference", "inf"),
    ("line", "line"),
    ("dispatch", "disp"),
    ("app_response", "app"),
    ("feedback", "fb"),
    ("total", "total"),
];

fn current_unix_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Seconds since session start on the monotonic clock (`clock.py::SessionClock`).
#[derive(Debug, Clone, Copy)]
pub struct SessionClock {
    t0_mono: Instant,
    t0_wall: f64,
}

impl Default for SessionClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionClock {
    /// Starts a new session clock anchored at the current monotonic and wall time.
    pub fn new() -> Self {
        Self {
            t0_mono: Instant::now(),
            t0_wall: current_unix_secs(),
        }
    }

    /// Creates a session clock from explicit monotonic and wall-clock origins.
    pub fn from_parts(t0_mono: Instant, t0_wall: f64) -> Self {
        Self { t0_mono, t0_wall }
    }

    /// Returns the monotonic origin instant (`t = 0`).
    pub fn t0_mono(&self) -> Instant {
        self.t0_mono
    }

    /// Returns the wall-clock Unix timestamp (seconds) at session start (`t = 0`).
    pub fn t0_wall(&self) -> f64 {
        self.t0_wall
    }

    /// Seconds elapsed since session start on the monotonic clock.
    pub fn now(&self) -> f64 {
        self.t0_mono.elapsed().as_secs_f64()
    }

    /// Converts a monotonic [`Instant`] into signed seconds relative to session start.
    pub fn from_mono(&self, mono: Instant) -> f64 {
        if let Some(d) = mono.checked_duration_since(self.t0_mono) {
            d.as_secs_f64()
        } else if let Some(d) = self.t0_mono.checked_duration_since(mono) {
            -d.as_secs_f64()
        } else {
            0.0
        }
    }

    /// Converts session seconds `t` to a wall-clock Unix timestamp (seconds).
    pub fn wall(&self, t: f64) -> f64 {
        self.t0_wall + t
    }
}

/// Computes `(b - a) * 1000.0` rounded to 0.1 ms using round-half-to-even,
/// matching Python's `round((b - a) * 1000.0, 1)` (`clock.py::ms`).
///
/// Returns `None` if either endpoint is `None` or the result is non-finite.
pub fn ms(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    let (a, b) = (a?, b?);
    let raw = (b - a) * 1000.0;
    if !raw.is_finite() {
        return None;
    }
    let rounded = (raw * 10.0).round_ties_even() / 10.0;
    if rounded == 0.0 {
        Some(0.0)
    } else {
        Some(rounded)
    }
}

/// Dynamically typed metadata value for [`ActionTiming::extra`] without
/// requiring `serde_json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ExtraValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<ExtraValue>),
    Object(BTreeMap<String, ExtraValue>),
}

impl From<bool> for ExtraValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl From<i64> for ExtraValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<u32> for ExtraValue {
    fn from(v: u32) -> Self {
        Self::Int(i64::from(v))
    }
}

impl From<f64> for ExtraValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}

impl From<String> for ExtraValue {
    fn from(v: String) -> Self {
        Self::String(v)
    }
}

impl From<&str> for ExtraValue {
    fn from(v: &str) -> Self {
        Self::String(v.to_string())
    }
}

/// Derived millisecond latency clocks for one action (`ActionTiming.clocks()`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionClocks {
    /// Frame captured -> request sent (age of newest frame, including encode time).
    pub observation: Option<f64>,
    /// Request sent -> response headers received.
    pub transport: Option<f64>,
    /// Response headers (or request sent if no headers mark) -> first token of line.
    pub inference: Option<f64>,
    /// Line complete -> OS event posted (includes safety gate / risk decision).
    pub dispatch: Option<f64>,
    /// Event posted -> first changed frame after it (screen reacted).
    pub app_response: Option<f64>,
    /// Changed frame -> next planner request including it.
    pub feedback: Option<f64>,
    /// First token of line -> newline.
    pub line: Option<f64>,
    /// Frame captured -> OS event posted.
    pub total: Option<f64>,
}

impl ActionClocks {
    /// Looks up one derived clock by its canonical name.
    pub fn get(&self, name: &str) -> Option<f64> {
        match name {
            "observation" => self.observation,
            "transport" => self.transport,
            "inference" => self.inference,
            "dispatch" => self.dispatch,
            "app_response" => self.app_response,
            "feedback" => self.feedback,
            "line" => self.line,
            "total" => self.total,
            _ => None,
        }
    }

    /// Returns all eight derived clocks keyed by their canonical wire names.
    pub fn to_map(&self) -> BTreeMap<String, Option<f64>> {
        let mut map = BTreeMap::new();
        for &(key, _) in &TABLE_COLUMNS {
            map.insert(key.to_string(), self.get(key));
        }
        map
    }
}

/// Serializable snapshot matching `ActionTiming.to_dict()` (all marks plus derived `clocks`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionTimingRecord {
    pub turn: u32,
    pub index: u32,
    pub command: String,
    pub frame_t: Option<f64>,
    pub request_t: Option<f64>,
    pub headers_t: Option<f64>,
    pub line_start_t: Option<f64>,
    pub line_done_t: Option<f64>,
    pub dispatched_t: Option<f64>,
    pub app_response_t: Option<f64>,
    pub feedback_t: Option<f64>,
    #[serde(default)]
    pub extra: BTreeMap<String, ExtraValue>,
    pub clocks: ActionClocks,
}

/// Session-clock marks (in seconds) for one command (`clock.py::ActionTiming`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionTiming {
    pub turn: u32,
    pub index: u32,
    pub command: String,
    pub frame_t: Option<f64>,
    pub request_t: Option<f64>,
    pub headers_t: Option<f64>,
    pub line_start_t: Option<f64>,
    pub line_done_t: Option<f64>,
    pub dispatched_t: Option<f64>,
    pub app_response_t: Option<f64>,
    pub feedback_t: Option<f64>,
    #[serde(default)]
    pub extra: BTreeMap<String, ExtraValue>,
}

impl ActionTiming {
    /// Creates a new [`ActionTiming`] with all timestamp marks unset.
    pub fn new(turn: u32, index: u32, command: impl Into<String>) -> Self {
        Self {
            turn,
            index,
            command: command.into(),
            frame_t: None,
            request_t: None,
            headers_t: None,
            line_start_t: None,
            line_done_t: None,
            dispatched_t: None,
            app_response_t: None,
            feedback_t: None,
            extra: BTreeMap::new(),
        }
    }

    /// Computes the six latency clocks plus `line` and `total` (milliseconds).
    pub fn clocks(&self) -> ActionClocks {
        let headers = self.headers_t.or(self.request_t);
        ActionClocks {
            observation: ms(self.frame_t, self.request_t),
            transport: ms(self.request_t, self.headers_t),
            inference: ms(headers, self.line_start_t),
            dispatch: ms(self.line_done_t, self.dispatched_t),
            app_response: ms(self.dispatched_t, self.app_response_t),
            feedback: ms(self.app_response_t, self.feedback_t),
            line: ms(self.line_start_t, self.line_done_t),
            total: ms(self.frame_t, self.dispatched_t),
        }
    }

    /// Formats a compact single-line breakdown:
    /// `"obs=... net=... inf=... line=... disp=... app=... fb=... total=... ms"`.
    pub fn format(&self) -> String {
        let c = self.clocks();
        let parts: Vec<String> = TABLE_COLUMNS
            .iter()
            .map(|&(name, short)| match c.get(name) {
                Some(v) => format!("{short}={v:.0}"),
                None => format!("{short}=-"),
            })
            .collect();
        format!("{} ms", parts.join(" "))
    }

    /// Produces a serializable [`ActionTimingRecord`] containing all raw marks
    /// and the derived [`ActionClocks`] (`ActionTiming.to_dict()`).
    pub fn to_record(&self) -> ActionTimingRecord {
        ActionTimingRecord {
            turn: self.turn,
            index: self.index,
            command: self.command.clone(),
            frame_t: self.frame_t,
            request_t: self.request_t,
            headers_t: self.headers_t,
            line_start_t: self.line_start_t,
            line_done_t: self.line_done_t,
            dispatched_t: self.dispatched_t,
            app_response_t: self.app_response_t,
            feedback_t: self.feedback_t,
            extra: self.extra.clone(),
            clocks: self.clocks(),
        }
    }

    /// Formats one column-aligned row for the timing table using terminal
    /// display width so CJK commands never push numbers out of their columns.
    pub fn table_row(&self) -> String {
        let c = self.clocks();
        let mut cells = String::with_capacity(TABLE_COLUMNS.len() * METRIC_COLUMN_WIDTH);
        for &(key, _) in &TABLE_COLUMNS {
            let cell = match c.get(key) {
                Some(v) => format!("{v:.0}"),
                None => "-".to_string(),
            };
            cells.push_str(&pad(&cell, METRIC_COLUMN_WIDTH, Align::Right));
        }
        let cmd = pad(
            &truncate_default(&self.command, COMMAND_COLUMN_WIDTH),
            COMMAND_COLUMN_WIDTH,
            Align::Left,
        );
        let idx = pad(
            &format!("{}.{}", self.turn, self.index),
            INDEX_COLUMN_WIDTH,
            Align::Left,
        );
        format!("{idx}  {cmd}{cells}")
    }
}

/// Formats the header and divider line of the latency timing table (`clock.py::timing_header`).
pub fn timing_header() -> String {
    let mut head = format!(
        "{}  {}",
        pad("#", INDEX_COLUMN_WIDTH, Align::Right),
        pad("command", COMMAND_COLUMN_WIDTH, Align::Left)
    );
    for &(_, label) in &TABLE_COLUMNS {
        head.push_str(&pad(label, METRIC_COLUMN_WIDTH, Align::Right));
    }
    let rule = "-".repeat(head.len());
    format!("{head}\n{rule}")
}

/// Formats a complete timing table for a slice of [`ActionTiming`] entries.
pub fn timing_table(timings: &[ActionTiming]) -> String {
    let mut out = timing_header();
    for entry in timings {
        out.push('\n');
        out.push_str(&entry.table_row());
    }
    out
}

// =============================================================================
// Model Activity Records (`activity.py`)
// =============================================================================

/// Maximum number of Unicode scalar values carried by any string field in a [`ModelCall`].
pub const MAX_TEXT: usize = 64;

/// Allowed wire values for `model.call` `source`.
pub const SOURCES: [&str; 3] = ["planner", "decider", "helper"];

/// Vendors that run locally on the user's computer (zero per-request cost).
pub const LOCAL_VENDORS: [&str; 2] = ["ollama", "lmstudio"];

/// Scripted planners with no underlying model (zero per-request cost).
pub const FAKE_VENDORS: [&str; 3] = ["fake", "demo", "scripted"];

/// Vendors billed as a subscription rather than per request.
pub const PLAN_VENDORS: [&str; 2] = ["chatgpt", "codex"];

/// Who wrote a model request (`activity.py::SOURCES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelCallSource {
    Planner,
    Decider,
    Helper,
}

impl ModelCallSource {
    /// Wire string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Planner => "planner",
            Self::Decider => "decider",
            Self::Helper => "helper",
        }
    }
}

impl fmt::Display for ModelCallSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ModelCallSource {
    type Err = ClockConsoleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "planner" => Ok(Self::Planner),
            "decider" => Ok(Self::Decider),
            "helper" => Ok(Self::Helper),
            other => Err(ClockConsoleError::UnknownSource(other.to_string())),
        }
    }
}

/// How the dollar cost of a model request was determined (`activity.py::cost`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BillingKind {
    /// Provider reported a finite, non-negative `cost_usd`.
    Reported,
    /// Local inference engine (`ollama`, `lmstudio`): `$0.00`.
    Local,
    /// Scripted/demo planner (`fake`, `demo`, `scripted`): `$0.00`.
    Fake,
    /// Subscription plan (`chatgpt`, `codex`): per-request cost is `None`.
    Plan,
    /// Price unknown: per-request cost is `None`, never estimated.
    Unknown,
}

impl BillingKind {
    /// Wire string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reported => "reported",
            Self::Local => "local",
            Self::Fake => "fake",
            Self::Plan => "plan",
            Self::Unknown => "unknown",
        }
    }
}

impl fmt::Display for BillingKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Billing and token-count fields extracted from a provider timing object
/// (`activity.py` duck-typed `timing` parameter).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CallTimingInfo {
    /// Provider-reported bill for the request in USD (e.g., OpenRouter `usage.cost`).
    pub cost_usd: Option<f64>,
    /// Prompt/input token count, validated to be non-negative before emission.
    pub input_tokens: Option<i64>,
    /// Completion/output token count, validated to be non-negative before emission.
    pub output_tokens: Option<i64>,
}

/// Truncates a string to at most [`MAX_TEXT`] Unicode scalar values (`activity.py::_short`).
#[inline]
fn short(s: &str) -> String {
    s.chars().take(MAX_TEXT).collect()
}

/// Validates a non-negative token count (`activity.py::_count`).
#[inline]
fn valid_count(v: Option<i64>) -> Option<u64> {
    match v {
        Some(n) if n >= 0 => Some(n as u64),
        _ => None,
    }
}

/// Splits `"vendor:model"` on the first `:` (`activity.py::split_name`).
///
/// Example: `"openrouter:google/gemini-3.1-flash-lite"` ->
/// `("openrouter", "google/gemini-3.1-flash-lite")`.
/// If no `:` is present, returns `(name, "")`.
pub fn split_name(name: &str) -> (&str, &str) {
    match name.split_once(':') {
        Some((vendor, model)) => (vendor, model),
        None => (name, ""),
    }
}

/// Returns `(dollars, billing)` for one request (`activity.py::cost`).
///
/// Never estimates pricing: returns `Some(usd)` only when reported by the
/// provider (finite and non-negative) or `0.0` for local/fake vendors.
pub fn cost(vendor: &str, timing: Option<&CallTimingInfo>) -> (Option<f64>, BillingKind) {
    if let Some(reported) = timing.and_then(|t| t.cost_usd)
        && reported.is_finite()
        && reported >= 0.0
    {
        return (Some(reported), BillingKind::Reported);
    }
    if LOCAL_VENDORS.contains(&vendor) {
        return (Some(0.0), BillingKind::Local);
    }
    if FAKE_VENDORS.contains(&vendor) {
        return (Some(0.0), BillingKind::Fake);
    }
    if PLAN_VENDORS.contains(&vendor) {
        return (None, BillingKind::Plan);
    }
    (None, BillingKind::Unknown)
}

/// One `model.call` activity log payload (`activity.py::model_call`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCall {
    pub task_id: Option<String>,
    pub source: ModelCallSource,
    pub provider: String,
    pub model: String,
    pub turn: Option<u32>,
    /// Number of screenshots included in the request (clamped `>= 0`).
    pub images: usize,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub usd: Option<f64>,
    pub billing: BillingKind,
    pub cmd_ids: Vec<String>,
}

/// Builds a [`ModelCall`] payload using a typed [`ModelCallSource`].
pub fn model_call_typed(
    source: ModelCallSource,
    provider_name: &str,
    timing: Option<&CallTimingInfo>,
    images: i64,
    task_id: Option<&str>,
    turn: Option<u32>,
    cmd_ids: impl IntoIterator<Item = impl AsRef<str>>,
) -> ModelCall {
    let (vendor, model) = split_name(provider_name);
    let (usd, billing) = cost(vendor, timing);
    ModelCall {
        task_id: task_id.map(short),
        source,
        provider: short(vendor),
        model: short(model),
        turn,
        images: images.max(0) as usize,
        input_tokens: valid_count(timing.and_then(|t| t.input_tokens)),
        output_tokens: valid_count(timing.and_then(|t| t.output_tokens)),
        usd,
        billing,
        cmd_ids: cmd_ids.into_iter().map(|c| short(c.as_ref())).collect(),
    }
}

/// Builds a [`ModelCall`] payload validating `source` against [`SOURCES`]
/// (`activity.py::model_call`).
pub fn model_call(
    source: &str,
    provider_name: &str,
    timing: Option<&CallTimingInfo>,
    images: i64,
    task_id: Option<&str>,
    turn: Option<u32>,
    cmd_ids: impl IntoIterator<Item = impl AsRef<str>>,
) -> Result<ModelCall, ClockConsoleError> {
    let parsed = ModelCallSource::from_str(source)?;
    Ok(model_call_typed(
        parsed,
        provider_name,
        timing,
        images,
        task_id,
        turn,
        cmd_ids,
    ))
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn unicode_tables_are_sorted_and_disjoint() {
        for pair in ZERO_WIDTH_RANGES.windows(2) {
            assert!(pair[0].0 <= pair[0].1, "inverted zero range {:?}", pair[0]);
            assert!(
                pair[0].1 < pair[1].0,
                "overlapping/unsorted zero ranges {:?} and {:?}",
                pair[0],
                pair[1]
            );
        }
        for pair in WIDE_RANGES.windows(2) {
            assert!(pair[0].0 <= pair[0].1, "inverted wide range {:?}", pair[0]);
            assert!(
                pair[0].1 < pair[1].0,
                "overlapping/unsorted wide ranges {:?} and {:?}",
                pair[0],
                pair[1]
            );
        }
    }

    #[test]
    fn display_width_handles_ascii_cjk_combining_and_format_chars() {
        assert_eq!(display_width(""), 0);
        assert_eq!(display_width("hello"), 5);
        // CJK ideographs, Hiragana, Katakana, Hangul, fullwidth ASCII.
        assert_eq!(display_width("中文"), 4);
        assert_eq!(display_width("かなカナ"), 8);
        assert_eq!(display_width("한글"), 4);
        assert_eq!(display_width("ＡＢＣ"), 6);
        assert_eq!(display_width("a\u{3000}b"), 4);
        // Combining marks (Mn) inside ASCII and CJK blocks count as 0.
        assert_eq!(display_width("e\u{0301}"), 1);
        assert_eq!(display_width("か\u{3099}"), 2);
        assert_eq!(display_width("a\u{302A}b"), 2);
        // Format controls (Cf) count as 0.
        assert_eq!(display_width("a\u{200B}b\u{FEFF}\u{00AD}c"), 3);
        // Variation selector (Mn) counts as 0.
        assert_eq!(display_width("\u{2705}\u{FE0F}"), 2);
        // ZWJ counts as 0; visible emoji parts are summed (per console.py).
        assert_eq!(display_width("\u{1F468}\u{200D}\u{1F469}"), 4);
        // Ambiguous width chars like em-dash and ellipsis are width 1 in console.py.
        assert_eq!(display_width("—…"), 2);
        // Control chars (Cc) are not in {Mn, Me, Cf}, matching console.py.
        assert_eq!(display_width("\x00"), 1);
    }

    #[test]
    fn truncate_respects_columns_and_short_widths() {
        assert_eq!(truncate_default("hello", 5), "hello");
        assert_eq!(truncate_default("hello", 10), "hello");
        assert_eq!(truncate_default("hello world", 8), "hello...");
        // Wide char that would overflow keep is dropped before ellipsis.
        assert_eq!(truncate_default("中文测试", 6), "中...");
        assert_eq!(truncate_default("中文测试", 7), "中文...");
        // Custom ellipsis.
        assert_eq!(truncate("abcdef", 4, "…"), "abc…");
        // Width smaller than ellipsis returns only ellipsis.
        assert_eq!(truncate_default("abcdef", 2), "...");
        assert_eq!(truncate_default("abcdef", 0), "...");
    }

    #[test]
    fn pad_supports_left_right_center_and_wide_text() {
        assert_eq!(pad("hi", 5, Align::Left), "hi   ");
        assert_eq!(pad("hi", 5, Align::Right), "   hi");
        assert_eq!(pad("hi", 5, Align::Center), " hi  ");
        assert_eq!(pad("hi", 6, Align::Center), "  hi  ");
        assert_eq!(pad("中文", 6, Align::Left), "中文  ");
        assert_eq!(pad("中文", 6, Align::Right), "  中文");
        assert_eq!(pad("中文", 3, Align::Left), "中文");
    }

    #[test]
    fn session_clock_tracks_monotonic_and_wall_time() {
        let base = Instant::now();
        let clock = SessionClock::from_parts(base, 1_700_000_000.0);
        assert_eq!(clock.t0_mono(), base);
        assert_eq!(clock.t0_wall(), 1_700_000_000.0);
        assert_eq!(clock.from_mono(base), 0.0);
        assert!((clock.from_mono(base + Duration::from_millis(250)) - 0.25).abs() < 1e-9);
        if let Some(earlier) = base.checked_sub(Duration::from_millis(100)) {
            assert!((clock.from_mono(earlier) + 0.1).abs() < 1e-9);
        }
        assert_eq!(clock.wall(12.5), 1_700_000_012.5);
        assert!(SessionClock::new().now() >= 0.0);
    }

    #[test]
    fn ms_rounds_to_tenth_and_handles_missing_values() {
        assert_eq!(ms(None, Some(1.0)), None);
        assert_eq!(ms(Some(1.0), None), None);
        assert_eq!(ms(Some(f64::NAN), Some(1.0)), None);
        assert_eq!(ms(Some(1.0), Some(f64::INFINITY)), None);
        assert_eq!(ms(Some(1.0), Some(1.01234)), Some(12.3));
        assert_eq!(ms(Some(1.0), Some(1.01236)), Some(12.4));
        assert_eq!(ms(Some(1.0), Some(1.0)), Some(0.0));
        assert_eq!(ms(Some(2.0), Some(1.5)), Some(-500.0));
        // Avoid negative zero after rounding tiny negative delta.
        let z = ms(Some(1.0), Some(1.0 - 1e-6)).unwrap();
        assert!(z == 0.0 && z.is_sign_positive());
    }

    #[test]
    fn action_timing_clocks_format_record_and_table_alignment() {
        let mut t = ActionTiming::new(1, 2, "type 你好世界很长很长的中文命令字符串");
        t.frame_t = Some(1.000);
        t.request_t = Some(1.010);
        t.headers_t = Some(1.030);
        t.line_start_t = Some(1.080);
        t.line_done_t = Some(1.100);
        t.dispatched_t = Some(1.115);
        t.app_response_t = Some(1.160);
        t.feedback_t = None;
        t.extra
            .insert("dry_run".to_string(), ExtraValue::from(true));

        let c = t.clocks();
        assert_eq!(c.observation, Some(10.0));
        assert_eq!(c.transport, Some(20.0));
        assert_eq!(c.inference, Some(50.0));
        assert_eq!(c.line, Some(20.0));
        assert_eq!(c.dispatch, Some(15.0));
        assert_eq!(c.app_response, Some(45.0));
        assert_eq!(c.feedback, None);
        assert_eq!(c.total, Some(115.0));
        assert_eq!(c.get("unknown"), None);
        assert_eq!(c.to_map().len(), 8);

        assert_eq!(
            t.format(),
            "obs=10 net=20 inf=50 line=20 disp=15 app=45 fb=- total=115 ms"
        );

        let rec = t.to_record();
        assert_eq!(rec.clocks, c);
        assert_eq!(rec.extra.get("dry_run"), Some(&ExtraValue::Bool(true)));

        // Display width of every row matches the header line even with CJK commands.
        let header = timing_header();
        let mut header_lines = header.lines();
        let head_line = header_lines.next().unwrap();
        let sep_line = header_lines.next().unwrap();
        assert_eq!(display_width(head_line), 97);
        assert_eq!(sep_line.len(), head_line.len());
        let row = t.table_row();
        assert_eq!(display_width(&row), display_width(head_line));
        assert_eq!(timing_table(&[t]).lines().count(), 3);
    }

    #[test]
    fn action_timing_inference_falls_back_to_request_t() {
        let mut t = ActionTiming::new(0, 1, "click 10 20");
        t.request_t = Some(1.0);
        t.line_start_t = Some(1.25);
        let c = t.clocks();
        assert_eq!(c.transport, None);
        assert_eq!(c.inference, Some(250.0));
    }

    #[test]
    fn split_name_and_cost_rules() {
        assert_eq!(
            split_name("openrouter:google/gemini-3.1-flash-lite"),
            ("openrouter", "google/gemini-3.1-flash-lite")
        );
        assert_eq!(split_name("ollama:llama3:8b"), ("ollama", "llama3:8b"));
        assert_eq!(split_name("localonly"), ("localonly", ""));

        let reported = CallTimingInfo {
            cost_usd: Some(0.0125),
            input_tokens: Some(120),
            output_tokens: Some(40),
        };
        assert_eq!(
            cost("openrouter", Some(&reported)),
            (Some(0.0125), BillingKind::Reported)
        );
        // Reported cost overrides vendor fallback.
        assert_eq!(
            cost("ollama", Some(&reported)),
            (Some(0.0125), BillingKind::Reported)
        );
        // Zero reported cost is still Reported.
        let reported_zero = CallTimingInfo {
            cost_usd: Some(0.0),
            ..Default::default()
        };
        assert_eq!(
            cost("openai", Some(&reported_zero)),
            (Some(0.0), BillingKind::Reported)
        );
        // Negative / non-finite reported cost is ignored.
        for bad in [-0.01, f64::NAN, f64::INFINITY] {
            let bad_timing = CallTimingInfo {
                cost_usd: Some(bad),
                ..Default::default()
            };
            assert_eq!(
                cost("ollama", Some(&bad_timing)),
                (Some(0.0), BillingKind::Local)
            );
            assert_eq!(
                cost("openai", Some(&bad_timing)),
                (None, BillingKind::Unknown)
            );
        }

        assert_eq!(cost("ollama", None), (Some(0.0), BillingKind::Local));
        assert_eq!(cost("lmstudio", None), (Some(0.0), BillingKind::Local));
        assert_eq!(cost("fake", None), (Some(0.0), BillingKind::Fake));
        assert_eq!(cost("demo", None), (Some(0.0), BillingKind::Fake));
        assert_eq!(cost("scripted", None), (Some(0.0), BillingKind::Fake));
        assert_eq!(cost("chatgpt", None), (None, BillingKind::Plan));
        assert_eq!(cost("codex", None), (None, BillingKind::Plan));
        assert_eq!(cost("anthropic", None), (None, BillingKind::Unknown));
    }

    #[test]
    fn model_call_validates_source_clamps_and_truncates_strings() {
        let long_model = "m".repeat(100);
        let long_task = "t".repeat(80);
        let long_cmd = "中".repeat(70);
        let provider_name = format!("openrouter:{long_model}");
        let timing = CallTimingInfo {
            cost_usd: Some(0.002),
            input_tokens: Some(-5),
            output_tokens: Some(42),
        };

        let call = model_call(
            "planner",
            &provider_name,
            Some(&timing),
            -3,
            Some(&long_task),
            Some(4),
            [long_cmd.as_str(), "c2"],
        )
        .expect("valid source");

        assert_eq!(call.source, ModelCallSource::Planner);
        assert_eq!(call.provider, "openrouter");
        assert_eq!(call.model.chars().count(), MAX_TEXT);
        assert_eq!(call.task_id.as_deref().unwrap().chars().count(), MAX_TEXT);
        assert_eq!(call.cmd_ids[0].chars().count(), MAX_TEXT);
        assert_eq!(call.cmd_ids[1], "c2");
        assert_eq!(call.turn, Some(4));
        assert_eq!(call.images, 0);
        assert_eq!(call.input_tokens, None);
        assert_eq!(call.output_tokens, Some(42));
        assert_eq!(call.usd, Some(0.002));
        assert_eq!(call.billing, BillingKind::Reported);

        let err = model_call(
            "mystery",
            "fake:script",
            None,
            1,
            None,
            None,
            Vec::<&str>::new(),
        )
        .unwrap_err();
        assert_eq!(err, ClockConsoleError::UnknownSource("mystery".to_string()));
    }

    #[test]
    fn enums_round_trip_strings() {
        for s in SOURCES {
            let parsed = ModelCallSource::from_str(s).unwrap();
            assert_eq!(parsed.to_string(), s);
        }
        assert_eq!(BillingKind::Reported.to_string(), "reported");
        assert_eq!(BillingKind::Local.to_string(), "local");
        assert_eq!(BillingKind::Fake.to_string(), "fake");
        assert_eq!(BillingKind::Plan.to_string(), "plan");
        assert_eq!(BillingKind::Unknown.to_string(), "unknown");
        assert_eq!(Align::Left.as_str(), "<");
        assert_eq!(Align::Right.as_str(), ">");
        assert_eq!(Align::Center.as_str(), "^");
    }
}
