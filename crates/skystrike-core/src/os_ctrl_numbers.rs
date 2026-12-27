//! Overlay number badges (`show numbers`, `hide numbers`, `click <1..=48>`):
//! multilingual command parsing, non-overlapping badge layout, and revision-safe
//! session lifecycle.
//!
//! Pure-Rust clean-room port of OpenSky's `app/controls/numbers.js` (with its
//! supporting helpers from `app/commands.js`, `app/languages.js`, and
//! `app/controls/map.js`).
//!
//! Security and safety invariants:
//! - Malformed or ambiguous numeric selections are reserved locally as
//!   [`NumberCommand::Invalid`] so an expired number, extra clause, or partial
//!   match is never forwarded to an external model.
//! - Only logical pixel badge coordinates ([`BadgePoint`]) leave the controller
//!   for overlay rendering; native control identities stay inside the session.
//! - A selection consumes the active badge list before approval/review and is
//!   strictly bounded by both revision monotonicity and the 20-second wall-clock
//!   lifetime ([`NUMBERS_LIFETIME_MS`]).
//! - Empty control snapshots never query display dimensions or start a session.

use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum number of numbered overlay badges displayed at once (`1..=48`).
pub const MAX_NUMBER_BADGES: usize = 48;

/// Maximum lifetime of an active numbered badge list in milliseconds (20 s).
pub const NUMBERS_LIFETIME_MS: u64 = 20_000;

/// Half-extent of a badge pill in logical pixels (`28 × 28` logical px).
pub const BADGE_HALF_PX: f64 = 14.0;

/// Minimum horizontal separation between two placed badges in logical pixels.
const CROWD_MIN_DX: f64 = 33.0;

/// Minimum vertical separation between two placed badges in logical pixels.
const CROWD_MIN_DY: f64 = 32.0;

/// Fixed message returned when no supported controls can be numbered.
pub const MSG_NO_CONTROLS: &str = "No supported controls found in the active window.";

/// Fixed message returned when numbered badges are displayed.
pub const MSG_SHOWN: &str = "Say or type “click 1” or “hide numbers”.";

/// Fixed message returned when numbered badges are hidden.
pub const MSG_HIDDEN: &str = "Numbers hidden.";

/// Fixed message returned when a selection is invalid, missing, or expired.
pub const MSG_NO_MATCH: &str = "No matching number. Try “show numbers”.";

/// Fixed message returned after a numbered control click completes.
pub const MSG_DONE: &str = "Done";

/// English single-word numerals `0..=19`.
const ENGLISH_BASE: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

/// English tens prefixes included in `0..=49` word table.
const ENGLISH_TENS: [&str; 3] = ["twenty", "thirty", "forty"];

/// Extra English numeral words treated as numerals by [`is_named_target`].
const EXTRA_NUMERALS: [&str; 6] = ["fifty", "sixty", "seventy", "eighty", "ninety", "hundred"];

/// Higher tens prefixes that reserve `click <tens>` locally even when inactive.
const HIGHER_TENS: [&str; 5] = ["fifty", "sixty", "seventy", "eighty", "ninety"];

/// Words after a number that still sound like a badge choice with an added clause.
const ADDED_WORDS: [&str; 14] = [
    "and", "or", "then", "plus", "once", "twice", "again", "now", "also", "but", "before", "after",
    "button", "buttons",
];

/// Chinese digits `0..=9`.
const CHINESE_DIGITS: [&str; 10] = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"];

/// Chinese tens prefixes for `10..=49`.
const CHINESE_TENS: [&str; 4] = ["十", "二十", "三十", "四十"];

/// Trailing sentence punctuation stripped by [`spoken`].
const TRAILING_PUNCTUATION: [char; 10] = ['。', '.', '!', '！', '?', '？', '؟', '۔', '।', '።'];

/// Parsed local number-badge command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum NumberCommand {
    /// Display numbered badges for supported controls in the active window.
    Show,
    /// Hide any active numbered badges.
    Hide,
    /// Select a 1-based badge number in `1..=48`.
    Select(usize),
    /// Reserved locally as a malformed or ambiguous numeric selection (`0` in JS).
    Invalid,
}

/// Logical display dimensions in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DisplaySize {
    pub width: f64,
    pub height: f64,
}

/// Overlay badge position in logical pixels.
///
/// Only these coordinates leave the main process for overlay rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BadgePoint {
    pub x: i32,
    pub y: i32,
}

/// Native control identity retained locally inside the session.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ControlTarget {
    pub window: String,
    pub control_id: String,
    /// When `true`, the control requires a pointer click rather than a direct
    /// accessibility press.
    #[serde(default)]
    pub pointer: bool,
}

/// Normalized control entry produced from a window snapshot (`0..=1000` space).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlItem {
    pub name: String,
    pub role: String,
    pub left: f64,
    pub top: f64,
    pub w: f64,
    pub h: f64,
    pub x: i32,
    pub y: i32,
    pub target: ControlTarget,
}

impl ControlItem {
    /// Build a [`ControlItem`] from logical screen coordinates inside a display
    /// bounding rectangle `(bounds_x, bounds_y, bounds_width, bounds_height)`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_screen_rect(
        name: impl Into<String>,
        role: impl Into<String>,
        rect_x: f64,
        rect_y: f64,
        rect_width: f64,
        rect_height: f64,
        bounds_x: f64,
        bounds_y: f64,
        bounds_width: f64,
        bounds_height: f64,
        target: ControlTarget,
    ) -> Self {
        let left = ((rect_x - bounds_x) * 1000.0) / bounds_width;
        let top = ((rect_y - bounds_y) * 1000.0) / bounds_height;
        let w = (rect_width * 1000.0) / bounds_width;
        let h = (rect_height * 1000.0) / bounds_height;
        let x = js_round(left + w / 2.0);
        let y = js_round(top + h / 2.0);
        Self {
            name: name.into(),
            role: role.into(),
            left,
            top,
            w,
            h,
            x,
            y,
            target,
        }
    }
}

/// Result of laying out numbered overlay badges for a snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutResult {
    pub points: Vec<BadgePoint>,
    pub targets: Vec<ControlItem>,
}

/// Control selected by its 1-based badge number, handed to the review guard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectedControl {
    pub number: usize,
    pub item: ControlItem,
}

/// Click action emitted after a numbered selection passes review.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ClickStep {
    pub x: i32,
    pub y: i32,
}

/// Revision ticket returned by [`Numbers::begin_show`] to guard against stale
/// asynchronous control snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShowTicket {
    pub revision: u64,
}

/// Consumed selection awaiting review/approval before dispatching a click.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingSelection {
    pub revision: u64,
    pub number: usize,
    pub item: ControlItem,
}

impl PendingSelection {
    /// Convert into the [`SelectedControl`] payload expected by the review guard.
    pub fn as_selected(&self) -> SelectedControl {
        SelectedControl {
            number: self.number,
            item: self.item.clone(),
        }
    }

    /// Click coordinates for this control's center.
    pub fn click_step(&self) -> ClickStep {
        ClickStep {
            x: self.item.x,
            y: self.item.y,
        }
    }
}

/// Side effects requested by [`Numbers::clear`] or expiration transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ClearEffect {
    /// Whether a badge list was active before clearing.
    pub was_active: bool,
    /// Whether the caller should hide the overlay UI.
    pub hide_overlay: bool,
    /// Whether the caller should close the underlying accessibility session.
    pub close_access: bool,
}

/// Outcome of committing a snapshot via [`Numbers::commit_show`].
#[derive(Debug, Clone, PartialEq)]
pub enum ShowOutcome {
    /// Discarded because the session was cleared or aborted while loading.
    Discarded,
    /// No supported controls could be numbered; session remains inactive.
    Empty(&'static str),
    /// Badges are now active and should be displayed until `expires_at_ms`.
    Shown {
        points: Vec<BadgePoint>,
        expires_at_ms: u64,
        revision: u64,
        message: &'static str,
    },
}

/// Outcome of handling a non-`Show` command via [`Numbers::handle_selection`].
#[derive(Debug, Clone, PartialEq)]
pub enum SelectOutcome {
    /// Overlay hidden in response to [`NumberCommand::Hide`].
    Hidden(&'static str),
    /// Selection was invalid, out of range, or expired.
    NoMatch(&'static str),
    /// Valid selection consumed; caller must run review/approval then check
    /// [`Numbers::can_complete_selection`] before clicking.
    Ready(PendingSelection),
}

/// Errors that can occur while executing a numbered control command.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NumbersError {
    /// The active guard signal was aborted.
    #[error("aborted")]
    Aborted,
    /// The underlying control changed before activation.
    #[error("target changed")]
    TargetChanged,
    /// The user declined or cancelled the review prompt.
    #[error("cancelled")]
    Cancelled,
    /// Another host-specific error.
    #[error("{0}")]
    Host(String),
}

/// Host adapter trait for driving [`Numbers::run_with`] synchronously.
pub trait NumbersHost {
    /// Current wall-clock timestamp in milliseconds.
    fn now_ms(&self) -> u64;

    /// Returns `true` if the current guard signal has been aborted.
    fn is_aborted(&self) -> bool;

    /// Returns `true` when restricted window scope allows only direct buttons.
    fn buttons_only(&self) -> bool {
        false
    }

    /// Snapshot supported controls in the active window.
    fn map_controls(&mut self) -> Result<Vec<ControlItem>, NumbersError>;

    /// Query logical display dimensions (only called when `map_controls` is non-empty).
    fn display_size(&mut self) -> Result<DisplaySize, NumbersError>;

    /// Display badge points on the overlay and schedule expiry for `revision`.
    fn show(&mut self, points: &[BadgePoint], revision: u64, expires_at_ms: u64);

    /// Hide the overlay badges and cancel any pending expiry timer.
    fn hide(&mut self);

    /// Close the native accessibility handle when no longer needed.
    fn close_access(&mut self);

    /// Run native verification and user review for the selected control.
    fn select(&mut self, selected: &SelectedControl) -> Result<(), NumbersError>;

    /// Perform the final click step after review succeeds.
    fn click(&mut self, step: ClickStep) -> Result<(), NumbersError>;

    /// Optional notification invoked when a badge list expires.
    fn on_expire(&mut self) {}
}

struct PrefixRegexes {
    wake: Regex,
    polite_modal: Regex,
    please: Regex,
}

fn prefix_regexes() -> &'static PrefixRegexes {
    static PATTERNS: OnceLock<PrefixRegexes> = OnceLock::new();
    PATTERNS.get_or_init(|| PrefixRegexes {
        wake: Regex::new(r"(?i)^(?:hey,?\s+)?open\s*sky[,.!]?\s+")
            .expect("static wake prefix regex must compile"),
        polite_modal: Regex::new(r"(?i)^(?:please,?\s+)?(?:can|could)\s+you\s+")
            .expect("static polite modal prefix regex must compile"),
        please: Regex::new(r"(?i)^please,?\s+").expect("static please prefix regex must compile"),
    })
}

fn english_words() -> &'static [String] {
    static WORDS: OnceLock<Vec<String>> = OnceLock::new();
    WORDS.get_or_init(|| {
        let mut list: Vec<String> = ENGLISH_BASE.iter().map(|s| (*s).to_string()).collect();
        for tens in ENGLISH_TENS {
            list.push(tens.to_string());
            for one in &ENGLISH_BASE[1..10] {
                list.push(format!("{tens} {one}"));
            }
        }
        list
    })
}

fn chinese_words() -> &'static [String] {
    static WORDS: OnceLock<Vec<String>> = OnceLock::new();
    WORDS.get_or_init(|| {
        let mut list: Vec<String> = CHINESE_DIGITS.iter().map(|s| (*s).to_string()).collect();
        for tens in CHINESE_TENS {
            list.push(tens.to_string());
            for one in &CHINESE_DIGITS[1..10] {
                list.push(format!("{tens}{one}"));
            }
        }
        list
    })
}

/// Returns `true` when Chinese voice/text number commands are enabled for
/// `language` (defaults to `"auto"` when `None`).
pub fn chinese_commands(language: Option<&str>) -> bool {
    matches!(
        language.unwrap_or("auto"),
        "auto" | "zh" | "zh-Hans" | "zh-Hant"
    )
}

/// Strip wake-word and polite command prefixes (`Hey Opensky, please ...`,
/// `Could you ...`, `Please ...`).
pub fn without_command_prefix(input: &str) -> &str {
    let patterns = prefix_regexes();
    let mut s = input;
    if let Some(m) = patterns.wake.find(s) {
        s = &s[m.end()..];
    }
    if let Some(m) = patterns.polite_modal.find(s) {
        s = &s[m.end()..];
    }
    if let Some(m) = patterns.please.find(s) {
        s = &s[m.end()..];
    }
    s
}

/// Normalize spoken or typed English input for command matching:
/// trim, lowercase, remove trailing sentence punctuation, collapse whitespace,
/// strip wake/polite prefixes, and remove trailing `(,)? please`.
pub fn spoken(input: &str) -> String {
    let lowered = input.trim().to_lowercase();
    let trimmed = lowered.trim_end_matches(TRAILING_PUNCTUATION).trim();
    let collapsed = collapse_whitespace(trimmed);
    let stripped = without_command_prefix(&collapsed);
    let without_trailing_please = stripped
        .strip_suffix(", please")
        .or_else(|| stripped.strip_suffix(" please"))
        .unwrap_or(stripped);
    without_trailing_please.to_string()
}

fn collapse_whitespace(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for (idx, part) in input.split_whitespace().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push_str(part);
    }
    out
}

fn is_word_boundary(rest: &str) -> bool {
    rest.as_bytes()
        .first()
        .is_none_or(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
}

fn is_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_single_word_numeral(word: &str) -> bool {
    ENGLISH_BASE.contains(&word) || ENGLISH_TENS.contains(&word) || EXTRA_NUMERALS.contains(&word)
}

/// Parse a `1..=48` selection from either 1–2 non-zero-leading ASCII digits or
/// an exact entry in `names`. Returns `0` for any invalid or out-of-range input.
fn parse_selection(value: &str, names: &[String]) -> usize {
    let bytes = value.as_bytes();
    let index = if (bytes.len() == 1 && (b'1'..=b'9').contains(&bytes[0]))
        || (bytes.len() == 2 && (b'1'..=b'9').contains(&bytes[0]) && bytes[1].is_ascii_digit())
    {
        value.parse::<usize>().unwrap_or(0)
    } else {
        names.iter().position(|name| name == value).unwrap_or(0)
    };
    if (1..=MAX_NUMBER_BADGES).contains(&index) {
        index
    } else {
        0
    }
}

/// Returns `true` if `token` matches `/^(?:\d+(?:[a-z]+|%|:\d+)|[a-z]{2,})$/`.
fn is_name_token(token: &str) -> bool {
    if token.len() >= 2 && token.bytes().all(|b| b.is_ascii_lowercase()) {
        return true;
    }
    let digit_len = token.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digit_len == 0 {
        return false;
    }
    let rest = &token[digit_len..];
    if rest == "%" {
        return true;
    }
    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_lowercase()) {
        return true;
    }
    if let Some(after_colon) = rest.strip_prefix(':') {
        return is_ascii_digits(after_colon);
    }
    false
}

/// “Click three dots”, “click one of the results”, “click 10:30” or
/// “click 100%” names something on the screen rather than a numbered badge.
fn is_named_target(value: &str) -> bool {
    let next = value
        .split(' ')
        .find(|word| !is_single_word_numeral(word) && !is_ascii_digits(word))
        // Whisper writes “2 p.m.”
        .map(|word| word.replace('.', ""))
        .unwrap_or_default();
    is_name_token(&next) && !ADDED_WORDS.contains(&next.as_str())
}

fn starts_with_reserved_click_prefix(after_click: &str) -> bool {
    if let Some(rest) = after_click.strip_prefix("number")
        && is_word_boundary(rest)
    {
        return true;
    }
    let bytes = after_click.as_bytes();
    if bytes.first().is_some_and(|b| b.is_ascii_digit()) {
        return true;
    }
    if bytes.len() >= 2 && matches!(bytes[0], b'+' | b'-' | b'#') && bytes[1].is_ascii_digit() {
        return true;
    }
    HIGHER_TENS
        .iter()
        .any(|tens| after_click.strip_prefix(tens).is_some_and(is_word_boundary))
}

/// Parse a user utterance or typed line into a [`NumberCommand`].
///
/// Returns `None` when the input is an ordinary request that should continue to
/// the normal command or model pipeline. Returns `Some(NumberCommand::Invalid)`
/// (`0` in OpenSky) to reserve malformed or ambiguous numeric selections locally.
pub fn number_command(input: &str, active: bool, language: Option<&str>) -> Option<NumberCommand> {
    if chinese_commands(language) {
        let trimmed = input.trim();
        let phrase = trimmed
            .strip_suffix(['。', '！', '.', '!'])
            .unwrap_or(trimmed);
        if phrase == "显示编号" || phrase == "顯示編號" {
            return Some(NumberCommand::Show);
        }
        if phrase == "隐藏编号" || phrase == "隱藏編號" {
            return Some(NumberCommand::Hide);
        }
        if let Some(rest) = phrase
            .strip_prefix("点击编号")
            .or_else(|| phrase.strip_prefix("點擊編號"))
        {
            let value = rest.trim_start_matches(' ');
            let idx = parse_selection(value, chinese_words());
            return Some(if idx > 0 {
                NumberCommand::Select(idx)
            } else {
                NumberCommand::Invalid
            });
        }
        if active && (phrase.starts_with("点击") || phrase.starts_with("點擊")) {
            return Some(NumberCommand::Invalid);
        }
    }

    let text = spoken(input);
    if text == "show numbers" || text == "show the numbers" {
        return Some(NumberCommand::Show);
    }
    if text == "hide numbers" || text == "hide the numbers" {
        return Some(NumberCommand::Hide);
    }

    let Some(after_click) = text.strip_prefix("click ") else {
        return (active && text == "click").then_some(NumberCommand::Invalid);
    };
    if after_click.is_empty() {
        return None;
    }

    let raw_value = after_click.strip_prefix("number ").unwrap_or(after_click);
    let value = raw_value.replace('-', " ");
    let index = parse_selection(&value, english_words());
    if index > 0 {
        return Some(NumberCommand::Select(index));
    }

    let click_number_prefix = after_click
        .strip_prefix("number")
        .is_some_and(is_word_boundary);
    if !active && !click_number_prefix && is_named_target(&value) {
        return None;
    }

    let first_word = value.split(' ').next().unwrap_or("");
    let starts_with_word_numeral =
        ENGLISH_BASE.contains(&first_word) || ENGLISH_TENS.contains(&first_word);

    if active || starts_with_reserved_click_prefix(after_click) || starts_with_word_numeral {
        return Some(NumberCommand::Invalid);
    }

    None
}

/// Whether the host app can press this control directly without moving the mouse.
pub fn pressable(item: &ControlItem) -> bool {
    item.role == "button" && !item.target.pointer
}

/// Return the unique index in `items` covering `(x, y)` in normalized `0..=1000`
/// coordinates.
///
/// If multiple controls overlap at `(x, y)`, `listitem` containers are filtered
/// out first; any remaining ambiguity returns `None`.
pub fn hit_index(items: &[ControlItem], x: f64, y: f64) -> Option<usize> {
    let mut matches: Vec<usize> = items
        .iter()
        .enumerate()
        .filter_map(|(idx, c)| {
            (x >= c.left && y >= c.top && x < c.left + c.w && y < c.top + c.h).then_some(idx)
        })
        .collect();
    if matches.len() > 1 {
        matches.retain(|&idx| items[idx].role != "listitem");
    }
    (matches.len() == 1).then(|| matches[0])
}

#[derive(Debug, Clone, Copy)]
struct LogicalRect {
    left: f64,
    top: f64,
    right: f64,
    bottom: f64,
}

fn js_round(value: f64) -> i32 {
    (value + 0.5).floor() as i32
}

/// Lay out up to [`MAX_NUMBER_BADGES`] numbered badges beside their controls so
/// labels stay readable. Falls back to the control's top-left corner (clamped
/// inside the display) when no side slot is free, skipping crowded overlaps.
pub fn layout(items: &[ControlItem], size: DisplaySize, buttons_only: bool) -> LayoutResult {
    let mut points: Vec<BadgePoint> = Vec::new();
    let mut targets: Vec<ControlItem> = Vec::new();

    let mut ordered: Vec<(usize, &ControlItem)> = items.iter().enumerate().collect();
    ordered.sort_by(|a, b| {
        a.1.top
            .total_cmp(&b.1.top)
            .then_with(|| a.1.left.total_cmp(&b.1.left))
    });

    let rects: Vec<LogicalRect> = ordered
        .iter()
        .map(|(_, item)| LogicalRect {
            left: (item.left * size.width) / 1000.0,
            top: (item.top * size.height) / 1000.0,
            right: ((item.left + item.w) * size.width) / 1000.0,
            bottom: ((item.top + item.h) * size.height) / 1000.0,
        })
        .collect();

    let crowded = |pts: &[BadgePoint], x: f64, y: f64| -> bool {
        pts.iter().any(|p| {
            (f64::from(p.x) - x).abs() < CROWD_MIN_DX && (f64::from(p.y) - y).abs() < CROWD_MIN_DY
        })
    };

    let is_free = |pts: &[BadgePoint], x: f64, y: f64| -> bool {
        x >= BADGE_HALF_PX + 2.0
            && y >= BADGE_HALF_PX + 2.0
            && x <= size.width - BADGE_HALF_PX - 2.0
            && y <= size.height - BADGE_HALF_PX - 2.0
            && !crowded(pts, x, y)
            && !rects.iter().any(|r| {
                x + BADGE_HALF_PX > r.left
                    && x - BADGE_HALF_PX < r.right
                    && y + BADGE_HALF_PX > r.top
                    && y - BADGE_HALF_PX < r.bottom
            })
    };

    for (i, (orig_idx, item)) in ordered.iter().enumerate() {
        if buttons_only && !pressable(item) {
            continue;
        }
        if hit_index(items, f64::from(item.x), f64::from(item.y)) != Some(*orig_idx) {
            continue;
        }
        let r = rects[i];
        let middle = (r.top + r.bottom) / 2.0;
        let center = (r.left + r.right) / 2.0;
        let candidates = [
            (r.left - BADGE_HALF_PX - 5.0, middle),
            (r.right + BADGE_HALF_PX + 5.0, middle),
            (center, r.bottom + BADGE_HALF_PX + 3.0),
            (center, r.top - BADGE_HALF_PX - 3.0),
        ];
        let beside = candidates
            .into_iter()
            .find(|&(cx, cy)| is_free(&points, cx, cy));
        let (raw_x, raw_y) = beside.unwrap_or_else(|| {
            (
                r.left
                    .min(size.width - BADGE_HALF_PX - 2.0)
                    .max(BADGE_HALF_PX + 2.0),
                r.top
                    .min(size.height - BADGE_HALF_PX - 2.0)
                    .max(BADGE_HALF_PX + 2.0),
            )
        });
        let x = js_round(raw_x);
        let y = js_round(raw_y);
        if beside.is_none() && crowded(&points, f64::from(x), f64::from(y)) {
            continue;
        }
        points.push(BadgePoint { x, y });
        targets.push((*item).clone());
        if targets.len() == MAX_NUMBER_BADGES {
            break;
        }
    }

    LayoutResult { points, targets }
}

/// Revision-safe state machine for active `show numbers` overlay sessions.
#[derive(Debug, Default, Clone)]
pub struct Numbers {
    revision: u64,
    targets: Option<Vec<ControlItem>>,
    expires_at_ms: Option<u64>,
}

impl Numbers {
    /// Create a new inactive [`Numbers`] session controller.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when numbered badges are currently active.
    pub fn is_active(&self) -> bool {
        self.targets.is_some()
    }

    /// Monotonically increasing revision counter, bumped on every [`Numbers::clear`].
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Currently active numbered controls in 1-based badge order.
    pub fn targets(&self) -> Option<&[ControlItem]> {
        self.targets.as_deref()
    }

    /// Wall-clock expiration deadline in milliseconds, if active.
    pub fn expires_at_ms(&self) -> Option<u64> {
        self.expires_at_ms
    }

    /// Clear any active badges and bump `revision` (invalidating any in-flight
    /// snapshot or review preview even when no badges are visible yet).
    pub fn clear(&mut self, keep_access: bool) -> ClearEffect {
        self.revision = self.revision.wrapping_add(1);
        if !self.is_active() {
            return ClearEffect::default();
        }
        self.targets = None;
        self.expires_at_ms = None;
        ClearEffect {
            was_active: true,
            hide_overlay: true,
            close_access: !keep_access,
        }
    }

    /// Begin a `show numbers` snapshot load: clears any existing session and
    /// returns a [`ShowTicket`] bound to the new revision.
    pub fn begin_show(&mut self) -> (ClearEffect, ShowTicket) {
        let effect = self.clear(false);
        let ticket = ShowTicket {
            revision: self.revision,
        };
        (effect, ticket)
    }

    /// Commit a loaded snapshot for `ticket`.
    ///
    /// Discards the snapshot if `aborted` is `true` or `self.revision` has
    /// advanced since [`Numbers::begin_show`]. When `items` is empty, `size` is
    /// not needed and no session is started.
    pub fn commit_show(
        &mut self,
        ticket: ShowTicket,
        items: &[ControlItem],
        size: Option<DisplaySize>,
        buttons_only: bool,
        now_ms: u64,
        aborted: bool,
    ) -> ShowOutcome {
        if aborted || self.revision != ticket.revision {
            return ShowOutcome::Discarded;
        }
        if items.is_empty() {
            return ShowOutcome::Empty(MSG_NO_CONTROLS);
        }
        let Some(display_size) = size else {
            return ShowOutcome::Empty(MSG_NO_CONTROLS);
        };
        let LayoutResult { points, targets } = layout(items, display_size, buttons_only);
        if targets.is_empty() {
            return ShowOutcome::Empty(MSG_NO_CONTROLS);
        }
        let expires_at_ms = now_ms.saturating_add(NUMBERS_LIFETIME_MS);
        self.targets = Some(targets);
        self.expires_at_ms = Some(expires_at_ms);
        ShowOutcome::Shown {
            points,
            expires_at_ms,
            revision: self.revision,
            message: MSG_SHOWN,
        }
    }

    /// Expire the active badge list if its revision still matches `revision`
    /// (called when the 20-second timer fires).
    pub fn expire_revision(&mut self, revision: u64) -> ClearEffect {
        if self.is_active() && self.revision == revision {
            self.clear(false)
        } else {
            ClearEffect::default()
        }
    }

    /// Expire the active badge list if `now_ms` has reached or passed the
    /// 20-second wall-clock deadline.
    pub fn expire_if_due(&mut self, now_ms: u64) -> ClearEffect {
        if self.expires_at_ms.is_some_and(|exp| now_ms >= exp) {
            self.clear(false)
        } else {
            ClearEffect::default()
        }
    }

    /// Process a [`NumberCommand::Hide`], [`NumberCommand::Invalid`], or
    /// [`NumberCommand::Select`] against the active session.
    ///
    /// A valid, unexpired selection immediately clears the badge list with
    /// `keep_access = true` before review so the list is strictly single-use
    /// while preserving native handles for guard verification.
    pub fn handle_selection(
        &mut self,
        command: NumberCommand,
        now_ms: u64,
    ) -> (ClearEffect, SelectOutcome) {
        let valid_item = match command {
            NumberCommand::Select(n) if n >= 1 => {
                let not_expired = self.expires_at_ms.is_some_and(|exp| now_ms < exp);
                if not_expired {
                    self.targets
                        .as_ref()
                        .and_then(|list| list.get(n - 1))
                        .cloned()
                        .map(|item| (n, item))
                } else {
                    None
                }
            }
            _ => None,
        };

        let Some((number, item)) = valid_item else {
            let effect = self.clear(false);
            let outcome = if command == NumberCommand::Hide {
                SelectOutcome::Hidden(MSG_HIDDEN)
            } else {
                SelectOutcome::NoMatch(MSG_NO_MATCH)
            };
            return (effect, outcome);
        };

        // Consume the list before awaiting approval; keep native access open
        // so the guard can verify the exact control and window.
        let effect = self.clear(true);
        let pending = PendingSelection {
            revision: self.revision,
            number,
            item,
        };
        (effect, SelectOutcome::Ready(pending))
    }

    /// Check whether `pending` may proceed to click after review finishes.
    ///
    /// Returns `Err(NumbersError::Aborted)` if `aborted` is `true`, `Ok(false)`
    /// if the session revision changed while review was in flight, or `Ok(true)`
    /// when safe to click.
    pub fn can_complete_selection(
        &self,
        pending: &PendingSelection,
        aborted: bool,
    ) -> Result<bool, NumbersError> {
        if aborted {
            return Err(NumbersError::Aborted);
        }
        Ok(self.revision == pending.revision)
    }

    /// Execute a [`NumberCommand`] end-to-end against a synchronous [`NumbersHost`].
    pub fn run_with<H: NumbersHost>(
        &mut self,
        command: NumberCommand,
        host: &mut H,
    ) -> Result<Option<&'static str>, NumbersError> {
        if command == NumberCommand::Show {
            let (clear_effect, ticket) = self.begin_show();
            apply_clear_effect(clear_effect, host);
            let items = host.map_controls()?;
            if host.is_aborted() || self.revision != ticket.revision {
                return Ok(None);
            }
            let size = if items.is_empty() {
                None
            } else {
                Some(host.display_size()?)
            };
            let buttons_only = host.buttons_only();
            let now_ms = host.now_ms();
            let aborted = host.is_aborted();
            return match self.commit_show(ticket, &items, size, buttons_only, now_ms, aborted) {
                ShowOutcome::Discarded => Ok(None),
                ShowOutcome::Empty(msg) => Ok(Some(msg)),
                ShowOutcome::Shown {
                    points,
                    expires_at_ms,
                    revision,
                    message,
                } => {
                    host.show(&points, revision, expires_at_ms);
                    Ok(Some(message))
                }
            };
        }

        let now_ms = host.now_ms();
        let (clear_effect, outcome) = self.handle_selection(command, now_ms);
        apply_clear_effect(clear_effect, host);
        match outcome {
            SelectOutcome::Hidden(msg) | SelectOutcome::NoMatch(msg) => Ok(Some(msg)),
            SelectOutcome::Ready(pending) => {
                host.select(&pending.as_selected())?;
                if !self.can_complete_selection(&pending, host.is_aborted())? {
                    return Ok(None);
                }
                host.click(pending.click_step())?;
                Ok(Some(MSG_DONE))
            }
        }
    }

    /// Trigger timer expiry on a [`NumbersHost`] for `revision`.
    pub fn expire_with<H: NumbersHost>(&mut self, revision: u64, host: &mut H) {
        let effect = self.expire_revision(revision);
        if effect.was_active {
            apply_clear_effect(effect, host);
            host.on_expire();
        }
    }
}

fn apply_clear_effect<H: NumbersHost>(effect: ClearEffect, host: &mut H) {
    if effect.hide_overlay {
        host.hide();
    }
    if effect.close_access {
        host.close_access();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOUNDS_W: f64 = 1000.0;
    const BOUNDS_H: f64 = 800.0;

    fn make_item(id: &str, role: &str, name: &str, x: f64, y: f64, w: f64, h: f64) -> ControlItem {
        ControlItem::from_screen_rect(
            name,
            role,
            x,
            y,
            w,
            h,
            0.0,
            0.0,
            BOUNDS_W,
            BOUNDS_H,
            ControlTarget {
                window: "local".to_string(),
                control_id: id.to_string(),
                pointer: false,
            },
        )
    }

    fn save_button() -> ControlItem {
        make_item("a", "button", "Save", 100.0, 50.0, 60.0, 30.0)
    }

    fn other_button() -> ControlItem {
        make_item("b", "button", "Save", 400.0, 50.0, 60.0, 30.0)
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum HostEvent {
        Show(Vec<BadgePoint>),
        Hide,
        CloseAccess,
        Select(String, usize),
        Click(i32, i32),
        Expire,
    }

    struct MockHost {
        now_ms: u64,
        aborted: bool,
        buttons_only: bool,
        controls: Vec<ControlItem>,
        size_error: bool,
        select_result: Result<(), NumbersError>,
        abort_on_select: bool,
        events: Vec<HostEvent>,
        last_revision: Option<u64>,
    }

    impl MockHost {
        fn new(controls: Vec<ControlItem>) -> Self {
            Self {
                now_ms: 100,
                aborted: false,
                buttons_only: false,
                controls,
                size_error: false,
                select_result: Ok(()),
                abort_on_select: false,
                events: Vec::new(),
                last_revision: None,
            }
        }
    }

    impl NumbersHost for MockHost {
        fn now_ms(&self) -> u64 {
            self.now_ms
        }

        fn is_aborted(&self) -> bool {
            self.aborted
        }

        fn buttons_only(&self) -> bool {
            self.buttons_only
        }

        fn map_controls(&mut self) -> Result<Vec<ControlItem>, NumbersError> {
            Ok(self.controls.clone())
        }

        fn display_size(&mut self) -> Result<DisplaySize, NumbersError> {
            if self.size_error {
                return Err(NumbersError::Host(
                    "Can't verify the display selected in GNOME.".to_string(),
                ));
            }
            Ok(DisplaySize {
                width: BOUNDS_W,
                height: BOUNDS_H,
            })
        }

        fn show(&mut self, points: &[BadgePoint], revision: u64, _expires_at_ms: u64) {
            self.last_revision = Some(revision);
            self.events.push(HostEvent::Show(points.to_vec()));
        }

        fn hide(&mut self) {
            self.events.push(HostEvent::Hide);
        }

        fn close_access(&mut self) {
            self.events.push(HostEvent::CloseAccess);
        }

        fn select(&mut self, selected: &SelectedControl) -> Result<(), NumbersError> {
            self.events.push(HostEvent::Select(
                selected.item.target.control_id.clone(),
                selected.number,
            ));
            if self.abort_on_select {
                self.aborted = true;
            }
            self.select_result.clone()
        }

        fn click(&mut self, step: ClickStep) -> Result<(), NumbersError> {
            self.events.push(HostEvent::Click(step.x, step.y));
            Ok(())
        }

        fn on_expire(&mut self) {
            self.events.push(HostEvent::Expire);
        }
    }

    #[test]
    fn exact_english_commands_digits_and_spoken_numbers() {
        assert_eq!(
            number_command("Hey Opensky, please show numbers.", false, None),
            Some(NumberCommand::Show)
        );
        assert_eq!(
            number_command("Hey Opensky. Show numbers.", false, None),
            Some(NumberCommand::Show)
        );
        assert_eq!(
            number_command("Hide the numbers!", false, None),
            Some(NumberCommand::Hide)
        );
        assert_eq!(
            number_command("Click 7.", false, None),
            Some(NumberCommand::Select(7))
        );
        assert_eq!(
            number_command("Click number twenty-one, please.", false, None),
            Some(NumberCommand::Select(21))
        );
        assert_eq!(
            number_command("click forty eight", false, None),
            Some(NumberCommand::Select(48))
        );
        assert_eq!(
            number_command("click", true, None),
            Some(NumberCommand::Invalid)
        );
        assert_eq!(
            number_command("click fifty", false, None),
            Some(NumberCommand::Invalid)
        );

        for text in [
            "click",
            "type click 7",
            "label show numbers",
            "click the Save button",
            "show page numbers",
        ] {
            assert_eq!(number_command(text, false, None), None, "{text}");
        }

        for text in [
            "click 7 and scroll",
            "click 0",
            "click 07",
            "click 4.5",
            "click 999",
            "click number five twice",
            "click forty nine",
            "click 49",
            "click number",
        ] {
            assert_eq!(
                number_command(text, false, None),
                Some(NumberCommand::Invalid),
                "{text}"
            );
        }
    }

    #[test]
    fn ordinary_requests_starting_with_number_are_not_selections() {
        for text in [
            "Click three dots.",
            "click 3 dots menu",
            "click one of the results",
            "click one more time",
            "click 5 stars",
            "click twenty-four hours",
            "click 100 results",
            "click 2-factor authentication",
            "click 3D view",
            "click 2nd result",
            "Click 10:30.",
            "Click 10:30 AM.",
            "Click 9:00 a.m.",
            "Click 2 p.m.",
            "click 5:00 pm slot",
            "click 16:9",
            "Click 100%.",
            "click 50% off",
        ] {
            assert_eq!(number_command(text, false, None), None, "inactive: {text}");
            // With numbers on the screen, it could be a misheard one.
            assert_eq!(
                number_command(text, true, None),
                Some(NumberCommand::Invalid),
                "active: {text}"
            );
        }

        // Choice-like utterances stay reserved locally even when inactive.
        for text in [
            "click 7 then scroll",
            "click seven and nine",
            "click 5 or 6",
            "click seven twice",
            "click 7 again",
            "click 7 button",
            "click number three dots",
            "click 7, 8",
            "click seventy one",
            "click number 10:30",
            "click 7 and 10:30",
            "click 7 then. scroll",
            "click 7: 8",
            "click 7.5",
        ] {
            assert_eq!(
                number_command(text, false, None),
                Some(NumberCommand::Invalid),
                "{text}"
            );
        }
    }

    #[test]
    fn chinese_number_commands_in_both_scripts() {
        for lang in ["auto", "zh", "zh-Hans", "zh-Hant"] {
            assert_eq!(
                number_command("显示编号。", false, Some(lang)),
                Some(NumberCommand::Show),
                "{lang}"
            );
            assert_eq!(
                number_command("顯示編號", false, Some(lang)),
                Some(NumberCommand::Show),
                "{lang}"
            );
            assert_eq!(
                number_command("隐藏编号", false, Some(lang)),
                Some(NumberCommand::Hide),
                "{lang}"
            );
            assert_eq!(
                number_command("隱藏編號！", false, Some(lang)),
                Some(NumberCommand::Hide),
                "{lang}"
            );
            assert_eq!(
                number_command("点击编号 2", false, Some(lang)),
                Some(NumberCommand::Select(2)),
                "{lang}"
            );
            assert_eq!(
                number_command("點擊編號十。", false, Some(lang)),
                Some(NumberCommand::Select(10)),
                "{lang}"
            );
            assert_eq!(
                number_command("点击编号二十一", false, Some(lang)),
                Some(NumberCommand::Select(21)),
                "{lang}"
            );
            assert_eq!(
                number_command("點擊編號四十八", false, Some(lang)),
                Some(NumberCommand::Select(48)),
                "{lang}"
            );
            assert_eq!(
                number_command("click 7", false, Some(lang)),
                Some(NumberCommand::Select(7)),
                "{lang}"
            );
        }

        for text in [
            "点击编号",
            "點擊編號零",
            "点击编号02",
            "點擊編號四十九",
            "点击编号49",
            "点击编号2.5",
            "點擊編號二再捲動",
        ] {
            assert_eq!(
                number_command(text, false, None),
                Some(NumberCommand::Invalid),
                "{text}"
            );
        }

        for text in [
            "不要点击编号二",
            "点击保存",
            "显示编号并点击二",
            "type 显示编号",
        ] {
            assert_eq!(number_command(text, false, None), None, "{text}");
        }

        assert_eq!(number_command("点击编号二", true, Some("en")), None);
        assert_eq!(number_command("顯示編號", false, Some("ko")), None);
        assert_eq!(
            number_command("点击保存", true, Some("zh")),
            Some(NumberCommand::Invalid)
        );
        assert_eq!(
            number_command("點擊二", true, Some("auto")),
            Some(NumberCommand::Invalid)
        );
    }

    #[test]
    fn layout_orders_top_then_left_and_places_badge_beside_control() {
        let save = save_button();
        let other = other_button();
        let result = layout(
            &[other, save],
            DisplaySize {
                width: BOUNDS_W,
                height: BOUNDS_H,
            },
            false,
        );
        assert_eq!(result.points.len(), 2);
        assert!(result.points[0].x < result.points[1].x);
        // Badge sits to the left of `save` (100 - 14 - 5 = 81, 50 + 15 = 65).
        assert_eq!(result.points[0], BadgePoint { x: 81, y: 65 });
        assert_eq!(result.targets[0].target.control_id, "a");
        assert_eq!(result.targets[1].target.control_id, "b");
    }

    #[test]
    fn layout_skips_ambiguous_hits_and_crowded_badges_and_keeps_edges_on_screen() {
        let items = vec![
            save_button(),
            make_item("overlap", "button", "Save", 100.0, 50.0, 60.0, 30.0),
            make_item("b", "button", "Save", 0.0, 0.0, 10.0, 10.0),
            make_item("c", "button", "Save", 12.0, 0.0, 10.0, 10.0),
            make_item("d", "button", "Save", 990.0, 790.0, 10.0, 10.0),
        ];
        let result = layout(
            &items,
            DisplaySize {
                width: BOUNDS_W,
                height: BOUNDS_H,
            },
            false,
        );
        assert_eq!(result.points.len(), 2);
        for p in &result.points {
            assert!(p.x >= 16 && p.x <= 984 && p.y >= 16 && p.y <= 784, "{p:?}");
        }
    }

    #[test]
    fn layout_badges_never_cover_another_control_when_room_exists() {
        let row: Vec<ControlItem> = (0..3)
            .map(|i| {
                make_item(
                    &format!("row{i}"),
                    "button",
                    &format!("Item {i}"),
                    100.0 + f64::from(i) * 66.0,
                    50.0,
                    60.0,
                    30.0,
                )
            })
            .collect();
        let result = layout(
            &row,
            DisplaySize {
                width: BOUNDS_W,
                height: BOUNDS_H,
            },
            false,
        );
        assert_eq!(result.points.len(), 3);
        for p in &result.points {
            for i in 0..3 {
                let cx = 100 + i * 66;
                let cy = 50;
                assert!(
                    p.x + 14 <= cx || p.x - 14 >= cx + 60 || p.y + 14 <= cy || p.y - 14 >= cy + 30,
                    "badge {p:?} overlaps button at ({cx}, {cy})"
                );
            }
        }
    }

    #[test]
    fn layout_caps_at_max_number_badges() {
        let items: Vec<ControlItem> = (0..60)
            .map(|i| {
                let col = i % 10;
                let row = i / 10;
                make_item(
                    &format!("b{i}"),
                    "button",
                    &format!("Btn {i}"),
                    40.0 + (col as f64) * 90.0,
                    40.0 + (row as f64) * 90.0,
                    40.0,
                    24.0,
                )
            })
            .collect();
        let result = layout(
            &items,
            DisplaySize {
                width: BOUNDS_W,
                height: BOUNDS_H,
            },
            false,
        );
        assert_eq!(result.points.len(), MAX_NUMBER_BADGES);
        assert_eq!(result.targets.len(), MAX_NUMBER_BADGES);
    }

    #[test]
    fn restricted_window_only_numbers_pressable_buttons_keeping_overlap_exclusions() {
        let link = make_item("a", "link", "Save", 100.0, 50.0, 60.0, 30.0);
        let other = other_button();
        let result = layout(
            &[link.clone(), other],
            DisplaySize {
                width: BOUNDS_W,
                height: BOUNDS_H,
            },
            true,
        );
        assert_eq!(result.targets.len(), 1);
        assert_eq!(result.targets[0].target.control_id, "b");

        // Button covered by a link at the exact same bounds is excluded as ambiguous.
        let covered_btn = make_item("c", "button", "Save", 100.0, 50.0, 60.0, 30.0);
        let covered = layout(
            &[link, covered_btn],
            DisplaySize {
                width: BOUNDS_W,
                height: BOUNDS_H,
            },
            true,
        );
        assert!(covered.targets.is_empty());

        // Pointer-only button is not pressable.
        let mut ptr_btn = other_button();
        ptr_btn.target.pointer = true;
        assert!(!pressable(&ptr_btn));
        let ptr_layout = layout(
            &[ptr_btn],
            DisplaySize {
                width: BOUNDS_W,
                height: BOUNDS_H,
            },
            true,
        );
        assert!(ptr_layout.targets.is_empty());
    }

    #[test]
    fn session_consumes_one_selection_and_keeps_access_until_click() {
        let mut numbers = Numbers::new();
        let mut host = MockHost::new(vec![other_button(), save_button()]);
        let msg = numbers.run_with(NumberCommand::Show, &mut host).unwrap();
        assert_eq!(msg, Some(MSG_SHOWN));
        assert!(numbers.is_active());

        let msg = numbers
            .run_with(NumberCommand::Select(2), &mut host)
            .unwrap();
        assert_eq!(msg, Some(MSG_DONE));
        assert!(!numbers.is_active());
        assert_eq!(
            host.events[1..],
            [
                HostEvent::Hide,
                HostEvent::Select("b".to_string(), 2),
                HostEvent::Click(430, 81),
            ]
        );

        // Reusing the same number cannot trigger a second select or click.
        let msg = numbers
            .run_with(NumberCommand::Select(2), &mut host)
            .unwrap();
        assert_eq!(msg, Some(MSG_NO_MATCH));
        assert_eq!(
            host.events
                .iter()
                .filter(|e| matches!(e, HostEvent::Click(_, _)))
                .count(),
            1
        );
    }

    #[test]
    fn expired_hidden_and_invalid_numbers_cannot_reach_review() {
        let mut numbers = Numbers::new();
        let mut host = MockHost::new(vec![other_button(), save_button()]);

        for action in [
            Some(NumberCommand::Hide),
            Some(NumberCommand::Invalid),
            Some(NumberCommand::Select(3)),
            None, // expire
        ] {
            numbers.run_with(NumberCommand::Show, &mut host).unwrap();
            match action {
                Some(cmd) => {
                    numbers.run_with(cmd, &mut host).unwrap();
                }
                None => {
                    let rev = host.last_revision.unwrap();
                    numbers.expire_with(rev, &mut host);
                }
            }
            assert!(!numbers.is_active());
            let res = numbers
                .run_with(NumberCommand::Select(1), &mut host)
                .unwrap();
            assert_eq!(res, Some(MSG_NO_MATCH));
        }

        assert!(
            !host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::Select(_, _)))
        );
    }

    #[test]
    fn suspended_timer_cannot_extend_selection_beyond_twenty_seconds() {
        let mut numbers = Numbers::new();
        let mut host = MockHost::new(vec![other_button(), save_button()]);
        host.now_ms = 100;
        numbers.run_with(NumberCommand::Show, &mut host).unwrap();
        // Wall clock jumped past 100 + 20_000 without timer firing.
        host.now_ms = 20_101;
        let res = numbers
            .run_with(NumberCommand::Select(1), &mut host)
            .unwrap();
        assert_eq!(res, Some(MSG_NO_MATCH));
        assert!(!numbers.is_active());
        assert!(
            !host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::Select(_, _)))
        );
    }

    #[test]
    fn changed_declined_or_aborted_targets_never_click() {
        let mut numbers = Numbers::new();
        let mut host = MockHost::new(vec![other_button(), save_button()]);

        numbers.run_with(NumberCommand::Show, &mut host).unwrap();
        host.select_result = Err(NumbersError::TargetChanged);
        assert_eq!(
            numbers.run_with(NumberCommand::Select(1), &mut host),
            Err(NumbersError::TargetChanged)
        );
        assert!(
            !host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::Click(_, _)))
        );

        host.select_result = Err(NumbersError::Cancelled);
        numbers.run_with(NumberCommand::Show, &mut host).unwrap();
        assert_eq!(
            numbers.run_with(NumberCommand::Select(1), &mut host),
            Err(NumbersError::Cancelled)
        );

        host.select_result = Ok(());
        host.abort_on_select = true;
        numbers.run_with(NumberCommand::Show, &mut host).unwrap();
        assert_eq!(
            numbers.run_with(NumberCommand::Select(1), &mut host),
            Err(NumbersError::Aborted)
        );
        assert!(
            !host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::Click(_, _)))
        );
    }

    #[test]
    fn stale_snapshot_or_clear_during_load_discards_badges() {
        let mut numbers = Numbers::new();
        let (_, old_ticket) = numbers.begin_show();
        // A newer show begins before the old snapshot arrives.
        let (_, new_ticket) = numbers.begin_show();
        let size = Some(DisplaySize {
            width: BOUNDS_W,
            height: BOUNDS_H,
        });

        let new_outcome = numbers.commit_show(
            new_ticket,
            &[other_button(), save_button()],
            size,
            false,
            1_000,
            false,
        );
        assert!(matches!(new_outcome, ShowOutcome::Shown { .. }));

        // Late arrival of the older snapshot is discarded without replacing active targets.
        let old_outcome =
            numbers.commit_show(old_ticket, &[save_button()], size, false, 11_000, false);
        assert_eq!(old_outcome, ShowOutcome::Discarded);
        assert_eq!(numbers.targets().map(|t| t.len()), Some(2));

        // Expiring the old revision does nothing; expiring the new revision clears it.
        assert!(!numbers.expire_revision(old_ticket.revision).was_active);
        assert!(numbers.is_active());
        assert!(numbers.expire_revision(new_ticket.revision).was_active);
        assert!(!numbers.is_active());
    }

    #[test]
    fn hiding_while_review_loads_prevents_late_click() {
        let mut numbers = Numbers::new();
        let (_, ticket) = numbers.begin_show();
        numbers.commit_show(
            ticket,
            &[save_button()],
            Some(DisplaySize {
                width: BOUNDS_W,
                height: BOUNDS_H,
            }),
            false,
            1_000,
            false,
        );
        let (_, outcome) = numbers.handle_selection(NumberCommand::Select(1), 2_000);
        let SelectOutcome::Ready(pending) = outcome else {
            panic!("expected ready selection");
        };
        // User hides numbers while preview/review is in flight.
        let (_, hide_outcome) = numbers.handle_selection(NumberCommand::Hide, 2_500);
        assert_eq!(hide_outcome, SelectOutcome::Hidden(MSG_HIDDEN));
        assert_eq!(numbers.can_complete_selection(&pending, false), Ok(false));
    }

    #[test]
    fn empty_window_never_queries_display_size_or_starts_session() {
        let mut numbers = Numbers::new();
        let mut host = MockHost::new(Vec::new());
        host.size_error = true;
        let msg = numbers.run_with(NumberCommand::Show, &mut host).unwrap();
        assert_eq!(msg, Some(MSG_NO_CONTROLS));
        assert!(!numbers.is_active());
        assert!(host.events.is_empty());
    }
}
