//! Resolve a spoken target ("the search field", "the second result") to a screen point.
//!
//! Pure-Rust clean-room port of Freefall's `freefall/live/resolve.py`.
//!
//! Resolution order, cheapest first:
//! 1. Fuzzy match against the client's accessibility tree (zero model cost, milliseconds),
//!    briefly retrying when a pushed element table matches or a screen frame changes.
//! 2. Optional choice question over the numbered accessibility table (`Decider`, text only).
//! 3. Optional vision grounder (`ProviderGrounder`) on the newest captured frame.
//!
//! No network, async runtime, or `unsafe` code is used here; providers and frame/ring
//! signals plug in through small synchronous traits.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ff_decide::{Answer, Decider, Question};
use crate::ff_elements::{ElementTable, IndexedElement, SyncElementStore};
use crate::ff_lines_commands::{ArgValue, GRID, POINTER, Parsed, grid_to_frame, parse_line};
use crate::types::{CapturedFrame, CoordinateSpace};

// ---------------------------------------------------------------------------
// Constants & role tables
// ---------------------------------------------------------------------------

/// Accessibility roles treated as text-entry fields.
pub const TEXT_ROLES: &[&str] = &[
    "AXTextField",
    "AXTextArea",
    "AXSearchField",
    "AXComboBox",
    "AXSecureTextField",
];

/// Accessibility roles treated as clickable buttons / controls.
pub const BUTTON_ROLES: &[&str] = &[
    "AXButton",
    "AXMenuButton",
    "AXPopUpButton",
    "AXLink",
    "AXCheckBox",
    "AXRadioButton",
    "AXTab",
    "AXMenuItem",
];

/// Additional interactive roles beyond [`TEXT_ROLES`] and [`BUTTON_ROLES`].
const EXTRA_INTERACTIVE_ROLES: &[&str] = &[
    "AXCell",
    "AXRow",
    "AXMenuBarItem",
    "AXDisclosureTriangle",
    "AXImage",
    "AXStaticText",
];

/// Filler words ignored when matching a spoken target against AX candidates.
pub const STOP_WORDS: &[&str] = &[
    "the", "a", "an", "on", "in", "of", "to", "at", "for", "please", "that", "this", "it", "one",
    "item", "element", "named", "called", "labeled", "with", "list", "page", "screen", "window",
    "click", "open", "press", "tap",
];

/// Default AX retry polling interval in seconds.
pub const AX_POLL_S: f64 = 0.25;

/// Default total wait time for AX retries in [`Resolver::find`].
pub const DEFAULT_WAIT_S: f64 = 1.5;

/// Default minimum score required by [`match_ax`].
pub const DEFAULT_THRESHOLD: f64 = 0.5;

/// Default maximum number of candidates passed to the choice tier.
pub const DEFAULT_MAX_CHOICES: usize = 40;

/// Timeout budget (seconds) matching Freefall's choice-tier timeout.
pub const CHOOSER_TIMEOUT_S: f64 = 6.0;

/// Minimum choice probability/confidence accepted from the chooser tier.
pub const CHOOSER_MIN_PROB: f64 = 0.4;

/// Timeout budget (seconds) matching Freefall's grounder-tier timeout.
pub const GROUNDER_TIMEOUT_S: f64 = 15.0;

/// Score band below the best match included when counting ordinal groups.
pub const ORDINAL_SCORE_BAND: f64 = 0.15;

/// Maximum value characters included per option in the choice tier prompt.
pub const MAX_CHOICE_VALUE_CHARS: usize = 40;

/// Maximum tokens requested from a vision grounding provider.
pub const GROUNDER_MAX_TOKENS: u32 = 200;

/// Short poll slice used when waiting on both an element store and a frame signal.
const DUAL_WAIT_SLICE_MS: u64 = 20;

/// Returns `true` if `role` is a text-entry accessibility role.
pub fn is_text_role(role: &str) -> bool {
    TEXT_ROLES.contains(&role)
}

/// Returns `true` if `role` is a button/link/menu/checkbox/tab role.
pub fn is_button_role(role: &str) -> bool {
    BUTTON_ROLES.contains(&role)
}

/// Returns `true` if `role` belongs to the `INTERACTIVE` set from `resolve.py`.
pub fn is_interactive_role(role: &str) -> bool {
    is_text_role(role) || is_button_role(role) || EXTRA_INTERACTIVE_ROLES.contains(&role)
}

/// Returns `true` if `word` is an ignored stop word.
pub fn is_stop_word(word: &str) -> bool {
    STOP_WORDS.contains(&word)
}

/// Returns the role set implied by a normalized spoken role word, if any.
pub fn role_words(word: &str) -> Option<&'static [&'static str]> {
    match word {
        "field" | "box" | "input" | "textbox" | "searchbox" | "bar" => Some(TEXT_ROLES),
        "button" => Some(BUTTON_ROLES),
        "password" => Some(&["AXSecureTextField"]),
        "link" => Some(&["AXLink"]),
        "checkbox" => Some(&["AXCheckBox"]),
        "tab" => Some(&["AXTab", "AXRadioButton"]),
        "menu" => Some(&[
            "AXMenuItem",
            "AXMenuButton",
            "AXPopUpButton",
            "AXMenuBarItem",
        ]),
        _ => None,
    }
}

/// Maps an ordinal word (`"first"`, `"2nd"`, `"last"`, ...) to its 1-based index
/// (or `-1` for `"last"`).
pub fn parse_ordinal(word: &str) -> Option<i32> {
    match word {
        "first" | "1st" => Some(1),
        "second" | "2nd" => Some(2),
        "third" | "3rd" => Some(3),
        "fourth" | "4th" => Some(4),
        "fifth" | "5th" => Some(5),
        "sixth" | "6th" => Some(6),
        "seventh" => Some(7),
        "eighth" => Some(8),
        "ninth" => Some(9),
        "tenth" => Some(10),
        "last" => Some(-1),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Tokenization
// ---------------------------------------------------------------------------

/// Lowercases `text`, extracts ASCII alphanumeric tokens, and applies the
/// lightweight singularization rule (`len > 3`, ends with `s`, not `ss`).
pub fn words(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut out = Vec::new();
    let mut start: Option<usize> = None;

    for (idx, ch) in lower.char_indices() {
        if ch.is_ascii_alphanumeric() {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            out.push(singularize(&lower[s..idx]));
        }
    }
    if let Some(s) = start {
        out.push(singularize(&lower[s..]));
    }
    out
}

fn singularize(token: &str) -> String {
    if token.len() > 3 && token.ends_with('s') && !token.ends_with("ss") {
        token[..token.len() - 1].to_owned()
    } else {
        token.to_owned()
    }
}

// ---------------------------------------------------------------------------
// Candidate & Found data types
// ---------------------------------------------------------------------------

fn default_dim() -> i32 {
    1
}

/// Accessibility candidate evaluated by [`score_candidate`], [`match_ax`], and [`Resolver`].
///
/// Mirrors the dict shape accepted by Freefall's `resolve.py`. Missing `w`/`h`
/// during deserialization default to `1` to match `c.get("w", 1)` in `score_candidate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Candidate {
    #[serde(default)]
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default)]
    pub x: i32,
    #[serde(default)]
    pub y: i32,
    #[serde(default = "default_dim")]
    pub w: i32,
    #[serde(default = "default_dim")]
    pub h: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<String>,
}

impl Default for Candidate {
    fn default() -> Self {
        Self {
            role: String::new(),
            title: None,
            label: None,
            placeholder: None,
            id: None,
            value: None,
            x: 0,
            y: 0,
            w: 1,
            h: 1,
            layer: None,
        }
    }
}

impl Candidate {
    /// Center point `(int(x + w / 2), int(y + h / 2))` matching `resolve.py`.
    pub fn center(&self) -> (i32, i32) {
        let cx = (f64::from(self.x) + f64::from(self.w) / 2.0) as i32;
        let cy = (f64::from(self.y) + f64::from(self.h) / 2.0) as i32;
        (cx, cy)
    }

    /// Returns `true` when the candidate sits in an overlay layer (menu, popover, sheet, dialog).
    pub fn has_layer(&self) -> bool {
        self.layer.as_deref().is_some_and(|l| !l.is_empty())
    }

    /// Reading-order row bucket used for ordinal and choice sorting (`round(y / 8)`).
    fn row_bucket(&self) -> i64 {
        (f64::from(self.y) / 8.0).round_ties_even() as i64
    }
}

impl From<&IndexedElement> for Candidate {
    fn from(el: &IndexedElement) -> Self {
        Self {
            role: el.role.clone(),
            title: el.title.clone(),
            label: el.label.clone(),
            placeholder: el.placeholder.clone(),
            id: el.id.clone(),
            value: el.value.clone(),
            x: el.x,
            y: el.y,
            w: el.w,
            h: el.h,
            layer: el.layer.map(|l| l.as_str().to_owned()),
        }
    }
}

impl From<IndexedElement> for Candidate {
    fn from(el: IndexedElement) -> Self {
        Self::from(&el)
    }
}

/// Resolved screen target returned by [`Resolver::find`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Found {
    pub x: i32,
    pub y: i32,
    pub label: String,
    /// Resolution source: `"ax"`, `"ax+choice"`, or `"grounder:<name>"`.
    pub via: String,
    pub ms: f64,
    pub score: f64,
    pub role: String,
}

impl Found {
    pub fn new(x: i32, y: i32, label: impl Into<String>, via: impl Into<String>, ms: f64) -> Self {
        Self {
            x,
            y,
            label: label.into(),
            via: via.into(),
            ms,
            score: 1.0,
            role: String::new(),
        }
    }

    /// Wire summary matching `Found.as_dict()` (`ms` rounded to 1 decimal place).
    pub fn as_dict(&self) -> FoundDict {
        FoundDict {
            x: self.x,
            y: self.y,
            label: self.label.clone(),
            via: self.via.clone(),
            ms: (self.ms * 10.0).round_ties_even() / 10.0,
        }
    }
}

/// Compact serializable projection produced by [`Found::as_dict`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundDict {
    pub x: i32,
    pub y: i32,
    pub label: String,
    pub via: String,
    pub ms: f64,
}

// ---------------------------------------------------------------------------
// Candidate text, scoring, and AX matching
// ---------------------------------------------------------------------------

/// Concatenates candidate text attributes (`title`, `label`, `placeholder`, `id`, `value`)
/// separated by single spaces.
pub fn candidate_text(c: &Candidate) -> String {
    let parts = [
        c.title.as_deref().unwrap_or(""),
        c.label.as_deref().unwrap_or(""),
        c.placeholder.as_deref().unwrap_or(""),
        c.id.as_deref().unwrap_or(""),
        c.value.as_deref().unwrap_or(""),
    ];
    parts.join(" ")
}

/// Human-readable label for a candidate: `"<role> '<name>'"` trimmed.
pub fn describe(c: &Candidate) -> String {
    let name = [
        c.title.as_deref(),
        c.label.as_deref(),
        c.placeholder.as_deref(),
        c.id.as_deref(),
    ]
    .into_iter()
    .flatten()
    .find(|s| !s.is_empty())
    .unwrap_or("");
    format!("{} '{}'", c.role, name).trim().to_owned()
}

/// Scores how well candidate `c` matches `target_words` and optional `roles`.
///
/// Mirrors `resolve.py::score_candidate`, returning a value in `[0.0, 1.0]`.
pub fn score_candidate(
    target_words: &[String],
    roles: Option<&HashSet<&'static str>>,
    c: &Candidate,
) -> f64 {
    let cw: HashSet<String> = words(&candidate_text(c)).into_iter().collect();
    let has_roles = roles.is_some_and(|r| !r.is_empty());

    let mut s = if target_words.is_empty() {
        if has_roles { 0.6 } else { 0.0 }
    } else {
        let hit = target_words
            .iter()
            .filter(|w| {
                cw.contains(w.as_str())
                    || cw.iter().any(|x| {
                        x.len() > 2 && (x.starts_with(w.as_str()) || w.starts_with(x.as_str()))
                    })
            })
            .count();
        hit as f64 / target_words.len() as f64
    };

    if has_roles {
        if roles.is_some_and(|r| r.contains(c.role.as_str())) {
            s += 0.3;
        } else {
            s *= 0.5;
        }
    }

    if c.role == "AXStaticText" {
        s *= 0.8;
    } else if !is_interactive_role(&c.role) {
        s *= 0.6;
    }

    if c.w <= 0 || c.h <= 0 {
        s = 0.0;
    }

    s.min(1.0)
}

/// Finds the best AX candidate for a spoken description, supporting ordinals
/// such as `"the second result"` or `"the last tab"`.
pub fn match_ax<'a>(
    target: &str,
    candidates: &'a [Candidate],
    threshold: f64,
) -> Option<(&'a Candidate, f64)> {
    let toks = words(target);
    let ordinal = toks.iter().find_map(|t| parse_ordinal(t));

    let mut role_set: HashSet<&'static str> = HashSet::new();
    for t in &toks {
        if let Some(rs) = role_words(t) {
            role_set.extend(rs.iter().copied());
        }
    }
    let roles = if role_set.is_empty() {
        None
    } else {
        Some(&role_set)
    };

    let content: Vec<String> = toks
        .into_iter()
        .filter(|t| !is_stop_word(t) && parse_ordinal(t).is_none() && role_words(t).is_none())
        .collect();

    let scored: Vec<(f64, &'a Candidate)> = candidates
        .iter()
        .map(|c| (score_candidate(&content, roles, c), c))
        .filter(|(s, _)| *s > 0.0)
        .collect();

    if scored.is_empty() {
        return None;
    }

    let best = scored
        .iter()
        .map(|(s, _)| *s)
        .fold(f64::NEG_INFINITY, f64::max);
    if best < threshold {
        return None;
    }

    let Some(ord) = ordinal else {
        // Equal matches: overlay layer (menu/popover/sheet/dialog) wins, then higher (smaller y).
        // Strict comparison preserves Python max() first-wins tie-breaking.
        let mut best_entry = scored[0];
        let mut best_key = (best_entry.0, best_entry.1.has_layer(), -best_entry.1.y);
        for &(s, c) in &scored[1..] {
            let key = (s, c.has_layer(), -c.y);
            if cmp_non_ordinal_key(key, best_key).is_gt() {
                best_entry = (s, c);
                best_key = key;
            }
        }
        return Some((best_entry.1, best_entry.0));
    };

    // Ordinals: among good matches, keep the most common role (e.g. rows rather
    // than a heading matching the same word), then pick in reading order.
    let group: Vec<(f64, &'a Candidate)> = scored
        .into_iter()
        .filter(|(s, _)| *s >= best - ORDINAL_SCORE_BAND)
        .collect();

    // Preserve insertion order so ties match Python dict + max() first-wins behavior.
    let mut role_order: Vec<&'a str> = Vec::new();
    let mut counts: HashMap<&'a str, usize> = HashMap::new();
    for &(_, c) in &group {
        let role = c.role.as_str();
        let entry = counts.entry(role).or_insert_with(|| {
            role_order.push(role);
            0
        });
        *entry += 1;
    }

    let chosen_role = {
        let mut best_role = *role_order.first()?;
        let mut best_key = (
            counts[best_role],
            is_interactive_role(best_role) && best_role != "AXStaticText",
        );
        for &role in &role_order[1..] {
            let key = (
                counts[role],
                is_interactive_role(role) && role != "AXStaticText",
            );
            if key > best_key {
                best_role = role;
                best_key = key;
            }
        }
        best_role
    };

    let mut role_group: Vec<&'a Candidate> = group
        .into_iter()
        .filter(|&(_, c)| c.role.as_str() == chosen_role)
        .map(|(_, c)| c)
        .collect();
    role_group.sort_by_key(|c| (c.row_bucket(), c.x));

    if role_group.is_empty() {
        return None;
    }

    let idx = if ord == -1 {
        role_group.len() - 1
    } else if ord >= 1 {
        (ord - 1) as usize
    } else {
        return None;
    };

    role_group.get(idx).map(|&c| (c, best))
}

fn cmp_non_ordinal_key(a: (f64, bool, i32), b: (f64, bool, i32)) -> std::cmp::Ordering {
    a.0.total_cmp(&b.0)
        .then_with(|| a.1.cmp(&b.1))
        .then_with(|| a.2.cmp(&b.2))
}

/// Convenience wrapper matching a spoken target directly against an [`ElementTable`].
pub fn match_ax_table<'a>(
    target: &str,
    table: &'a ElementTable,
    threshold: f64,
) -> Option<(u32, &'a IndexedElement, f64)> {
    let entries: Vec<(u32, &'a IndexedElement)> = table.iter().collect();
    let candidates: Vec<Candidate> = entries.iter().map(|(_, el)| Candidate::from(*el)).collect();
    let (matched, score) = match_ax(target, &candidates, threshold)?;
    // Find exact pointer offset inside `candidates` to recover the matching entry id.
    let base = candidates.as_ptr() as usize;
    let offset = (matched as *const Candidate as usize - base) / std::mem::size_of::<Candidate>();
    let (id, el) = entries.get(offset)?;
    Some((*id, *el, score))
}

// ---------------------------------------------------------------------------
// Grounder
// ---------------------------------------------------------------------------

/// Errors raised by a grounding provider backend.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct ResolveError {
    pub message: String,
}

impl ResolveError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Chat message passed to a [`GroundingProvider`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrounderMessage {
    pub role: String,
    pub content: String,
}

impl GrounderMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// Token usage reported by a [`GroundingProvider`] call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrounderUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

/// Output returned by a single [`GroundingProvider::locate_raw`] invocation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrounderOutput {
    pub text: String,
    #[serde(default)]
    pub usage: GrounderUsage,
}

/// Vision model backend invoked by [`ProviderGrounder`].
pub trait GroundingProvider {
    /// Coordinate space emitted by the model (`Pixels` or `Norm1000`).
    fn coordinate_space(&self) -> CoordinateSpace {
        CoordinateSpace::Pixels
    }

    /// Sends the grounding messages and screenshot frame and returns the raw reply text.
    fn locate_raw(
        &mut self,
        messages: &[GrounderMessage],
        frame: &CapturedFrame,
        max_tokens: u32,
    ) -> Result<GrounderOutput, ResolveError>;
}

/// Grounder interface consumed by [`Resolver`].
pub trait Grounder {
    fn name(&self) -> &str;

    fn locate(
        &mut self,
        target: &str,
        frame: &CapturedFrame,
    ) -> Result<Option<(i32, i32)>, ResolveError>;
}

/// Builds the system and user prompt sent to a grounding model.
pub fn build_grounding_messages(
    target: &str,
    frame: &CapturedFrame,
    space: CoordinateSpace,
) -> Vec<GrounderMessage> {
    let units = match space {
        CoordinateSpace::Norm1000 => {
            format!("on a 0-{GRID} grid (0 0 top-left, {GRID} {GRID} bottom-right)")
        }
        CoordinateSpace::Pixels => {
            format!(
                "in screenshot pixels (the screenshot is {}x{})",
                frame.width, frame.height
            )
        }
    };
    let prompt = format!(
        "Click the center of: {target}.\n\
         Reply with exactly one line `click X Y` {units}, or `say \"not found\"` if it is not visible."
    );
    vec![
        GrounderMessage::new(
            "system",
            "You are a GUI grounding model. Output one command line only.",
        ),
        GrounderMessage::new("user", prompt),
    ]
}

/// Extracts the first valid pointer coordinate from a grounding model reply.
pub fn parse_grounding_reply(
    text: &str,
    frame_width: u32,
    frame_height: u32,
    space: CoordinateSpace,
) -> Option<(i32, i32)> {
    let fw = i64::from(frame_width);
    let fh = i64::from(frame_height);

    for line in text.lines() {
        let parsed = match space {
            CoordinateSpace::Norm1000 => {
                match parse_line(line, Some(GRID + 1), Some(GRID + 1), 0, None, false) {
                    Some(Parsed::Command(cmd)) => Some(grid_to_frame(cmd, fw, fh)),
                    other => other,
                }
            }
            CoordinateSpace::Pixels => parse_line(line, Some(fw), Some(fh), 0, None, false),
        };
        if let Some(Parsed::Command(cmd)) = parsed
            && POINTER.contains(&cmd.verb.as_str())
            && let (Some(x), Some(y)) = (
                cmd.args.get("x").and_then(ArgValue::as_f64),
                cmd.args.get("y").and_then(ArgValue::as_f64),
            )
        {
            return Some((x as i32, y as i32));
        }
    }
    None
}

/// Ask a vision model for one `click X Y` line on the newest captured frame.
#[derive(Debug, Clone)]
pub struct ProviderGrounder<P> {
    pub spec: String,
    pub name: String,
    pub provider: P,
    pub calls: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl<P: GroundingProvider> ProviderGrounder<P> {
    pub fn new(spec: impl Into<String>, provider: P) -> Self {
        let spec = spec.into();
        let name = spec.clone();
        Self {
            spec,
            name,
            provider,
            calls: 0,
            input_tokens: 0,
            output_tokens: 0,
        }
    }

    pub fn locate(
        &mut self,
        target: &str,
        frame: &CapturedFrame,
    ) -> Result<Option<(i32, i32)>, ResolveError> {
        let space = self.provider.coordinate_space();
        let msgs = build_grounding_messages(target, frame, space);
        self.calls += 1;
        let out = self
            .provider
            .locate_raw(&msgs, frame, GROUNDER_MAX_TOKENS)?;
        self.input_tokens += out.usage.input_tokens;
        self.output_tokens += out.usage.output_tokens;
        Ok(parse_grounding_reply(
            &out.text,
            frame.width,
            frame.height,
            space,
        ))
    }
}

impl<P: GroundingProvider> Grounder for ProviderGrounder<P> {
    fn name(&self) -> &str {
        &self.name
    }

    fn locate(
        &mut self,
        target: &str,
        frame: &CapturedFrame,
    ) -> Result<Option<(i32, i32)>, ResolveError> {
        ProviderGrounder::locate(self, target, frame)
    }
}

// ---------------------------------------------------------------------------
// Choice tier helpers
// ---------------------------------------------------------------------------

/// Formats a string like Python `repr(s)` for short single-line option values.
fn py_repr_short(value: &str, max_chars: usize) -> String {
    let clipped: String = value.chars().take(max_chars).collect();
    let has_single = clipped.contains('\'');
    let has_double = clipped.contains('"');
    let quote = if has_single && !has_double { '"' } else { '\'' };
    let mut out = String::with_capacity(clipped.len() + 2);
    out.push(quote);
    for ch in clipped.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if c.is_control() => {
                let code = c as u32;
                if code <= 0xff {
                    out.push_str(&format!("\\x{code:02x}"));
                } else {
                    out.push_str(&format!("\\u{code:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Builds the reading-order choice question for `Resolver`'s second tier.
///
/// Mirrors `resolve.py::_choose`: filters `w > 0 && h > 0`, takes up to
/// `max_choices` *before* sorting into reading order, appends `"none of these"`.
pub fn build_choice_question(
    target: &str,
    candidates: &[Candidate],
    max_choices: usize,
) -> Option<(Vec<Candidate>, Question)> {
    let mut usable: Vec<Candidate> = candidates
        .iter()
        .filter(|c| c.w > 0 && c.h > 0)
        .take(max_choices)
        .cloned()
        .collect();
    if usable.is_empty() {
        return None;
    }

    usable.sort_by_key(|c| (c.row_bucket(), c.x));

    let mut options: Vec<String> = usable
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let value_suffix = c
                .value
                .as_deref()
                .filter(|v| !v.is_empty())
                .map(|v| format!(" = {}", py_repr_short(v, MAX_CHOICE_VALUE_CHARS)))
                .unwrap_or_default();
            format!("{}. {}{}", i + 1, describe(c), value_suffix)
        })
        .collect();
    options.push("none of these".to_owned());

    let instructions = format!(
        "Elements of the app on screen, in reading order (top to bottom). \
         Which one does the user mean by: {}?",
        py_repr_short(target, target.chars().count())
    );
    let question = Question::choice("target", instructions, options);
    Some((usable, question))
}

/// Interprets a chooser [`Answer`] against the numbered `usable` candidates and `options`.
pub fn pick_choice_answer(
    usable: &[Candidate],
    options: &[String],
    answer: Option<&Answer>,
) -> Option<Candidate> {
    let ans = answer?;
    let choice = ans.choice.as_deref()?;
    if choice.is_empty() || choice == "none of these" {
        return None;
    }

    let prob = ans
        .probabilities
        .as_ref()
        .and_then(|m| m.get(choice).copied())
        .or(ans.confidence)
        .unwrap_or(1.0);
    if prob < CHOOSER_MIN_PROB {
        return None;
    }

    let idx = options.iter().position(|opt| opt == choice)?;
    usable.get(idx).cloned()
}

// ---------------------------------------------------------------------------
// Frame signal & Resolver
// ---------------------------------------------------------------------------

/// Minimal frame-change wakeup interface mirroring `FrameRing` for AX retries.
pub trait FrameSignal {
    /// Current monotonic frame sequence number.
    fn seq(&self) -> u64;

    /// Returns `true` if a changed frame with `seq > after_seq` has arrived.
    fn has_changed_since(&self, after_seq: u64) -> bool {
        self.seq() > after_seq
    }

    /// Blocks up to `timeout` until a changed frame with `seq > after_seq` arrives.
    fn wait_for_changed(&self, after_seq: u64, timeout: Duration) -> bool;
}

/// Counters tracking which tier satisfied each [`Resolver::find`] call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolveStats {
    pub ax: u64,
    pub ax_choice: u64,
    pub grounder: u64,
    pub miss: u64,
}

/// Callback returning the current AX candidate list, or `None` if unavailable.
pub type AxQueryFn = Box<dyn FnMut() -> Option<Vec<Candidate>>>;

/// Callback returning the newest captured frame, if any.
pub type FrameFn = Box<dyn FnMut() -> Option<CapturedFrame>>;

/// Three-tier target resolver:
/// AX fuzzy match -> numbered AX choice question -> vision grounder.
pub struct Resolver {
    ax_query: Option<AxQueryFn>,
    elements: Option<Arc<SyncElementStore>>,
    ring: Option<Arc<dyn FrameSignal>>,
    grounder: Option<Box<dyn Grounder>>,
    frame_fn: FrameFn,
    chooser: Option<Box<dyn Decider>>,
    pub max_choices: usize,
    pub poll_interval: Duration,
    pub threshold: f64,
    pub stats: ResolveStats,
}

impl Resolver {
    pub fn new(
        ax_query: Option<AxQueryFn>,
        grounder: Option<Box<dyn Grounder>>,
        frame_fn: FrameFn,
    ) -> Self {
        Self {
            ax_query,
            elements: None,
            ring: None,
            grounder,
            frame_fn,
            chooser: None,
            max_choices: DEFAULT_MAX_CHOICES,
            poll_interval: Duration::from_secs_f64(AX_POLL_S),
            threshold: DEFAULT_THRESHOLD,
            stats: ResolveStats::default(),
        }
    }

    /// Attaches a choice-tier [`Decider`] (equivalent to `chooser` in `resolve.py`).
    pub fn with_chooser(mut self, chooser: Box<dyn Decider>) -> Self {
        self.chooser = Some(chooser);
        self
    }

    /// Caps the number of AX elements sent to the choice tier.
    pub fn with_max_choices(mut self, max_choices: usize) -> Self {
        self.max_choices = max_choices;
        self
    }

    /// Attaches a pushed [`SyncElementStore`] to wake pending AX retries early.
    pub fn with_elements(mut self, elements: Arc<SyncElementStore>) -> Self {
        self.elements = Some(elements);
        self
    }

    /// Attaches a [`FrameSignal`] to wake pending AX retries when a changed frame arrives.
    pub fn with_frame_signal(mut self, ring: Arc<dyn FrameSignal>) -> Self {
        self.ring = Some(ring);
        self
    }

    /// Overrides the maximum delay between AX retries.
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval;
        self
    }

    /// Overrides the fuzzy match threshold used by [`match_ax`].
    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = threshold;
        self
    }

    fn found(c: &Candidate, via: &str, t0: Instant, score: f64) -> Found {
        let (cx, cy) = c.center();
        Found {
            x: cx,
            y: cy,
            label: describe(c),
            via: via.to_owned(),
            ms: t0.elapsed().as_secs_f64() * 1000.0,
            score,
            role: c.role.clone(),
        }
    }

    fn choose(&self, target: &str, cands: &[Candidate]) -> Option<Candidate> {
        let chooser = self.chooser.as_ref()?;
        let (usable, question) = build_choice_question(target, cands, self.max_choices)?;
        let options = question.options.clone().unwrap_or_default();
        let answers = chooser.decide(std::slice::from_ref(&question), target, &[], None);
        pick_choice_answer(&usable, &options, answers.first())
    }

    fn wait_for_retry(&self, target: &str, mut prev_gen: u64, delay: Duration, seq: u64) {
        if delay.is_zero() {
            return;
        }
        let deadline = Instant::now() + delay;

        match (self.elements.as_ref(), self.ring.as_ref()) {
            (None, None) => {
                std::thread::sleep(delay);
            }
            (Some(elements), None) => {
                while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
                    if remaining.is_zero() {
                        break;
                    }
                    let Some((next_gen, table)) = elements.next_table(prev_gen, remaining) else {
                        break;
                    };
                    prev_gen = next_gen;
                    if match_ax_table(target, &table, self.threshold).is_some() {
                        break;
                    }
                }
            }
            (None, Some(ring)) => {
                let _ = ring.wait_for_changed(seq, delay);
            }
            (Some(elements), Some(ring)) => {
                let slice = Duration::from_millis(DUAL_WAIT_SLICE_MS);
                while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
                    if remaining.is_zero() || ring.has_changed_since(seq) {
                        break;
                    }
                    let step = remaining.min(slice);
                    if let Some((next_gen, table)) = elements.next_table(prev_gen, step) {
                        prev_gen = next_gen;
                        if match_ax_table(target, &table, self.threshold).is_some() {
                            break;
                        }
                    }
                }
            }
        }
    }

    /// Resolves `target` using AX fuzzy matching (retrying up to `wait_s` seconds),
    /// then the optional choice tier, then the optional vision grounder.
    pub fn find(&mut self, target: &str, wait_s: f64) -> Option<Found> {
        let t0 = Instant::now();
        let wait = if wait_s.is_finite() && wait_s > 0.0 {
            Duration::from_secs_f64(wait_s)
        } else {
            Duration::ZERO
        };
        let deadline = t0 + wait;
        let mut last_cands: Option<Vec<Candidate>> = None;

        while self.ax_query.is_some() {
            let prev_gen = self.elements.as_ref().map_or(0, |s| s.generation());
            let seq = self.ring.as_ref().map_or(0, |r| r.seq());

            let cands = match self.ax_query.as_mut() {
                Some(q) => q(),
                None => break,
            };
            let Some(cands) = cands else {
                // Client cannot answer AX queries.
                break;
            };

            if let Some((matched, score)) = match_ax(target, &cands, self.threshold) {
                self.stats.ax += 1;
                return Some(Self::found(matched, "ax", t0, score));
            }
            last_cands = Some(cands);

            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            if remaining.is_zero() {
                break;
            }
            let delay = self.poll_interval.min(remaining);
            self.wait_for_retry(target, prev_gen, delay, seq);
        }

        if let Some(ref cands) = last_cands
            && !cands.is_empty()
            && self.chooser.is_some()
            && let Some(chosen) = self.choose(target, cands)
        {
            self.stats.ax_choice += 1;
            return Some(Self::found(&chosen, "ax+choice", t0, 0.8));
        }

        let frame = (self.frame_fn)();
        if let (Some(grounder), Some(frame)) = (self.grounder.as_mut(), frame.as_ref())
            && let Ok(Some((x, y))) = grounder.locate(target, frame)
        {
            self.stats.grounder += 1;
            return Some(Found {
                x,
                y,
                label: target.to_owned(),
                via: format!("grounder:{}", grounder.name()),
                ms: t0.elapsed().as_secs_f64() * 1000.0,
                score: 0.7,
                role: String::new(),
            });
        }

        self.stats.miss += 1;
        None
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use crate::ff_decide::QuestionKind;
    use crate::ff_elements::{ElementLayer, ElementTable};

    fn cand(role: &str, title: &str, x: i32, y: i32, w: i32, h: i32) -> Candidate {
        Candidate {
            role: role.to_owned(),
            title: (!title.is_empty()).then(|| title.to_owned()),
            x,
            y,
            w,
            h,
            ..Candidate::default()
        }
    }

    fn test_frame(width: u32, height: u32) -> CapturedFrame {
        CapturedFrame {
            width,
            height,
            jpeg_bytes: Vec::new(),
            secure_desktop_active: false,
            is_private_mode: false,
        }
    }

    struct StubProvider {
        space: CoordinateSpace,
        reply: Result<GrounderOutput, ResolveError>,
        last_messages: Vec<GrounderMessage>,
        last_max_tokens: u32,
    }

    impl GroundingProvider for StubProvider {
        fn coordinate_space(&self) -> CoordinateSpace {
            self.space
        }

        fn locate_raw(
            &mut self,
            messages: &[GrounderMessage],
            _frame: &CapturedFrame,
            max_tokens: u32,
        ) -> Result<GrounderOutput, ResolveError> {
            self.last_messages = messages.to_vec();
            self.last_max_tokens = max_tokens;
            self.reply.clone()
        }
    }

    struct StubDecider {
        choice: Option<String>,
        prob: Option<f64>,
        confidence: Option<f64>,
    }

    impl Decider for StubDecider {
        fn name(&self) -> &str {
            "stub"
        }

        fn decide(
            &self,
            questions: &[Question],
            _text: &str,
            _images: &[CapturedFrame],
            _state: Option<&BTreeMap<String, String>>,
        ) -> Vec<Answer> {
            let q = &questions[0];
            let mut probabilities = None;
            if let (Some(c), Some(p)) = (&self.choice, self.prob) {
                let mut map = BTreeMap::new();
                map.insert(c.clone(), p);
                probabilities = Some(map);
            }
            vec![Answer {
                name: q.name.clone(),
                kind: QuestionKind::Choice,
                probability: None,
                choice: self.choice.clone(),
                probabilities,
                score: None,
                latency_ms: 1.0,
                backend: "stub".to_owned(),
                confidence: self.confidence,
            }]
        }
    }

    struct StubFrameSignal {
        seq: AtomicU64,
        changed: AtomicBool,
    }

    impl FrameSignal for StubFrameSignal {
        fn seq(&self) -> u64 {
            self.seq.load(Ordering::SeqCst)
        }

        fn has_changed_since(&self, after_seq: u64) -> bool {
            self.changed.load(Ordering::SeqCst) && self.seq.load(Ordering::SeqCst) > after_seq
        }

        fn wait_for_changed(&self, after_seq: u64, timeout: Duration) -> bool {
            let deadline = Instant::now() + timeout;
            while Instant::now() < deadline {
                if self.has_changed_since(after_seq) {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            false
        }
    }

    #[test]
    fn words_lowercases_splits_and_singularizes() {
        assert_eq!(
            words("Search Fields! Address_bar 2nd tabs & pass class"),
            vec![
                "search", "field", "address", "bar", "2nd", "tab", "pass", "class"
            ]
        );
        assert_eq!(words("is us as"), vec!["is", "us", "as"]);
    }

    #[test]
    fn describe_prefers_title_label_placeholder_id() {
        let mut c = Candidate {
            role: "AXButton".to_owned(),
            id: Some("btn-id".to_owned()),
            ..Candidate::default()
        };
        assert_eq!(describe(&c), "AXButton 'btn-id'");
        c.placeholder = Some("Search".to_owned());
        assert_eq!(describe(&c), "AXButton 'Search'");
        c.label = Some("Go".to_owned());
        assert_eq!(describe(&c), "AXButton 'Go'");
        c.title = Some("Submit".to_owned());
        assert_eq!(describe(&c), "AXButton 'Submit'");
        assert_eq!(describe(&Candidate::default()), "''");
    }

    #[test]
    fn score_candidate_respects_role_boost_penalty_and_zero_size() {
        let search_words = vec!["search".to_owned()];
        let text_roles: HashSet<&'static str> = TEXT_ROLES.iter().copied().collect();

        let field = cand("AXTextField", "Search", 0, 0, 100, 30);
        let button = cand("AXButton", "Search", 0, 0, 100, 30);
        let text = cand("AXStaticText", "Search", 0, 0, 100, 30);
        let group = cand("AXGroup", "Search", 0, 0, 100, 30);
        let zero = cand("AXTextField", "Search", 0, 0, 0, 30);

        assert_eq!(
            score_candidate(&search_words, Some(&text_roles), &field),
            1.0
        );
        assert!((score_candidate(&search_words, Some(&text_roles), &button) - 0.5).abs() < 1e-9);
        assert!((score_candidate(&search_words, None, &text) - 0.8).abs() < 1e-9);
        assert!((score_candidate(&search_words, None, &group) - 0.6).abs() < 1e-9);
        assert_eq!(
            score_candidate(&search_words, Some(&text_roles), &zero),
            0.0
        );
        assert!((score_candidate(&[], Some(&text_roles), &field) - 0.9).abs() < 1e-9);
        assert_eq!(score_candidate(&[], None, &field), 0.0);
    }

    #[test]
    fn match_ax_prefers_overlay_layer_then_higher_y() {
        let mut menu_item = cand("AXButton", "Save", 10, 200, 80, 24);
        menu_item.layer = Some("menu".to_owned());
        let background_top = cand("AXButton", "Save", 10, 50, 80, 24);
        let background_bottom = cand("AXButton", "Save", 10, 120, 80, 24);

        let cands = vec![background_bottom.clone(), background_top.clone(), menu_item];
        let (m, score) = match_ax("click the save button", &cands, DEFAULT_THRESHOLD).unwrap();
        assert_eq!(m.layer.as_deref(), Some("menu"));
        assert_eq!(score, 1.0);

        let no_layer = vec![background_bottom, background_top];
        let (m2, _) = match_ax("save button", &no_layer, DEFAULT_THRESHOLD).unwrap();
        assert_eq!(m2.y, 50);
    }

    #[test]
    fn match_ax_handles_ordinals_and_keeps_dominant_interactive_role() {
        let cands = vec![
            cand("AXStaticText", "Result header", 0, 10, 200, 20),
            cand("AXLink", "Result B", 100, 50, 150, 20),
            cand("AXLink", "Result A", 10, 52, 80, 20), // same round(y/8) row bucket, smaller x
            cand("AXLink", "Result C", 10, 90, 150, 20),
        ];

        let (first, _) = match_ax("the first result", &cands, DEFAULT_THRESHOLD).unwrap();
        assert_eq!(first.title.as_deref(), Some("Result A"));

        let (second, _) = match_ax("second result", &cands, DEFAULT_THRESHOLD).unwrap();
        assert_eq!(second.title.as_deref(), Some("Result B"));

        let (last, _) = match_ax("last result", &cands, DEFAULT_THRESHOLD).unwrap();
        assert_eq!(last.title.as_deref(), Some("Result C"));

        assert!(match_ax("fourth result", &cands, DEFAULT_THRESHOLD).is_none());
    }

    #[test]
    fn match_ax_table_bridges_indexed_element_table() {
        let mut el = IndexedElement {
            role: "AXButton".to_owned(),
            x: 100,
            y: 200,
            w: 80,
            h: 30,
            title: Some("Apply".to_owned()),
            label: None,
            placeholder: None,
            id: None,
            value: None,
            help: None,
            ancestor: None,
            dialog: None,
            enabled: true,
            layer: Some(ElementLayer::Dialog),
            offscreen: false,
        };
        el.title = Some("Apply".to_owned());
        let table = ElementTable::new("t1".to_owned(), 1, 1280, 720, vec![(7, el)], false, vec![]);
        let (id, found, score) = match_ax_table("apply button", &table, DEFAULT_THRESHOLD).unwrap();
        assert_eq!(id, 7);
        assert_eq!(found.title.as_deref(), Some("Apply"));
        assert_eq!(score, 1.0);
    }

    #[test]
    fn grounder_parses_pixels_and_norm1000_and_tracks_usage() {
        let frame = test_frame(1000, 500);
        let p_norm = StubProvider {
            space: CoordinateSpace::Norm1000,
            reply: Ok(GrounderOutput {
                text: "click 500 500\n".to_owned(),
                usage: GrounderUsage {
                    input_tokens: 120,
                    output_tokens: 8,
                },
            }),
            last_messages: Vec::new(),
            last_max_tokens: 0,
        };
        let mut g = ProviderGrounder::new("gemini-computer-use:test", p_norm);
        let pt = g.locate("the blue button", &frame).unwrap().unwrap();
        assert_eq!(pt, (500, 250));
        assert_eq!(g.calls, 1);
        assert_eq!(g.input_tokens, 120);
        assert_eq!(g.output_tokens, 8);
        assert_eq!(g.provider.last_max_tokens, GROUNDER_MAX_TOKENS);
        assert!(g.provider.last_messages[1].content.contains("0-1000 grid"));

        let p_px = StubProvider {
            space: CoordinateSpace::Pixels,
            reply: Ok(GrounderOutput {
                text: "say \"not found\"".to_owned(),
                usage: GrounderUsage::default(),
            }),
            last_messages: Vec::new(),
            last_max_tokens: 0,
        };
        let mut g_px = ProviderGrounder::new("local", p_px);
        assert_eq!(g_px.locate("missing", &frame).unwrap(), None);
        assert!(g_px.provider.last_messages[1].content.contains("1000x500"));
    }

    #[test]
    fn choice_question_sorts_after_slice_and_validates_probability() {
        let mut a = cand("AXButton", "Second", 10, 50, 40, 20);
        a.value =
            Some("a very long value that definitely exceeds forty characters total".to_owned());
        let b = cand("AXButton", "First", 10, 10, 40, 20);
        let c_zero = cand("AXButton", "Hidden", 0, 0, 0, 20);
        let c_dropped = cand("AXButton", "Third", 10, 5, 40, 20);

        let (usable, q) =
            build_choice_question("the top one", &[a, b, c_zero, c_dropped], 2).unwrap();
        assert_eq!(usable.len(), 2);
        assert_eq!(usable[0].title.as_deref(), Some("First"));
        assert_eq!(usable[1].title.as_deref(), Some("Second"));
        let opts = q.options.unwrap();
        assert_eq!(opts.len(), 3);
        assert_eq!(opts[0], "1. AXButton 'First'");
        assert!(opts[1].starts_with("2. AXButton 'Second' = '"));
        assert_eq!(opts[2], "none of these");

        let ans_ok = Answer {
            name: "target".to_owned(),
            kind: QuestionKind::Choice,
            probability: None,
            choice: Some(opts[0].clone()),
            probabilities: Some(BTreeMap::from([(opts[0].clone(), 0.7)])),
            score: None,
            latency_ms: 0.0,
            backend: "test".to_owned(),
            confidence: None,
        };
        assert_eq!(
            pick_choice_answer(&usable, &opts, Some(&ans_ok))
                .unwrap()
                .title
                .as_deref(),
            Some("First")
        );

        let ans_low = Answer {
            probabilities: Some(BTreeMap::from([(opts[0].clone(), 0.39)])),
            ..ans_ok.clone()
        };
        assert!(pick_choice_answer(&usable, &opts, Some(&ans_low)).is_none());

        let ans_none = Answer {
            choice: Some("none of these".to_owned()),
            probabilities: None,
            ..ans_ok
        };
        assert!(pick_choice_answer(&usable, &opts, Some(&ans_none)).is_none());
    }

    #[test]
    fn resolver_falls_through_ax_to_choice_to_grounder_to_miss() {
        // Tier 1: AX fuzzy hit
        let mut r = Resolver::new(
            Some(Box::new(|| {
                Some(vec![cand("AXButton", "Settings", 100, 40, 80, 30)])
            })),
            None,
            Box::new(|| None),
        );
        let f = r.find("settings button", 0.0).unwrap();
        assert_eq!((f.x, f.y), (140, 55));
        assert_eq!(f.via, "ax");
        assert_eq!(r.stats.ax, 1);
        assert_eq!(f.as_dict().via, "ax");

        // Tier 2: AX miss -> choice hit
        let decider = StubDecider {
            choice: Some("1. AXButton 'Gear'".to_owned()),
            prob: Some(0.9),
            confidence: None,
        };
        let mut r2 = Resolver::new(
            Some(Box::new(|| {
                Some(vec![cand("AXButton", "Gear", 20, 20, 40, 20)])
            })),
            None,
            Box::new(|| None),
        )
        .with_chooser(Box::new(decider));
        let f2 = r2.find("preferences", 0.0).unwrap();
        assert_eq!(f2.via, "ax+choice");
        assert_eq!((f2.x, f2.y), (40, 30));
        assert_eq!(r2.stats.ax_choice, 1);

        // Tier 3: AX unavailable -> grounder hit
        let provider = StubProvider {
            space: CoordinateSpace::Pixels,
            reply: Ok(GrounderOutput {
                text: "click 321 123".to_owned(),
                usage: GrounderUsage::default(),
            }),
            last_messages: Vec::new(),
            last_max_tokens: 0,
        };
        let mut r3 = Resolver::new(
            Some(Box::new(|| None)),
            Some(Box::new(ProviderGrounder::new("stub-vlm", provider))),
            Box::new(|| Some(test_frame(800, 600))),
        );
        let f3 = r3.find("canvas icon", 0.0).unwrap();
        assert_eq!((f3.x, f3.y), (321, 123));
        assert_eq!(f3.via, "grounder:stub-vlm");
        assert_eq!(r3.stats.grounder, 1);

        // Grounder error -> miss
        let bad_provider = StubProvider {
            space: CoordinateSpace::Pixels,
            reply: Err(ResolveError::new("boom")),
            last_messages: Vec::new(),
            last_max_tokens: 0,
        };
        let mut r4 = Resolver::new(
            Some(Box::new(|| Some(Vec::new()))),
            Some(Box::new(ProviderGrounder::new("bad", bad_provider))),
            Box::new(|| Some(test_frame(800, 600))),
        );
        assert!(r4.find("nothing", 0.0).is_none());
        assert_eq!(r4.stats.miss, 1);
    }

    #[test]
    fn resolver_wakes_early_on_frame_signal_during_ax_retry() {
        let attempts = Arc::new(AtomicU64::new(0));
        let attempts_q = Arc::clone(&attempts);
        let signal = Arc::new(StubFrameSignal {
            seq: AtomicU64::new(0),
            changed: AtomicBool::new(false),
        });
        let signal_t = Arc::clone(&signal);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            signal_t.changed.store(true, Ordering::SeqCst);
            signal_t.seq.store(1, Ordering::SeqCst);
        });

        let mut r = Resolver::new(
            Some(Box::new(move || {
                let n = attempts_q.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    Some(Vec::new())
                } else {
                    Some(vec![cand("AXButton", "Continue", 50, 60, 100, 30)])
                }
            })),
            None,
            Box::new(|| None),
        )
        .with_frame_signal(signal)
        .with_poll_interval(Duration::from_secs(2));

        let start = Instant::now();
        let found = r.find("continue button", 2.0).unwrap();
        handle.join().unwrap();

        assert_eq!((found.x, found.y), (100, 75));
        assert!(start.elapsed() < Duration::from_millis(500));
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
    }
}
