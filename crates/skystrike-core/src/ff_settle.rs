//! Post-action visual settle & frame-delta quiet state machine.
//!
//! Clean-room Rust port of Freefall's `brain/settle.py` ("act or wait"):
//! replaces fixed post-action sleeps with an event-driven decision loop that
//! wakes on every new frame or quiet-window expiration and evaluates:
//!
//! 1. **Frame-delta motion (`real_changes` / `changing_until`)**: wait while
//!    real visual changes occurred within the last `quiet_s`, ignoring thin
//!    carets/focus rings (`<= CARET_PX`) and pre-action background churn areas
//!    (videos, tickers) while keeping empty-rect pixel-diff heartbeats.
//! 2. **Judge signals (`WaitJudge`)**:
//!    - [`LocalJudge`]: zero-cost local heuristics — moving accessibility busy
//!      or progress indicators (`BUSY_ROLES`), small square spinner loops
//!      (`SPINNER_SHARE`, `SPINNER_REPEATS`), recently changed window counts
//!      (`OPEN_S`), and the caller's `other_acting` flag.
//!    - [`DecisionJudge`]: single-request 3-predicate judge (`page_loading`,
//!      `sheet_opening`, `agent_acting`) cached per frame sequence number and
//!      failing closed (`loading = 1.0`) on backend errors or timeouts.
//! 3. **Calibrated decision table (`StepPlan`)**:
//!    - probability `>= threshold` (`0.7`): wait and recheck;
//!    - probability in `[unsure, threshold)` (`[0.3, 0.7)`): one recheck per
//!      question per step, then act if still unsettled;
//!    - otherwise: act (`settled`).
//! 4. **Hard caps & early-end rules**: every wait is strictly bounded by
//!    `cap_s`, supports immediate kill-switch interruption (`STOP_POLL_S`), and
//!    restricts early termination of planner `wait MS` lines to safe trailing
//!    verbs (`EARLY_END_OK`).
//!
//! Both a pure sans-I/O state machine ([`SettleMachine`]) and a trait-driven
//! step driver ([`ActOrWait`]) are provided so async runtimes and deterministic
//! virtual-clock tests share the exact same rules.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::types::{ActionCommand, UiElement};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// No real change for this long: the screen stopped moving.
///
/// More than one frame interval at 4 fps, so a still screen is not mistaken
/// for a gap between two frames of an animation.
pub const QUIET_S: f64 = 0.3;

/// A window or sheet that appeared this recently may still be sliding in.
pub const OPEN_S: f64 = 0.35;

/// Extra settle budget beyond the reaction window (`react_s`) after a turn.
pub const SETTLE_EXTRA_S: f64 = 1.0;

/// A judge probability at or above this value means wait.
pub const WAIT_THRESHOLD: f64 = 0.7;

/// Below this probability means no; between `UNSURE` and `WAIT_THRESHOLD` gets
/// a single recheck per question.
pub const UNSURE: f64 = 0.3;

/// A changed region whose shorter edge is at most this many pixels is treated
/// as a blinking caret or focus ring rather than screen motion.
pub const CARET_PX: f64 = 4.0;

/// Maximum fraction of total frame area for a spinner-shaped changed region.
pub const SPINNER_SHARE: f64 = 0.01;

/// Minimum repeated small-square changes in the last second after the action
/// to classify as an active spinner.
pub const SPINNER_REPEATS: usize = 3;

/// Accessibility roles of busy and progress indicators (macOS, Windows, Linux).
pub const BUSY_ROLES: &[&str] = &[
    "AXBusyIndicator",
    "AXProgressIndicator",
    "progress bar",
    "progressbar",
    "busy",
];

/// Polling cadence ceiling for kill-switch / stop checks while waiting.
pub const STOP_POLL_S: f64 = 0.05;

/// Quiet duration for a planner's `wait MS` line (capped to `MS / 4`, floored
/// at `QUIET_S`).
pub const WAIT_LINE_QUIET_S: f64 = 0.6;

/// Maximum re-plans one step may make while the early check reports "not ready".
pub const MAX_EARLY_WAITS: usize = 2;

/// DSL verbs allowed after a `wait MS` line for it to be eligible to end early.
///
/// Element lines re-verify target identity and non-input lines post no OS
/// events; pixel clicks, keys, or typing after a wait always get the full wait.
pub const EARLY_END_OK: &[&str] = &[
    "el_press",
    "el_type",
    "el_focus",
    "say",
    "answer",
    "el_answer",
    "done",
    "note",
    "task",
    "wait",
];

/// Canonical ordered names of the three settle questions.
pub const QUESTIONS: &[&str] = &["loading", "opening", "other_acting"];

/// Default pixel margin used when testing whether one changed rectangle sits
/// inside another (churn and spinner matching).
pub const CHURN_MARGIN_PX: f64 = 8.0;

/// Pre-action changes covering half the frame or more are never classified as
/// localized background churn.
pub const CHURN_MAX_FRAME_SHARE: f64 = 0.5;

/// Sliding lookback window (seconds) for spinner and busy-indicator motion.
pub const RECENT_WINDOW_S: f64 = 1.0;

/// Minimum timeout budget (seconds) handed to an external decider request.
pub const MIN_DECIDER_BUDGET_S: f64 = 0.01;

// ---------------------------------------------------------------------------
// Geometry & Frame Types
// ---------------------------------------------------------------------------

/// Axis-aligned rectangle `(x, y, w, h)` in screenshot pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    /// Creates a new rectangle from `(x, y, w, h)`.
    pub const fn new(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self { x, y, w, h }
    }

    /// Returns `true` when all four coordinates are finite numbers.
    pub fn is_valid(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.w.is_finite() && self.h.is_finite()
    }

    /// Area in square pixels (`w * h`).
    pub fn area(self) -> f64 {
        self.w * self.h
    }

    /// Returns `true` if the shorter edge is at most [`CARET_PX`].
    pub fn is_caret(self) -> bool {
        is_caret(self)
    }

    /// Returns `true` if `self` lies within `area` expanded by `margin` px on
    /// every side.
    pub fn inside(self, area: Self, margin: f64) -> bool {
        rect_inside(self, area, margin)
    }

    /// Returns `true` if `self` strictly overlaps `other` (touching edges do
    /// not count).
    pub fn overlaps(self, other: Self) -> bool {
        rects_overlap(self, other)
    }
}

/// Changed region reported by the capture client for a single frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangedRect {
    /// Client did not report a changed-region field (unknown).
    #[default]
    Unknown,
    /// Client explicitly reported an empty changed region (`[]`), e.g. a
    /// heartbeat frame whose pixels still differed on the receiver side.
    Empty,
    /// Client reported a concrete changed bounding box `[x, y, w, h]`.
    Area(Rect),
}

impl ChangedRect {
    /// Extracts the concrete [`Rect`] if `self` is [`ChangedRect::Area`] with
    /// finite coordinates; returns `None` for both `Unknown` and `Empty`.
    pub fn as_rect(self) -> Option<Rect> {
        match self {
            Self::Area(r) if r.is_valid() => Some(r),
            _ => None,
        }
    }
}

/// Per-frame metadata inspected by the settle state machine.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameMeta {
    /// Reported changed bounding area, if any.
    #[serde(default)]
    pub changed_rect: ChangedRect,
    /// Visible window count reported alongside this frame, if available.
    #[serde(default)]
    pub windows: Option<usize>,
    /// Client-clock timestamp when the frame's pixels were captured.
    #[serde(default)]
    pub captured: Option<f64>,
    /// Client-clock envelope timestamp when the frame was sent.
    #[serde(default)]
    pub client_ts: Option<f64>,
    /// Whether split metadata for this frame has already arrived.
    #[serde(default)]
    pub meta_received: bool,
}

/// Timestamped screen frame in the capture ring, carrying only the fields the
/// settle state machine needs (no image bytes required).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SettleFrame {
    /// Monotonic sequence number assigned by the frame ring.
    pub seq: u64,
    /// Frame width in screenshot pixel space.
    pub width: u32,
    /// Frame height in screenshot pixel space.
    pub height: u32,
    /// Session clock time (seconds) when the frame was captured/received.
    pub t: f64,
    /// Whether the frame passed the pixel change gate.
    pub changed: bool,
    /// Associated client and window metadata.
    #[serde(default)]
    pub meta: FrameMeta,
}

impl SettleFrame {
    /// Convenience constructor for a changed frame with optional rect and
    /// window count.
    pub fn new(
        seq: u64,
        width: u32,
        height: u32,
        t: f64,
        changed: bool,
        changed_rect: ChangedRect,
        windows: Option<usize>,
    ) -> Self {
        Self {
            seq,
            width,
            height,
            t,
            changed,
            meta: FrameMeta {
                changed_rect,
                windows,
                captured: None,
                client_ts: None,
                meta_received: false,
            },
        }
    }

    /// Total frame area (`width * height`) in square pixels.
    pub fn frame_area(&self) -> f64 {
        f64::from(self.width) * f64::from(self.height)
    }

    /// Returns the reported changed rectangle when present and valid.
    pub fn changed_rect(&self) -> Option<Rect> {
        self.meta.changed_rect.as_rect()
    }
}

/// One element entry in an accessibility element table snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SettleElement {
    /// Accessibility role / control type string (e.g. `"AXProgressIndicator"`,
    /// `"progress bar"`, `"progressbar"`, `"busy"`).
    pub role: String,
    /// Bounding rectangle `[x, y, w, h]` in screenshot pixel space.
    pub bounds: Rect,
}

impl SettleElement {
    /// Creates a new element entry.
    pub fn new(role: impl Into<String>, bounds: Rect) -> Self {
        Self {
            role: role.into(),
            bounds,
        }
    }

    /// Converts a SkyStrike [`UiElement`] into a [`SettleElement`].
    ///
    /// Maps Windows UIA `"ProgressBar"` control types to `"progressbar"` so
    /// [`is_busy_role`] recognizes them automatically.
    pub fn from_ui_element(el: &UiElement) -> Self {
        let [l, t, r, b] = el.bounds;
        let role = if el.control_type.eq_ignore_ascii_case("progressbar") {
            "progressbar".to_string()
        } else {
            el.control_type.clone()
        };
        Self {
            role,
            bounds: Rect::new(
                f64::from(l),
                f64::from(t),
                f64::from(r.saturating_sub(l)),
                f64::from(b.saturating_sub(t)),
            ),
        }
    }
}

/// Accessibility element table associated with a frame.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ElementTable {
    /// Sequence number of the frame this table was read for.
    ///
    /// When `None`, the table is treated as matching the newest frame (mirroring
    /// `getattr(table, "frame_seq", newest.seq)` in Freefall).
    pub frame_seq: Option<u64>,
    /// Elements indexed in arbitrary order.
    pub elements: Vec<SettleElement>,
}

impl ElementTable {
    /// Builds an [`ElementTable`] from SkyStrike's UIA element slice.
    pub fn from_ui_elements(frame_seq: Option<u64>, elements: &[UiElement]) -> Self {
        Self {
            frame_seq,
            elements: elements
                .iter()
                .map(SettleElement::from_ui_element)
                .collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// Frame Timestamp Ordering & Visual Diff Primitives
// ---------------------------------------------------------------------------

fn finite_time(value: Option<f64>) -> Option<f64> {
    value.filter(|v| v.is_finite())
}

/// Returns `true` when frame `f` shows the screen after an action posted at
/// session time `since` (and optional client clock time `client_t`).
///
/// Mirrors `freefall.capture.ring.shows_after`:
/// - When `client_t` is provided and `f.meta.captured` is finite, compares
///   `captured > client_t` directly (handling frames that arrive before the
///   client ack, and rejecting late pre-action frames).
/// - Otherwise, when `client_t` is provided and `f.meta.client_ts` is finite
///   and strictly `< client_t`, returns `false` (strict `<` preserves
///   coarse-clock ties).
/// - Otherwise falls back to session time `f.t > since`.
pub fn shows_after(f: &SettleFrame, since: f64, client_t: Option<f64>) -> bool {
    if let Some(ct) = client_t {
        if let Some(captured) = finite_time(f.meta.captured) {
            return captured > ct;
        }
        if let Some(client_ts) = finite_time(f.meta.client_ts)
            && client_ts < ct
        {
            return false;
        }
    }
    f.t > since
}

/// Returns `true` if `r` is contained inside `area` expanded by `margin` px.
pub fn rect_inside(r: Rect, area: Rect, margin: f64) -> bool {
    r.x >= area.x - margin
        && r.y >= area.y - margin
        && r.x + r.w <= area.x + area.w + margin
        && r.y + r.h <= area.y + area.h + margin
}

/// Returns `true` if `r` is thin enough (`min(w, h) <= CARET_PX`) to be a
/// blinking caret or focus ring.
pub fn is_caret(r: Rect) -> bool {
    r.w.min(r.h) <= CARET_PX
}

/// Returns `true` if `a` and `b` strictly overlap in 2D space.
pub fn rects_overlap(a: Rect, b: Rect) -> bool {
    a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h
}

/// Returns `true` if `role` is one of [`BUSY_ROLES`].
pub fn is_busy_role(role: &str) -> bool {
    BUSY_ROLES.contains(&role)
}

/// Identifies areas that kept changing on their own before the step started
/// (such as a playing video or live ticker).
///
/// An area qualifies once it changed at least twice at the same/nested place
/// before `(since, client_t)`. A single pre-action change (e.g. the previous
/// action's own reaction) does not qualify, nor does a caret or an area
/// covering half the frame or more.
pub fn churn_areas(frames: &[SettleFrame], since: f64, client_t: Option<f64>) -> Vec<Rect> {
    let mut rects = Vec::new();
    for f in frames {
        if shows_after(f, since, client_t) || !f.changed {
            continue;
        }
        let Some(r) = f.changed_rect() else {
            continue;
        };
        if is_caret(r) || r.area() >= CHURN_MAX_FRAME_SHARE * f.frame_area() {
            continue;
        }
        rects.push(r);
    }

    let mut out = Vec::new();
    for (i, &r) in rects.iter().enumerate() {
        if rects[..i]
            .iter()
            .any(|&o| rect_inside(r, o, CHURN_MARGIN_PX) || rect_inside(o, r, CHURN_MARGIN_PX))
        {
            out.push(r);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// View, Signals, Questions & Decision Table
// ---------------------------------------------------------------------------

/// The three canonical questions evaluated by a settle judge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitQuestionKind {
    Loading,
    Opening,
    OtherActing,
}

impl WaitQuestionKind {
    /// All three questions in canonical evaluation order.
    pub const ALL: [Self; 3] = [Self::Loading, Self::Opening, Self::OtherActing];

    /// Short question name used in [`QUESTIONS`] and wait logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Loading => "loading",
            Self::Opening => "opening",
            Self::OtherActing => "other_acting",
        }
    }

    /// Predicate question name used by the decider backend.
    pub const fn predicate_name(self) -> &'static str {
        match self {
            Self::Loading => "page_loading",
            Self::Opening => "sheet_opening",
            Self::OtherActing => "agent_acting",
        }
    }

    /// Maps a decider predicate name back to a [`WaitQuestionKind`].
    pub fn from_predicate_name(name: &str) -> Option<Self> {
        match name {
            "page_loading" => Some(Self::Loading),
            "sheet_opening" => Some(Self::Opening),
            "agent_acting" => Some(Self::OtherActing),
            _ => None,
        }
    }
}

impl fmt::Display for WaitQuestionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Predicate question specification sent to a [`WaitDecider`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WaitQuestion {
    pub name: &'static str,
    pub kind: &'static str,
    pub instructions: &'static str,
}

/// Predicate answer returned by a [`WaitDecider`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredicateAnswer {
    pub name: String,
    pub probability: Option<f64>,
    #[serde(default)]
    pub latency_ms: f64,
}

impl PredicateAnswer {
    /// Creates a predicate answer with a probability and zero latency.
    pub fn new(name: impl Into<String>, probability: Option<f64>) -> Self {
        Self {
            name: name.into(),
            probability,
            latency_ms: 0.0,
        }
    }

    /// Sets the backend latency in milliseconds.
    pub fn with_latency_ms(mut self, latency_ms: f64) -> Self {
        self.latency_ms = latency_ms;
        self
    }
}

/// Standard `page_loading` predicate question (from Freefall `decide/base.py`).
pub const fn page_loading_question() -> WaitQuestion {
    WaitQuestion {
        name: "page_loading",
        kind: "predicate",
        instructions: "Is a page or app in the screenshot still loading? Yes: a spinner, a progress bar, a blank or half-drawn page, or grey placeholder blocks where content will appear. No: the page or window is fully drawn, even if it shows an error.",
    }
}

/// Standard `sheet_opening` predicate question (from Freefall `decide/base.py`).
pub const fn sheet_opening_question() -> WaitQuestion {
    WaitQuestion {
        name: "sheet_opening",
        kind: "predicate",
        instructions: "Is a dialog, sheet, menu or popover in the screenshot caught partway through opening or closing? Yes: it is faded, cut off at an edge or drawn mid-slide. No: it is fully drawn, or none is on screen.",
    }
}

/// Standard `agent_acting` predicate question (from Freefall `decide/base.py`).
pub const fn agent_acting_question() -> WaitQuestion {
    WaitQuestion {
        name: "agent_acting",
        kind: "predicate",
        instructions: "Is an assistant or agent in the screenshot still writing its reply or still working? Yes: a typing indicator, a stop or cancel button next to a reply in progress, or a 'thinking' or 'working' label. No: its reply is finished, or no assistant is on screen.",
    }
}

/// The three wait predicate questions bundled for a single decider request.
pub const fn wait_questions() -> [WaitQuestion; 3] {
    [
        page_loading_question(),
        sheet_opening_question(),
        agent_acting_question(),
    ]
}

/// Returns the first of the three wait predicates answered at or above
/// `threshold`, or `None` if all are below `threshold` or absent.
pub fn wait_reason(answers: &[PredicateAnswer], threshold: f64) -> Option<WaitQuestionKind> {
    for a in answers {
        if let Some(kind) = WaitQuestionKind::from_predicate_name(&a.name)
            && let Some(p) = a.probability
            && p >= threshold
        {
            return Some(kind);
        }
    }
    None
}

/// One judge's answers: a probability in `[0.0, 1.0]` per question, or `None`
/// when the judge cannot tell.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Signals {
    pub loading: Option<f64>,
    pub opening: Option<f64>,
    pub other_acting: Option<f64>,
    /// Number of decider requests made during this look.
    pub asks: usize,
    /// Time spent on this look in seconds (used by virtual-clock benchmarks).
    pub cost_s: f64,
}

impl Signals {
    /// Returns the three `(question, probability)` pairs in canonical order.
    pub const fn items(&self) -> [(WaitQuestionKind, Option<f64>); 3] {
        [
            (WaitQuestionKind::Loading, self.loading),
            (WaitQuestionKind::Opening, self.opening),
            (WaitQuestionKind::OtherActing, self.other_acting),
        ]
    }

    /// Returns the three `(&str, probability)` pairs in canonical order.
    pub const fn items_str(&self) -> [(&'static str, Option<f64>); 3] {
        [
            ("loading", self.loading),
            ("opening", self.opening),
            ("other_acting", self.other_acting),
        ]
    }
}

/// Pre-action baseline captured once when a step's wait begins.
///
/// Because a frame ring only retains a small window of recent frames, frames
/// from before the action may be evicted while waiting; freezing this baseline
/// preserves background churn areas and the pre-action window count.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SettleBaseline {
    pub churn: Vec<Rect>,
    pub before: Option<SettleFrame>,
}

impl SettleBaseline {
    /// Computes the baseline from the ring snapshot at the start of a wait.
    pub fn capture(frames: &[SettleFrame], since: f64, client_t: Option<f64>) -> Self {
        let before = frames
            .iter()
            .rev()
            .find(|f| !shows_after(f, since, client_t))
            .cloned();
        let churn = churn_areas(frames, since, client_t);
        Self { churn, before }
    }
}

/// Immutable snapshot of what a [`WaitJudge`] sees at one point in time.
#[derive(Debug, Clone)]
pub struct View<'a> {
    /// Session clock timestamp when the step's action was posted.
    pub since: f64,
    /// Current session clock timestamp.
    pub now: f64,
    /// Frames currently in the ring, oldest first.
    pub frames: &'a [SettleFrame],
    /// Accessibility element table for the newest frame, if available.
    pub table: Option<&'a ElementTable>,
    /// Caller-supplied signal that another agent/model is currently acting.
    pub other_acting: bool,
    /// Precomputed pre-action churn areas; `None` computes them from `frames`.
    pub churn: Option<&'a [Rect]>,
    /// Precomputed last frame before the action; `None` finds it in `frames`.
    pub before: Option<&'a SettleFrame>,
    /// Hard deadline (session time) for the current wait step, if any.
    pub deadline: Option<f64>,
    /// Client's own clock timestamp when it posted the action, if available.
    pub client_t: Option<f64>,
}

impl<'a> View<'a> {
    /// Creates a minimal view with default optional fields.
    pub fn new(since: f64, now: f64, frames: &'a [SettleFrame]) -> Self {
        Self {
            since,
            now,
            frames,
            table: None,
            other_acting: false,
            churn: None,
            before: None,
            deadline: None,
            client_t: None,
        }
    }

    /// Returns the newest frame in the ring, if any.
    pub fn newest(&self) -> Option<&'a SettleFrame> {
        self.frames.last()
    }

    /// Returns `true` if frame `f` reflects the screen after the step's action.
    pub fn after(&self, f: &SettleFrame) -> bool {
        shows_after(f, self.since, self.client_t)
    }

    /// Returns the pre-action churn areas, using the frozen baseline if set or
    /// computing them from `self.frames`.
    pub fn churn_areas(&self) -> Cow<'a, [Rect]> {
        match self.churn {
            Some(c) => Cow::Borrowed(c),
            None => Cow::Owned(churn_areas(self.frames, self.since, self.client_t)),
        }
    }

    /// Returns the last frame captured before the step's action.
    pub fn frame_before(&self) -> Option<&'a SettleFrame> {
        if let Some(b) = self.before {
            return Some(b);
        }
        self.frames.iter().rev().find(|f| !self.after(f))
    }
}

/// Changed frames after `since` that represent genuine screen motion.
///
/// Filters out blinking carets (`<= CARET_PX`) and changes contained inside
/// pre-action churn areas. Frames with [`ChangedRect::Unknown`] or
/// [`ChangedRect::Empty`] (e.g. pixel-diff heartbeats) always count when
/// `f.changed` is `true`.
pub fn real_changes<'a>(view: &View<'a>) -> Vec<&'a SettleFrame> {
    let churn = view.churn_areas();
    let mut out = Vec::new();
    for f in view.frames {
        if !f.changed || !view.after(f) {
            continue;
        }
        if let Some(r) = f.changed_rect()
            && (is_caret(r) || churn.iter().any(|&a| rect_inside(r, a, CHURN_MARGIN_PX)))
        {
            continue;
        }
        out.push(f);
    }
    out
}

/// Returns the session time at which the screen will count as still again
/// (`newest_real_change.t + quiet_s`), or `None` if it is already still.
pub fn changing_until(view: &View<'_>, quiet_s: f64) -> Option<f64> {
    let mut churn = None;
    for f in view.frames.iter().rev() {
        if !f.changed || !view.after(f) {
            continue;
        }
        if let Some(r) = f.changed_rect() {
            if is_caret(r) {
                continue;
            }
            let areas = churn.get_or_insert_with(|| view.churn_areas());
            if areas.iter().any(|&a| rect_inside(r, a, CHURN_MARGIN_PX)) {
                continue;
            }
        }
        let still_at = f.t + quiet_s;
        return (still_at > view.now).then_some(still_at);
    }
    None
}

/// Returns `Some(rect)` if frame `f`'s changed region is a non-caret small
/// roughly-square area (aspect ratio in `[0.5, 2.0]`, area `<= SPINNER_SHARE`
/// of the frame).
pub fn small_square(f: &SettleFrame) -> Option<Rect> {
    let r = f.changed_rect()?;
    if is_caret(r) {
        return None;
    }
    if r.area() > SPINNER_SHARE * f.frame_area() {
        return None;
    }
    let ratio = r.w / r.h;
    if !(0.5..=2.0).contains(&ratio) {
        return None;
    }
    Some(r)
}

/// Detects an active spinner or turning progress ring: the newest recent
/// post-action change is a small square that changed at the same location at
/// least [`SPINNER_REPEATS`] times in the last second, all after the action.
pub fn is_spinner(view: &View<'_>) -> bool {
    let cutoff = view.now - RECENT_WINDOW_S;
    let mut rev = view
        .frames
        .iter()
        .rev()
        .filter(|f| f.changed && f.changed_rect().is_some() && f.t > cutoff && view.after(f));
    let Some(last) = rev.next() else {
        return false;
    };
    let Some(r) = small_square(last) else {
        return false;
    };
    let mut same = 1;
    for f in rev {
        if small_square(f).is_some_and(|o| {
            rect_inside(o, r, CHURN_MARGIN_PX) || rect_inside(r, o, CHURN_MARGIN_PX)
        }) {
            same += 1;
            if same >= SPINNER_REPEATS {
                return true;
            }
        }
    }
    same >= SPINNER_REPEATS
}

/// Detects a moving accessibility busy or progress indicator: an element with a
/// role in [`BUSY_ROLES`] whose bounds overlap a post-action changed rect from
/// the last second.
///
/// Still indicators (e.g. a static disk usage bar or finished download) do not
/// trigger a wait, and tables older than the newest frame's `seq` are ignored.
/// Note that thin changed rects (like a 3 px tall progress bar) are intentionally
/// NOT filtered as carets here.
pub fn is_busy_table(view: &View<'_>) -> bool {
    let (Some(table), Some(newest)) = (view.table, view.newest()) else {
        return false;
    };
    if table.frame_seq.unwrap_or(newest.seq) < newest.seq {
        return false;
    }
    if !table
        .elements
        .iter()
        .any(|el| is_busy_role(&el.role) && el.bounds.is_valid())
    {
        return false;
    }
    let cutoff = view.now - RECENT_WINDOW_S;
    let moved: Vec<Rect> = view
        .frames
        .iter()
        .filter(|f| f.changed && f.t > cutoff && view.after(f))
        .filter_map(|f| f.changed_rect())
        .collect();
    if moved.is_empty() {
        return false;
    }
    table.elements.iter().any(|el| {
        is_busy_role(&el.role)
            && el.bounds.is_valid()
            && moved.iter().any(|&r| rects_overlap(el.bounds, r))
    })
}

/// Detects a recently opened (or closed) window/sheet: the newest post-action
/// frame reports a different window count than the frame before the step and
/// arrived less than [`OPEN_S`] ago.
pub fn is_window_opened(view: &View<'_>) -> bool {
    let (Some(before), Some(newest)) = (view.frame_before(), view.newest()) else {
        return false;
    };
    if !view.after(newest) {
        return false;
    }
    match (before.meta.windows, newest.meta.windows) {
        (Some(w0), Some(w1)) if w0 != w1 => (view.now - newest.t) < OPEN_S,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Decision & StepPlan (pure, zero-clock, zero-I/O)
// ---------------------------------------------------------------------------

/// Reason returned by [`StepPlan::decide`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionReason {
    Settled,
    Loading,
    Opening,
    OtherActing,
    Unsure(WaitQuestionKind),
}

impl DecisionReason {
    /// Returns the canonical string label matching Freefall's `settle.py`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Settled => "settled",
            Self::Loading => "loading",
            Self::Opening => "opening",
            Self::OtherActing => "other_acting",
            Self::Unsure(WaitQuestionKind::Loading) => "unsure:loading",
            Self::Unsure(WaitQuestionKind::Opening) => "unsure:opening",
            Self::Unsure(WaitQuestionKind::OtherActing) => "unsure:other_acting",
        }
    }

    /// Maps a [`WaitQuestionKind`] to its confident wait reason.
    pub const fn from_question(q: WaitQuestionKind) -> Self {
        match q {
            WaitQuestionKind::Loading => Self::Loading,
            WaitQuestionKind::Opening => Self::Opening,
            WaitQuestionKind::OtherActing => Self::OtherActing,
        }
    }
}

impl fmt::Display for DecisionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Output of a single [`StepPlan::decide`] evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Decision {
    /// `true` when the next step may act; `false` when it should wait.
    pub act: bool,
    /// Why the plan chose to act or wait.
    pub reason: DecisionReason,
    /// When `act` is `false`, session time to look again (or sooner on a new
    /// frame).
    pub wake_at: Option<f64>,
}

/// Pure act-or-wait rules for one step, without any clock or I/O.
#[derive(Debug, Clone)]
pub struct StepPlan {
    pub quiet_s: f64,
    pub threshold: f64,
    pub unsure: f64,
    /// Unsettled questions that have already been granted their single recheck.
    pub rechecked: HashSet<WaitQuestionKind>,
}

impl Default for StepPlan {
    fn default() -> Self {
        Self::new(QUIET_S, WAIT_THRESHOLD, UNSURE)
    }
}

impl StepPlan {
    /// Constructs a new `StepPlan` with explicit timing and probability bounds.
    pub fn new(quiet_s: f64, threshold: f64, unsure: f64) -> Self {
        Self {
            quiet_s,
            threshold,
            unsure,
            rechecked: HashSet::new(),
        }
    }

    /// Returns `None` when the screen is still, otherwise the session time at
    /// which it will count as still.
    pub fn still(&self, view: &View<'_>) -> Option<f64> {
        changing_until(view, self.quiet_s)
    }

    /// Applies the calibrated decision table to `signals` at `view.now`.
    pub fn decide(&mut self, view: &View<'_>, signals: &Signals, recheck_s: f64) -> Decision {
        self.decide_at(view.now, view.newest().map(|f| f.t), signals, recheck_s)
    }

    /// Pure coordinate-free variant of [`StepPlan::decide`] taking `now` and
    /// `newest_frame_t` directly (avoids holding a borrow on [`View`]).
    pub fn decide_at(
        &mut self,
        now: f64,
        newest_frame_t: Option<f64>,
        signals: &Signals,
        recheck_s: f64,
    ) -> Decision {
        for (kind, prob) in signals.items() {
            if let Some(p) = prob
                && p >= self.threshold
            {
                let mut wake = now + recheck_s;
                if kind == WaitQuestionKind::Opening
                    && let Some(nt) = newest_frame_t
                {
                    let open_done = nt + OPEN_S;
                    if open_done > now {
                        wake = wake.min(open_done);
                    }
                }
                return Decision {
                    act: false,
                    reason: DecisionReason::from_question(kind),
                    wake_at: Some(wake),
                };
            }
        }

        for (kind, prob) in signals.items() {
            if let Some(p) = prob
                && p >= self.unsure
                && !self.rechecked.contains(&kind)
            {
                self.rechecked.insert(kind);
                return Decision {
                    act: false,
                    reason: DecisionReason::Unsure(kind),
                    wake_at: Some(now + recheck_s),
                };
            }
        }

        Decision {
            act: true,
            reason: DecisionReason::Settled,
            wake_at: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Judges: WaitJudge, LocalJudge, DecisionJudge
// ---------------------------------------------------------------------------

/// Evaluates a [`View`] to produce settle [`Signals`].
pub trait WaitJudge {
    /// Human-readable judge identifier (e.g. `"local"`, `"decision"`).
    fn name(&self) -> &str;

    /// Maximum interval before rechecking after a `"wait"` on a still screen.
    fn recheck_s(&self) -> f64;

    /// Inspects `view` and returns probability signals for the three questions.
    fn look(&mut self, view: &View<'_>) -> Signals;
}

/// Approach (a): cheap local heuristics only — no model call.
///
/// Signals:
/// - `loading`: moving accessibility busy/progress indicator OR active spinner;
/// - `opening`: window count changed within [`OPEN_S`];
/// - `other_acting`: caller's `view.other_acting` flag.
#[derive(Debug, Clone)]
pub struct LocalJudge {
    pub recheck_s: f64,
}

impl Default for LocalJudge {
    fn default() -> Self {
        Self::new(QUIET_S)
    }
}

impl LocalJudge {
    pub const fn new(recheck_s: f64) -> Self {
        Self { recheck_s }
    }
}

impl WaitJudge for LocalJudge {
    fn name(&self) -> &str {
        "local"
    }

    fn recheck_s(&self) -> f64 {
        self.recheck_s
    }

    fn look(&mut self, view: &View<'_>) -> Signals {
        Signals {
            loading: Some(if is_busy_table(view) || is_spinner(view) {
                1.0
            } else {
                0.0
            }),
            opening: Some(if is_window_opened(view) { 1.0 } else { 0.0 }),
            other_acting: Some(if view.other_acting { 1.0 } else { 0.0 }),
            asks: 0,
            cost_s: 0.0,
        }
    }
}

/// Backend contract used by [`DecisionJudge`] to answer the three wait
/// predicate questions on a single frame.
pub trait WaitDecider {
    /// Evaluates `questions` against `frame` and optional text `context`,
    /// bounded by `budget_s` when present.
    fn decide(
        &mut self,
        questions: &[WaitQuestion],
        context: &str,
        frame: &SettleFrame,
        budget_s: Option<f64>,
    ) -> Result<Vec<PredicateAnswer>, String>;
}

/// Approach (b): single decider request with three predicate questions on the
/// newest frame, cached per frame sequence number.
///
/// - The caller's `view.other_acting` flag always overrides `other_acting` to
///   `1.0` without polluting the cached model answer.
/// - A failed or timed-out request fails closed to `loading = 1.0` and caches
///   that result for the frame so the same frame is never re-queried.
pub struct DecisionJudge<D> {
    decider: D,
    recheck_s: f64,
    context_fn: Box<dyn Fn() -> String>,
    asked: Option<(u64, Signals)>,
}

impl<D: WaitDecider> DecisionJudge<D> {
    /// Creates a `DecisionJudge` with default `recheck_s = QUIET_S` and empty
    /// text context.
    pub fn new(decider: D) -> Self {
        Self {
            decider,
            recheck_s: QUIET_S,
            context_fn: Box::new(String::new),
            asked: None,
        }
    }

    /// Overrides the recheck interval.
    pub fn with_recheck_s(mut self, recheck_s: f64) -> Self {
        self.recheck_s = recheck_s;
        self
    }

    /// Sets a static text context string sent with every decider request.
    pub fn with_context(mut self, context: impl Into<String>) -> Self {
        let ctx = context.into();
        self.context_fn = Box::new(move || ctx.clone());
        self
    }

    /// Sets a dynamic context provider invoked before each decider request.
    pub fn with_context_fn<F>(mut self, f: F) -> Self
    where
        F: Fn() -> String + 'static,
    {
        self.context_fn = Box::new(f);
        self
    }

    /// Seeds cached answers already obtained for `frame_seq` (e.g. alongside
    /// `step_done`) so the frame is not queried a second time.
    pub fn seed(&mut self, frame_seq: u64, answers: &[PredicateAnswer]) {
        self.asked = Some((frame_seq, signals_from_answers(answers)));
    }

    /// Borrows the underlying decider.
    pub fn decider(&self) -> &D {
        &self.decider
    }

    /// Mutably borrows the underlying decider.
    pub fn decider_mut(&mut self) -> &mut D {
        &mut self.decider
    }
}

fn signals_from_answers(answers: &[PredicateAnswer]) -> Signals {
    let mut s = Signals::default();
    for a in answers {
        match WaitQuestionKind::from_predicate_name(&a.name) {
            Some(WaitQuestionKind::Loading) => s.loading = a.probability,
            Some(WaitQuestionKind::Opening) => s.opening = a.probability,
            Some(WaitQuestionKind::OtherActing) => s.other_acting = a.probability,
            None => {}
        }
    }
    s
}

impl<D: WaitDecider> WaitJudge for DecisionJudge<D> {
    fn name(&self) -> &str {
        "decision"
    }

    fn recheck_s(&self) -> f64 {
        self.recheck_s
    }

    fn look(&mut self, view: &View<'_>) -> Signals {
        let Some(frame) = view.newest() else {
            return Signals::default();
        };
        if let Some((seq, cached)) = self.asked
            && seq == frame.seq
        {
            return Signals {
                loading: cached.loading,
                opening: cached.opening,
                other_acting: if view.other_acting {
                    Some(1.0)
                } else {
                    cached.other_acting
                },
                asks: 0,
                cost_s: 0.0,
            };
        }

        let qs = wait_questions();
        let budget = view
            .deadline
            .map(|d| (d - view.now).max(MIN_DECIDER_BUDGET_S));
        let ctx = (self.context_fn)();

        match self.decider.decide(&qs, &ctx, frame, budget) {
            Err(_) => {
                // Unknown is never "no": wait (loading=1.0) for a new frame or
                // the cap; this frame is not asked again.
                let fail_cached = Signals {
                    loading: Some(1.0),
                    ..Signals::default()
                };
                self.asked = Some((frame.seq, fail_cached));
                Signals {
                    loading: Some(1.0),
                    opening: None,
                    other_acting: if view.other_acting { Some(1.0) } else { None },
                    asks: 1,
                    cost_s: 0.0,
                }
            }
            Ok(answers) => {
                let model = signals_from_answers(&answers);
                let cost_s = answers
                    .iter()
                    .map(|a| a.latency_ms)
                    .reduce(f64::max)
                    .unwrap_or(0.0)
                    / 1000.0;
                self.asked = Some((frame.seq, model));
                Signals {
                    loading: model.loading,
                    opening: model.opening,
                    other_acting: if view.other_acting {
                        Some(1.0)
                    } else {
                        model.other_acting
                    },
                    asks: 1,
                    cost_s,
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rule Builders & Early-End Predicates
// ---------------------------------------------------------------------------

/// Configuration governing one step's wait phase.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WaitRule {
    /// Maximum seconds to wait for the first changed frame reaction.
    pub react_s: f64,
    /// Hard upper bound (seconds from start) for the entire wait step.
    pub cap_s: f64,
    /// When `true` and no reaction arrives within `react_s`, ends with
    /// [`StepEndReason::NoChange`] without consulting the judge.
    pub need_reaction: bool,
    /// When `true`, the first reaction frame is judged immediately without
    /// waiting `quiet_s` first; once any judge says wait, the screen must also
    /// become still.
    pub trust_first: bool,
    /// Minimum distinct post-action real changes required before a still screen
    /// may end the wait early.
    pub min_changes: usize,
    /// Optional per-step override for `quiet_s`.
    pub quiet_s: Option<f64>,
}

impl Default for WaitRule {
    fn default() -> Self {
        Self {
            react_s: 1.5,
            cap_s: 1.5 + SETTLE_EXTRA_S,
            need_reaction: true,
            trust_first: false,
            min_changes: 1,
            quiet_s: None,
        }
    }
}

/// Wait rule after executing a turn (mirrors Freefall `settle_rule`).
pub const fn settle_rule(react_s: f64) -> WaitRule {
    WaitRule {
        react_s,
        cap_s: react_s + SETTLE_EXTRA_S,
        need_reaction: true,
        trust_first: true,
        min_changes: 1,
        quiet_s: None,
    }
}

/// Wait rule when an early readiness check says the screen is not ready yet
/// (mirrors Freefall `early_wait_rule`).
pub const fn early_wait_rule() -> WaitRule {
    WaitRule {
        react_s: 0.0,
        cap_s: SETTLE_EXTRA_S + QUIET_S,
        need_reaction: false,
        trust_first: false,
        min_changes: 0,
        quiet_s: None,
    }
}

/// Wait rule for a planner's `wait MS` line (mirrors Freefall `wait_line_rule`):
/// bounded by `cap_s`, ending early only after 2 real changes and a quiet span
/// of `max(QUIET_S, min(WAIT_LINE_QUIET_S, cap_s / 4))`.
pub fn wait_line_rule(cap_s: f64) -> WaitRule {
    let quiet = QUIET_S.max(WAIT_LINE_QUIET_S.min(cap_s / 4.0));
    WaitRule {
        react_s: cap_s,
        cap_s,
        need_reaction: false,
        trust_first: false,
        min_changes: 2,
        quiet_s: Some(quiet),
    }
}

/// Returns `true` if a `wait MS` line may end early given the trailing command
/// verbs after it.
///
/// - `None` (reply still streaming; following lines unknown) -> `false`.
/// - `Some(&[])` (wait is the final line; next turn plans on it) -> `false`.
/// - `Some(verbs)` -> `true` iff every verb is in [`EARLY_END_OK`].
pub fn may_end_early(after_verbs: Option<&[&str]>) -> bool {
    let Some(verbs) = after_verbs else {
        return false;
    };
    !verbs.is_empty() && verbs.iter().all(|v| EARLY_END_OK.contains(v))
}

/// SkyStrike [`ActionCommand`] counterpart to [`may_end_early`].
///
/// Permits early end only when the trailing commands are known, non-empty, and
/// consist solely of element-verified or non-input commands (never raw pixel
/// clicks, pointer moves/drags/scrolls, typing, or key presses).
pub fn may_end_early_commands(after: Option<&[ActionCommand]>) -> bool {
    let Some(cmds) = after else {
        return false;
    };
    if cmds.is_empty() {
        return false;
    }
    cmds.iter().all(|cmd| {
        matches!(
            cmd,
            ActionCommand::ClickElement { .. }
                | ActionCommand::TypeElement { .. }
                | ActionCommand::InvokeElement { .. }
                | ActionCommand::Say { .. }
                | ActionCommand::AskUser { .. }
                | ActionCommand::Done { .. }
                | ActionCommand::Wait { .. }
        )
    })
}

// ---------------------------------------------------------------------------
// Wait Log, Terminal Result & Sans-I/O Settle State Machine
// ---------------------------------------------------------------------------

/// Individual wait reason recorded in [`StepWait::waits`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitLogEntry {
    Reaction,
    Changing,
    Loading,
    Opening,
    OtherActing,
    Unsure(WaitQuestionKind),
}

impl WaitLogEntry {
    /// Returns the canonical string label matching Freefall's `settle.py`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reaction => "reaction",
            Self::Changing => "changing",
            Self::Loading => "loading",
            Self::Opening => "opening",
            Self::OtherActing => "other_acting",
            Self::Unsure(WaitQuestionKind::Loading) => "unsure:loading",
            Self::Unsure(WaitQuestionKind::Opening) => "unsure:opening",
            Self::Unsure(WaitQuestionKind::OtherActing) => "unsure:other_acting",
        }
    }

    /// Converts a non-`Settled` [`DecisionReason`] into a [`WaitLogEntry`].
    pub const fn from_decision_reason(reason: DecisionReason) -> Option<Self> {
        match reason {
            DecisionReason::Settled => None,
            DecisionReason::Loading => Some(Self::Loading),
            DecisionReason::Opening => Some(Self::Opening),
            DecisionReason::OtherActing => Some(Self::OtherActing),
            DecisionReason::Unsure(q) => Some(Self::Unsure(q)),
        }
    }
}

impl fmt::Display for WaitLogEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Terminal outcome of one step's settle wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepEndReason {
    Settled,
    NoChange,
    Cap,
    Stopped,
}

impl StepEndReason {
    /// Returns the canonical string label matching Freefall's `settle.py`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Settled => "settled",
            Self::NoChange => "no_change",
            Self::Cap => "cap",
            Self::Stopped => "stopped",
        }
    }
}

impl fmt::Display for StepEndReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Summary of how one step's wait ended.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepWait {
    /// Total elapsed session time spent waiting (seconds).
    pub waited_s: f64,
    /// Why the wait ended.
    pub reason: StepEndReason,
    /// First post-action changed frame observed during the reaction window.
    pub changed: Option<SettleFrame>,
    /// Number of times `judge.look` was invoked.
    pub looks: usize,
    /// Total decider requests made across all looks.
    pub asks: usize,
    /// Ordered sequence of wait reasons encountered before ending.
    pub waits: Vec<WaitLogEntry>,
}

impl StepWait {
    /// Creates an empty [`StepWait`] with the given terminal reason.
    pub const fn new(reason: StepEndReason) -> Self {
        Self {
            waited_s: 0.0,
            reason,
            changed: None,
            looks: 0,
            asks: 0,
            waits: Vec::new(),
        }
    }
}

/// Action requested by [`SettleMachine::poll`].
#[derive(Debug, Clone, PartialEq)]
pub enum SettlePoll {
    /// Wait for the first post-action changed frame up to `timeout_s` (bounded
    /// by stop checks every `poll_interval_s`), then call
    /// [`SettleMachine::finish_reaction`].
    WaitReaction {
        since: f64,
        timeout_s: f64,
        client_t: Option<f64>,
        poll_interval_s: f64,
    },
    /// Wait until a frame newer than `after_seq` arrives, a stop is signaled,
    /// or session clock reaches `wake_at`.
    WaitUntil {
        wake_at: f64,
        after_seq: u64,
        poll_interval_s: f64,
    },
    /// The screen is eligible for judgment: construct a [`View`] via
    /// [`SettleMachine::view`], query the judge, and feed the result into
    /// [`SettleMachine::apply_signals`].
    NeedJudge { deadline: f64 },
    /// The wait has terminated with a final [`StepWait`].
    Done(StepWait),
}

/// Result of feeding judge signals into [`SettleMachine::apply_signals`].
#[derive(Debug, Clone, PartialEq)]
pub enum SettleStep {
    /// The judge approved acting; the wait is finished.
    Act(StepWait),
    /// The judge requested waiting until `wake_at` (or an earlier frame/stop).
    Wait { wake_at: f64, poll_interval_s: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MachinePhase {
    AwaitingReaction,
    CheckNoReaction,
    Settling,
    Finished(StepEndReason),
}

/// Pure, sans-I/O state machine implementing the full `ActOrWait.wait` loop.
///
/// Async callers (e.g. `tokio`) and synchronous/virtual drivers alike can step
/// this machine without duplicating any settle rules, baseline capture,
/// deduplication, `trust_first`, or `min_changes` logic.
#[derive(Debug, Clone)]
pub struct SettleMachine {
    since: f64,
    t0: f64,
    deadline: f64,
    client_t: Option<f64>,
    rule: WaitRule,
    baseline: SettleBaseline,
    plan: StepPlan,
    phase: MachinePhase,
    first: bool,
    changed: Option<SettleFrame>,
    looks: usize,
    asks: usize,
    waits: Vec<WaitLogEntry>,
}

impl SettleMachine {
    /// Initializes a settle state machine at `t0`, freezing the pre-action
    /// baseline from `initial_frames`.
    pub fn new(
        since: f64,
        t0: f64,
        initial_frames: &[SettleFrame],
        rule: WaitRule,
        default_quiet_s: f64,
        threshold: f64,
        client_t: Option<f64>,
    ) -> Self {
        let quiet = rule.quiet_s.unwrap_or(default_quiet_s);
        let baseline = SettleBaseline::capture(initial_frames, since, client_t);
        let react = rule.react_s.min(rule.cap_s);
        let phase = if react > 0.0 {
            MachinePhase::AwaitingReaction
        } else if rule.need_reaction {
            MachinePhase::CheckNoReaction
        } else {
            MachinePhase::Settling
        };
        Self {
            since,
            t0,
            deadline: t0 + rule.cap_s,
            client_t,
            rule,
            baseline,
            plan: StepPlan::new(quiet, threshold, UNSURE),
            phase,
            first: false,
            changed: None,
            looks: 0,
            asks: 0,
            waits: Vec::new(),
        }
    }

    /// Hard deadline (session clock seconds) for this step.
    pub const fn deadline(&self) -> f64 {
        self.deadline
    }

    /// Frozen pre-action baseline captured when this machine started.
    pub fn baseline(&self) -> &SettleBaseline {
        &self.baseline
    }

    /// Builds a [`View`] bound to this machine's frozen baseline, deadline,
    /// `since`, and `client_t`.
    pub fn view<'a>(
        &'a self,
        now: f64,
        frames: &'a [SettleFrame],
        table: Option<&'a ElementTable>,
        other_acting: bool,
    ) -> View<'a> {
        View {
            since: self.since,
            now,
            frames,
            table,
            other_acting,
            churn: Some(&self.baseline.churn),
            before: self.baseline.before.as_ref(),
            deadline: Some(self.deadline),
            client_t: self.client_t,
        }
    }

    fn finish(&mut self, now: f64, reason: StepEndReason) -> StepWait {
        self.phase = MachinePhase::Finished(reason);
        StepWait {
            waited_s: now - self.t0,
            reason,
            changed: self.changed.clone(),
            looks: self.looks,
            asks: self.asks,
            waits: self.waits.clone(),
        }
    }

    /// Completes the reaction phase after waiting for a first changed frame.
    ///
    /// Returns `Some(StepWait)` if the wait terminated immediately (`Stopped`
    /// or `NoChange`), or `None` when the machine transitioned to the settling
    /// loop.
    pub fn finish_reaction(
        &mut self,
        now: f64,
        changed: Option<SettleFrame>,
        stopped: bool,
    ) -> Option<StepWait> {
        self.changed = changed;
        if stopped {
            return Some(self.finish(now, StepEndReason::Stopped));
        }
        if self.changed.is_none() && self.rule.need_reaction {
            return Some(self.finish(now, StepEndReason::NoChange));
        }
        self.first = self.rule.trust_first && self.changed.is_some();
        self.phase = MachinePhase::Settling;
        None
    }

    /// Advances the state machine one step given the current session time,
    /// latest ring frames, and stop flag.
    pub fn poll(&mut self, now: f64, frames: &[SettleFrame], stopped: bool) -> SettlePoll {
        match self.phase {
            MachinePhase::Finished(reason) => SettlePoll::Done(self.finish(now, reason)),
            MachinePhase::CheckNoReaction => {
                let reason = if stopped {
                    StepEndReason::Stopped
                } else {
                    StepEndReason::NoChange
                };
                SettlePoll::Done(self.finish(now, reason))
            }
            MachinePhase::AwaitingReaction => {
                if stopped {
                    return SettlePoll::Done(self.finish(now, StepEndReason::Stopped));
                }
                let react = self.rule.react_s.min(self.rule.cap_s);
                SettlePoll::WaitReaction {
                    since: self.since,
                    timeout_s: react,
                    client_t: self.client_t,
                    poll_interval_s: STOP_POLL_S,
                }
            }
            MachinePhase::Settling => {
                if stopped {
                    return SettlePoll::Done(self.finish(now, StepEndReason::Stopped));
                }
                if now >= self.deadline {
                    return SettlePoll::Done(self.finish(now, StepEndReason::Cap));
                }

                let (change_count, still_at) = {
                    let view = self.view(now, frames, None, false);
                    let changes = real_changes(&view);
                    let mut count = changes.len();
                    if let Some(ref ch) = self.changed
                        && !changes.contains(&ch)
                    {
                        count += 1;
                    }
                    let still_at = if count >= self.rule.min_changes && !self.first {
                        changes
                            .last()
                            .map(|last| last.t + self.plan.quiet_s)
                            .filter(|&still_at| still_at > now)
                    } else {
                        None
                    };
                    (count, still_at)
                };

                let after_seq = frames.last().map_or(0, |f| f.seq);

                if change_count < self.rule.min_changes {
                    if self.waits.last() != Some(&WaitLogEntry::Reaction) {
                        self.waits.push(WaitLogEntry::Reaction);
                    }
                    return SettlePoll::WaitUntil {
                        wake_at: self.deadline,
                        after_seq,
                        poll_interval_s: STOP_POLL_S,
                    };
                }

                if let Some(still_at) = still_at {
                    if self.waits.last() != Some(&WaitLogEntry::Changing) {
                        self.waits.push(WaitLogEntry::Changing);
                    }
                    return SettlePoll::WaitUntil {
                        wake_at: still_at.min(self.deadline),
                        after_seq,
                        poll_interval_s: STOP_POLL_S,
                    };
                }

                SettlePoll::NeedJudge {
                    deadline: self.deadline,
                }
            }
        }
    }

    /// Applies the [`Signals`] produced by a judge for a view taken at
    /// `view_now` whose newest frame had timestamp `newest_frame_t`.
    ///
    /// `now_after_look` is read after the judge completes (so any decider
    /// latency is accounted for in `StepWait::waited_s`).
    pub fn apply_signals(
        &mut self,
        view_now: f64,
        newest_frame_t: Option<f64>,
        signals: Signals,
        recheck_s: f64,
        now_after_look: f64,
    ) -> SettleStep {
        self.looks += 1;
        self.asks += signals.asks;
        let decision = self
            .plan
            .decide_at(view_now, newest_frame_t, &signals, recheck_s);
        if decision.act {
            return SettleStep::Act(self.finish(now_after_look, StepEndReason::Settled));
        }
        self.first = false;
        if let Some(entry) = WaitLogEntry::from_decision_reason(decision.reason) {
            self.waits.push(entry);
        }
        let wake_at = decision.wake_at.unwrap_or(self.deadline).min(self.deadline);
        SettleStep::Wait {
            wake_at,
            poll_interval_s: STOP_POLL_S,
        }
    }
}

// ---------------------------------------------------------------------------
// Driver Traits & ActOrWait
// ---------------------------------------------------------------------------

/// Session clock abstraction for [`ActOrWait`].
pub trait SettleClock {
    /// Current session time in seconds.
    fn now(&self) -> f64;
}

/// Frame ring operations required by [`ActOrWait`].
pub trait FrameRingAccess {
    /// Returns up to the latest `n` frames, oldest first.
    fn latest(&self, n: usize) -> Vec<SettleFrame>;

    /// Current highest sequence number in the ring (`0` when empty).
    fn seq(&self) -> u64;

    /// Waits up to `timeout_s` for the first changed frame showing the screen
    /// after `(since, client_t)`, returning `None` on timeout or stop.
    fn wait_change_after(
        &mut self,
        since: f64,
        timeout_s: f64,
        client_t: Option<f64>,
        stopped: &dyn Fn() -> bool,
    ) -> Option<SettleFrame>;

    /// Waits until a frame with `seq > after_seq` arrives, `stopped()` becomes
    /// `true`, or session time reaches `min(at, deadline)`.
    fn wait_next_frame_or(
        &mut self,
        after_seq: u64,
        at: f64,
        deadline: f64,
        stopped: &dyn Fn() -> bool,
    );
}

/// Optional callback returning an element table for a settle frame.
pub type FrameTableFn = Box<dyn Fn(&SettleFrame) -> Option<ElementTable>>;

/// Event-driven step wait driver wrapping [`SettleMachine`] over a frame ring,
/// judge, and clock (mirrors Freefall's `ActOrWait`).
pub struct ActOrWait<R, J, C> {
    pub ring: R,
    pub judge: J,
    pub clock: C,
    pub stopped: Box<dyn Fn() -> bool>,
    pub table: FrameTableFn,
    pub other_acting: Box<dyn Fn() -> bool>,
    pub quiet_s: f64,
    pub threshold: f64,
}

impl<R, J, C> ActOrWait<R, J, C>
where
    R: FrameRingAccess,
    J: WaitJudge,
    C: SettleClock,
{
    /// Constructs a new `ActOrWait` driver with default `QUIET_S` and
    /// `WAIT_THRESHOLD` and no-op callbacks.
    pub fn new(ring: R, judge: J, clock: C) -> Self {
        Self {
            ring,
            judge,
            clock,
            stopped: Box::new(|| false),
            table: Box::new(|_| None),
            other_acting: Box::new(|| false),
            quiet_s: QUIET_S,
            threshold: WAIT_THRESHOLD,
        }
    }

    pub fn with_stopped<F>(mut self, f: F) -> Self
    where
        F: Fn() -> bool + 'static,
    {
        self.stopped = Box::new(f);
        self
    }

    pub fn with_table<F>(mut self, f: F) -> Self
    where
        F: Fn(&SettleFrame) -> Option<ElementTable> + 'static,
    {
        self.table = Box::new(f);
        self
    }

    pub fn with_other_acting<F>(mut self, f: F) -> Self
    where
        F: Fn() -> bool + 'static,
    {
        self.other_acting = Box::new(f);
        self
    }

    pub fn with_quiet_s(mut self, quiet_s: f64) -> Self {
        self.quiet_s = quiet_s;
        self
    }

    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = threshold;
        self
    }

    /// Runs one step's wait according to `rule` starting from the action posted
    /// at session time `since` (and optional client clock `client_t`).
    pub fn wait(&mut self, since: f64, rule: WaitRule, client_t: Option<f64>) -> StepWait {
        let t0 = self.clock.now();
        let initial_frames = self.ring.latest(1 << 16);
        let mut machine = SettleMachine::new(
            since,
            t0,
            &initial_frames,
            rule,
            self.quiet_s,
            self.threshold,
            client_t,
        );

        loop {
            let now = self.clock.now();
            let frames = self.ring.latest(1 << 16);
            match machine.poll(now, &frames, (self.stopped)()) {
                SettlePoll::Done(done) => return done,
                SettlePoll::WaitReaction {
                    since,
                    timeout_s,
                    client_t,
                    ..
                } => {
                    let changed = self.ring.wait_change_after(
                        since,
                        timeout_s,
                        client_t,
                        self.stopped.as_ref(),
                    );
                    if let Some(done) =
                        machine.finish_reaction(self.clock.now(), changed, (self.stopped)())
                    {
                        return done;
                    }
                }
                SettlePoll::WaitUntil { wake_at, .. } => {
                    let seq = self.ring.seq();
                    self.ring.wait_next_frame_or(
                        seq,
                        wake_at,
                        machine.deadline(),
                        self.stopped.as_ref(),
                    );
                }
                SettlePoll::NeedJudge { .. } => {
                    let table = frames.last().and_then(|f| (self.table)(f));
                    let other_acting = (self.other_acting)();
                    let newest_t = frames.last().map(|f| f.t);
                    let signals = {
                        let view = machine.view(now, &frames, table.as_ref(), other_acting);
                        self.judge.look(&view)
                    };
                    let recheck_s = self.judge.recheck_s();
                    let now_after = self.clock.now();
                    match machine.apply_signals(now, newest_t, signals, recheck_s, now_after) {
                        SettleStep::Act(done) => return done,
                        SettleStep::Wait { wake_at, .. } => {
                            let seq = self.ring.seq();
                            self.ring.wait_next_frame_or(
                                seq,
                                wake_at,
                                machine.deadline(),
                                self.stopped.as_ref(),
                            );
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic Virtual Clock & Ring (for tests and offline benchmarks)
// ---------------------------------------------------------------------------

/// Deterministic virtual session clock shared by [`VirtualRing`] and
/// [`ActOrWait`] in tests and offline timeline benchmarks.
#[derive(Debug, Clone)]
pub struct VirtualClock {
    t: Arc<Mutex<f64>>,
}

impl Default for VirtualClock {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl VirtualClock {
    /// Creates a new virtual clock initialized to `start_t` seconds.
    pub fn new(start_t: f64) -> Self {
        Self {
            t: Arc::new(Mutex::new(start_t)),
        }
    }

    /// Sets the virtual clock to `t`.
    pub fn set(&self, t: f64) {
        *self.t.lock().expect("virtual clock lock poisoned") = t;
    }

    /// Advances the virtual clock to at least `t`.
    pub fn advance_to(&self, t: f64) {
        let mut guard = self.t.lock().expect("virtual clock lock poisoned");
        if t > *guard {
            *guard = t;
        }
    }

    /// Advances the virtual clock by `dt` seconds.
    pub fn advance_by(&self, dt: f64) {
        let mut guard = self.t.lock().expect("virtual clock lock poisoned");
        *guard += dt;
    }
}

impl SettleClock for VirtualClock {
    fn now(&self) -> f64 {
        *self.t.lock().expect("virtual clock lock poisoned")
    }
}

/// Virtual frame ring replaying a fixed timeline of frames on a
/// [`VirtualClock`] (mirrors Freefall `scripts/bench_wait.py:VirtualRing`).
#[derive(Debug, Clone)]
pub struct VirtualRing {
    timeline: Vec<SettleFrame>,
    clock: VirtualClock,
    size: usize,
}

impl VirtualRing {
    /// Creates a virtual ring with capacity `size` (Freefall default is `8`).
    ///
    /// Frames are sorted by `t` and assigned monotonic `1..=N` sequence numbers
    /// whenever their `seq` is `0`.
    pub fn new(mut timeline: Vec<SettleFrame>, clock: VirtualClock, size: usize) -> Self {
        timeline.sort_by(|a, b| a.t.total_cmp(&b.t));
        for (i, f) in timeline.iter_mut().enumerate() {
            if f.seq == 0 {
                f.seq = (i + 1) as u64;
            }
        }
        Self {
            timeline,
            clock,
            size,
        }
    }

    fn visible(&self) -> Vec<SettleFrame> {
        let now = self.clock.now();
        let end = self.timeline.partition_point(|f| f.t <= now + 1e-9);
        let start = end.saturating_sub(self.size);
        self.timeline[start..end].to_vec()
    }

    fn wait_until<P>(&mut self, predicate: P, end: f64) -> Option<SettleFrame>
    where
        P: Fn(&SettleFrame) -> bool,
    {
        loop {
            for f in self.visible() {
                if predicate(&f) {
                    return Some(f);
                }
            }
            let now = self.clock.now();
            let next_t = self
                .timeline
                .iter()
                .map(|f| f.t)
                .find(|&ft| ft > now + 1e-9);
            match next_t {
                Some(nt) if nt <= end => self.clock.set(nt),
                _ => {
                    self.clock.advance_to(end);
                    return None;
                }
            }
        }
    }
}

impl FrameRingAccess for VirtualRing {
    fn latest(&self, n: usize) -> Vec<SettleFrame> {
        if n == 0 || self.size == 0 {
            return Vec::new();
        }
        let now = self.clock.now();
        let end = self.timeline.partition_point(|f| f.t <= now + 1e-9);
        let keep = self.size.min(n);
        let start = end.saturating_sub(keep);
        self.timeline[start..end].to_vec()
    }

    fn seq(&self) -> u64 {
        let now = self.clock.now();
        let end = self.timeline.partition_point(|f| f.t <= now + 1e-9);
        if end == 0 || self.size == 0 {
            0
        } else {
            self.timeline[end - 1].seq
        }
    }

    fn wait_change_after(
        &mut self,
        since: f64,
        timeout_s: f64,
        client_t: Option<f64>,
        stopped: &dyn Fn() -> bool,
    ) -> Option<SettleFrame> {
        let end = self.clock.now() + timeout_s;
        loop {
            if stopped() {
                return None;
            }
            let now = self.clock.now();
            if now >= end {
                return None;
            }
            let step_end = (now + STOP_POLL_S).min(end);
            if let Some(f) = self.wait_until(
                |f| (f.changed && shows_after(f, since, client_t)) || stopped(),
                step_end,
            ) {
                if stopped() {
                    return None;
                }
                return Some(f);
            }
        }
    }

    fn wait_next_frame_or(
        &mut self,
        after_seq: u64,
        at: f64,
        deadline: f64,
        stopped: &dyn Fn() -> bool,
    ) {
        let end = at.min(deadline);
        loop {
            if stopped() {
                return;
            }
            let now = self.clock.now();
            if now >= end {
                return;
            }
            let step_end = (now + STOP_POLL_S).min(end);
            if self
                .wait_until(|f| f.seq > after_seq || stopped(), step_end)
                .is_some()
            {
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MouseButton;
    use std::sync::atomic::{AtomicBool, Ordering};

    const W: u32 = 1280;
    const H: u32 = 800;

    fn approx_eq(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    fn fr(t: f64, rect: Option<[f64; 4]>, windows: Option<usize>, changed: bool) -> SettleFrame {
        let changed_rect = match rect {
            Some([x, y, w, h]) => ChangedRect::Area(Rect::new(x, y, w, h)),
            None => ChangedRect::Unknown,
        };
        SettleFrame::new(0, W, H, t, changed, changed_rect, windows)
    }

    fn fr_empty(t: f64, changed: bool) -> SettleFrame {
        SettleFrame::new(0, W, H, t, changed, ChangedRect::Empty, Some(1))
    }

    struct AlwaysJudge {
        signals: Signals,
        recheck_s: f64,
        looks: usize,
    }

    impl AlwaysJudge {
        fn new(loading: Option<f64>, opening: Option<f64>, other_acting: Option<f64>) -> Self {
            Self {
                signals: Signals {
                    loading,
                    opening,
                    other_acting,
                    asks: 0,
                    cost_s: 0.0,
                },
                recheck_s: 0.3,
                looks: 0,
            }
        }
    }

    impl WaitJudge for AlwaysJudge {
        fn name(&self) -> &str {
            "always"
        }

        fn recheck_s(&self) -> f64 {
            self.recheck_s
        }

        fn look(&mut self, _view: &View<'_>) -> Signals {
            self.looks += 1;
            self.signals
        }
    }

    struct FakeDecider {
        answers: Vec<(String, f64)>,
        calls: Vec<(Vec<String>, u64, String, Option<f64>)>,
        latency_ms: f64,
        fail: bool,
        clock: Option<VirtualClock>,
        delay_s: f64,
    }

    impl FakeDecider {
        fn new(answers: &[(&str, f64)]) -> Self {
            Self {
                answers: answers.iter().map(|&(k, v)| (k.to_string(), v)).collect(),
                calls: Vec::new(),
                latency_ms: 0.0,
                fail: false,
                clock: None,
                delay_s: 0.0,
            }
        }
    }

    impl WaitDecider for FakeDecider {
        fn decide(
            &mut self,
            questions: &[WaitQuestion],
            context: &str,
            frame: &SettleFrame,
            budget_s: Option<f64>,
        ) -> Result<Vec<PredicateAnswer>, String> {
            self.calls.push((
                questions.iter().map(|q| q.name.to_string()).collect(),
                frame.seq,
                context.to_string(),
                budget_s,
            ));
            if let Some(ref clock) = self.clock
                && self.delay_s > 0.0
            {
                let spent = budget_s.map_or(self.delay_s, |b| self.delay_s.min(b));
                clock.advance_by(spent);
                if let Some(b) = budget_s
                    && self.delay_s > b
                {
                    return Err("decider timeout".to_string());
                }
            }
            if self.fail {
                return Err("decider down".to_string());
            }
            Ok(questions
                .iter()
                .map(|q| {
                    let p = self
                        .answers
                        .iter()
                        .find(|(k, _)| k == q.name)
                        .map(|(_, v)| *v);
                    PredicateAnswer::new(q.name, p).with_latency_ms(self.latency_ms)
                })
                .collect())
        }
    }

    fn run_virtual<J: WaitJudge>(
        frames: Vec<SettleFrame>,
        judge: J,
        rule: WaitRule,
    ) -> (f64, StepWait) {
        let clock = VirtualClock::new(0.0);
        let ring = VirtualRing::new(frames, clock.clone(), 8);
        let mut aow = ActOrWait::new(ring, judge, clock.clone());
        let out = aow.wait(0.0, rule, None);
        (clock.now(), out)
    }

    // --- Decision table tests ---

    #[test]
    fn wait_at_or_above_threshold_act_below_it() {
        let frames = [fr(0.5, Some([0.0, 0.0, 100.0, 100.0]), Some(1), true)];
        let view = View::new(0.0, 1.0, &frames);

        let d1 = StepPlan::default().decide(
            &view,
            &Signals {
                loading: Some(0.7),
                ..Default::default()
            },
            0.3,
        );
        assert!(!d1.act);
        assert_eq!(d1.reason, DecisionReason::Loading);

        let d2 = StepPlan::default().decide(
            &view,
            &Signals {
                opening: Some(0.95),
                ..Default::default()
            },
            0.3,
        );
        assert!(!d2.act);
        assert_eq!(d2.reason, DecisionReason::Opening);

        let d3 = StepPlan::default().decide(
            &view,
            &Signals {
                other_acting: Some(1.0),
                ..Default::default()
            },
            0.3,
        );
        assert!(!d3.act);
        assert_eq!(d3.reason, DecisionReason::OtherActing);

        let d4 = StepPlan::default().decide(
            &view,
            &Signals {
                loading: Some(0.1),
                opening: Some(0.2),
                other_acting: Some(0.0),
                ..Default::default()
            },
            0.3,
        );
        assert!(d4.act);
        assert_eq!(d4.reason, DecisionReason::Settled);

        // Nothing known => nothing in progress => act.
        let d5 = StepPlan::default().decide(&view, &Signals::default(), 0.3);
        assert!(d5.act);
    }

    #[test]
    fn unsettled_answer_gets_one_recheck_then_acts() {
        let view = View::new(0.0, 1.0, &[]);
        let mut plan = StepPlan::default();
        let unsure = Signals {
            loading: Some(0.5),
            ..Default::default()
        };

        let first = plan.decide(&view, &unsure, 0.3);
        assert!(!first.act);
        assert_eq!(first.reason.as_str(), "unsure:loading");
        assert!(approx_eq(first.wake_at.unwrap(), 1.3));

        let second = plan.decide(&view, &unsure, 0.3);
        assert!(second.act);
        assert_eq!(second.reason, DecisionReason::Settled);

        // A sure wait never turns into an act, however often it is asked.
        let sure = Signals {
            loading: Some(0.9),
            ..Default::default()
        };
        for _ in 0..5 {
            assert!(!plan.decide(&view, &sure, 0.3).act);
        }
    }

    #[test]
    fn opening_wake_clamps_to_open_s_only_when_in_future() {
        // Fresh frame at t=0.9, now=1.0 -> newest.t + 0.35 = 1.25 < 1.0 + 0.3 = 1.3.
        let fresh = [fr(0.9, Some([0.0, 0.0, 200.0, 200.0]), Some(2), true)];
        let d_fresh = StepPlan::default().decide(
            &View::new(0.0, 1.0, &fresh),
            &Signals {
                opening: Some(0.9),
                ..Default::default()
            },
            0.3,
        );
        assert!(!d_fresh.act);
        assert!(approx_eq(d_fresh.wake_at.unwrap(), 1.25));

        // Old frame at t=0.2, now=1.0 -> newest.t + 0.35 = 0.55 <= now, so wake stays 1.3.
        let old = [fr(0.2, Some([0.0, 0.0, 200.0, 200.0]), Some(2), true)];
        let d_old = StepPlan::default().decide(
            &View::new(0.0, 1.0, &old),
            &Signals {
                opening: Some(0.9),
                ..Default::default()
            },
            0.3,
        );
        assert!(!d_old.act);
        assert!(approx_eq(d_old.wake_at.unwrap(), 1.3));
    }

    // --- Frame-diff, caret, churn & heartbeat tests ---

    #[test]
    fn caret_and_video_churn_are_not_screen_moving() {
        let video = Some([100.0, 100.0, 640.0, 360.0]);
        let frames = vec![
            fr(-1.0, video, Some(1), true),
            fr(-0.5, video, Some(1), true),
            fr(0.2, video, Some(1), true),
            fr(0.4, Some([310.0, 306.0, 2.0, 18.0]), Some(1), true),
        ];
        assert!(real_changes(&View::new(0.0, 0.5, &frames)).is_empty());

        let mut moved = frames.clone();
        moved.push(fr(0.45, Some([900.0, 500.0, 200.0, 60.0]), Some(1), true));
        let ts: Vec<f64> = real_changes(&View::new(0.0, 0.5, &moved))
            .iter()
            .map(|f| f.t)
            .collect();
        assert_eq!(ts, vec![0.45]);

        // One earlier change is the previous action's reaction, not churn.
        let once = vec![
            fr(-0.5, Some([100.0, 100.0, 300.0, 300.0]), Some(1), true),
            fr(0.2, Some([120.0, 120.0, 100.0, 100.0]), Some(1), true),
        ];
        assert_eq!(real_changes(&View::new(0.0, 0.3, &once)).len(), 1);
    }

    #[test]
    fn large_pre_action_area_is_not_classified_as_churn() {
        // 1000 * 600 = 600_000 >= 0.5 * 1280 * 800 (512_000) -> not churn.
        let big = Some([0.0, 0.0, 1000.0, 600.0]);
        let frames = vec![
            fr(-1.0, big, Some(1), true),
            fr(-0.5, big, Some(1), true),
            fr(0.2, big, Some(1), true),
        ];
        assert!(churn_areas(&frames, 0.0, None).is_empty());
        assert_eq!(real_changes(&View::new(0.0, 0.3, &frames)).len(), 1);
    }

    #[test]
    fn heartbeat_with_new_pixels_counts_as_change() {
        let frames = vec![fr_empty(-0.25, false), fr_empty(0.25, true)];
        let ts: Vec<f64> = real_changes(&View::new(0.0, 0.3, &frames))
            .iter()
            .map(|f| f.t)
            .collect();
        assert_eq!(ts, vec![0.25]);

        let unchanged = vec![fr_empty(0.25, false)];
        assert!(real_changes(&View::new(0.0, 0.3, &unchanged)).is_empty());
    }

    #[test]
    fn shows_after_honors_client_clock_captured_and_envelope_ts() {
        // Frame arrived before session ack (t < since), but captured > client_t.
        let mut early_arrival = fr(0.9, None, Some(1), true);
        early_arrival.meta.captured = Some(10.5);
        assert!(shows_after(&early_arrival, 1.0, Some(10.0)));

        // Frame arrived after session ack (t > since), but captured <= client_t.
        let mut late_old = fr(1.5, None, Some(1), true);
        late_old.meta.captured = Some(9.8);
        assert!(!shows_after(&late_old, 1.0, Some(10.0)));

        // No captured yet, envelope client_ts strictly before client_t -> false.
        let mut early_env = fr(1.5, None, Some(1), true);
        early_env.meta.client_ts = Some(9.9);
        assert!(!shows_after(&early_env, 1.0, Some(10.0)));

        // Coarse-clock tie (client_ts == client_t) falls back to session t > since.
        let mut tie_env = fr(1.5, None, Some(1), true);
        tie_env.meta.client_ts = Some(10.0);
        assert!(shows_after(&tie_env, 1.0, Some(10.0)));
    }

    // --- LocalJudge tests ---

    #[test]
    fn local_judge_detects_busy_roles_spinners_windows_and_other_agents() {
        let mut judge = LocalJudge::default();
        let spin = Some([620.0, 380.0, 40.0, 40.0]);

        let quiet_frames = vec![
            fr(-0.25, None, Some(1), true),
            fr(0.25, Some([400.0, 300.0, 120.0, 40.0]), Some(1), true),
        ];
        let s_quiet = judge.look(&View::new(0.0, 1.0, &quiet_frames));
        assert_eq!(
            s_quiet.items_str(),
            [
                ("loading", Some(0.0)),
                ("opening", Some(0.0)),
                ("other_acting", Some(0.0)),
            ]
        );

        let spin_frames = vec![
            fr(-0.25, None, Some(1), true),
            fr(0.25, spin, Some(1), true),
            fr(0.5, spin, Some(1), true),
            fr(0.75, spin, Some(1), true),
        ];
        assert_eq!(
            judge.look(&View::new(0.0, 0.8, &spin_frames)).loading,
            Some(1.0)
        );

        // Two post-action changes at a small square (press + release): not a spinner.
        let btn = Some([600.0, 20.0, 32.0, 32.0]);
        let pressed_frames = vec![
            fr(-0.2, btn, Some(1), true),
            fr(0.1, btn, Some(1), true),
            fr(0.25, btn, Some(1), true),
        ];
        assert_eq!(
            judge.look(&View::new(0.0, 0.4, &pressed_frames)).loading,
            Some(0.0)
        );

        // Moving 3px progress bar overlapping AXProgressIndicator counts as loading.
        let filling_frames = vec![
            fr(-0.25, None, Some(1), true),
            fr(0.5, Some([300.0, 400.0, 90.0, 3.0]), Some(1), true),
            fr(0.75, Some([300.0, 400.0, 120.0, 3.0]), Some(1), true),
        ];
        let bar_table = ElementTable {
            frame_seq: None,
            elements: vec![SettleElement::new(
                "AXProgressIndicator",
                Rect::new(300.0, 396.0, 600.0, 10.0),
            )],
        };
        let mut filling_view = View::new(0.0, 1.0, &filling_frames);
        filling_view.table = Some(&bar_table);
        assert_eq!(judge.look(&filling_view).loading, Some(1.0));

        // Still progress bar elsewhere on screen does NOT count as loading.
        let far_table = ElementTable {
            frame_seq: None,
            elements: vec![SettleElement::new(
                "AXProgressIndicator",
                Rect::new(40.0, 700.0, 300.0, 10.0),
            )],
        };
        let mut still_bar_view = View::new(0.0, 1.0, &quiet_frames);
        still_bar_view.table = Some(&far_table);
        assert_eq!(judge.look(&still_bar_view).loading, Some(0.0));

        // Stale table (frame_seq < newest.seq) is ignored.
        let mut seq_frames = filling_frames.clone();
        for (i, f) in seq_frames.iter_mut().enumerate() {
            f.seq = (i + 1) as u64;
        }
        let stale_table = ElementTable {
            frame_seq: Some(2),
            elements: bar_table.elements.clone(),
        };
        let mut stale_view = View::new(0.0, 1.0, &seq_frames);
        stale_view.table = Some(&stale_table);
        assert_eq!(judge.look(&stale_view).loading, Some(0.0));

        // Window count change within OPEN_S triggers opening; old one does not.
        let sheet_frames = vec![
            fr(-0.25, None, Some(1), true),
            fr(0.25, Some([340.0, 0.0, 600.0, 400.0]), Some(2), true),
        ];
        assert_eq!(
            judge.look(&View::new(0.0, 0.4, &sheet_frames)).opening,
            Some(1.0)
        );
        assert_eq!(
            judge.look(&View::new(0.0, 1.0, &sheet_frames)).opening,
            Some(0.0)
        );

        // Caller's other_acting flag propagates directly.
        let mut other_view = View::new(0.0, 1.0, &[]);
        other_view.other_acting = true;
        assert_eq!(judge.look(&other_view).other_acting, Some(1.0));
    }

    // --- DecisionJudge tests ---

    #[test]
    fn decision_judge_asks_once_per_frame_and_does_not_cache_caller_flag() {
        let mut decider = FakeDecider::new(&[
            ("page_loading", 0.9),
            ("sheet_opening", 0.1),
            ("agent_acting", 0.05),
        ]);
        decider.latency_ms = 42.0;
        let mut judge = DecisionJudge::new(decider).with_context("click Save");

        let mut f = fr(0.25, Some([0.0, 0.0, 100.0, 100.0]), Some(1), true);
        f.seq = 7;
        let frames = [f];

        let a = judge.look(&View::new(0.0, 0.5, &frames));
        let mut v_other = View::new(0.0, 0.8, &frames);
        v_other.other_acting = true;
        let b = judge.look(&v_other);
        let c = judge.look(&View::new(0.0, 0.9, &frames));

        assert_eq!(judge.decider().calls.len(), 1);
        assert_eq!(
            judge.decider().calls[0].0,
            vec!["page_loading", "sheet_opening", "agent_acting"]
        );
        assert_eq!(judge.decider().calls[0].1, 7);
        assert_eq!(judge.decider().calls[0].2, "click Save");
        assert_eq!(
            (a.loading, a.opening, a.other_acting, a.asks),
            (Some(0.9), Some(0.1), Some(0.05), 1)
        );
        assert!(approx_eq(a.cost_s, 0.042));
        assert_eq!(b.other_acting, Some(1.0));
        assert_eq!(b.asks, 0);
        assert_eq!(c.other_acting, Some(0.05));
    }

    #[test]
    fn decision_judge_failed_request_fails_closed_and_caches_per_frame() {
        let mut decider = FakeDecider::new(&[]);
        decider.fail = true;
        let mut judge = DecisionJudge::new(decider);

        let mut f = fr(0.25, None, Some(1), true);
        f.seq = 3;
        let frames = [f];

        let first = judge.look(&View::new(0.0, 1.0, &frames));
        let second = judge.look(&View::new(0.0, 1.3, &frames));

        assert_eq!(judge.decider().calls.len(), 1);
        assert_eq!(first.loading, Some(1.0));
        assert_eq!(first.asks, 1);
        assert_eq!(second.loading, Some(1.0));
        assert_eq!(second.asks, 0);
    }

    #[test]
    fn decision_judge_seed_prevents_redundant_query() {
        let decider = FakeDecider::new(&[("page_loading", 0.99)]);
        let mut judge = DecisionJudge::new(decider);
        judge.seed(
            5,
            &[
                PredicateAnswer::new("page_loading", Some(0.05)),
                PredicateAnswer::new("sheet_opening", Some(0.02)),
                PredicateAnswer::new("agent_acting", Some(0.01)),
            ],
        );

        let mut f = fr(0.25, None, Some(1), true);
        f.seq = 5;
        let s = judge.look(&View::new(0.0, 0.5, &[f]));
        assert_eq!(judge.decider().calls.len(), 0);
        assert_eq!(s.loading, Some(0.05));
        assert_eq!(s.asks, 0);
    }

    #[test]
    fn slow_decider_never_outlasts_cap() {
        let clock = VirtualClock::new(0.0);
        let frames = vec![fr(0.0, Some([0.0, 0.0, 300.0, 300.0]), Some(1), true)];
        let ring = VirtualRing::new(frames, clock.clone(), 8);
        let mut decider = FakeDecider::new(&[("page_loading", 0.0)]);
        decider.clock = Some(clock.clone());
        decider.delay_s = 5.0;

        let mut aow = ActOrWait::new(ring, DecisionJudge::new(decider), clock.clone());
        let rule = WaitRule {
            react_s: 0.3,
            cap_s: 0.4,
            need_reaction: false,
            trust_first: false,
            min_changes: 1,
            quiet_s: None,
        };
        let out = aow.wait(-0.5, rule, None);
        assert_eq!(out.reason, StepEndReason::Cap);
        assert!(out.waited_s <= 0.4 + 1e-6);
    }

    // --- ActOrWait driver tests ---

    #[test]
    fn wrong_wait_ends_at_hard_cap() {
        let (t, out) = run_virtual(
            vec![
                fr(-0.5, None, Some(1), true),
                fr(0.25, Some([0.0, 0.0, 300.0, 300.0]), Some(1), true),
            ],
            AlwaysJudge::new(Some(0.99), None, None),
            WaitRule {
                react_s: 1.5,
                cap_s: 4.0,
                need_reaction: true,
                trust_first: false,
                min_changes: 1,
                quiet_s: None,
            },
        );
        assert_eq!(out.reason, StepEndReason::Cap);
        assert!(approx_eq(t, 4.0));
        assert!(out.waits.contains(&WaitLogEntry::Loading));
        assert!(
            out.waits
                .iter()
                .all(|w| matches!(w, WaitLogEntry::Changing | WaitLogEntry::Loading))
        );
    }

    #[test]
    fn never_settling_screen_ends_at_cap() {
        let mut frames = vec![fr(-0.5, None, Some(1), true)];
        for i in 1..40 {
            frames.push(fr(
                0.25 * f64::from(i),
                Some([0.0, 0.0, 900.0, 700.0]),
                Some(1),
                true,
            ));
        }
        let (t, out) = run_virtual(
            frames,
            AlwaysJudge::new(None, None, None),
            WaitRule {
                react_s: 1.5,
                cap_s: 2.0,
                need_reaction: true,
                trust_first: false,
                min_changes: 1,
                quiet_s: None,
            },
        );
        assert_eq!(out.reason, StepEndReason::Cap);
        assert!(approx_eq(t, 2.0));
    }

    #[test]
    fn no_reaction_reported_without_consulting_judge() {
        let clock = VirtualClock::new(0.0);
        let ring = VirtualRing::new(vec![fr(-0.5, None, Some(1), true)], clock.clone(), 8);
        let mut aow = ActOrWait::new(ring, AlwaysJudge::new(None, None, None), clock.clone());
        let out = aow.wait(
            0.0,
            WaitRule {
                react_s: 1.5,
                cap_s: 4.0,
                need_reaction: true,
                trust_first: false,
                min_changes: 1,
                quiet_s: None,
            },
            None,
        );
        assert_eq!(out.reason, StepEndReason::NoChange);
        assert!(out.changed.is_none());
        assert!(approx_eq(clock.now(), 1.5));
        assert_eq!(aow.judge.looks, 0);
    }

    #[test]
    fn trust_first_acts_on_reaction_when_nothing_in_progress() {
        let frames = vec![
            fr(-0.5, None, Some(1), true),
            fr(0.25, Some([400.0, 300.0, 120.0, 40.0]), Some(1), true),
        ];
        let (t1, out1) = run_virtual(
            frames.clone(),
            LocalJudge::default(),
            WaitRule {
                react_s: 1.5,
                cap_s: 4.0,
                need_reaction: true,
                trust_first: true,
                min_changes: 1,
                quiet_s: None,
            },
        );
        assert_eq!(out1.reason, StepEndReason::Settled);
        assert!(approx_eq(t1, 0.25));

        // Without trust_first, the screen must also remain still for quiet_s.
        let (t2, out2) = run_virtual(
            frames,
            LocalJudge::default(),
            WaitRule {
                react_s: 1.5,
                cap_s: 4.0,
                need_reaction: false,
                trust_first: false,
                min_changes: 1,
                quiet_s: None,
            },
        );
        assert_eq!(out2.reason, StepEndReason::Settled);
        assert!(approx_eq(t2, 0.25 + QUIET_S));
    }

    #[test]
    fn wait_line_requires_two_changes_and_quiet_to_end_early() {
        // 0 changes -> lasts full 0.5 s (cap).
        let (t0, o0) = run_virtual(
            vec![fr(-0.5, None, Some(1), true)],
            LocalJudge::default(),
            wait_line_rule(0.5),
        );
        assert_eq!(o0.reason, StepEndReason::Cap);
        assert!(approx_eq(t0, 0.5));

        // 1 change -> still lasts full 0.5 s (cap).
        let (t1, o1) = run_virtual(
            vec![
                fr(-0.5, None, Some(1), true),
                fr(0.1, Some([0.0, 0.0, 600.0, 400.0]), Some(1), true),
            ],
            LocalJudge::default(),
            wait_line_rule(0.5),
        );
        assert_eq!(o1.reason, StepEndReason::Cap);
        assert!(approx_eq(t1, 0.5));

        // 2 changes by 0.2 s on a 3.0 s wait -> settles at 0.2 + 0.6 = 0.8 s.
        let (t2, o2) = run_virtual(
            vec![
                fr(-0.5, None, Some(1), true),
                fr(0.1, Some([0.0, 0.0, 600.0, 400.0]), Some(1), true),
                fr(0.2, Some([0.0, 0.0, 600.0, 400.0]), Some(1), true),
            ],
            LocalJudge::default(),
            wait_line_rule(3.0),
        );
        assert_eq!(o2.reason, StepEndReason::Settled);
        assert!(approx_eq(t2, 0.8));
    }

    #[test]
    fn stop_flag_terminates_wait_within_stop_poll_s() {
        let clock = VirtualClock::new(0.0);
        let ring = VirtualRing::new(
            vec![
                fr(-0.5, None, Some(1), true),
                fr(0.1, Some([0.0, 0.0, 300.0, 300.0]), Some(1), true),
            ],
            clock.clone(),
            8,
        );
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clock = clock.clone();
        let stop_ref = Arc::clone(&stop_flag);
        let mut aow = ActOrWait::new(ring, AlwaysJudge::new(Some(1.0), None, None), clock.clone())
            .with_stopped(move || {
                if stop_clock.now() >= 0.2 {
                    stop_ref.store(true, Ordering::SeqCst);
                }
                stop_ref.load(Ordering::SeqCst)
            });

        let out = aow.wait(0.0, settle_rule(1.5), None);
        assert_eq!(out.reason, StepEndReason::Stopped);
        assert!(out.waited_s <= 0.25 + 1e-6);
    }

    // --- Rule helpers, questions, wait_reason, may_end_early ---

    #[test]
    fn rule_helpers_match_freefall_formulas() {
        let sr = settle_rule(1.5);
        assert!(approx_eq(sr.react_s, 1.5));
        assert!(approx_eq(sr.cap_s, 2.5));
        assert!(sr.need_reaction && sr.trust_first && sr.min_changes == 1);

        let er = early_wait_rule();
        assert!(approx_eq(er.react_s, 0.0));
        assert!(approx_eq(er.cap_s, SETTLE_EXTRA_S + QUIET_S));
        assert!(!er.need_reaction && er.min_changes == 0);

        let wr_short = wait_line_rule(1.0);
        assert!(approx_eq(wr_short.quiet_s.unwrap(), QUIET_S));
        let wr_mid = wait_line_rule(2.0);
        assert!(approx_eq(wr_mid.quiet_s.unwrap(), 0.5));
        let wr_long = wait_line_rule(5.0);
        assert!(approx_eq(wr_long.quiet_s.unwrap(), WAIT_LINE_QUIET_S));
        assert_eq!(wr_long.min_changes, 2);
    }

    #[test]
    fn wait_questions_and_wait_reason_mapping() {
        let qs = wait_questions();
        assert_eq!(
            qs.iter().map(|q| q.name).collect::<Vec<_>>(),
            vec!["page_loading", "sheet_opening", "agent_acting"]
        );
        assert!(qs.iter().all(|q| q.kind == "predicate"));

        let mk = |l: f64, o: f64, a: f64| {
            vec![
                PredicateAnswer::new("page_loading", Some(l)),
                PredicateAnswer::new("sheet_opening", Some(o)),
                PredicateAnswer::new("agent_acting", Some(a)),
            ]
        };

        assert_eq!(wait_reason(&mk(0.1, 0.1, 0.1), WAIT_THRESHOLD), None);
        assert_eq!(wait_reason(&mk(0.69, 0.1, 0.1), WAIT_THRESHOLD), None);
        assert_eq!(
            wait_reason(&mk(0.7, 0.1, 0.1), WAIT_THRESHOLD),
            Some(WaitQuestionKind::Loading)
        );
        assert_eq!(
            wait_reason(&mk(0.1, 0.9, 0.1), WAIT_THRESHOLD),
            Some(WaitQuestionKind::Opening)
        );
        assert_eq!(
            wait_reason(&mk(0.1, 0.1, 0.8), WAIT_THRESHOLD),
            Some(WaitQuestionKind::OtherActing)
        );
        assert_eq!(wait_reason(&[], WAIT_THRESHOLD), None);
    }

    #[test]
    fn may_end_early_verbs_and_action_commands() {
        assert!(may_end_early(Some(&["el_press", "done"])));
        assert!(may_end_early(Some(&["el_type", "say", "wait"])));
        assert!(!may_end_early(None));
        assert!(!may_end_early(Some(&[])));
        for verb in [
            "click", "double", "drag", "scroll", "move", "press", "type", "hold",
        ] {
            assert!(!may_end_early(Some(&["el_press", verb])), "verb={verb}");
        }

        assert!(may_end_early_commands(Some(&[
            ActionCommand::ClickElement { id: 4 },
            ActionCommand::Done {
                summary: "ok".into(),
            },
        ])));
        assert!(!may_end_early_commands(None));
        assert!(!may_end_early_commands(Some(&[])));
        assert!(!may_end_early_commands(Some(&[
            ActionCommand::ClickElement { id: 4 },
            ActionCommand::Click {
                x: 10,
                y: 20,
                button: MouseButton::Left,
                count: 1,
            },
        ])));
        assert!(!may_end_early_commands(Some(&[ActionCommand::Press {
            combo: "Return".into(),
        }])));
    }

    #[test]
    fn ui_element_adapter_recognizes_windows_progress_bar() {
        let uia = [UiElement {
            runtime_id: vec![1, 2],
            name: "Downloading".into(),
            control_type: "ProgressBar".into(),
            bounds: [300, 396, 900, 406],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        }];
        let table = ElementTable::from_ui_elements(Some(2), &uia);
        let frames = [
            SettleFrame::new(1, W, H, -0.2, true, ChangedRect::Unknown, Some(1)),
            SettleFrame::new(
                2,
                W,
                H,
                0.5,
                true,
                ChangedRect::Area(Rect::new(300.0, 400.0, 120.0, 3.0)),
                Some(1),
            ),
        ];
        let mut view = View::new(0.0, 0.8, &frames);
        view.table = Some(&table);
        assert!(is_busy_table(&view));
    }

    #[test]
    fn old_frame_saying_opening_never_spins_driver() {
        let clock = VirtualClock::new(2.0);
        let frames = vec![
            fr_empty(0.0, false),
            fr(1.0, Some([0.0, 0.0, 300.0, 300.0]), Some(1), true),
        ];
        let ring = VirtualRing::new(frames, clock.clone(), 8);
        let decider = FakeDecider::new(&[
            ("page_loading", 0.0),
            ("sheet_opening", 0.9),
            ("agent_acting", 0.0),
        ]);
        let mut aow = ActOrWait::new(ring, DecisionJudge::new(decider), clock.clone());
        let rule = WaitRule {
            react_s: 0.5,
            cap_s: 0.6,
            need_reaction: false,
            trust_first: false,
            min_changes: 1,
            quiet_s: None,
        };
        let out = aow.wait(0.5, rule, None);
        assert_eq!(out.reason, StepEndReason::Cap);
        assert!(out.looks < 10);
        assert_eq!(aow.judge.decider().calls.len(), 1);
    }

    #[test]
    fn sans_io_settle_machine_drives_reaction_quiet_and_judge() {
        let pre = [SettleFrame::new(
            1,
            W,
            H,
            -0.25,
            false,
            ChangedRect::Empty,
            Some(1),
        )];
        let mut machine = SettleMachine::new(
            0.0,
            0.0,
            &pre,
            WaitRule {
                react_s: 1.0,
                cap_s: 2.0,
                need_reaction: true,
                trust_first: false,
                min_changes: 1,
                quiet_s: None,
            },
            QUIET_S,
            WAIT_THRESHOLD,
            None,
        );

        assert!(matches!(
            machine.poll(0.0, &pre, false),
            SettlePoll::WaitReaction { .. }
        ));

        let react_frame = SettleFrame::new(
            2,
            W,
            H,
            0.25,
            true,
            ChangedRect::Area(Rect::new(100.0, 100.0, 200.0, 80.0)),
            Some(1),
        );
        assert!(
            machine
                .finish_reaction(0.25, Some(react_frame.clone()), false)
                .is_none()
        );

        let frames = [pre[0].clone(), react_frame];
        // At 0.25, screen is still within quiet_s (0.25 + 0.3 = 0.55).
        match machine.poll(0.25, &frames, false) {
            SettlePoll::WaitUntil { wake_at, .. } => assert!(approx_eq(wake_at, 0.55)),
            other => panic!("expected WaitUntil, got {other:?}"),
        }

        // At 0.55, screen is still -> NeedJudge.
        assert!(matches!(
            machine.poll(0.55, &frames, false),
            SettlePoll::NeedJudge { .. }
        ));

        let mut judge = LocalJudge::default();
        let signals = {
            let view = machine.view(0.55, &frames, None, false);
            judge.look(&view)
        };
        match machine.apply_signals(0.55, Some(0.25), signals, judge.recheck_s(), 0.55) {
            SettleStep::Act(done) => {
                assert_eq!(done.reason, StepEndReason::Settled);
                assert!(approx_eq(done.waited_s, 0.55));
                assert_eq!(done.looks, 1);
                assert_eq!(done.waits, vec![WaitLogEntry::Changing]);
            }
            other => panic!("expected Act, got {other:?}"),
        }
    }
}
