//! Freefall multi-step `observe -> plan -> act -> settle -> verify -> retry`
//! state machine and loop controller in pure Rust.
//!
//! Clean-room rewrite of `freefall/src/freefall/brain/loop.py`, preserving its
//! full safety, refocus, repeat/no-progress, streaming, settle, verification,
//! and retry semantics without async-runtime or network dependencies.
//!
//! # Architecture
//! - **Pure helpers & classifiers**: shortcut/chord matching, task intent
//!   classifiers (show, question, send, commit, pay, mail), URL canonicalization,
//!   streaming `say` extraction, and stale-plan geometry filters.
//! - **`StreamGuard`**: deduplicates, reorders, and detects divergence across
//!   retried or out-of-order streaming planner chunks.
//! - **`PlannedWindowTracker`**: tracks the top-level window a left click landed
//!   on so terminal confirmations bind keyboard lines to the intended window.
//! - **`BrainLoop`**: deterministic state machine driving the full turn loop
//!   through a pluggable [`LoopHost`] trait so live async runtimes, CLI runners,
//!   and unit-test harnesses share identical control-flow logic.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

// ============================================================================
// Constants
// ============================================================================

/// How long a run ending on error/cancel waits to move back and release a held mouse button.
pub const LET_GO_TIMEOUT_S: f64 = 3.0;
/// How long after a user takeover the loop waits for user idle before replanning.
pub const TAKEOVER_IDLE_S: f64 = 1.5;
/// Polling cadence for checking the kill switch while waiting on a model stream.
pub const KILL_POLL_S: f64 = 0.1;
/// Maximum duration of a single decider request.
pub const DECIDE_TIMEOUT_S: f64 = 8.0;
/// Maximum backoff before the single retry of `step_done` verification.
pub const DONE_RETRY_MAX_WAIT_S: f64 = 5.0;
/// Default backoff after a transient model/decider blip.
pub const BLIP_WAIT_S: f64 = 1.0;
/// Grace window after a terminal prompt closes during which late Return/Enter is still the answer.
pub const ANSWER_GRACE_S: f64 = 0.1;
/// How long after an approved click during refocus to wait for the new front app.
pub const RETARGET_WAIT_S: f64 = 0.5;
/// Polling interval while waiting for retarget front-app change.
pub const RETARGET_POLL_S: f64 = 0.05;
/// Minimum elapsed seconds before opening the exact same URL back-to-back is allowed again.
pub const OPEN_AGAIN_S: f64 = 30.0;
/// Minimum quiet duration before repeated identical pointer lines in one reply are cut short.
pub const SAME_LINE_QUIET_S: f64 = 1.0;
/// Maximum wait after pressing the Windows Start key before sending subsequent key lines.
pub const START_HOLD_S: f64 = 1.5;
/// Polling cadence while waiting for Windows Start to open.
pub const START_HOLD_POLL_S: f64 = 0.02;
/// Minimum gap between partial streamed `say` updates after the first.
pub const SAY_STREAM_GAP_S: f64 = 0.03;
/// Minimum `needs_replan` probability to interrupt the current turn.
pub const REPLAN_THRESHOLD: f64 = 0.6;
/// Grace period after our own dispatch during which screen changes are ignored by replan watch.
pub const REPLAN_POST_ACTION_GRACE_S: f64 = 1.0;
/// Pixel margin used when matching already-changing areas (videos, tickers, ads).
pub const CHANGING_AREA_MARGIN: i32 = 8;
/// Cap on tracked autonomously changing areas per run.
pub const CHANGING_AREAS_CAP: usize = 16;

/// Consecutive turns whose every line was refused before stopping as stuck.
pub const REFUSED_TURNS_LIMIT: usize = 3;
/// Consecutive turns with no screen/table progress before stopping as stuck.
pub const STILL_TURNS_LIMIT: usize = 3;
/// Maximum total wait (ms) in a repeat-`say` turn that still counts toward `STILL_TURNS_LIMIT`.
pub const STILL_SAY_WAIT_MS: u64 = 1000;
/// Identical pointer action count in a single reply before skipping the rest of the turn.
pub const SAME_LINE_LIMIT: usize = 8;
/// Consecutive turns where every action was an open-again skip before stopping as stuck.
pub const OPEN_AGAIN_STREAK_LIMIT: usize = 2;
/// Maximum strokes (`drag` or `hold mouse` path) permitted in a single turn.
pub const MAX_STROKES_PER_TURN: usize = 6;
/// Maximum `move` points permitted in a single held-mouse stroke.
pub const MAX_STROKE_POINTS: usize = 40;
/// Maximum label characters kept when snapping `point X Y` onto an element.
pub const MAX_LABEL_CHARS: usize = 80;
/// Maximum characters retained in the rolling typed-text buffers.
pub const TYPED_BUFFER_CAP: usize = 500;
/// Maximum pending interrupt reasons retained.
pub const INTERRUPT_REASONS_CAP: usize = 8;
/// Default number of confirmed history lines exposed to the planner prompt.
pub const PLANNER_HISTORY_WINDOW: usize = 12;
/// Maximum out-of-order chunks buffered in [`StreamGuard`].
pub const MAX_STREAM_PENDING: usize = 256;

/// Settle rule constants (matching `freefall/brain/settle.py`).
pub const SETTLE_QUIET_S: f64 = 0.3;
pub const SETTLE_EXTRA_S: f64 = 1.0;
pub const WAIT_LINE_QUIET_S: f64 = 0.6;
pub const WAIT_THRESHOLD: f64 = 0.7;
pub const MAX_EARLY_WAITS: usize = 2;
/// Probability assigned when the accessibility element table proves task completion.
pub const TABLE_PROOF_P: f64 = 0.95;

/// Feedback and reason strings matching Freefall's protocol.
pub const REJECTED_FEEDBACK: &str =
    "Your last line was rejected and did not run; re-check the screen before acting.";
pub const ANSWER_KEY: &str = "user key_down";
pub const STOPPED_BEFORE_SEND: &str = "stopped_before_send";
pub const NO_ACKNOWLEDGEMENT: &str = "sent_without_acknowledgement";
pub const AX_FOCUS_FAILED: &str = "ax_focus_failed";
pub const SECURE_FIELD: &str = "secure_field";
pub const TARGET_NOT_IN_FRONT: &str = "target app is not in front; nothing was typed";
pub const PLANNED_IS_TERMINAL: &str = "the last click landed on the terminal the prompt was answered in, not on the app; \
     nothing was typed. Bring the app to the front first, then send the line";
pub const PLANNED_CLOSED: &str = "the window this line was planned for closed; nothing was typed";
pub const PLANNED_REPLACED: &str = "another window of the app came to the front in place of the window this line was planned for; \
     nothing was typed";
pub const CLICK_TARGET_GONE: &str = "the app this line was for could not be brought back to the front after the user \
     clicked the terminal to answer; nothing was sent";
pub const REFUSED_STUCK: &str = "every line was refused";
pub const STILL_STUCK: &str = "turns in a row changed nothing on screen";
pub const START_KEPT_OPEN: &str = "not pressed: Start is already open, and the key would close it";
pub const SECURE_FOCUS_REASON: &str =
    "always asks: credentials: the focused field is a password field, or could not be read";
pub const TASK_COMMIT_ASK: &str = "This task will ";

/// Apps a pending click is never adopted into without asking (lowercase bundle/exe names).
pub const ADOPT_NEVER: &[&str] = &[
    "com.apple.securityagent",
    "com.apple.coreservicesuiagent",
    "com.apple.coreservices.uiagent",
    "com.apple.usernotificationcenter",
    "com.apple.localauthentication.uiagent",
    "credentialuibroker.exe",
    "consent.exe",
];

/// Accessibility roles that keep keyboard focus once clicked or pressed.
pub const TEXT_ROLES: &[&str] = &[
    "AXTextField",
    "AXTextArea",
    "AXSearchField",
    "AXComboBox",
    "AXSecureTextField",
    "field",
    "combobox",
    "password",
];

/// Multi-line body roles used for email body detection.
pub const MULTILINE_ROLES: &[&str] = &["AXTextArea", "AXWebArea", "document", "Document"];

/// Modifier keys normalized without left/right side prefix.
pub const MODIFIER_KEYS: &[&str] = &["cmd", "control", "option", "shift", "fn", "globe"];
/// Chord modifiers that turn a key or typed character into a shortcut.
pub const CHORD_MODIFIERS: &[&str] = &["cmd", "control", "option"];
/// Keys that press the focused control.
pub const FOCUS_KEYS: &[&str] = &["space", "return", "enter"];
/// Keys that submit / press Return.
pub const RETURN_KEYS: &[&str] = &["return", "enter"];
/// Keys that keep focus inside an app-search or address-bar opener.
pub const OPENER_KEYS: &[&str] = &[
    "up",
    "down",
    "left",
    "right",
    "home",
    "end",
    "delete",
    "forwarddelete",
];
/// In-window navigation/editing keys that never activate another window.
pub const IN_WINDOW_KEYS: &[&str] = &[
    "delete",
    "forwarddelete",
    "left",
    "right",
    "up",
    "down",
    "home",
    "end",
    "tab",
];
/// Single-key shortcuts (with Cmd on macOS or Ctrl elsewhere) that stay inside the active window.
pub const IN_WINDOW_SHORTCUTS: &[&str] = &["a", "c", "x", "v", "z", "l"];
/// Linux desktops where Super / Alt+F2 opens an app launcher.
pub const LAUNCHER_DESKTOPS: &[&str] = &["GNOME", "KDE"];

// ============================================================================
// Platform, Config, Phase & Result Types
// ============================================================================

/// Target OS platform for shortcut classification and Start-key behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Platform {
    MacOs,
    Windows,
    Linux,
}

impl Platform {
    /// Resolves an optional explicit platform to a concrete OS (defaulting to host OS).
    pub fn resolve(platform: Option<Self>) -> Self {
        platform.unwrap_or_else(Self::host)
    }

    /// Returns the host platform at compile time.
    pub fn host() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::MacOs
        }
        #[cfg(target_os = "windows")]
        {
            Self::Windows
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            Self::Linux
        }
    }

    /// Parses a platform string loosely (`"macos"`, `"darwin"`, `"windows"`, `"win32"`, `"linux"`).
    pub fn from_str_lossy(raw: &str) -> Option<Self> {
        let t = raw.trim();
        if t.eq_ignore_ascii_case("macos")
            || t.eq_ignore_ascii_case("darwin")
            || t.eq_ignore_ascii_case("osx")
        {
            Some(Self::MacOs)
        } else if t.eq_ignore_ascii_case("windows")
            || t.eq_ignore_ascii_case("win32")
            || t.eq_ignore_ascii_case("win")
        {
            Some(Self::Windows)
        } else if t.eq_ignore_ascii_case("linux")
            || t.eq_ignore_ascii_case("x11")
            || t.eq_ignore_ascii_case("wayland")
        {
            Some(Self::Linux)
        } else {
            None
        }
    }

    /// Return keycodes recognized during terminal prompt answer grace window.
    pub fn return_keycodes(self) -> &'static [u32] {
        match self {
            Self::Windows => &[0x0D],
            Self::MacOs | Self::Linux => &[36, 76],
        }
    }
}

/// Coordinate space setting for the planner.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateSpaceMode {
    #[default]
    Auto,
    Pixels,
    Norm1000,
}

/// Configuration for [`BrainLoop`], mirroring `BrainConfig` in `loop.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainConfig {
    pub max_turns: usize,
    pub max_seconds: f64,
    pub max_tokens: usize,
    pub frames_per_turn: usize,
    pub app_response_timeout_s: f64,
    pub dry_run: bool,
    pub verify_done: bool,
    pub done_threshold: f64,
    pub early_done_threshold: Option<f64>,
    pub replan_check: Option<bool>,
    pub replan_min_area: f64,
    pub show_events: bool,
    pub coordinate_space: CoordinateSpaceMode,
    pub language: String,
    pub guide: bool,
    pub platform: Option<Platform>,
    pub draw: bool,
    pub draw_visible: bool,
    pub app_client: bool,
    pub background: bool,
    pub frames_held_max_s: f64,
    pub private_drive: bool,
    /// When `true` (CLI default), a denied or failed mutating/release line stops the run.
    pub stops_on_refused_line: bool,
}

impl Default for BrainConfig {
    fn default() -> Self {
        Self {
            max_turns: 6,
            max_seconds: 120.0,
            max_tokens: 600,
            frames_per_turn: 1,
            app_response_timeout_s: 1.5,
            dry_run: true,
            verify_done: true,
            done_threshold: 0.5,
            early_done_threshold: Some(0.8),
            replan_check: None,
            replan_min_area: 0.02,
            show_events: true,
            coordinate_space: CoordinateSpaceMode::Auto,
            language: String::new(),
            guide: false,
            platform: None,
            draw: true,
            draw_visible: false,
            app_client: false,
            background: false,
            frames_held_max_s: 30.0,
            private_drive: false,
            stops_on_refused_line: true,
        }
    }
}

impl BrainConfig {
    /// Returns the resolved platform for this configuration.
    pub fn resolved_platform(&self) -> Platform {
        Platform::resolve(self.platform)
    }

    /// Whether mid-stream stale-plan checking is enabled.
    pub fn replan_enabled(&self) -> bool {
        !self.guide && self.replan_check.unwrap_or(!self.dry_run)
    }
}

/// Terminal status of a [`BrainLoop`] run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Done,
    Asked,
    Unverified,
    MaxTurns,
    Timeout,
    Stopped,
    Stuck,
    Error,
}

/// Explicit state-machine phase of the multi-step loop controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopPhase {
    Idle,
    WaitingFirstFrame,
    WaitingFrames,
    Observing,
    EarlyChecking,
    EarlyWaiting,
    Planning,
    Acting,
    Settling,
    Verifying,
    InterruptRecovery,
    Retrying,
    Finished(RunStatus),
}

/// Per-command execution timing and audit record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionTiming {
    pub turn: usize,
    pub index: usize,
    pub command: String,
    pub frame_t: f64,
    pub request_t: f64,
    pub headers_t: Option<f64>,
    pub line_start_t: f64,
    pub line_done_t: f64,
    pub dispatched_t: Option<f64>,
    pub app_response_t: Option<f64>,
    pub feedback_t: Option<f64>,
    pub verdict: Option<VerdictAction>,
    pub risk: Option<f64>,
    pub risk_ms: Option<f64>,
    pub risk_backend: Option<String>,
    pub error: Option<String>,
    pub skipped: Option<String>,
    pub soft: bool,
    pub stroke_limit: bool,
    pub repeat_skipped: bool,
    pub draw_checked: bool,
    pub stroke_checked: bool,
    pub stop_reason: Option<String>,
    pub app_frame_seq: Option<u64>,
}

impl ActionTiming {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        turn: usize,
        index: usize,
        command: impl Into<String>,
        frame_t: f64,
        request_t: f64,
        headers_t: Option<f64>,
        line_start_t: f64,
        line_done_t: f64,
    ) -> Self {
        Self {
            turn,
            index,
            command: command.into(),
            frame_t,
            request_t,
            headers_t,
            line_start_t,
            line_done_t,
            dispatched_t: None,
            app_response_t: None,
            feedback_t: None,
            verdict: None,
            risk: None,
            risk_ms: None,
            risk_backend: None,
            error: None,
            skipped: None,
            soft: false,
            stroke_limit: false,
            repeat_skipped: false,
            draw_checked: false,
            stroke_checked: false,
            stop_reason: None,
            app_frame_seq: None,
        }
    }

    /// Formats a compact human-readable timing summary line.
    pub fn format_summary(&self) -> String {
        let model_ms = ((self.line_done_t - self.request_t) * 1000.0).round() as i64;
        let disp_ms = self
            .dispatched_t
            .map(|d| ((d - self.line_done_t) * 1000.0).round() as i64);
        match disp_ms {
            Some(d) => format!("model={}ms dispatch={}ms", model_ms, d),
            None => format!("model={}ms", model_ms),
        }
    }

    /// Formats one row for [`timing_table`].
    pub fn table_row(&self) -> String {
        let model_ms = ((self.line_done_t - self.request_t) * 1000.0).round() as i64;
        let disp_ms = self
            .dispatched_t
            .map(|d| format!("{}ms", ((d - self.line_done_t) * 1000.0).round() as i64))
            .unwrap_or_else(|| "-".to_string());
        let react_ms = match (self.dispatched_t, self.app_response_t) {
            (Some(d), Some(r)) => format!("{}ms", ((r - d) * 1000.0).round() as i64),
            _ => "-".to_string(),
        };
        format!(
            "{}.{:02} | {:>6}ms | {:>8} | {:>8} | {}",
            self.turn, self.index, model_ms, disp_ms, react_ms, self.command
        )
    }
}

/// Formats a complete timing table for a run's actions.
pub fn timing_table(timings: &[ActionTiming]) -> String {
    let mut lines = Vec::with_capacity(timings.len() + 1);
    lines.push("step |    model | dispatch | reaction | command".to_string());
    for t in timings {
        lines.push(t.table_row());
    }
    lines.join("\n")
}

/// Final outcome of [`BrainLoop::run`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunResult {
    pub status: RunStatus,
    pub summary: String,
    pub turns: usize,
    pub commands: usize,
    pub timings: Vec<ActionTiming>,
    pub error: Option<String>,
    pub verified_p: Option<f64>,
    pub failed_model: String,
    pub stuck_reason: String,
}

impl RunResult {
    pub fn new(status: RunStatus) -> Self {
        Self {
            status,
            summary: String::new(),
            turns: 0,
            commands: 0,
            timings: Vec::new(),
            error: None,
            verified_p: None,
            failed_model: String::new(),
            stuck_reason: String::new(),
        }
    }
}

// ============================================================================
// Frame, Element Table, Window, Command & Verdict Types
// ============================================================================

/// Lightweight snapshot of a captured frame as observed by the loop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameSnapshot {
    pub seq: u64,
    pub t: f64,
    pub width: u32,
    pub height: u32,
    pub changed: bool,
    /// Client-reported changed bounding box `[x, y, w, h]`; `Some([0,0,0,0])` or empty means none.
    pub changed_rect: Option<Vec<i32>>,
    /// Client-reported visible window count for dialog/sheet change detection.
    pub windows: Option<u32>,
    /// Client-clock capture timestamp (seconds) for `shows_after` ordering.
    pub captured_client_t: Option<f64>,
    /// Optional verified timestamp if later than `t`.
    pub verified_t: Option<f64>,
    pub label: Option<String>,
    pub byte_len: usize,
}

impl FrameSnapshot {
    /// Effective observation timestamp (`max(t, verified_t)`).
    pub fn obs_t(&self) -> f64 {
        self.verified_t.map_or(self.t, |v| self.t.max(v))
    }
}

/// Normalized accessibility element tracked by the loop's element table.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopElement {
    pub id: Option<usize>,
    pub role: String,
    pub subrole: String,
    pub title: String,
    pub label: String,
    pub placeholder: String,
    pub value: String,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    /// Marked when sourced from a fresh client focus report.
    pub reported_focus: bool,
}

impl LoopElement {
    /// Returns non-empty display names (`title`, `label`, `placeholder`) in order.
    pub fn shown_names(&self) -> Vec<&str> {
        [
            self.title.trim(),
            self.label.trim(),
            self.placeholder.trim(),
        ]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect()
    }

    /// Returns all names associated with this element (including value if distinct).
    pub fn element_names(&self) -> Vec<&str> {
        let mut out = self.shown_names();
        let val = self.value.trim();
        if !val.is_empty() && !out.contains(&val) {
            out.push(val);
        }
        out
    }

    /// Primary human-readable name for the element.
    pub fn element_name(&self) -> String {
        [
            self.title.trim(),
            self.label.trim(),
            self.placeholder.trim(),
        ]
        .into_iter()
        .find(|s| !s.is_empty())
        .unwrap_or_default()
        .to_string()
    }

    /// Short description (`role "name"` or `role`).
    pub fn describe(&self) -> String {
        let role = if self.role.is_empty() {
            "element"
        } else {
            self.role.as_str()
        };
        let name = self.element_name();
        if name.is_empty() {
            role.to_string()
        } else {
            format!("{role} \"{}\"", truncate_chars(&name, MAX_LABEL_CHARS))
        }
    }

    /// Bounding area in pixels (clamped to `>= 0`).
    pub fn area(&self) -> i64 {
        i64::from(self.w.max(0)) * i64::from(self.h.max(0))
    }

    /// Whether pixel `(px, py)` falls inside `[x, x+w) x [y, y+h)`.
    pub fn contains_point(&self, px: i32, py: i32) -> bool {
        px >= self.x
            && px < self.x.saturating_add(self.w)
            && py >= self.y
            && py < self.y.saturating_add(self.h)
    }

    /// Whether the element's role is one of [`TEXT_ROLES`].
    pub fn is_text_role(&self) -> bool {
        TEXT_ROLES.iter().any(|r| *r == self.role)
    }

    /// Whether the element takes typed text (rather than being a button pressed by Space).
    pub fn takes_text(&self) -> bool {
        self.is_text_role()
            || matches!(
                self.role.as_str(),
                "AXSecureTextField" | "AXWebArea" | "document"
            )
            || contains_ignore_ascii_case(&self.role, "text")
    }

    /// Whether the element is a clickable button-like control (not a text field).
    pub fn is_button_like(&self) -> bool {
        if self.takes_text() {
            return false;
        }
        contains_ignore_ascii_case(&self.role, "button")
            || contains_ignore_ascii_case(&self.role, "menuitem")
            || self.role.eq_ignore_ascii_case("axlink")
            || self.role.eq_ignore_ascii_case("link")
    }

    fn field_haystack(&self) -> String {
        let title = self.title.trim();
        let label = self.label.trim();
        let placeholder = self.placeholder.trim();
        let val = self.value.trim();
        let cap = self.role.len()
            + self.subrole.len()
            + title.len()
            + label.len()
            + placeholder.len()
            + val.len()
            + 6;
        let mut hay = String::with_capacity(cap);
        hay.push_str(&self.role);
        hay.push(' ');
        hay.push_str(&self.subrole);
        hay.push(' ');
        let mut first = true;
        let mut push_name = |s: &str| {
            if !s.is_empty() {
                if !first {
                    hay.push(' ');
                }
                hay.push_str(s);
                first = false;
            }
        };
        push_name(title);
        push_name(label);
        push_name(placeholder);
        if !val.is_empty() && val != title && val != label && val != placeholder {
            push_name(val);
        }
        hay
    }

    /// Whether Return in this field searches/filters rather than sending a message.
    pub fn is_search_field(&self) -> bool {
        let pats = patterns();
        let title = self.title.trim();
        let label = self.label.trim();
        let placeholder = self.placeholder.trim();
        let val = self.value.trim();
        if (!title.is_empty() && pats.composer_name.is_match(title))
            || (!label.is_empty() && pats.composer_name.is_match(label))
            || (!placeholder.is_empty() && pats.composer_name.is_match(placeholder))
            || (!val.is_empty() && pats.composer_name.is_match(val))
        {
            return false;
        }
        let hay = self.field_haystack();
        pats.search_field.is_match(&hay)
    }

    /// Whether this field is explicitly named for writing a message/reply/comment/post.
    pub fn is_message_field(&self) -> bool {
        if self.is_search_field() {
            return false;
        }
        let hay = self.field_haystack();
        patterns().message_field.is_match(&hay)
    }

    /// Conservative check for credentials/payment/signature fields that always ask.
    pub fn is_always_ask_target(&self) -> bool {
        if self.role == "AXSecureTextField" || self.role.eq_ignore_ascii_case("password") {
            return true;
        }
        let hay = self.field_haystack();
        patterns().sensitive_field.is_match(&hay)
    }
}

/// Snapshot of an accessibility element table read for a frame.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElementTableSnapshot {
    pub frame_seq: u64,
    pub width: u32,
    pub height: u32,
    pub table_id: u64,
    pub elements: BTreeMap<usize, LoopElement>,
    pub offscreen: Vec<LoopElement>,
    pub truncated: bool,
}

impl ElementTableSnapshot {
    /// Smallest visible element under `(x, y)` (tie-broken by element index).
    pub fn hit(&self, x: i32, y: i32) -> Option<(usize, &LoopElement)> {
        self.elements
            .iter()
            .filter(|(_, el)| el.contains_point(x, y))
            .min_by_key(|&(n, el)| (el.area(), *n))
            .map(|(&n, el)| (n, el))
    }

    /// Elements the safety gate judges a pixel line at `(x, y)` by:
    /// the smallest visible hit, plus the smallest hit including `offscreen` if different.
    pub fn gate_hits(&self, x: i32, y: i32) -> Vec<LoopElement> {
        let visible = self.hit(x, y).map(|(_, el)| el);
        if self.offscreen.is_empty() {
            return visible.cloned().into_iter().collect();
        }
        let all_pick = self
            .elements
            .values()
            .chain(self.offscreen.iter())
            .enumerate()
            .filter(|(_, el)| el.contains_point(x, y))
            .min_by_key(|(idx, el)| (el.area(), *idx))
            .map(|(_, el)| el);
        match (visible, all_pick) {
            (Some(v), Some(p)) if v != p => vec![v.clone(), p.clone()],
            (Some(v), _) => vec![v.clone()],
            (None, Some(p)) => vec![p.clone()],
            (None, None) => Vec::new(),
        }
    }

    /// All visible and offscreen elements combined.
    pub fn all_elements(&self) -> Vec<LoopElement> {
        let mut out = Vec::with_capacity(self.elements.len() + self.offscreen.len());
        out.extend(self.elements.values().cloned());
        out.extend(self.offscreen.iter().cloned());
        out
    }
}

/// Top-level window identifier `(window_id, pid)`.
pub type WindowId = (u64, u32);

/// Short-lived transient UI surface kind that closes when focus moves to the terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransientKind {
    Search,
    Menu,
    Popup,
}

impl TransientKind {
    pub fn closed_name(self) -> &'static str {
        match self {
            Self::Search => "Start-menu or app search",
            Self::Menu => "menu",
            Self::Popup => "popup",
        }
    }
}

/// Window binding established when a confirmation prompt opens (public #3172).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowBinding {
    pub window: WindowId,
    pub replaced: bool,
}

/// Tracks the window the last approved left click landed on (`planned_window.py`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlannedWindowTracker {
    pub window: Option<WindowId>,
    pub seen: bool,
}

impl PlannedWindowTracker {
    pub fn drop_binding(&mut self) {
        self.window = None;
        self.seen = false;
    }

    /// Records the window under an approved left click (not yet verified in front).
    pub fn clicked(&mut self, window: Option<WindowId>) {
        self.window = window;
        self.seen = false;
    }

    /// Called right before a keyboard line is sent with `front` currently in front.
    pub fn look(&mut self, front: Option<WindowId>) {
        let Some(planned) = self.window else {
            return;
        };
        if front == Some(planned) {
            self.seen = true;
        } else {
            self.drop_binding();
        }
    }

    /// Called after a non-left-click line ran.
    pub fn ran(&mut self, cmd: &LoopCommand, platform: Platform) {
        if self.window.is_some() && !keeps_window(cmd, platform) {
            self.drop_binding();
        }
    }

    /// Evaluates whether a terminal confirmation binds its line to the planned window.
    pub fn at_prompt(
        &self,
        front: Option<WindowId>,
        kind: Option<TransientKind>,
    ) -> Option<WindowBinding> {
        let win = self.window?;
        if !self.seen {
            return None;
        }
        let front = front?;
        if front.1 == win.1 {
            if kind.is_some() {
                return None;
            }
            if front != win {
                return Some(WindowBinding {
                    window: win,
                    replaced: true,
                });
            }
        }
        Some(WindowBinding {
            window: win,
            replaced: false,
        })
    }
}

/// Returns `true` if `cmd` keeps focus in the active window (cannot bring another window forward).
pub fn keeps_window(cmd: &LoopCommand, platform: Platform) -> bool {
    match cmd.verb {
        LoopVerb::Type => !has_line_break(&cmd.text),
        LoopVerb::Press => {
            let keys = chord_keys(cmd.keys.iter().map(String::as_str));
            let shortcut_mod = match platform {
                Platform::MacOs => "cmd",
                Platform::Windows | Platform::Linux => "control",
            };
            let mut has_non_shift = false;
            let mut all_in_window = true;
            for k in &keys {
                if k != "shift" {
                    has_non_shift = true;
                    if !IN_WINDOW_KEYS.contains(&k.as_str()) {
                        all_in_window = false;
                        break;
                    }
                }
            }
            if has_non_shift && all_in_window {
                return true;
            }
            keys.len() == 2
                && keys.contains(shortcut_mod)
                && keys
                    .iter()
                    .filter(|k| k.as_str() != shortcut_mod)
                    .all(|k| IN_WINDOW_SHORTCUTS.contains(&k.as_str()))
        }
        LoopVerb::Move
        | LoopVerb::Scroll
        | LoopVerb::Wait
        | LoopVerb::Say
        | LoopVerb::Note
        | LoopVerb::Answer
        | LoopVerb::ElAnswer
        | LoopVerb::Done
        | LoopVerb::Inspect
        | LoopVerb::Task
        | LoopVerb::Point
        | LoopVerb::ElPoint => true,
        _ => false,
    }
}

/// Overlay drawing verb category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DrawVerb {
    Circle,
    Arrow,
    Highlight,
    Clear,
    Box,
    Ellipse,
    Line,
    Stroke,
    Step,
    Label,
    Card,
    Text,
    Pen,
    Marker,
    Erase,
}

impl DrawVerb {
    /// Legacy v1 draw lines permitted when `cfg.draw` is false.
    pub fn is_legacy(self) -> bool {
        matches!(
            self,
            Self::Circle | Self::Arrow | Self::Highlight | Self::Clear
        )
    }
}

/// Freefall command verb taxonomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopVerb {
    Move,
    Click,
    Double,
    Drag,
    Scroll,
    Type,
    Press,
    Hold,
    Release,
    Wait,
    Inspect,
    Say,
    Answer,
    ElAnswer,
    Done,
    Task,
    Note,
    Point,
    PointAt,
    ElPoint,
    ElPress,
    ElType,
    ElFocus,
    Open,
    Copy,
    Draw(DrawVerb),
}

impl LoopVerb {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Move => "move",
            Self::Click => "click",
            Self::Double => "double",
            Self::Drag => "drag",
            Self::Scroll => "scroll",
            Self::Type => "type",
            Self::Press => "press",
            Self::Hold => "hold",
            Self::Release => "release",
            Self::Wait => "wait",
            Self::Inspect => "inspect",
            Self::Say => "say",
            Self::Answer => "answer",
            Self::ElAnswer => "el_answer",
            Self::Done => "done",
            Self::Task => "task",
            Self::Note => "note",
            Self::Point => "point",
            Self::PointAt => "point_at",
            Self::ElPoint => "el_point",
            Self::ElPress => "el_press",
            Self::ElType => "el_type",
            Self::ElFocus => "el_focus",
            Self::Open => "open",
            Self::Copy => "copy",
            Self::Draw(d) => match d {
                DrawVerb::Circle => "circle",
                DrawVerb::Arrow => "arrow",
                DrawVerb::Highlight => "highlight",
                DrawVerb::Clear => "clear",
                DrawVerb::Box => "box",
                DrawVerb::Ellipse => "ellipse",
                DrawVerb::Line => "line",
                DrawVerb::Stroke => "stroke",
                DrawVerb::Step => "step",
                DrawVerb::Label => "label",
                DrawVerb::Card => "card",
                DrawVerb::Text => "text",
                DrawVerb::Pen => "pen",
                DrawVerb::Marker => "marker",
                DrawVerb::Erase => "erase",
            },
        }
    }

    pub fn is_mutating(self) -> bool {
        matches!(
            self,
            Self::Click
                | Self::Double
                | Self::Drag
                | Self::Type
                | Self::Press
                | Self::Hold
                | Self::Scroll
                | Self::Open
                | Self::Copy
                | Self::ElPress
                | Self::ElType
                | Self::ElFocus
        )
    }

    pub fn is_draw(self) -> bool {
        matches!(self, Self::Draw(_) | Self::Answer | Self::ElAnswer)
    }

    pub fn is_pure_draw(self) -> bool {
        matches!(self, Self::Draw(_))
    }

    pub fn is_guide_allowed(self) -> bool {
        matches!(
            self,
            Self::Say
                | Self::Done
                | Self::Note
                | Self::Task
                | Self::Wait
                | Self::Inspect
                | Self::PointAt
                | Self::ElPoint
                | Self::Answer
                | Self::ElAnswer
                | Self::Draw(_)
        )
    }

    pub fn is_still_verb(self) -> bool {
        matches!(
            self,
            Self::Click | Self::Double | Self::Drag | Self::Scroll | Self::ElPress
        )
    }

    pub fn is_same_line_verb(self) -> bool {
        matches!(
            self,
            Self::Click | Self::Double | Self::Drag | Self::Scroll | Self::Open | Self::ElPress
        )
    }

    pub fn is_text_verb(self) -> bool {
        matches!(self, Self::Type | Self::ElType)
    }

    pub fn is_early_end_ok(self) -> bool {
        matches!(
            self,
            Self::ElPress
                | Self::ElType
                | Self::ElFocus
                | Self::Say
                | Self::Answer
                | Self::ElAnswer
                | Self::Done
                | Self::Note
                | Self::Task
                | Self::Wait
        )
    }
}

/// Task management operation for `task` lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskOp {
    Add,
    Activate,
    Done,
}

/// Parsed command line executed by [`BrainLoop`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopCommand {
    pub verb: LoopVerb,
    pub raw: String,
    pub as_written: String,
    pub index: usize,
    pub x: Option<i32>,
    pub y: Option<i32>,
    pub x2: Option<i32>,
    pub y2: Option<i32>,
    pub w: Option<i32>,
    pub h: Option<i32>,
    pub button: String,
    pub text: String,
    pub keys: Vec<String>,
    pub key: Option<String>,
    pub ms: Option<u64>,
    pub el: Option<usize>,
    pub element: Option<LoopElement>,
    pub table_id: Option<u64>,
    pub label: Option<String>,
    pub task_op: Option<TaskOp>,
    pub task_id: Option<u64>,
    pub has_legacy_draw_extras: bool,
    pub ax_only: bool,
    pub confirmed: bool,
    pub source: Option<String>,
}

impl LoopCommand {
    /// Creates a minimal command with sensible defaults.
    pub fn new(verb: LoopVerb, raw: impl Into<String>, index: usize) -> Self {
        let raw = raw.into();
        let as_written = raw.clone();
        Self {
            verb,
            raw,
            as_written,
            index,
            x: None,
            y: None,
            x2: None,
            y2: None,
            w: None,
            h: None,
            button: "left".to_string(),
            text: String::new(),
            keys: Vec::new(),
            key: None,
            ms: None,
            el: None,
            element: None,
            table_id: None,
            label: None,
            task_op: None,
            task_id: None,
            has_legacy_draw_extras: false,
            ax_only: false,
            confirmed: false,
            source: None,
        }
    }

    pub fn click(x: i32, y: i32, index: usize) -> Self {
        let mut cmd = Self::new(LoopVerb::Click, format!("click {x} {y}"), index);
        cmd.x = Some(x);
        cmd.y = Some(y);
        cmd
    }

    pub fn move_to(x: i32, y: i32, index: usize) -> Self {
        let mut cmd = Self::new(LoopVerb::Move, format!("move {x} {y}"), index);
        cmd.x = Some(x);
        cmd.y = Some(y);
        cmd
    }

    pub fn drag(x1: i32, y1: i32, x2: i32, y2: i32, index: usize) -> Self {
        let mut cmd = Self::new(LoopVerb::Drag, format!("drag {x1} {y1} {x2} {y2}"), index);
        cmd.x = Some(x1);
        cmd.y = Some(y1);
        cmd.x2 = Some(x2);
        cmd.y2 = Some(y2);
        cmd
    }

    pub fn type_text(text: impl Into<String>, index: usize) -> Self {
        let text = text.into();
        let mut cmd = Self::new(LoopVerb::Type, format!("type \"{text}\""), index);
        cmd.text = text;
        cmd
    }

    pub fn press(keys: Vec<String>, index: usize) -> Self {
        let raw = format!("press {}", keys.join("+"));
        let mut cmd = Self::new(LoopVerb::Press, raw, index);
        cmd.keys = keys;
        cmd
    }

    pub fn hold(key: impl Into<String>, index: usize) -> Self {
        let key = key.into();
        let mut cmd = Self::new(LoopVerb::Hold, format!("hold {key}"), index);
        cmd.key = Some(key);
        cmd
    }

    pub fn release(key: impl Into<String>, index: usize) -> Self {
        let key = key.into();
        let mut cmd = Self::new(LoopVerb::Release, format!("release {key}"), index);
        cmd.key = Some(key);
        cmd
    }

    pub fn wait_ms(ms: u64, index: usize) -> Self {
        let mut cmd = Self::new(LoopVerb::Wait, format!("wait {ms}"), index);
        cmd.ms = Some(ms);
        cmd
    }

    pub fn say(text: impl Into<String>, index: usize) -> Self {
        let text = text.into();
        let mut cmd = Self::new(LoopVerb::Say, format!("say \"{text}\""), index);
        cmd.text = text;
        cmd
    }

    pub fn done(summary: impl Into<String>, index: usize) -> Self {
        let summary = summary.into();
        let raw = if summary.is_empty() {
            "done".to_string()
        } else {
            format!("done \"{summary}\"")
        };
        let mut cmd = Self::new(LoopVerb::Done, raw, index);
        cmd.text = summary;
        cmd
    }

    pub fn open(target: impl Into<String>, index: usize) -> Self {
        let target = target.into();
        let mut cmd = Self::new(LoopVerb::Open, format!("open \"{target}\""), index);
        cmd.text = target;
        cmd
    }

    /// Returns a copy annotated with `ax_only` / `confirmed` flags from a gate verdict.
    pub fn with_verdict_flags(&self, verdict: &GateVerdict) -> Self {
        let mut out = self.clone();
        if verdict.fast {
            out.ax_only = true;
        }
        if verdict.confirmed {
            out.confirmed = true;
        }
        out
    }

    /// Returns the element description for element-targeted lines (`press #N`, `type #N`, `focus #N`).
    pub fn element_text(&self) -> Option<String> {
        self.element.as_ref().map(LoopElement::describe)
    }

    /// True when this command may move keyboard focus elsewhere.
    pub fn moves_focus(&self) -> bool {
        match self.verb {
            LoopVerb::ElFocus
            | LoopVerb::ElType
            | LoopVerb::ElPress
            | LoopVerb::Click
            | LoopVerb::Double
            | LoopVerb::Drag
            | LoopVerb::Open
            | LoopVerb::Type => true,
            LoopVerb::Hold | LoopVerb::Release => match self.key.as_deref() {
                Some("all") | None => true,
                Some(k) => !is_modifier_key(k),
            },
            LoopVerb::Press => !self.keys.iter().all(|k| is_modifier_key(k)),
            _ => false,
        }
    }

    /// True when this command sends input to the app holding keyboard focus.
    pub fn sends_keys(&self) -> bool {
        match self.verb {
            LoopVerb::Type | LoopVerb::Press | LoopVerb::ElType | LoopVerb::ElPress => true,
            LoopVerb::Hold => self.key.as_deref() != Some("mouse"),
            _ => false,
        }
    }

    /// True for a bare keyboard line (not element-targeted) whose keys go wherever focus is.
    pub fn is_key_line(&self) -> bool {
        match self.verb {
            LoopVerb::Type | LoopVerb::Press => true,
            LoopVerb::Hold => self.key.as_deref() != Some("mouse"),
            _ => false,
        }
    }

    /// True when the safety gate reads keyboard focus for this command.
    pub fn needs_focus(&self) -> bool {
        match self.verb {
            LoopVerb::Press => {
                let keys = chord_keys(self.keys.iter().map(String::as_str));
                keys.iter().any(|k| FOCUS_KEYS.contains(&k.as_str())) || pastes_chord(&keys)
            }
            LoopVerb::Hold => self
                .key
                .as_deref()
                .is_some_and(|k| FOCUS_KEYS.contains(&unside_key(k).as_str())),
            LoopVerb::Type | LoopVerb::ElType => {
                self.text.chars().any(|c| matches!(c, ' ' | '\n' | '\r'))
            }
            _ => false,
        }
    }

    /// True when Space or Return reaches whatever control currently has focus.
    pub fn presses_focused(&self) -> bool {
        match self.verb {
            LoopVerb::Press => {
                let keys = chord_keys(self.keys.iter().map(String::as_str));
                keys.iter().any(|k| RETURN_KEYS.contains(&k.as_str()))
                    || (keys.contains("space")
                        && keys.iter().all(|k| matches!(k.as_str(), "space" | "shift")))
            }
            LoopVerb::Hold => self.key.as_deref().is_some_and(|k| {
                let u = unside_key(k);
                FOCUS_KEYS.contains(&u.as_str()) || RETURN_KEYS.contains(&u.as_str())
            }),
            LoopVerb::Type => self.text.contains(' ') || has_line_break(&self.text),
            _ => false,
        }
    }

    /// True for an approved left-button pixel click or double-click.
    pub fn is_left_pixel_click(&self) -> bool {
        matches!(self.verb, LoopVerb::Click | LoopVerb::Double)
            && self.button.eq_ignore_ascii_case("left")
            && self.x.is_some()
            && self.y.is_some()
    }

    /// True for a `release` command that releases something currently held.
    pub fn lets_go(&self, held_at_set: bool, gate_mouse_held: bool) -> bool {
        if self.verb != LoopVerb::Release {
            return false;
        }
        self.key.as_deref() != Some("mouse") || held_at_set || gate_mouse_held
    }

    /// True when this draw command is permitted on clients without full `draw` capability.
    pub fn is_legacy_draw(&self) -> bool {
        match self.verb {
            LoopVerb::Draw(d) => d.is_legacy() && !self.has_legacy_draw_extras,
            _ => false,
        }
    }
}

/// Gate action produced by safety assessment / finalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerdictAction {
    Allow,
    Confirm,
    Deny,
}

/// Safety gate verdict for one command line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateVerdict {
    pub action: VerdictAction,
    pub reason: String,
    pub risk: Option<f64>,
    pub decision_ms: Option<f64>,
    pub backend: String,
    pub fast: bool,
    pub confirmed: bool,
    pub force: bool,
    pub into: Option<String>,
}

impl GateVerdict {
    pub fn allow(reason: impl Into<String>) -> Self {
        Self {
            action: VerdictAction::Allow,
            reason: reason.into(),
            risk: None,
            decision_ms: None,
            backend: String::new(),
            fast: false,
            confirmed: false,
            force: false,
            into: None,
        }
    }

    pub fn confirm(reason: impl Into<String>, force: bool) -> Self {
        Self {
            action: VerdictAction::Confirm,
            reason: reason.into(),
            risk: None,
            decision_ms: None,
            backend: String::new(),
            fast: false,
            confirmed: false,
            force,
            into: None,
        }
    }

    pub fn deny(reason: impl Into<String>) -> Self {
        Self {
            action: VerdictAction::Deny,
            reason: reason.into(),
            risk: None,
            decision_ms: None,
            backend: String::new(),
            fast: false,
            confirmed: false,
            force: false,
            into: None,
        }
    }
}

/// Context computed by [`BrainLoop::plan_command`] and handed to the safety gate.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlanAssessmentInput {
    pub targets: Vec<LoopElement>,
    pub held: BTreeSet<String>,
    pub app: Option<String>,
    pub screen: Vec<LoopElement>,
    pub blind: String,
    pub focus: Vec<LoopElement>,
    pub request: String,
}

/// Result returned by executing one command line on the host.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExecOutcome {
    pub posted_t: Option<f64>,
    pub posted_client_t: Option<f64>,
    pub error: Option<String>,
    pub via: Option<String>,
    pub opened_app: Option<String>,
    pub opened_kind: Option<String>,
    pub events: Vec<String>,
}

impl ExecOutcome {
    pub fn ok(posted_t: f64) -> Self {
        Self {
            posted_t: Some(posted_t),
            ..Self::default()
        }
    }

    pub fn err(error: impl Into<String>) -> Self {
        Self {
            error: Some(error.into()),
            ..Self::default()
        }
    }
}

// ============================================================================
// Settle, StreamGuard, Planner & Decider Types
// ============================================================================

/// Parameters governing a single settle / wait step (`settle.py`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SettleRule {
    pub react_s: f64,
    pub cap_s: f64,
    pub need_reaction: bool,
    pub trust_first: bool,
    pub min_changes: usize,
    pub quiet_s: Option<f64>,
}

/// Post-turn settle rule (`Brain._settle`).
pub fn settle_rule(react_s: f64) -> SettleRule {
    SettleRule {
        react_s,
        cap_s: react_s + SETTLE_EXTRA_S,
        need_reaction: true,
        trust_first: true,
        min_changes: 1,
        quiet_s: None,
    }
}

/// Early-wait rule when the overlapped check says the screen is still loading/opening.
pub fn early_wait_rule() -> SettleRule {
    SettleRule {
        react_s: 0.0,
        cap_s: SETTLE_EXTRA_S + SETTLE_QUIET_S,
        need_reaction: false,
        trust_first: false,
        min_changes: 0,
        quiet_s: None,
    }
}

/// Rule for a planner `wait MS` line eligible to end early.
pub fn wait_line_rule(cap_s: f64) -> SettleRule {
    let quiet = (cap_s / 4.0).clamp(SETTLE_QUIET_S, WAIT_LINE_QUIET_S);
    SettleRule {
        react_s: cap_s,
        cap_s,
        need_reaction: false,
        trust_first: false,
        min_changes: 2,
        quiet_s: Some(quiet),
    }
}

/// True when every line after `wait MS` is known and safe for early settle completion.
pub fn may_end_early(lines_after: Option<&[LoopCommand]>) -> bool {
    match lines_after {
        Some(lines) if !lines.is_empty() => lines.iter().all(|c| c.verb.is_early_end_ok()),
        _ => false,
    }
}

/// How a settle or wait step terminated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitReason {
    Settled,
    NoChange,
    Cap,
    Stopped,
}

/// Result of a settle or wait step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepWaitOutcome {
    pub waited_s: f64,
    pub reason: WaitReason,
    pub changed_frame: Option<FrameSnapshot>,
    pub looks: usize,
    pub asks: usize,
    pub waits: Vec<String>,
}

impl StepWaitOutcome {
    pub fn settled(waited_s: f64, changed_frame: Option<FrameSnapshot>) -> Self {
        Self {
            waited_s,
            reason: WaitReason::Settled,
            changed_frame,
            looks: 1,
            asks: 0,
            waits: Vec::new(),
        }
    }

    pub fn no_change(waited_s: f64) -> Self {
        Self {
            waited_s,
            reason: WaitReason::NoChange,
            changed_frame: None,
            looks: 0,
            asks: 0,
            waits: Vec::new(),
        }
    }
}

/// Incoming streaming chunk from a planner provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamChunk {
    Plain(String),
    Delta {
        text: String,
        offset: isize,
        attempt: usize,
    },
}

/// Deduplicates, reorders, and validates streaming planner text chunks (`stream_guard.py`).
#[derive(Debug, Clone, Default)]
pub struct StreamGuard {
    pub text: String,
    pub attempt: usize,
    got: String,
    got_chars: usize,
    pending: BTreeMap<usize, String>,
    pub repeats: usize,
    pub reordered: usize,
    pub restarts: usize,
    pub diverged: Option<String>,
}

impl StreamGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of chunks still waiting behind an unfilled gap.
    pub fn missing(&self) -> usize {
        self.pending.len()
    }

    /// Feeds one chunk and returns the newly verified contiguous text to pass to the parser.
    pub fn feed(&mut self, chunk: StreamChunk) -> String {
        if self.diverged.is_some() {
            return String::new();
        }
        let (offset, text, attempt) = match chunk {
            StreamChunk::Plain(s) => {
                self.got_chars += s.chars().count();
                self.got.push_str(&s);
                return self.emit();
            }
            StreamChunk::Delta {
                text,
                offset,
                attempt,
            } => (offset, text, attempt),
        };
        if attempt < self.attempt {
            self.repeats += 1;
            return String::new();
        }
        if attempt > self.attempt {
            self.attempt = attempt;
            self.restarts += 1;
            self.got.clear();
            self.got_chars = 0;
            self.pending.clear();
        }
        if offset < 0 {
            return self.stop("a chunk with a negative offset");
        }
        let o = offset as usize;
        let len_chars = text.chars().count();
        let end = o.saturating_add(len_chars);
        let have = self.got_chars;

        if end <= have {
            if slice_chars_ref(&self.got, o, end) != text {
                return self.stop("the same part of the reply arrived with different text");
            }
            self.repeats += 1;
            return String::new();
        }
        if o > have {
            if let Some(existing) = self.pending.get(&o) {
                if existing != &text {
                    return self.stop("the same part of the reply arrived with different text");
                }
                self.repeats += 1;
                return String::new();
            }
            if self.pending.len() >= MAX_STREAM_PENDING {
                return self.stop("too many chunks out of order");
            }
            self.pending.insert(o, text);
            self.reordered += 1;
            return String::new();
        }
        let overlap = have - o;
        if slice_chars_ref(&self.got, o, have) != slice_chars_ref(&text, 0, overlap) {
            return self.stop("the same part of the reply arrived with different text");
        }
        self.got
            .push_str(slice_chars_ref(&text, overlap, len_chars));
        self.got_chars += len_chars - overlap;
        self.drain();
        self.emit()
    }

    fn drain(&mut self) {
        while let Some((&o, _)) = self.pending.first_key_value() {
            if o > self.got_chars {
                return;
            }
            let Some((o, s)) = self.pending.pop_first() else {
                return;
            };
            let cur_have = self.got_chars;
            let s_len = s.chars().count();
            if o + s_len <= cur_have {
                if slice_chars_ref(&self.got, o, o + s_len) != s {
                    self.stop("the same part of the reply arrived with different text");
                    return;
                }
                continue;
            }
            let overlap = cur_have - o;
            if slice_chars_ref(&self.got, o, cur_have) != slice_chars_ref(&s, 0, overlap) {
                self.stop("the same part of the reply arrived with different text");
                return;
            }
            self.got.push_str(slice_chars_ref(&s, overlap, s_len));
            self.got_chars += s_len - overlap;
        }
    }

    fn emit(&mut self) -> String {
        if self.diverged.is_some() {
            return String::new();
        }
        if self.got.len() <= self.text.len() {
            if !self.text.starts_with(&self.got) {
                return self.stop("the model started its reply over with different lines");
            }
            return String::new();
        }
        if !self.got.starts_with(&self.text) {
            return self.stop("the model started its reply over with different lines");
        }
        let new = self.got[self.text.len()..].to_string();
        self.text.push_str(&new);
        new
    }

    fn stop(&mut self, why: &str) -> String {
        self.diverged = Some(why.to_string());
        String::new()
    }
}

/// Request snapshot handed to the host's planner for one turn.
#[derive(Debug, Clone, PartialEq)]
pub struct TurnRequest {
    pub task: String,
    pub turn: usize,
    pub max_turns: usize,
    pub frames: Vec<FrameSnapshot>,
    pub table: Option<ElementTableSnapshot>,
    pub confirmed_history: Vec<String>,
    pub confirmed_has_element_names: bool,
    pub feedback: Vec<String>,
    pub hints: Vec<String>,
    pub transcript: Vec<String>,
    pub held_keys: BTreeSet<String>,
    pub dry_run: bool,
    pub guide: bool,
    pub space: CoordinateSpaceMode,
    pub platform: Platform,
    pub language: String,
    pub max_tokens: usize,
}

/// Parsed item yielded from a planner turn.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
pub enum ParsedLine {
    Command(LoopCommand),
    Rejected { raw: String, reason: String },
}

/// Output returned by [`LoopHost::plan_turn`].
#[derive(Debug, Clone, Default)]
pub struct TurnStreamOutcome {
    pub items: Vec<ParsedLine>,
    /// Raw trailing buffer if the provider stopped at `max_tokens`.
    pub truncated_tail: Option<String>,
    /// Unfilled gap count if a guarded stream ended incomplete.
    pub stream_missing_chunks: usize,
    /// Divergence reason if a retried stream contradicted already-run lines.
    pub stream_diverged: Option<String>,
    /// Non-command prose lines ignored by the parser.
    pub prose: Vec<String>,
    /// Whether any non-whitespace reply text arrived.
    pub saw_text: bool,
    pub headers_t: Option<f64>,
    pub provider_name: String,
}

/// Error returned by the planner during a turn.
#[derive(Debug, Error, Clone, PartialEq)]
#[error("{message}")]
pub struct PlannerError {
    pub message: String,
    pub provider_name: String,
    /// True when the model server failed to parse the reply (eligible for 1 retry).
    pub unreadable_reply: bool,
    /// Optional transient blip delay in seconds (eligible for 1 retry).
    pub blip_wait_s: Option<f64>,
    /// Optional actionable next step appended to the final error message.
    pub next_step: Option<String>,
    /// True when the error originated in the model call (rather than dispatcher/host).
    pub is_model_failure: bool,
}

impl PlannerError {
    pub fn model(provider: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            provider_name: provider.into(),
            unreadable_reply: false,
            blip_wait_s: None,
            next_step: None,
            is_model_failure: true,
        }
    }
}

/// Answer returned by the verification / replan / act-or-wait decider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeciderAnswer {
    pub name: String,
    pub probability: Option<f64>,
    pub choice: Option<String>,
    pub latency_ms: f64,
    pub backend: String,
}

/// Error returned by the decider.
#[derive(Debug, Error, Clone, PartialEq)]
#[error("{message}")]
pub struct DeciderError {
    pub message: String,
    pub blip_wait_s: Option<f64>,
}

/// Structured telemetry event emitted by [`BrainLoop`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryEvent {
    pub kind: String,
    pub turn: Option<usize>,
    pub detail: String,
}

impl TelemetryEvent {
    pub fn new(kind: impl Into<String>, turn: Option<usize>, detail: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            turn,
            detail: detail.into(),
        }
    }
}

// ============================================================================
// Host Traits (Sans-I/O Dependency Injection)
// ============================================================================

/// Frontmost application and window inspection/activation interface (`act/focus.py`).
pub trait FrontAppReader {
    fn front_pid(&self) -> Option<u32>;
    fn front_window(&self) -> Option<WindowId> {
        None
    }
    fn window_at(&self, _x: i32, _y: i32) -> Option<WindowId> {
        None
    }
    fn window_alive(&self, _win: WindowId) -> bool {
        false
    }
    fn window_title(&self, _win: WindowId) -> Option<String> {
        None
    }
    fn app_name(&self, _pid: u32) -> Option<String> {
        None
    }
    fn bundle_id(&self, _pid: u32) -> Option<String> {
        None
    }
    fn transient_front(&self) -> Option<TransientKind> {
        None
    }
    fn supports_window_readers(&self) -> bool {
        false
    }
    fn bring_to_front(&mut self, _pid: u32) -> Option<String> {
        None
    }
    fn bring_window_to_front(&mut self, _win: WindowId) -> Option<String> {
        None
    }
}

/// Host environment trait driving [`BrainLoop`].
pub trait LoopHost {
    /// Session clock in seconds.
    fn clock_now(&self) -> f64;
    /// Monotonic clock in seconds (for prompt grace windows and hold timers).
    fn monotonic_now(&self) -> f64 {
        self.clock_now()
    }
    /// Advances time / sleeps for `seconds` (no-op or virtual clock advance in tests).
    fn sleep(&mut self, _seconds: f64) {}

    /// Waits for the initial frame at run start.
    fn wait_first_frame(&mut self, timeout_s: f64) -> Option<FrameSnapshot>;
    /// Returns up to `n` most recent frames (oldest first).
    fn latest_frames(&self, n: usize) -> Vec<FrameSnapshot>;
    /// Returns the newest frame in the ring.
    fn newest_frame(&self) -> Option<FrameSnapshot> {
        self.latest_frames(1).pop()
    }
    /// Monotonic count of changed frames recorded by the ring.
    fn ring_changes(&self) -> Option<u64> {
        None
    }
    /// Sequence number of the newest frame in the ring.
    fn ring_seq(&self) -> Option<u64> {
        self.newest_frame().map(|f| f.seq)
    }

    /// Returns `(reason, since_session_t)` while the client holds screen frames.
    fn frames_held(&self) -> Option<(String, f64)> {
        None
    }
    /// Returns `true` if `frame` belongs to an active (post-hold) capture generation.
    fn frame_ready(&self, _frame: &FrameSnapshot) -> bool {
        true
    }

    /// Reads the accessibility element table for `frame`.
    fn element_table_for(&mut self, _frame: &FrameSnapshot) -> Option<ElementTableSnapshot> {
        None
    }
    /// Returns the latest known element table without waiting.
    fn latest_element_table(&self) -> Option<ElementTableSnapshot> {
        None
    }
    /// True if this session expects accessibility element tables from the client.
    fn reads_tables(&self) -> bool {
        false
    }
    /// Latest client-reported focused element, if fresh.
    fn client_focus(&self) -> Option<LoopElement> {
        None
    }
    /// Raw client focus report even if held back after an app switch.
    fn raw_client_focus(&self) -> Option<LoopElement> {
        self.client_focus()
    }
    /// True if another app came to the front after focus was planned and no fresh report arrived.
    fn focus_unknown_after_switch(&self) -> bool {
        false
    }

    fn frontmost_app(&self) -> Option<String> {
        None
    }
    fn fresh_front(&self) -> Option<String> {
        self.frontmost_app()
    }
    fn front_bundle(&self) -> Option<String> {
        None
    }
    fn notes_app(&self) -> Option<String> {
        self.frontmost_app()
    }
    fn clicks_keep_app(&self) -> bool {
        false
    }
    fn front_app(&mut self) -> Option<&mut dyn FrontAppReader> {
        None
    }
    fn answers_at_terminal(&self) -> bool {
        false
    }

    fn is_killswitch_stopped(&self) -> bool {
        false
    }
    fn killswitch_reason(&self) -> Option<String> {
        None
    }
    fn trigger_killswitch(&mut self, _reason: &str) {}
    fn user_idle_s(&self) -> Option<f64> {
        None
    }

    fn max_type_chars(&self) -> Option<usize> {
        None
    }
    fn gate_held_keys(&self) -> BTreeSet<String> {
        BTreeSet::new()
    }
    fn gate_set_held_keys(&mut self, _held: BTreeSet<String>) {}
    fn gate_typed_in_task(&self) -> bool {
        false
    }
    fn gate_confirmations_enabled(&self) -> bool {
        true
    }
    fn gate_send_combos(&self) -> Vec<BTreeSet<String>> {
        Vec::new()
    }
    fn has_decider(&self) -> bool {
        true
    }

    /// Runs safety gate risk assessment for `cmd`.
    fn assess_command(
        &mut self,
        _cmd: &LoopCommand,
        _frame: &FrameSnapshot,
        _context: &str,
        _plan: &PlanAssessmentInput,
        _allow_fast: bool,
    ) -> GateVerdict {
        GateVerdict::allow("default allow")
    }
    /// Finalizes a verdict (including asking the user if `Confirm`).
    fn finalize_verdict(&mut self, _cmd: &LoopCommand, assessed: GateVerdict) -> GateVerdict {
        assessed
    }
    /// Interactive terminal confirmation used for `_ask_terminal` and `_ask_to_adopt`.
    /// Returns `None` if no terminal confirmation callback is configured.
    fn confirm_terminal(&mut self, _cmd: &LoopCommand, _verdict: &GateVerdict) -> Option<bool> {
        None
    }

    /// Executes one command on the client/OS.
    fn execute_command(&mut self, cmd: &LoopCommand, frame: &FrameSnapshot) -> ExecOutcome;
    /// Releases all held OS keys/buttons and returns descriptions of released events.
    fn release_all_held(&mut self) -> Vec<String> {
        Vec::new()
    }
    /// True when the executor guaranteed it posted zero input before returning `error`.
    fn posted_nothing(&self, _cmd: &LoopCommand, _error: &str) -> bool {
        false
    }
    /// True when a failed line may have partially executed (default: only `NO_ACKNOWLEDGEMENT`).
    fn may_have_sent(&self, _cmd: &LoopCommand, error: &str) -> bool {
        error == NO_ACKNOWLEDGEMENT
    }

    /// Runs a settle/wait step (`ActOrWait.wait`).
    fn settle_wait(
        &mut self,
        _since_t: f64,
        _client_t: Option<f64>,
        _rule: SettleRule,
    ) -> StepWaitOutcome {
        StepWaitOutcome::settled(0.0, self.newest_frame())
    }
    /// Runs an early-wait step after the overlapped decider reported the screen not ready.
    fn early_wait(&mut self, since_t: f64, _reason: &str, rule: SettleRule) -> StepWaitOutcome {
        self.settle_wait(since_t, None, rule)
    }

    /// Requests one planner turn and returns its parsed stream outcome.
    fn plan_turn(&mut self, request: &TurnRequest) -> Result<TurnStreamOutcome, PlannerError>;

    /// Asks the decision model one or more questions (`step_done`, `needs_replan`, etc.).
    fn decide(
        &mut self,
        _questions: &[&str],
        _text: &str,
        _frame: &FrameSnapshot,
    ) -> Result<Vec<DeciderAnswer>, DeciderError> {
        Ok(Vec::new())
    }

    /// Optional fast-path element-table completion proof (`table_proof.py`).
    fn try_table_proof(
        &mut self,
        _task: &str,
        _turn: usize,
        _frame: &FrameSnapshot,
        _confirmed: &[String],
    ) -> Option<f64> {
        None
    }

    /// Draw budget hooks (`draw.DrawBudget`).
    fn new_turn_draw_budget(&mut self) {}
    fn check_draw_budget(&mut self, _cmd: &LoopCommand, _now: f64) -> Option<String> {
        None
    }
    fn release_draw_budget(&mut self, _cmd: &LoopCommand) {}

    /// Streaming `say` hooks.
    fn on_say_partial(&mut self, _text: &str) {}
    fn on_say_withdraw(&mut self) {}

    /// Structured telemetry hook.
    fn on_log(&mut self, _event: TelemetryEvent) {}
}

// ============================================================================
// Precompiled Regex Bank (Zero Lookaround -> Guaranteed Valid in regex-automata)
// ============================================================================

struct LoopPatterns {
    deictic: Regex,
    chat_apps: Regex,
    send_task_direct: Regex,
    word_message: Regex,
    word_text: Regex,
    tell_or_ask: Regex,
    send_target: Regex,
    commit_task: Regex,
    commit_kinds: Vec<(Regex, &'static str)>,
    names_send: Regex,
    pay_task: Regex,
    mail_apps: Regex,
    mail_only_apps: Regex,
    mail_field_name: Regex,
    mail_app_field_name: Regex,
    search_field: Regex,
    message_field: Regex,
    composer_name: Regex,
    show_task: Regex,
    find_task: Regex,
    action_after: Regex,
    mark_task: Regex,
    mark_action: Regex,
    question_task: Regex,
    app_search_macos: Regex,
    app_search_windows: Regex,
    app_search_linux: Regex,
    browser_apps: Regex,
    sensitive_field: Regex,
}

fn patterns() -> &'static LoopPatterns {
    static PATS: OnceLock<LoopPatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static ff_loop regex");
        LoopPatterns {
            deictic: rx(r"(?i)\b(?:this|that|these|those|here|there|it)\b"),
            chat_apps: rx(
                r"(?i)whatsapp|messages|imessage|slack|telegram|signal|discord|teams|messenger|wechat|skype|mail|outlook|thunderbird|spark|superhuman|mimestream",
            ),
            send_task_direct: rx(
                r"(?i)\b(?:send|sends|sent|messages|messaging|reply|replies|respond|responds|responding|answer|answers|answering|write back|write to \w+|e-?mail|mail|dm|chat|post|tweet|texting|ping|notify|let \w+ know|whatsapp|imessage|slack|telegram|envoyer|envoie|envoies|envoyez|envoi|réponds|répondre|écris|écrire|dis|dites|enviar|envía|envia|manda|mandar|mensaje|responde|responder|escribe|escribir|dile|senden|schick|schicke|schreib|schreibe|antworte|nachricht)\b",
            ),
            word_message: rx(r"(?i)\bmessage\b"),
            word_text: rx(r"(?i)\btext\b"),
            tell_or_ask: rx(r"(?i)\b(?:tell|ask) (\w+)\b"),
            send_target: rx(r"(?i)\b(?:send|submit|post|reply|envoyer|enviar|senden|invia)\b"),
            commit_task: rx(
                r"(?i)\b(?:send|sends|submit|submits|reply|replies|respond|forward|post|publish|tweet|pay|pays|buy|purchase|order|checkout|check out|book|reserve|donate|subscribe|sign up|register|apply|envoyer|envoie|envoyez|répondre|réponds|transférer|payer|acheter|commander|enviar|envía|envia|responder|reenviar|pagar|comprar|pedir|senden|schick|schicke|absenden|antworte|weiterleiten|bezahlen|kaufen|bestellen)\b",
            ),
            commit_kinds: vec![
                (
                    rx(r"(?i)\b(?:reply|replies|respond|répondre|réponds|responder|antworte)\b"),
                    "send a reply",
                ),
                (
                    rx(r"(?i)\b(?:forward|transférer|reenviar|weiterleiten)\b"),
                    "forward a message",
                ),
                (
                    rx(r"(?i)\b(?:submit|submits|register|apply|sign up)\b"),
                    "submit a form",
                ),
                (rx(r"(?i)\b(?:post|publish|tweet)\b"), "post it"),
                (rx(r"(?i)\b(?:book|reserve)\b"), "make a booking"),
            ],
            names_send: rx(
                r"(?i)\b(?:send\w*|sent|envo\w*|envi[aeo]\w*|envía\w*|mand[ae]\w*|schick\w*|absenden|senden|invia\w*)\b",
            ),
            pay_task: rx(
                r"(?i)\b(?:pay|pays|buy|purchase|order|checkout|check out|donate|subscribe|payer|acheter|commander|pagar|comprar|pedir|bezahlen|kaufen|bestellen)\b",
            ),
            mail_apps: rx(
                r"(?i)\b(?:mail|outlook|olk|thunderbird|spark|superhuman|mimestream|airmail|mailspring)\b",
            ),
            mail_only_apps: rx(
                r"(?i)\b(?:mail|outlook|olk|superhuman|mimestream|airmail|mailspring)\b",
            ),
            mail_field_name: rx(
                r"(?i)^\W*(?:(?:message |mail |e-?mail )?body|to|cc|bcc|(?:to )?recipients?)\W*$",
            ),
            mail_app_field_name: rx(r"(?i)^\W*subject\W*$"),
            search_field: rx(r"(?i)search|find|filter|look ?up|recherche|buscar|suche"),
            message_field: rx(r"(?i)\b(?:messag\w*|repl(?:y|ies)|compos\w*|comments?|post)\b"),
            composer_name: rx(
                r"(?i)^\W*(?:message|reply|compose|(?:type|write|send) a (?:message|reply))\b",
            ),
            show_task: rx(
                r"(?i)(?:\b(?:show (?:me|us)|where|circle|highlight|point out|point (?:to|at)|draw|drawing|underline|annotate|diagram|locate|outline|où|montre[zr]?|montre-moi|entoure[zr]?|encercle[zr]?|surligne[zr]?|souligne[zr]?|indique-moi|pointe[zr]?|d[oó]nde|mu[eé]strame|ens[eé][nñ]ame|se[nñ]ala|rodea|resalta|subraya|ind[ií]came|wo|zeig(?:e)?(?: mir)?|umkreise|hebe|unterstreiche)\b|^\W*(?:(?:please|pls|can you|could you)\b\W*)*box\b|\bbox (?:the|it|this|that|them|around|each|every|all)\b)",
            ),
            find_task: rx(
                r"(?i)\b(?:find|which|trouve[zr]?|quel(?:le)?s?|encuentra|cu[aá]l(?:es)?|finde|welche[rsnm]?)\b",
            ),
            action_after: rx(
                r"(?i)\b(?:press|click|tap|open|select|delete|remove|close|skip|play|download|install|send|submit|type|enter|fill|turn|enable|disable|toggle|buy|add|run|launch|start|stop|save|copy|paste|accept|dismiss|change|set|use|clique[zr]?|appuie[zr]?|ouvre[zr]?|ferme[zr]?|supprime[zr]?|lance[zr]?|envoie[zr]?|pulsa|presiona|haz|abre|cierra|borra|elimina|env[ií]a|klicke?|dr[uü]cke?|[oö]ffne|schlie(?:ß|ss)e|l[oö]sche|sende|starte)\b",
            ),
            mark_task: rx(r"(?i)\b(?:mark|marca|markiere)\b"),
            mark_action: rx(
                r"(?i)\b(?:mark|marca|markiere)\b.*\b(?:as|read|unread|done|complete|spam|como|le[ií]do|als|gelesen)\b",
            ),
            question_task: rx(
                r"(?i)^\W*(?:(?:hey|hi|ok|okay|so|please)\b\W*)*(?:what|what's|whats|which|who|whose|where|why|how|when|is|are|does|do|did|explain|describe|tell me|identify)\b",
            ),
            app_search_macos: rx(r"(?i)^spotlight$"),
            app_search_windows: rx(
                r"(?i)^(?:search|searchhost|searchapp|start|startmenuexperiencehost)(?:\.exe)?$",
            ),
            app_search_linux: rx(r"(?i)^(?:gnome-shell|plasmashell|krunner)$"),
            browser_apps: rx(
                r"(?i)\b(?:safari|chrome|google chrome|chromium|firefox|edge|msedge|brave|arc|opera|vivaldi|zen|orion|waterfox|librewolf)\b",
            ),
            sensitive_field: rx(
                r"(?i)\b(?:password|passcode|pin|secret|token|api[- ]?key|credit card|card number|cvv|cvc|expiry|expiration|iban|ssn|social security|signature|sign in|log in)\b",
            ),
        }
    })
}

// ============================================================================
// Pure Helper Functions & Classifiers
// ============================================================================

/// UTF-8-safe character truncation.
pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => s[..idx].to_string(),
        None => s.to_string(),
    }
}

/// UTF-8-safe trailing character slice (equivalent to Python `s[-max_chars:]`).
pub fn tail_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    match s.char_indices().rev().nth(max_chars - 1) {
        Some((idx, _)) => s[idx..].to_string(),
        None => s.to_string(),
    }
}

/// UTF-8-safe borrowed character range slice `[start..end)`.
fn slice_chars_ref(s: &str, start: usize, end: usize) -> &str {
    if start >= end {
        return "";
    }
    let mut chars = s.char_indices();
    let Some((start_byte, _)) = chars.nth(start) else {
        return "";
    };
    let end_byte = chars.nth(end - start - 1).map_or(s.len(), |(idx, _)| idx);
    &s[start_byte..end_byte]
}

fn contains_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    let n = needle.len();
    if n == 0 {
        return true;
    }
    haystack
        .as_bytes()
        .windows(n)
        .any(|w| w.eq_ignore_ascii_case(needle.as_bytes()))
}

fn ends_with_ignore_ascii_case(haystack: &str, suffix: &str) -> bool {
    let n = suffix.len();
    haystack.len() >= n
        && haystack.as_bytes()[haystack.len() - n..].eq_ignore_ascii_case(suffix.as_bytes())
}

fn strip_prefix_ignore_ascii_case<'a>(haystack: &'a str, prefix: &str) -> Option<&'a str> {
    let n = prefix.len();
    if haystack.len() >= n && haystack.as_bytes()[..n].eq_ignore_ascii_case(prefix.as_bytes()) {
        Some(&haystack[n..])
    } else {
        None
    }
}

fn append_capped(buf: &mut String, extra: &str, cap: usize) {
    buf.push_str(extra);
    if buf.len() > cap
        && let Some((idx, _)) = buf.char_indices().rev().nth(cap)
    {
        let cut = idx + buf[idx..].chars().next().map_or(0, char::len_utf8);
        buf.drain(..cut);
    }
}

/// Strips left/right side prefixes from modifier key names (`lshift` -> `shift`).
pub fn unside_key(key: &str) -> String {
    let lower = key.trim().to_ascii_lowercase();
    match lower.as_str() {
        "lcmd" | "rcmd" | "left_cmd" | "right_cmd" | "lwin" | "rwin" | "win" | "super" | "meta"
        | "command" => "cmd".to_string(),
        "lcontrol" | "rcontrol" | "lctrl" | "rctrl" | "ctrl" | "left_control" | "right_control" => {
            "control".to_string()
        }
        "loption" | "roption" | "lalt" | "ralt" | "alt" | "left_option" | "right_option"
        | "left_alt" | "right_alt" => "option".to_string(),
        "lshift" | "rshift" | "left_shift" | "right_shift" => "shift".to_string(),
        "esc" => "escape".to_string(),
        "bksp" | "backspace" => "delete".to_string(),
        _ => lower,
    }
}

/// True if `key` is a modifier key.
pub fn is_modifier_key(key: &str) -> bool {
    let u = unside_key(key);
    MODIFIER_KEYS.contains(&u.as_str())
}

/// Normalizes a key chord for comparison: unsides modifiers and drops `fn`/`globe`.
pub fn chord_keys<'a, I>(keys: I) -> BTreeSet<String>
where
    I: IntoIterator<Item = &'a str>,
{
    keys.into_iter()
        .map(unside_key)
        .filter(|k| !k.is_empty() && k != "fn" && k != "globe")
        .collect()
}

/// Maps a typed character to the key name used when a chord modifier is held.
pub fn typed_key(ch: char) -> String {
    match ch {
        '\x1b' => "escape".to_string(),
        '\n' | '\r' => "return".to_string(),
        '\t' => "tab".to_string(),
        ' ' => "space".to_string(),
        _ => ch.to_ascii_lowercase().to_string(),
    }
}

/// Expands `cmd` combined with currently held keys into the chords it puts down.
pub fn shortcut_chords(cmd: &LoopCommand, held: &BTreeSet<String>) -> Vec<BTreeSet<String>> {
    match cmd.verb {
        LoopVerb::Press => {
            let mut set = chord_keys(cmd.keys.iter().map(String::as_str));
            for k in held {
                let u = unside_key(k);
                if !u.is_empty() && u != "mouse" && u != "fn" && u != "globe" {
                    set.insert(u);
                }
            }
            vec![set]
        }
        LoopVerb::Hold if cmd.key.as_deref() != Some("mouse") => {
            let mut set = BTreeSet::new();
            if let Some(k) = &cmd.key {
                let u = unside_key(k);
                if !u.is_empty() && u != "fn" && u != "globe" {
                    set.insert(u);
                }
            }
            for k in held {
                let u = unside_key(k);
                if !u.is_empty() && u != "mouse" && u != "fn" && u != "globe" {
                    set.insert(u);
                }
            }
            vec![set]
        }
        LoopVerb::Type | LoopVerb::ElType => {
            if held.is_empty() {
                return Vec::new();
            }
            let down: BTreeSet<String> = held
                .iter()
                .map(|k| unside_key(k))
                .filter(|k| !k.is_empty() && k != "mouse" && k != "fn" && k != "globe")
                .collect();
            if !down.iter().any(|k| CHORD_MODIFIERS.contains(&k.as_str())) {
                return Vec::new();
            }
            cmd.text
                .chars()
                .map(|ch| {
                    let mut set = down.clone();
                    let tk = unside_key(&typed_key(ch));
                    if !tk.is_empty() && tk != "fn" && tk != "globe" {
                        set.insert(tk);
                    }
                    set
                })
                .collect()
        }
        _ => Vec::new(),
    }
}

fn chord_set(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn matches_combos(
    keys: &BTreeSet<String>,
    combos: &[BTreeSet<String>],
    exact: &[BTreeSet<String>],
) -> bool {
    combos.iter().any(|c| {
        if exact.iter().any(|e| e == c) {
            keys == c
        } else {
            c.is_subset(keys)
        }
    })
}

struct PlatformCombos {
    global: (Vec<BTreeSet<String>>, Vec<BTreeSet<String>>),
    screenshot: Vec<BTreeSet<String>>,
    app_search: Vec<BTreeSet<String>>,
    address_bar: Vec<BTreeSet<String>>,
}

struct ComboBank {
    macos: PlatformCombos,
    windows: PlatformCombos,
    linux: PlatformCombos,
}

fn combo_bank() -> &'static ComboBank {
    static BANK: OnceLock<ComboBank> = OnceLock::new();
    BANK.get_or_init(|| {
        let macos = PlatformCombos {
            global: (
                vec![
                    chord_set(&["cmd", "space"]),
                    chord_set(&["cmd", "option", "space"]),
                    chord_set(&["cmd", "tab"]),
                    chord_set(&["cmd", "shift", "tab"]),
                    // SESSION_COMBOS_MACOS
                    chord_set(&["control", "cmd", "q"]),
                    chord_set(&["cmd", "shift", "q"]),
                    chord_set(&["cmd", "option", "shift", "q"]),
                    chord_set(&["cmd", "option", "escape"]),
                    chord_set(&["cmd", "option", "shift", "escape"]),
                    // SYSTEM_COMBOS_MACOS
                    chord_set(&["cmd", "option", "d"]),
                    chord_set(&["cmd", "f5"]),
                    chord_set(&["cmd", "option", "f5"]),
                    chord_set(&["control", "f2"]),
                    chord_set(&["control", "f3"]),
                    chord_set(&["control", "f8"]),
                ],
                vec![
                    chord_set(&["cmd", "space"]),
                    chord_set(&["cmd", "option", "space"]),
                ],
            ),
            screenshot: vec![
                chord_set(&["cmd", "shift", "3"]),
                chord_set(&["cmd", "shift", "4"]),
                chord_set(&["cmd", "shift", "5"]),
            ],
            app_search: vec![chord_set(&["cmd", "space"])],
            address_bar: vec![chord_set(&["cmd", "l"]), chord_set(&["cmd", "t"])],
        };

        let mut win_global = vec![
            chord_set(&["cmd"]),
            chord_set(&["cmd", "s"]),
            chord_set(&["cmd", "r"]),
            chord_set(&["cmd", "tab"]),
            chord_set(&["control", "escape"]),
            chord_set(&["option", "tab"]),
            chord_set(&["option", "shift", "tab"]),
            chord_set(&["option", "escape"]),
        ];
        for k in [
            "q", "e", "d", "m", "x", "i", "l", "v", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        ] {
            win_global.push(chord_set(&["cmd", k]));
        }
        let windows = PlatformCombos {
            global: (win_global, vec![chord_set(&["cmd"])]),
            screenshot: vec![
                chord_set(&["cmd", "shift", "s"]),
                chord_set(&["cmd", "g"]),
                chord_set(&["cmd", "option", "r"]),
            ],
            app_search: vec![
                chord_set(&["cmd"]),
                chord_set(&["cmd", "s"]),
                chord_set(&["control", "escape"]),
            ],
            address_bar: vec![
                chord_set(&["control", "l"]),
                chord_set(&["control", "t"]),
                chord_set(&["option", "d"]),
            ],
        };

        let linux = PlatformCombos {
            global: (
                vec![
                    chord_set(&["cmd"]),
                    chord_set(&["cmd", "space"]),
                    chord_set(&["cmd", "tab"]),
                    chord_set(&["cmd", "l"]),
                    chord_set(&["cmd", "d"]),
                    chord_set(&["option", "tab"]),
                    chord_set(&["option", "shift", "tab"]),
                    chord_set(&["option", "escape"]),
                    chord_set(&["option", "f2"]),
                ],
                vec![chord_set(&["cmd"])],
            ),
            screenshot: Vec::new(),
            app_search: vec![
                chord_set(&["cmd"]),
                chord_set(&["cmd", "space"]),
                chord_set(&["option", "f2"]),
            ],
            address_bar: vec![
                chord_set(&["control", "l"]),
                chord_set(&["control", "t"]),
                chord_set(&["option", "d"]),
            ],
        };

        ComboBank {
            macos,
            windows,
            linux,
        }
    })
}

fn platform_combos(platform: Platform) -> &'static PlatformCombos {
    let bank = combo_bank();
    match platform {
        Platform::MacOs => &bank.macos,
        Platform::Windows => &bank.windows,
        Platform::Linux => &bank.linux,
    }
}

fn global_combos(platform: Platform) -> &'static (Vec<BTreeSet<String>>, Vec<BTreeSet<String>>) {
    &platform_combos(platform).global
}

fn screenshot_combos(platform: Platform) -> &'static [BTreeSet<String>] {
    &platform_combos(platform).screenshot
}

fn app_search_combos(platform: Platform) -> &'static [BTreeSet<String>] {
    &platform_combos(platform).app_search
}

fn address_bar_combos(platform: Platform) -> &'static [BTreeSet<String>] {
    &platform_combos(platform).address_bar
}

/// True if `cmd` puts down a system-wide shortcut on `platform`.
pub fn is_global_shortcut(cmd: &LoopCommand, platform: Platform, held: &BTreeSet<String>) -> bool {
    let chords = shortcut_chords(cmd, held);
    if chords.is_empty() {
        return false;
    }
    let (combos, exact) = global_combos(platform);
    chords
        .iter()
        .any(|keys| matches_combos(keys, combos, exact))
}

/// True if `cmd` is refused by Private Drive (system shortcut or screenshot chord).
pub fn is_private_drive_shortcut(
    cmd: &LoopCommand,
    platform: Platform,
    held: &BTreeSet<String>,
) -> bool {
    let chords = shortcut_chords(cmd, held);
    if chords.is_empty() {
        return false;
    }
    let (global, exact) = global_combos(platform);
    if chords
        .iter()
        .any(|keys| matches_combos(keys, global, exact))
    {
        return true;
    }
    let combos = screenshot_combos(platform);
    chords.iter().any(|keys| matches_combos(keys, combos, &[]))
}

/// Returns whether Linux `XDG_CURRENT_DESKTOP` indicates GNOME or KDE (Super opens a launcher).
pub fn linux_desktop_has_launcher() -> bool {
    let Ok(desktops) = std::env::var("XDG_CURRENT_DESKTOP") else {
        return false;
    };
    desktops.split(':').any(|d| {
        let trimmed = d.trim();
        LAUNCHER_DESKTOPS
            .iter()
            .any(|ld| trimmed.eq_ignore_ascii_case(ld))
    })
}

/// Classifies a typed value from the reason string produced by the safety gate.
pub fn typed_kind(reason: Option<&str>) -> &'static str {
    let r = reason.unwrap_or("");
    if r.contains("password field") {
        "password"
    } else if r.contains("credentials") {
        "credential"
    } else if r.contains("payment") {
        "payment"
    } else {
        "text"
    }
}

/// True if `text` contains a carriage return or line feed.
pub fn has_line_break(text: &str) -> bool {
    text.contains('\n') || text.contains('\r')
}

/// Index of the first control character other than `\n`/`\r` that may move focus out of a field.
pub fn leaves_field_at(text: &str) -> Option<usize> {
    text.char_indices()
        .find(|&(_, ch)| (ch.is_control() && ch != '\n' && ch != '\r') || ch == '\x19')
        .map(|(idx, _)| idx)
}

/// True if `keys` represents an in-place text editing key (Backspace, arrows, Home/End, Select All).
pub fn edits_in_place(keys: &BTreeSet<String>) -> bool {
    let mut has_non_shift = false;
    let mut all_edit_nav = true;
    for k in keys {
        if k != "shift" {
            has_non_shift = true;
            if !matches!(
                k.as_str(),
                "delete" | "forwarddelete" | "left" | "right" | "up" | "down" | "home" | "end"
            ) {
                all_edit_nav = false;
                break;
            }
        }
    }
    if has_non_shift && all_edit_nav {
        return true;
    }
    if keys.len() == 2 && (keys.contains("cmd") || keys.contains("control")) {
        return keys.contains("a")
            || keys.contains("c")
            || keys.contains("x")
            || keys.contains("z")
            || keys.contains("delete")
            || keys.contains("forwarddelete")
            || keys.contains("left")
            || keys.contains("right");
    }
    false
}

/// True if `keys` is a paste shortcut (`cmd+v` or `control+v`).
pub fn pastes_chord(keys: &BTreeSet<String>) -> bool {
    keys.contains("v") && (keys.contains("cmd") || keys.contains("control"))
}

/// True if `cmd` is guaranteed to keep keyboard input in the same app (`loop.py:keeps_app`).
pub fn keeps_app(
    cmd: &LoopCommand,
    hit: Option<&LoopElement>,
    focus: Option<&LoopElement>,
    held: &BTreeSet<String>,
    clicks_keep_app: bool,
) -> bool {
    if held.iter().any(|k| CHORD_MODIFIERS.contains(&k.as_str())) {
        return false;
    }
    match cmd.verb {
        LoopVerb::Move | LoopVerb::Scroll => cmd.x.is_none() || hit.is_some(),
        LoopVerb::Wait
        | LoopVerb::Say
        | LoopVerb::Note
        | LoopVerb::Point
        | LoopVerb::Inspect
        | LoopVerb::Type => true,
        LoopVerb::Click
        | LoopVerb::Double
        | LoopVerb::ElFocus
        | LoopVerb::ElType
        | LoopVerb::ElPress => {
            let el = if matches!(
                cmd.verb,
                LoopVerb::ElFocus | LoopVerb::ElType | LoopVerb::ElPress
            ) {
                cmd.element.as_ref()
            } else {
                hit
            };
            clicks_keep_app && el.is_some_and(LoopElement::is_text_role)
        }
        LoopVerb::Press => {
            let keys = chord_keys(cmd.keys.iter().map(String::as_str));
            !keys.iter().any(|k| CHORD_MODIFIERS.contains(&k.as_str()))
                && focus.is_some_and(LoopElement::is_text_role)
        }
        _ => false,
    }
}

/// True if `text` starts with a URI scheme (`scheme:...`).
pub fn has_url_scheme(text: &str) -> bool {
    let t = text.trim();
    let Some(colon) = t.find(':') else {
        return false;
    };
    if colon == 0 {
        return false;
    }
    let scheme = &t[..colon];
    let mut chars = scheme.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphabetic()
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '.' | '-'))
}

/// Canonicalizes an `open` URL key: lowercases scheme & host, strips single trailing `/`, preserves path case.
pub fn open_address(text: &str) -> String {
    let t = text.trim();
    if !has_url_scheme(t) {
        return t.to_string();
    }
    let colon = t.find(':').unwrap_or(0);
    let after_colon = &t[colon + 1..];
    let (prefix_len, host_and_rest) = if let Some(rest) = after_colon.strip_prefix("//") {
        (colon + 3, rest)
    } else {
        (colon + 1, after_colon)
    };
    let host_end = host_and_rest
        .find(['/', '?', '#'])
        .unwrap_or(host_and_rest.len());
    let scheme_part = &t[..prefix_len];
    let host = &host_and_rest[..host_end];
    let rest = &host_and_rest[host_end..];
    let rest = if rest == "/" { "" } else { rest };
    let mut out = String::with_capacity(scheme_part.len() + host.len() + rest.len());
    for b in scheme_part.bytes() {
        out.push(b.to_ascii_lowercase() as char);
    }
    for ch in host.chars() {
        out.push(ch.to_ascii_lowercase());
    }
    out.push_str(rest);
    out
}

/// True if `utterance` contains a deictic reference (`this`, `that`, `here`, `it`, ...).
pub fn has_deictic(utterance: &str) -> bool {
    patterns().deictic.is_match(utterance)
}

/// True if the task asks to be shown, located, or highlighted rather than acted upon.
pub fn is_show_task(task: &str) -> bool {
    let pats = patterns();
    if pats.show_task.is_match(task)
        || (pats.mark_task.is_match(task) && !pats.mark_action.is_match(task))
    {
        return true;
    }
    if let Some(m) = pats.find_task.find(task) {
        return !pats.action_after.is_match(&task[m.end()..]);
    }
    false
}

/// True if the task is phrased as a question that a spoken answer can satisfy.
pub fn is_question_task(task: &str) -> bool {
    patterns().question_task.is_match(task)
}

/// True if `task` is about sending a message, email, reply, or chat.
///
/// Mirrors `SEND_TASK` in `loop.py` without requiring lookaround regex assertions.
pub fn is_send_task(task: &str) -> bool {
    let pats = patterns();
    if pats.send_task_direct.is_match(task) {
        return true;
    }
    // `(?<!error )(?<!commit )(?<!log )message`
    for m in pats.word_message.find_iter(task) {
        let before = &task[..m.start()];
        if !(ends_with_ignore_ascii_case(before, "error ")
            || ends_with_ignore_ascii_case(before, "commit ")
            || ends_with_ignore_ascii_case(before, "log "))
        {
            return true;
        }
    }
    // `text(?! (?:field|box|area|input|editor|file|into|in)\b)`
    for m in pats.word_text.find_iter(task) {
        let after = &task[m.end()..];
        let excluded = [
            " field", " box", " area", " input", " editor", " file", " into", " in",
        ]
        .iter()
        .any(|prefix| {
            strip_prefix_ignore_ascii_case(after, prefix).is_some_and(|rem| {
                rem.chars()
                    .next()
                    .is_none_or(|c| !(c.is_alphanumeric() || c == '_'))
            })
        });
        if !excluded {
            return true;
        }
    }
    // `tell (?!me\b|us\b)\w+` | `ask (?!me\b|us\b)\w+`
    for m in pats.tell_or_ask.find_iter(task) {
        let matched = &task[m.start()..m.end()];
        if let Some(word) = matched.split_whitespace().nth(1)
            && !word.eq_ignore_ascii_case("me")
            && !word.eq_ignore_ascii_case("us")
        {
            return true;
        }
    }
    false
}

pub fn is_commit_task(task: &str) -> bool {
    patterns().commit_task.is_match(task)
}

pub fn is_pay_task(task: &str) -> bool {
    patterns().pay_task.is_match(task)
}

pub fn names_send(task: &str) -> bool {
    patterns().names_send.is_match(task)
}

pub fn is_chat_app(name: &str) -> bool {
    patterns().chat_apps.is_match(name)
}

pub fn is_mail_app(name: &str) -> bool {
    patterns().mail_apps.is_match(name)
}

pub fn is_mail_only_app(name: &str) -> bool {
    patterns().mail_only_apps.is_match(name)
}

pub fn is_browser_app(name: &str) -> bool {
    patterns().browser_apps.is_match(name)
}

/// Classifies what a task commits for the once-per-task blind-click confirmation (`_task_commit`).
pub fn task_commit_kind(task: &str, apps: &[&str]) -> Option<&'static str> {
    let pats = patterns();
    if pats.commit_task.is_match(task) {
        for (rx, kind) in &pats.commit_kinds {
            if rx.is_match(task) {
                return Some(*kind);
            }
        }
        return if pats.names_send.is_match(task) {
            Some("send a message")
        } else {
            None
        };
    }
    if pats.names_send.is_match(task) && apps.iter().any(|a| pats.mail_apps.is_match(a)) {
        return Some("send a message");
    }
    None
}

/// Normalizes a send-dedup key (collapses whitespace, lowercases).
pub fn norm_send(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for (i, word) in s.split_whitespace().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        for ch in word.chars() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    }
    out
}

/// Loose app-name match (`"Chrome"` matches `"Google Chrome"`, Finder matches folders).
pub fn same_app(opened: &str, front: &str) -> bool {
    fn clean(s: &str) -> &str {
        let t = s.trim();
        if t.len() >= 4 && t.as_bytes()[t.len() - 4..].eq_ignore_ascii_case(b".app") {
            t[..t.len() - 4].trim()
        } else {
            t
        }
    }
    let a = clean(opened);
    let b = clean(front);
    !a.is_empty()
        && !b.is_empty()
        && (contains_ignore_ascii_case(b, a)
            || contains_ignore_ascii_case(a, b)
            || b.eq_ignore_ascii_case("finder"))
}

/// Truncates and sanitizes a window/app label for terminal confirmation prompts.
pub fn format_prompt_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(60));
    let mut chars_written = 0usize;
    let mut in_space = true;
    for c in raw.chars() {
        if c.is_control() || c.is_whitespace() {
            if !in_space {
                in_space = true;
            }
        } else {
            if in_space && chars_written > 0 {
                if chars_written >= 60 {
                    break;
                }
                out.push(' ');
                chars_written += 1;
            }
            if chars_written >= 60 {
                break;
            }
            out.push(c);
            chars_written += 1;
            in_space = false;
        }
    }
    out
}

/// Extracts partial spoken text from an in-progress `say "..."` buffer while streaming.
pub fn say_so_far(buffer: &str, thinking: bool) -> Option<String> {
    let s = buffer.trim();
    if thinking || s.len() < 3 || !s.as_bytes()[..3].eq_ignore_ascii_case(b"say") {
        return None;
    }
    let after = s[3..].trim_start_matches([' ', ':']);
    let quote = after.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let body = &after[quote.len_utf8()..];
    let mut out = String::with_capacity(body.len());
    let mut chars = body.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            let next = chars.next()?; // incomplete escape: wait for next chunk
            match next {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                '"' => out.push('"'),
                '\'' => out.push('\''),
                '\\' => out.push('\\'),
                other => {
                    out.push('\\');
                    out.push(other);
                }
            }
        } else if c == quote {
            break;
        } else {
            out.push(c);
        }
    }
    if out.trim().is_empty() {
        None
    } else {
        Some(out)
    }
}

/// True when `frame`'s changed bounding rect lies wholly outside all target `wins`.
pub fn is_outside_target(
    frame: &FrameSnapshot,
    base: Option<&FrameSnapshot>,
    wins: &[[i32; 4]],
) -> bool {
    if wins.is_empty() {
        return false;
    }
    if let Some(b) = base
        && (frame.windows != b.windows || (frame.width, frame.height) != (b.width, b.height))
    {
        return false;
    }
    let Some(rect) = &frame.changed_rect else {
        return false;
    };
    if rect.len() != 4 {
        return false;
    }
    let (x, y, w, h) = (rect[0], rect[1], rect[2], rect[3]);
    !wins.iter().any(|&[wx, wy, ww, wh]| {
        x < wx.saturating_add(ww)
            && wx < x.saturating_add(w)
            && y < wy.saturating_add(wh)
            && wy < y.saturating_add(h)
    })
}

/// True when `frame` reports only a small region change (caret, counter, pointer).
pub fn is_small_change(
    frame: &FrameSnapshot,
    base: Option<&FrameSnapshot>,
    replan_min_area: f64,
) -> bool {
    if let Some(b) = base
        && (frame.windows != b.windows || (frame.width, frame.height) != (b.width, b.height))
    {
        return false;
    }
    let Some(rect) = &frame.changed_rect else {
        return false;
    };
    if rect.is_empty() {
        return true;
    }
    if rect.len() != 4 {
        return false;
    }
    let area = (f64::from(rect[2].max(0))) * (f64::from(rect[3].max(0)));
    area < replan_min_area * f64::from(frame.width) * f64::from(frame.height)
}

/// Extracts the first act-or-wait reason at or above `threshold` from decider answers.
pub fn wait_reason_from_answers(answers: &[DeciderAnswer], threshold: f64) -> Option<String> {
    for ans in answers {
        let Some(p) = ans.probability else {
            continue;
        };
        if p >= threshold {
            let label = match ans.name.as_str() {
                "page_loading" => Some("loading"),
                "sheet_opening" => Some("opening"),
                "agent_acting" => Some("other_acting"),
                _ => None,
            };
            if let Some(reason) = label {
                return Some(reason.to_string());
            }
        }
    }
    None
}

// ============================================================================
// BrainLoop State Machine & Controller
// ============================================================================

/// Send-deduplication key `(how, app_and_target, typed_text)`.
pub type SendKey = (String, String, String);

/// Multi-step Freefall loop controller (`Brain` in `loop.py`).
pub struct BrainLoop {
    pub cfg: BrainConfig,
    pub phase: LoopPhase,
    pub task: String,
    pub task_from_partial: bool,

    // History, feedback, and narration
    pub confirmed: Vec<String>,
    confirmed_named: BTreeMap<usize, String>,
    pub feedback: Vec<String>,
    pub transcript: Vec<String>,
    pub hints: Vec<String>,
    pub private_hints: Vec<String>,
    pub said: Vec<String>,
    pub timings: Vec<ActionTiming>,
    pub acted: Vec<(LoopCommand, ExecOutcome)>,
    pub last_wait: Option<StepWaitOutcome>,
    pub replans_skipped: usize,
    pub takeovers: usize,

    // Accessibility & planning state
    pub table: Option<ElementTableSnapshot>,
    table_for: Option<u64>,
    pointer_at: Option<(i32, i32)>,
    focus: Option<LoopElement>,
    edit_focus: Option<Vec<LoopElement>>,
    client_stale: bool,
    planned_held: BTreeSet<String>,
    plan_app: Option<String>,
    plan_app_lost: bool,
    hold_points: BTreeMap<usize, Option<(i32, i32)>>,
    held_at: Option<(i32, i32)>,
    focus_at: BTreeMap<usize, Vec<LoopElement>>,
    secure_focus: bool,
    releasing: bool,

    // Refocus & planned window state (issues #236, #2997, #3172)
    refocus_due: bool,
    refocus_target: Option<u32>,
    target_kind: Option<TransientKind>,
    answered_in: Option<u32>,
    send_to: Option<u32>,
    send_to_win: Option<WindowId>,
    planned_window: PlannedWindowTracker,
    bound: Option<WindowBinding>,
    target_pending: bool,

    // Interrupt & terminal prompt state
    interrupted: bool,
    interrupt_reasons: Vec<String>,
    answering: bool,
    asked_t: f64,
    answered_t: f64,
    prompt_mouse: Vec<String>,
    prompt_clicked: bool,
    prompt_click_excused: bool,
    focus_click_target: Option<u32>,

    // Turn & settle tracking
    turn_no: usize,
    done_summary: Option<String>,
    last_dispatch_t: Option<f64>,
    last_dispatch_client_t: Option<f64>,
    last_posted_client_t: Option<f64>,
    last_mutating_cmd: Option<LoopCommand>,
    changes_at_mutation: Option<u64>,
    seq_at_mutation: Option<u64>,
    turn_mutated: bool,
    turn_commands: usize,
    step_start_t: f64,
    early_wait: Option<String>,
    verify_held: Option<String>,
    decide_blip: Option<f64>,

    // Per-turn guards & streaks
    inspected: bool,
    showed: bool,
    refused_turn: bool,
    refused_may_have_run: bool,
    turn_strokes: usize,
    stroke_points: usize,
    stroke_capped: bool,
    opened: Option<String>,
    last_open_url: Option<(String, f64)>,
    open_again_skips: usize,
    open_again_streak: usize,
    turn_verbs: BTreeSet<LoopVerb>,
    turn_actions: Vec<String>,
    prev_actions: Vec<String>,
    repeat_streak: usize,
    refused_streak: usize,
    turn_lines: Vec<String>,
    turn_action_verbs: Vec<LoopVerb>,
    turn_wait_ms: u64,
    prev_turn_lines: Option<Vec<String>>,
    table0: Option<BTreeMap<usize, LoopElement>>,
    still_streak: usize,
    changing_areas: Vec<[i32; 4]>,
    repeat_blocked: Vec<String>,
    same_line: Option<String>,
    same_count: usize,
    same_changes: Option<u64>,
    same_since: f64,
    same_skipped: Vec<String>,
    repeat_tail: Option<String>,
    prev_done: bool,
    turn_typed: bool,
    turn_typed_texts: Vec<String>,
    prev_typed_texts: Vec<String>,
    repeat_reworded: bool,
    turn_submits: bool,
    turn_launches: bool,
    retyped: bool,

    // Send & commit protection
    sent: Vec<(usize, SendKey)>,
    typed: String,
    typed_since_click: String,
    commits_allowed: BTreeSet<String>,
    in_opener: String,
    start_key: Option<(f64, u64)>,
    spoke: bool,
    answered: bool,
    draw_refused: bool,
    ran_action: bool,
    drew: bool,
}

impl BrainLoop {
    /// Creates a fresh loop controller with `cfg`.
    pub fn new(cfg: BrainConfig) -> Self {
        Self {
            cfg,
            phase: LoopPhase::Idle,
            task: String::new(),
            task_from_partial: false,
            confirmed: Vec::new(),
            confirmed_named: BTreeMap::new(),
            feedback: Vec::new(),
            transcript: Vec::new(),
            hints: Vec::new(),
            private_hints: Vec::new(),
            said: Vec::new(),
            timings: Vec::new(),
            acted: Vec::new(),
            last_wait: None,
            replans_skipped: 0,
            takeovers: 0,
            table: None,
            table_for: None,
            pointer_at: None,
            focus: None,
            edit_focus: None,
            client_stale: false,
            planned_held: BTreeSet::new(),
            plan_app: None,
            plan_app_lost: false,
            hold_points: BTreeMap::new(),
            held_at: None,
            focus_at: BTreeMap::new(),
            secure_focus: false,
            releasing: false,
            refocus_due: false,
            refocus_target: None,
            target_kind: None,
            answered_in: None,
            send_to: None,
            send_to_win: None,
            planned_window: PlannedWindowTracker::default(),
            bound: None,
            target_pending: false,
            interrupted: false,
            interrupt_reasons: Vec::new(),
            answering: false,
            asked_t: f64::INFINITY,
            answered_t: f64::NEG_INFINITY,
            prompt_mouse: Vec::new(),
            prompt_clicked: false,
            prompt_click_excused: false,
            focus_click_target: None,
            turn_no: 0,
            done_summary: None,
            last_dispatch_t: None,
            last_dispatch_client_t: None,
            last_posted_client_t: None,
            last_mutating_cmd: None,
            changes_at_mutation: None,
            seq_at_mutation: None,
            turn_mutated: false,
            turn_commands: 0,
            step_start_t: f64::NEG_INFINITY,
            early_wait: None,
            verify_held: None,
            decide_blip: None,
            inspected: false,
            showed: false,
            refused_turn: false,
            refused_may_have_run: false,
            turn_strokes: 0,
            stroke_points: 0,
            stroke_capped: false,
            opened: None,
            last_open_url: None,
            open_again_skips: 0,
            open_again_streak: 0,
            turn_verbs: BTreeSet::new(),
            turn_actions: Vec::new(),
            prev_actions: Vec::new(),
            repeat_streak: 0,
            refused_streak: 0,
            turn_lines: Vec::new(),
            turn_action_verbs: Vec::new(),
            turn_wait_ms: 0,
            prev_turn_lines: None,
            table0: None,
            still_streak: 0,
            changing_areas: Vec::new(),
            repeat_blocked: Vec::new(),
            same_line: None,
            same_count: 0,
            same_changes: None,
            same_since: 0.0,
            same_skipped: Vec::new(),
            repeat_tail: None,
            prev_done: false,
            turn_typed: false,
            turn_typed_texts: Vec::new(),
            prev_typed_texts: Vec::new(),
            repeat_reworded: false,
            turn_submits: false,
            turn_launches: false,
            retyped: false,
            sent: Vec::new(),
            typed: String::new(),
            typed_since_click: String::new(),
            commits_allowed: BTreeSet::new(),
            in_opener: String::new(),
            start_key: None,
            spoke: false,
            answered: false,
            draw_refused: false,
            ran_action: false,
            drew: false,
        }
    }

    // ------------------------------------------------------------------------
    // Public Interrupt, Utterance & Handoff API
    // ------------------------------------------------------------------------

    /// Carries sends recorded by an earlier routine brain into this brain as turn 0.
    pub fn carry_sends(&mut self, earlier: &BrainLoop) {
        let mut carried: Vec<(usize, SendKey)> =
            earlier.sent.iter().map(|(_, k)| (0, k.clone())).collect();
        carried.append(&mut self.sent);
        self.sent = carried;
    }

    /// Appends a final spoken utterance, upgrading a partial task if applicable.
    pub fn add_utterance(&mut self, text: impl Into<String>) {
        let text = text.into();
        self.transcript.push(text.clone());
        self.still_streak = 0;
        self.prev_turn_lines = None;
        if self.task_from_partial && !self.task.is_empty() {
            self.task_from_partial = false;
            if text.trim() != self.task.trim() {
                self.feedback.push(format!(
                    "The user finished speaking; full request: {text:?}"
                ));
                self.task = text;
            }
        }
    }

    /// True if a key pressed at `at` (monotonic) belongs to an open terminal prompt answer.
    pub fn answers_prompt(&self, keycode: Option<u32>, at: f64) -> bool {
        if at < self.asked_t {
            return false;
        }
        if self.answering {
            return true;
        }
        let return_codes = self.cfg.resolved_platform().return_keycodes();
        at < self.answered_t
            || (keycode.is_some_and(|kc| return_codes.contains(&kc))
                && (at - self.answered_t) < ANSWER_GRACE_S)
    }

    /// Signals a user takeover, stale-plan replan, or command rejection interrupt.
    pub fn interrupt(&mut self, reason: &str, keycode: Option<u32>, at: f64, has_front_app: bool) {
        if reason == ANSWER_KEY && self.answers_prompt(keycode, at) {
            return;
        }
        if matches!(reason, "user mouse_move" | "user mouse_down")
            && self.holds_prompt_mouse(reason, at, has_front_app)
        {
            return;
        }
        self.record_takeover(reason);
    }

    fn holds_prompt_mouse(&mut self, reason: &str, at: f64, has_front_app: bool) -> bool {
        if !has_front_app || !(self.asked_t <= at && (self.answering || at < self.answered_t)) {
            return false;
        }
        if !self.answering && self.prompt_mouse.is_empty() {
            return self.prompt_click_excused && reason == "user mouse_move";
        }
        if reason == "user mouse_down" {
            if self.prompt_clicked {
                self.release_prompt_mouse();
                return false;
            }
            if !self.answering {
                return false;
            }
            self.prompt_clicked = true;
        }
        self.prompt_mouse.push(reason.to_string());
        true
    }

    fn release_prompt_mouse(&mut self) {
        let held = std::mem::take(&mut self.prompt_mouse);
        self.prompt_clicked = false;
        for reason in held {
            self.record_takeover(&reason);
        }
    }

    /// Settles mouse input held during a terminal confirmation once the prompt closes.
    pub fn settle_prompt_mouse(&mut self, brought_after_click: Option<u32>) {
        self.prompt_click_excused = false;
        if self.prompt_mouse.is_empty() {
            self.prompt_clicked = false;
            return;
        }
        let had_click = self.prompt_clicked;
        self.prompt_clicked = false;
        let (target, answered_in) = (self.refocus_target, self.answered_in);
        if had_click
            && brought_after_click.is_some()
            && brought_after_click == answered_in
            && answered_in != target
        {
            self.prompt_mouse.clear();
            self.prompt_click_excused = true;
            self.focus_click_target = target;
            return;
        }
        self.release_prompt_mouse();
    }

    fn record_takeover(&mut self, reason: &str) {
        if reason.starts_with("user") {
            self.takeovers += 1;
            self.planned_window.drop_binding();
            self.bound = None;
            if self.target_pending {
                self.target_pending = false;
                self.refocus_target = None;
                self.target_kind = None;
            }
        }
        if !self.interrupted {
            self.interrupt_reasons.clear();
        }
        self.interrupt_reasons.push(reason.to_string());
        if self.interrupt_reasons.len() > INTERRUPT_REASONS_CAP {
            let drain_count = self.interrupt_reasons.len() - INTERRUPT_REASONS_CAP;
            self.interrupt_reasons.drain(..drain_count);
        }
        self.interrupted = true;
    }

    /// Marks the currently pending client refusal as one that may have partially run.
    pub fn mark_refused_may_have_run(&mut self) {
        self.refused_may_have_run = true;
    }

    /// Evaluates whether a mid-stream frame change warrants interrupting the current turn
    /// (`_replan_watch` pure filter + decider threshold).
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_replan_candidate(
        &mut self,
        host: &mut dyn LoopHost,
        request_t: f64,
        frame: &FrameSnapshot,
        base: Option<&FrameSnapshot>,
        front0: Option<&str>,
        wins0: Option<&[[i32; 4]]>,
        wins_now: Option<&[[i32; 4]]>,
        same_elements: bool,
    ) -> bool {
        if !frame.changed || frame.t <= request_t {
            return false;
        }
        if let Some(last_t) = self.last_dispatch_t
            && frame.t - last_t < REPLAN_POST_ACTION_GRACE_S
        {
            return false;
        }
        if is_small_change(frame, base, self.cfg.replan_min_area) {
            return false;
        }
        let front_now = host.frontmost_app();
        let front_moved = !self.cfg.background && front_now.as_deref() != front0;
        if !front_moved && let (Some(w0), Some(wn)) = (wins0, wins_now) {
            let same_wins = if w0.len() != wn.len() {
                false
            } else if w0 == wn {
                true
            } else {
                let mut s0 = w0.to_vec();
                let mut sn = wn.to_vec();
                s0.sort_unstable();
                sn.sort_unstable();
                s0 == sn
            };
            if same_wins && is_outside_target(frame, base, wn) {
                host.on_log(TelemetryEvent::new(
                    "replan_skipped",
                    Some(self.turn_no),
                    "outside the target app's windows",
                ));
                return false;
            }
        }
        if self.already_changing(frame, CHANGING_AREA_MARGIN) && same_elements {
            self.replans_skipped += 1;
            host.on_log(TelemetryEvent::new(
                "replan_skipped",
                Some(self.turn_no),
                "same elements, area already changing",
            ));
            return false;
        }
        let recent_plan = if self.confirmed.is_empty() {
            self.task.clone()
        } else {
            let start = self.confirmed.len().saturating_sub(6);
            self.confirmed[start..].join("; ")
        };
        let mut text = format!("Task: {}\nPlan so far: {}", self.task, recent_plan);
        if let Some(app) = host.notes_app()
            && !front_moved
        {
            text.push_str(&format!(
                    "\nThe task works in \"{app}\". Only a change in its windows can make the plan stale; \
                     ignore notifications, the menu bar and the clock; a dialog, alert or permission prompt \
                     over this app still counts."
                ));
        }
        if let Ok(answers) = host.decide(&["needs_replan"], &text, frame)
            && answers
                .first()
                .and_then(|a| a.probability)
                .is_some_and(|p| p >= REPLAN_THRESHOLD)
        {
            self.feedback
                .push("The screen changed unexpectedly; re-plan from the new screenshot.".into());
            self.record_takeover("needs_replan");
            return true;
        }
        false
    }

    fn already_changing(&mut self, frame: &FrameSnapshot, margin: i32) -> bool {
        let Some(rect) = &frame.changed_rect else {
            return false;
        };
        if rect.len() != 4 {
            return false;
        }
        let (x, y, w, h) = (rect[0], rect[1], rect[2], rect[3]);
        let known = self.changing_areas.iter().any(|&[ax, ay, aw, ah]| {
            x >= ax.saturating_sub(margin)
                && y >= ay.saturating_sub(margin)
                && x.saturating_add(w) <= ax.saturating_add(aw).saturating_add(margin)
                && y.saturating_add(h) <= ay.saturating_add(ah).saturating_add(margin)
        });
        if !known {
            self.changing_areas.push([x, y, w, h]);
            if self.changing_areas.len() > CHANGING_AREAS_CAP {
                let excess = self.changing_areas.len() - CHANGING_AREAS_CAP;
                self.changing_areas.drain(..excess);
            }
        }
        known
    }

    // ------------------------------------------------------------------------
    // Main Multi-Step Loop: observe -> plan -> act -> settle -> verify -> retry
    // ------------------------------------------------------------------------

    /// Executes the complete multi-step loop for `task` against `host`.
    pub fn run(&mut self, task: impl Into<String>, host: &mut dyn LoopHost) -> RunResult {
        self.task = task.into();
        self.commits_allowed.clear();
        let start = host.clock_now();

        self.phase = LoopPhase::WaitingFirstFrame;
        let Some(_first) = host.wait_first_frame(5.0) else {
            let mut err = RunResult::new(RunStatus::Error);
            err.error = Some(
                "no frames captured (Screen Recording permission? The app also holds frames \
                 while Accessibility is off or a focused password field cannot be hidden)"
                    .to_string(),
            );
            self.phase = LoopPhase::Finished(RunStatus::Error);
            return err;
        };

        let mut result = RunResult::new(RunStatus::MaxTurns);
        let mut turn: usize = 0;
        let mut reread = false;
        let mut blip_retried = false;
        let mut early_waits: usize = 0;

        while turn < self.cfg.max_turns {
            if host.is_killswitch_stopped() {
                result.status = RunStatus::Stopped;
                result.summary = host
                    .killswitch_reason()
                    .unwrap_or_else(|| "stopped".to_string());
                break;
            }
            if host.clock_now() - start > self.cfg.max_seconds {
                result.status = RunStatus::Timeout;
                break;
            }
            if self.interrupted {
                self.phase = LoopPhase::InterruptRecovery;
                if let Some((status, summary, error)) = self.after_interrupt(start, host) {
                    result.status = status;
                    result.summary = summary;
                    result.error = error;
                    break;
                }
                continue;
            }
            self.phase = LoopPhase::WaitingFrames;
            if let Some(why) = self.wait_frames(host) {
                result.status = RunStatus::Error;
                result.error = Some(format!("the app stopped sending the screen: {why}"));
                break;
            }

            turn += 1;

            // Optional overlapped early-done check after a mutating turn.
            let should_early = self.turn_mutated
                && !self.refused_turn
                && !self.stroke_capped
                && !self.retyped
                && self.cfg.early_done_threshold.is_some()
                && host.has_decider()
                && !self.cfg.dry_run;

            // Snapshot state so a turn dropped by early-wait or retried after a blip can restore it.
            let feedback_before = self.feedback.clone();
            let focus_before = self.focus.clone();
            let pointer_before = self.pointer_at;
            let edit_before = self.edit_focus.clone();

            if should_early {
                self.phase = LoopPhase::EarlyChecking;
                self.early_wait = None;
                let (early_p, decided_by) = self.early_done(host);
                let threshold = self.cfg.early_done_threshold.unwrap_or(0.8);
                let done = early_p.is_some_and(|p| p >= threshold);
                let timed_out = host.clock_now() - start > self.cfg.max_seconds;
                if host.is_killswitch_stopped() || done || timed_out {
                    if host.is_killswitch_stopped() {
                        result.status = RunStatus::Stopped;
                        result.summary = host
                            .killswitch_reason()
                            .unwrap_or_else(|| "stopped".to_string());
                    } else if done {
                        let p = early_p.unwrap_or(threshold);
                        host.on_log(TelemetryEvent::new(
                            "early_done",
                            Some(turn),
                            format!("p={p:.2} by={decided_by}"),
                        ));
                        result.status = RunStatus::Done;
                        result.verified_p = Some(p);
                        let what = if decided_by == "table_proof" {
                            "the element table (table_proof)".to_string()
                        } else {
                            format!("step_done (p={p:.2})")
                        };
                        result.summary =
                            format!("verified complete by {what} without another planner turn");
                    } else {
                        result.status = RunStatus::Timeout;
                    }
                    turn -= 1;
                    break;
                }
                if let Some(reason) = self.early_wait.clone()
                    && early_waits < MAX_EARLY_WAITS
                {
                    self.phase = LoopPhase::EarlyWaiting;
                    self.focus = focus_before;
                    self.pointer_at = pointer_before;
                    self.edit_focus = edit_before;
                    early_waits += 1;
                    host.on_log(TelemetryEvent::new("early_wait", Some(turn), &reason));
                    let step = host.early_wait(host.clock_now(), &reason, early_wait_rule());
                    self.note_wait("early_wait", step, host);
                    self.restore_feedback_preserving_new(&feedback_before);
                    self.turn_mutated = true;
                    turn -= 1;
                    continue;
                }
                early_waits = 0;
            }

            // Reset per-turn accumulators.
            self.begin_turn(turn, host);
            let changes0 = host.ring_changes();

            // Observe + Plan + Act for this turn.
            self.phase = LoopPhase::Observing;
            match self.execute_turn(turn, host) {
                Ok((n_cmds, _stopped)) => {
                    reread = false;
                    blip_retried = false;
                    result.commands += n_cmds;
                }
                Err(err) => {
                    if err.is_model_failure
                        && err.unreadable_reply
                        && !reread
                        && self.turn_commands == 0
                        && !host.is_killswitch_stopped()
                    {
                        self.phase = LoopPhase::Retrying;
                        reread = true;
                        host.on_log(TelemetryEvent::new(
                            "turn_retry",
                            Some(turn),
                            format!("unreadable: {}", truncate_chars(&err.message, 200)),
                        ));
                        self.feedback.push(
                            "Your last reply could not be read by the model server. Answer in plain \
                             command lines only, one per line, with no XML or tool-call markup."
                                .to_string(),
                        );
                        turn -= 1;
                        continue;
                    }
                    if err.is_model_failure
                        && err.blip_wait_s.is_some()
                        && !blip_retried
                        && self.turn_commands == 0
                        && !host.is_killswitch_stopped()
                    {
                        self.phase = LoopPhase::Retrying;
                        blip_retried = true;
                        let wait = err.blip_wait_s.unwrap_or(BLIP_WAIT_S);
                        host.on_log(TelemetryEvent::new(
                            "turn_retry",
                            Some(turn),
                            format!("blip wait={wait}s: {}", truncate_chars(&err.message, 200)),
                        ));
                        host.sleep(wait);
                        if host.is_killswitch_stopped() {
                            result.status = RunStatus::Stopped;
                            result.summary = host
                                .killswitch_reason()
                                .unwrap_or_else(|| "stopped".to_string());
                            break;
                        }
                        self.restore_feedback_preserving_new(&feedback_before);
                        turn -= 1;
                        continue;
                    }
                    result.status = RunStatus::Error;
                    let mut msg = err.message.clone();
                    if err.is_model_failure
                        && let Some(step) = &err.next_step
                    {
                        let tried = if blip_retried { " after one retry" } else { "" };
                        msg = format!(
                            "{step} (the model call failed{tried}: {})",
                            truncate_chars(&err.message, 200)
                        );
                    }
                    if err.unreadable_reply && reread {
                        msg = format!(
                            "the model server could not read the model's reply twice in a row, \
                             so the task stopped ({}). Try again, or pick another model.",
                            truncate_chars(&err.message, 200)
                        );
                    }
                    if err.is_model_failure {
                        let name = if err.provider_name.is_empty() {
                            "the model"
                        } else {
                            err.provider_name.as_str()
                        };
                        result.failed_model = truncate_chars(name, 80);
                    }
                    result.error = Some(msg);
                    break;
                }
            }

            if host.is_killswitch_stopped() {
                result.status = RunStatus::Stopped;
                result.summary = host
                    .killswitch_reason()
                    .unwrap_or_else(|| "stopped".to_string());
                break;
            }

            // Guide mode ends once something was shown and no further inspect was requested.
            if self.cfg.guide && self.showed && (self.done_summary.is_some() || !self.inspected) {
                result.status = RunStatus::Done;
                result.summary = self.done_summary.clone().unwrap_or_else(|| {
                    let start_idx = self.said.len().saturating_sub(2);
                    let joined = self.said[start_idx..].join(" ");
                    if joined.is_empty() {
                        "answered".to_string()
                    } else {
                        joined
                    }
                });
                break;
            }

            // Say-only turn: the model asked the user a question.
            if self.done_summary.is_none() && self.asked() {
                let last_said = self.said.last().cloned().unwrap_or_default();
                result.status = RunStatus::Asked;
                result.summary = last_said.clone();
                host.on_log(TelemetryEvent::new("asked", Some(turn), last_said));
                break;
            }

            // Done verification path.
            if let Some(summary) = self.done_summary.clone() {
                // Guard 1: Draw-only done on an action task.
                if self.draw_only_done() {
                    host.on_log(TelemetryEvent::new(
                        "done_check",
                        Some(turn),
                        "refused: only drawings ran",
                    ));
                    self.draw_refused = true;
                    self.answered = false;
                    self.feedback.push(
                        "You wrote done, but you only drew on the screen (box, circle, ...), and a \
                         drawing changes nothing in the app. If the task only asked to show it, say \
                         so with answer and done: answer \"<what you showed>\" then done. If it asks \
                         for an action, do it with click, type or press, or say what is blocking you."
                            .to_string(),
                    );
                    if self.after_repeat(changes0, &mut result, host) {
                        break;
                    }
                    if turn < self.cfg.max_turns {
                        self.done_summary = None;
                        continue;
                    }
                    result.status = RunStatus::Unverified;
                    result.summary = summary;
                    result.error = Some(
                        "model said done but only drew on the screen; the task asks for an action"
                            .to_string(),
                    );
                    break;
                }

                // Guard 2: Repeated typing then done (public #1313).
                if self.repeats_typing() {
                    host.on_log(TelemetryEvent::new(
                        "done_check",
                        Some(turn),
                        "refused: typed the same text again",
                    ));
                    if self.after_repeat(changes0, &mut result, host) {
                        break;
                    }
                    self.feedback.push(
                        "You wrote done after typing exactly the same text as last turn. Typing it \
                         again is not progress: a field that keeps its text may now hold it twice. \
                         Check the field and fix it, or say what is blocking you. Do not type the \
                         same text again."
                            .to_string(),
                    );
                    if turn < self.cfg.max_turns {
                        self.done_summary = None;
                        continue;
                    }
                    result.status = RunStatus::Unverified;
                    result.summary = summary;
                    result.error = Some(
                        "model said done after typing the same text again (no turns left)"
                            .to_string(),
                    );
                    break;
                }

                // Settle before judging completion.
                self.phase = LoopPhase::Settling;
                let acted = self.last_mutating_cmd.is_some();
                let no_change = (self.cfg.verify_done || acted) && self.settle(host);
                if host.is_killswitch_stopped() {
                    result.status = RunStatus::Stopped;
                    result.summary = host
                        .killswitch_reason()
                        .unwrap_or_else(|| "stopped".to_string());
                    break;
                }
                if no_change {
                    host.on_log(TelemetryEvent::new(
                        "done_check",
                        Some(turn),
                        "refused: no visible change after the last action",
                    ));
                    self.feedback.push(
                        "You wrote done, but your last action changed nothing on screen, so it did \
                         not take effect. If the task was already complete before it, reply with \
                         done alone; otherwise try another way."
                            .to_string(),
                    );
                    if self.after_repeat(changes0, &mut result, host) {
                        break;
                    }
                    if turn < self.cfg.max_turns {
                        self.done_summary = None;
                        continue;
                    }
                    result.status = RunStatus::Unverified;
                    result.summary = summary;
                    result.error = Some(
                        "model said done but its last action changed nothing on screen (no turns left)"
                            .to_string(),
                    );
                    break;
                }

                self.phase = LoopPhase::Verifying;
                let retry_until = if self.cfg.dry_run {
                    None
                } else {
                    Some(start + self.cfg.max_seconds)
                };
                let p = if self.cfg.verify_done {
                    self.verify_done(&summary, retry_until, host)
                } else {
                    None
                };
                if host.is_killswitch_stopped() {
                    result.status = RunStatus::Stopped;
                    result.summary = host
                        .killswitch_reason()
                        .unwrap_or_else(|| "stopped".to_string());
                    break;
                }
                result.verified_p = p;
                if self.cfg.verify_done && !self.cfg.dry_run && p.is_none() {
                    result.status = RunStatus::Unverified;
                    result.summary = summary;
                    result.error = Some(if let Some(held_why) = &self.verify_held {
                        format!(
                            "model said done but the app held the screen until the deadline \
                             ({held_why}), so it was not checked"
                        )
                    } else {
                        "model said done but step_done returned no verdict".to_string()
                    });
                    break;
                }
                if let Some(prob) = p
                    && prob < self.cfg.done_threshold
                {
                    if !self.cfg.dry_run && self.after_repeat(changes0, &mut result, host) {
                        break;
                    }
                    if !self.cfg.dry_run && turn < self.cfg.max_turns {
                        self.feedback.push(format!(
                            "Verifier thinks the task is not done yet (p={prob:.2}). \
                                 Check the screen and continue."
                        ));
                        self.done_summary = None;
                        continue;
                    }
                    let why = if self.cfg.dry_run {
                        "dry-run: the screen never changes"
                    } else {
                        "no turns left"
                    };
                    result.status = RunStatus::Unverified;
                    result.summary = summary;
                    result.error = Some(format!(
                        "model said done but step_done p={prob:.2} < {} \
                             (the latest screenshot does not show the claimed effect; {why})",
                        self.cfg.done_threshold
                    ));
                    break;
                }
                result.status = RunStatus::Done;
                result.summary = summary;
                break;
            }

            // Normal post-turn settle and repeat/no-progress check.
            self.phase = LoopPhase::Settling;
            self.settle(host);
            if self.after_repeat(changes0, &mut result, host) {
                break;
            }
        }

        // Pending user takeover when turns ran out upgrades MaxTurns to Stopped.
        if self.interrupted {
            if result.status == RunStatus::MaxTurns
                && self
                    .interrupted_reasons()
                    .iter()
                    .any(|r| r.starts_with("user"))
            {
                result.status = RunStatus::Stopped;
                result.summary = "the user took over".to_string();
                host.on_log(TelemetryEvent::new("takeover", Some(turn), "max_turns"));
            }
            self.interrupted = false;
            self.interrupt_reasons.clear();
        }

        result.turns = turn;
        self.let_go_before_exit(&format!("run ended: {:?}", result.status), host);
        let _released = host.release_all_held();
        result.timings = self.timings.clone();
        self.phase = LoopPhase::Finished(result.status);
        host.on_log(TelemetryEvent::new(
            "run_done",
            Some(turn),
            format!("status={:?} cmds={}", result.status, result.commands),
        ));
        result
    }

    // ------------------------------------------------------------------------
    // Turn Preparation & Execution
    // ------------------------------------------------------------------------

    fn begin_turn(&mut self, turn: usize, host: &mut dyn LoopHost) {
        self.turn_mutated = false;
        self.inspected = false;
        self.showed = false;
        self.refused_turn = false;
        self.turn_strokes = 0;
        self.stroke_points = 0;
        self.stroke_capped = false;
        self.turn_verbs.clear();
        self.turn_lines.clear();
        self.turn_action_verbs.clear();
        self.turn_wait_ms = 0;
        self.turn_actions.clear();
        self.repeat_blocked.clear();
        self.open_again_skips = 0;
        for line in std::mem::take(&mut self.same_skipped) {
            self.feedback.push(format!(
                "Your last reply wrote {line} again and again. It ran {SAME_LINE_LIMIT} times in a \
                 row with no change on screen, so the next copy and the rest of that reply were \
                 skipped. Look at the screen and do something different, or say what is blocking you."
            ));
        }
        self.same_line = None;
        self.same_count = 0;
        self.same_changes = None;
        self.repeat_tail = None;
        self.turn_typed = false;
        self.turn_submits = false;
        self.turn_launches = false;
        self.turn_typed_texts.clear();
        self.turn_no = turn;
        self.focus_at.clear();
        self.table0 = host.latest_element_table().map(|t| t.elements);
        self.turn_commands = 0;
        self.step_start_t = host.clock_now();
    }

    fn execute_turn(
        &mut self,
        turn: usize,
        host: &mut dyn LoopHost,
    ) -> Result<(usize, bool), PlannerError> {
        let frames = host.latest_frames(self.cfg.frames_per_turn.max(1));
        let Some(frame) = frames.last().cloned() else {
            return Err(PlannerError::model("", "no frames available for turn"));
        };
        host.new_turn_draw_budget();
        self.table = host.element_table_for(&frame);
        self.table_for = Some(frame.seq);
        self.client_stale = false;
        self.planned_held = host.gate_held_keys();
        self.plan_app = host.front_bundle();
        self.plan_app_lost = false;

        let request_t = host.clock_now();
        let obs_t = frame.obs_t();
        for t in &mut self.timings {
            if t.app_response_t.is_some()
                && t.feedback_t.is_none()
                && t.app_frame_seq.unwrap_or(u64::MAX) <= frame.seq
            {
                t.feedback_t = Some(request_t);
            }
        }

        let feedback = std::mem::take(&mut self.feedback);
        let req = TurnRequest {
            task: self.task.clone(),
            turn,
            max_turns: self.cfg.max_turns,
            frames,
            table: self.table.clone(),
            confirmed_history: self.planner_history(PLANNER_HISTORY_WINDOW),
            confirmed_has_element_names: self.names_in_history(PLANNER_HISTORY_WINDOW),
            feedback,
            hints: self.hints.clone(),
            transcript: self.transcript.clone(),
            held_keys: host.gate_held_keys(),
            dry_run: self.cfg.dry_run,
            guide: self.cfg.guide,
            space: self.cfg.coordinate_space,
            platform: self.cfg.resolved_platform(),
            language: self.cfg.language.clone(),
            max_tokens: self.cfg.max_tokens,
        };

        self.phase = LoopPhase::Planning;
        let outcome = host.plan_turn(&req)?;

        if let Some(why) = &outcome.stream_diverged {
            host.on_log(TelemetryEvent::new("stream_diverged", Some(turn), why));
            self.feedback.push(
                "Your reply started over with different lines after some had already run. \
                 Look at the new screenshot and plan from there."
                    .to_string(),
            );
            return Ok((0, true));
        }
        if outcome.stream_missing_chunks > 0 {
            host.on_log(TelemetryEvent::new(
                "stream_gap",
                Some(turn),
                format!("waiting={}", outcome.stream_missing_chunks),
            ));
            self.feedback.push(
                "Part of your reply was lost in transit; the lines after it did not run."
                    .to_string(),
            );
        } else if !outcome.saw_text && outcome.items.is_empty() && !self.stopping(host) {
            return Err(PlannerError::model(
                outcome.provider_name,
                "the planner returned no text",
            ));
        }

        let mut cut = String::new();
        if let Some(tail) = &outcome.truncated_tail {
            let trimmed = tail.trim();
            if !trimmed.is_empty() {
                cut = trimmed.to_string();
                let preview = truncate_chars(&cut, 80);
                host.on_log(TelemetryEvent::new("reply_cut", Some(turn), &cut));
                self.feedback.push(format!(
                    "Your reply was cut off at the token limit, so its last line {preview:?} did \
                     not run. Resend that command, and keep replies shorter."
                ));
            }
        }

        self.phase = LoopPhase::Acting;
        let mut n_cmds: usize = 0;
        let mut done_queued = false;
        let mut rejected = false;
        let mut skipped: Vec<String> = Vec::new();
        let mut runnable: Vec<LoopCommand> = Vec::new();

        for item in outcome.items {
            match item {
                ParsedLine::Rejected { raw, reason } => {
                    if done_queued {
                        host.on_log(TelemetryEvent::new("after_done", Some(turn), &raw));
                        continue;
                    }
                    if rejected {
                        host.on_log(TelemetryEvent::new("after_rejected", Some(turn), &raw));
                        skipped.push(raw);
                        continue;
                    }
                    self.feedback.push(format!("rejected {raw:?}: {reason}"));
                    host.on_log(TelemetryEvent::new(
                        "rejected",
                        Some(turn),
                        format!("{raw}: {reason}"),
                    ));
                    rejected = true;
                }
                ParsedLine::Command(cmd) => {
                    if done_queued {
                        host.on_log(TelemetryEvent::new("after_done", Some(turn), &cmd.raw));
                        continue;
                    }
                    if rejected {
                        host.on_log(TelemetryEvent::new("after_rejected", Some(turn), &cmd.raw));
                        skipped.push(cmd.raw);
                        continue;
                    }
                    if cmd.verb == LoopVerb::Done {
                        done_queued = true;
                    }
                    runnable.push(cmd);
                }
            }
        }

        let mut stopped = false;
        let total = runnable.len();
        for idx in 0..total {
            if self.stopping(host) {
                stopped = true;
            }
            let cmd = runnable[idx].clone();
            let remaining = &runnable[idx + 1..];
            n_cmds += 1;
            self.turn_commands = n_cmds;
            let now = host.clock_now();
            let timing = ActionTiming::new(
                turn,
                n_cmds,
                cmd.raw.clone(),
                obs_t,
                request_t,
                outcome.headers_t,
                now,
                now,
            );
            let plan = self.plan_command(&cmd, host);
            self.dispatch_command(cmd, timing, &frame, Some(plan), Some(remaining), host);
            if let Some(last) = self.timings.last()
                && !host.is_killswitch_stopped()
                && last.skipped.is_none()
                && runnable[idx].verb.is_mutating()
                && last.verdict != Some(VerdictAction::Deny)
            {
                self.turn_mutated = true;
            }
        }

        if !skipped.is_empty() {
            let mut shown: Vec<String> = skipped
                .iter()
                .take(5)
                .map(|raw| format!("{:?}", truncate_chars(raw, 80)))
                .collect();
            if skipped.len() > 5 {
                shown.push("...".to_string());
            }
            self.feedback.push(format!(
                "The {} line(s) after the rejected line did not run: {}. \
                 Look at the new screenshot and plan from there.",
                skipped.len(),
                shown.join("; ")
            ));
        }
        if n_cmds == 0 && cut.is_empty() && skipped.is_empty() && !stopped {
            self.feedback.push(
                "Your last reply had no valid command lines. Reply with commands only.".into(),
            );
        }

        Ok((n_cmds, stopped || host.is_killswitch_stopped()))
    }

    // ------------------------------------------------------------------------
    // Planning, Refusal, Guard & Dispatch Pipeline
    // ------------------------------------------------------------------------

    fn stopping(&self, host: &dyn LoopHost) -> bool {
        (host.is_killswitch_stopped() || self.interrupted) && !self.releasing
    }

    fn note_element(&mut self, cmd: &LoopCommand, status: &str) {
        self.confirmed
            .push(format!("{} ({status})", cmd.as_written));
        if let Some(what) = cmd.element_text() {
            let idx = self.confirmed.len() - 1;
            self.confirmed_named
                .insert(idx, format!("{} on {what} ({status})", cmd.as_written));
        }
    }

    pub fn planner_history(&self, last: usize) -> Vec<String> {
        let start = self.confirmed.len().saturating_sub(last);
        (start..self.confirmed.len())
            .map(|i| {
                self.confirmed_named
                    .get(&i)
                    .cloned()
                    .unwrap_or_else(|| self.confirmed[i].clone())
            })
            .collect()
    }

    pub fn names_in_history(&self, last: usize) -> bool {
        let start = self.confirmed.len().saturating_sub(last);
        (start..self.confirmed.len()).any(|i| self.confirmed_named.contains_key(&i))
    }

    fn focused_elements(&self, host: &dyn LoopHost) -> Vec<LoopElement> {
        if host.focus_unknown_after_switch() {
            return Vec::new();
        }
        let mut out = Vec::new();
        if let Some(f) = &self.focus {
            out.push(f.clone());
        }
        if !self.client_stale
            && let Some(cf) = host.client_focus()
        {
            out.push(cf);
        }
        out
    }

    fn table_blind(&self) -> String {
        let Some(table) = &self.table else {
            return "the element table for this frame could not be read".to_string();
        };
        if let Some(expected) = self.table_for
            && table.frame_seq < expected
        {
            return "the element table is older than the frame, so what the line lands on is unknown"
                    .to_string();
        }
        String::new()
    }

    /// Computes safety-gate targets and advances planned pointer/focus/held state (`_plan`).
    pub fn plan_command(&mut self, cmd: &LoopCommand, host: &dyn LoopHost) -> PlanAssessmentInput {
        let held = self.planned_held.clone();
        if self.plan_app.is_none() && !self.plan_app_lost {
            self.plan_app = host.front_bundle();
        }
        let app = self.plan_app.clone();
        let focus_before = self.focus.clone();
        let switched = host.focus_unknown_after_switch();
        let screen = self
            .table
            .as_ref()
            .map(ElementTableSnapshot::all_elements)
            .unwrap_or_default();

        let focus_key = match cmd.verb {
            LoopVerb::Press => chord_keys(cmd.keys.iter().map(String::as_str))
                .iter()
                .any(|k| FOCUS_KEYS.contains(&k.as_str())),
            LoopVerb::Hold => cmd
                .key
                .as_deref()
                .is_some_and(|k| FOCUS_KEYS.contains(&unside_key(k).as_str())),
            _ => false,
        };

        if matches!(
            cmd.verb,
            LoopVerb::Press | LoopVerb::Hold | LoopVerb::Type | LoopVerb::ElType
        ) {
            self.focus_at.insert(cmd.index, self.focused_elements(host));
        }

        let mut targets: Vec<LoopElement> = Vec::new();
        match cmd.verb {
            LoopVerb::Click | LoopVerb::Double if cmd.x.is_some() && cmd.y.is_some() => {
                if let Some(t) = &self.table {
                    targets.extend(t.gate_hits(cmd.x.unwrap(), cmd.y.unwrap()));
                }
            }
            LoopVerb::Drag if cmd.x2.is_some() && cmd.y2.is_some() => {
                if let Some(t) = &self.table {
                    targets.extend(t.gate_hits(cmd.x2.unwrap(), cmd.y2.unwrap()));
                }
            }
            LoopVerb::Hold | LoopVerb::Release
                if (cmd.key.as_deref() == Some("mouse")
                    || (cmd.key.as_deref() == Some("all")
                        && self.planned_held.contains("mouse")))
                    && self.pointer_at.is_some() =>
            {
                if let (Some(t), Some((px, py))) = (&self.table, self.pointer_at) {
                    targets.extend(t.gate_hits(px, py));
                }
            }
            _ if focus_key
                || (cmd.verb == LoopVerb::Type
                    && cmd.text.chars().any(|c| matches!(c, ' ' | '\n' | '\r'))) =>
            {
                targets.extend(self.focused_elements(host));
            }
            LoopVerb::Type => {
                let focused = self.focused_elements(host);
                let secret = if !focused.is_empty() {
                    focused
                } else if switched {
                    [self.focus.clone(), host.raw_client_focus()]
                        .into_iter()
                        .flatten()
                        .collect()
                } else {
                    Vec::new()
                };
                targets.extend(secret.into_iter().filter(LoopElement::is_always_ask_target));
            }
            LoopVerb::Press if pastes_chord(&chord_keys(cmd.keys.iter().map(String::as_str))) => {
                let focused = self.focused_elements(host);
                let secret = if !focused.is_empty() {
                    focused.clone()
                } else if switched {
                    [self.focus.clone(), host.raw_client_focus()]
                        .into_iter()
                        .flatten()
                        .collect()
                } else {
                    Vec::new()
                };
                targets.extend(secret.into_iter().filter(LoopElement::is_always_ask_target));
                if focused.is_empty() {
                    targets.extend(
                        screen
                            .iter()
                            .filter(|e| e.takes_text() && e.is_always_ask_target())
                            .cloned(),
                    );
                }
            }
            _ => {}
        }

        if matches!(cmd.verb, LoopVerb::Type | LoopVerb::ElType)
            && cmd.text.chars().any(|c| matches!(c, ' ' | '\n' | '\r'))
            && !self.client_stale
        {
            let f = host.client_focus();
            let raw = if f.is_none() && switched {
                host.raw_client_focus()
            } else {
                None
            };
            if let Some(mut b) = f.clone().or(raw) {
                if b.is_button_like() {
                    b.reported_focus = true;
                    targets.push(b);
                } else if let Some(mut fresh) = f
                    && has_line_break(&cmd.text)
                {
                    targets.retain(|t| t != &fresh);
                    fresh.reported_focus = true;
                    targets.push(fresh);
                }
            }
        }

        let mut blind = String::new();
        if host.reads_tables() {
            let pointer_line = matches!(
                cmd.verb,
                LoopVerb::Click | LoopVerb::Double | LoopVerb::Drag
            ) || (matches!(cmd.verb, LoopVerb::Hold | LoopVerb::Release)
                && matches!(cmd.key.as_deref(), Some("mouse" | "all")));
            if pointer_line {
                blind = self.table_blind();
            } else if (focus_key
                || (cmd.verb == LoopVerb::Type
                    && cmd.text.chars().any(|c| matches!(c, ' ' | '\n' | '\r'))))
                && targets.is_empty()
            {
                blind = "the focused element is unknown".to_string();
            }
        }

        // Advance planned pointer & held state.
        match cmd.verb {
            LoopVerb::Move | LoopVerb::Click | LoopVerb::Double | LoopVerb::Scroll => {
                if let (Some(x), Some(y)) = (cmd.x, cmd.y) {
                    self.pointer_at = Some((x, y));
                }
            }
            LoopVerb::Drag => {
                if let (Some(x2), Some(y2)) = (cmd.x2, cmd.y2) {
                    self.pointer_at = Some((x2, y2));
                }
            }
            LoopVerb::Hold => {
                if cmd.key.as_deref() == Some("mouse") {
                    self.hold_points.insert(cmd.index, self.pointer_at);
                    self.planned_held.insert("mouse".to_string());
                } else if let Some(k) = &cmd.key {
                    self.planned_held.insert(unside_key(k));
                }
            }
            LoopVerb::Release => {
                if cmd.key.as_deref() == Some("all") {
                    self.planned_held.clear();
                } else if let Some(k) = &cmd.key {
                    self.planned_held.remove(&unside_key(k));
                }
            }
            _ => {}
        }

        if cmd.moves_focus() {
            self.client_stale = true;
            if matches!(cmd.verb, LoopVerb::Type | LoopVerb::ElType)
                && leaves_field_at(&cmd.text).is_some()
            {
                self.focus = None;
            } else if matches!(cmd.verb, LoopVerb::ElFocus | LoopVerb::ElType) {
                self.focus = cmd.element.clone();
            } else if cmd.verb == LoopVerb::Type {
                if has_line_break(&cmd.text)
                    && self
                        .focus
                        .as_ref()
                        .is_some_and(LoopElement::is_search_field)
                {
                    self.focus = None;
                }
            } else if matches!(
                cmd.verb,
                LoopVerb::ElPress | LoopVerb::Click | LoopVerb::Double
            ) || focus_key
            {
                let el = if cmd.verb == LoopVerb::ElPress {
                    cmd.element.clone()
                } else {
                    targets.first().cloned()
                };
                let keys = match cmd.verb {
                    LoopVerb::Press => chord_keys(cmd.keys.iter().map(String::as_str)),
                    LoopVerb::Hold => cmd
                        .key
                        .as_deref()
                        .map(|k| chord_keys([k]))
                        .unwrap_or_default(),
                    _ => BTreeSet::new(),
                };
                let searched = keys.iter().any(|k| RETURN_KEYS.contains(&k.as_str()))
                    && el.as_ref().is_some_and(LoopElement::is_search_field);
                self.focus = el.filter(|e| e.is_text_role() && !searched);
            } else {
                self.focus = None;
            }
        }

        let hit_for_keeps = match cmd.verb {
            LoopVerb::Click | LoopVerb::Double => targets.first().cloned(),
            LoopVerb::Move | LoopVerb::Scroll => match (cmd.x, cmd.y, &self.table) {
                (Some(x), Some(y), Some(t)) => t.hit(x, y).map(|(_, e)| e.clone()),
                _ => None,
            },
            _ => None,
        };
        if !keeps_app(
            cmd,
            hit_for_keeps.as_ref(),
            focus_before.as_ref(),
            &held,
            host.clicks_keep_app(),
        ) {
            self.plan_app = None;
            self.plan_app_lost = true;
        }

        // Track editing-key focus run for Delete floor.
        let mut focus_list = Vec::new();
        if matches!(cmd.verb, LoopVerb::Press | LoopVerb::Hold) {
            focus_list = self
                .focus_at
                .get(&cmd.index)
                .filter(|v| !v.is_empty())
                .cloned()
                .unwrap_or_else(|| {
                    if switched {
                        Vec::new()
                    } else {
                        self.edit_focus.clone().unwrap_or_default()
                    }
                });
            let mut combined: BTreeSet<String> = match cmd.verb {
                LoopVerb::Press => chord_keys(cmd.keys.iter().map(String::as_str)),
                LoopVerb::Hold => cmd
                    .key
                    .as_deref()
                    .map(|k| chord_keys([k]))
                    .unwrap_or_default(),
                _ => BTreeSet::new(),
            };
            combined.extend(held.iter().cloned());
            combined.remove("mouse");
            let in_field = !focus_list.is_empty() && focus_list.iter().all(LoopElement::takes_text);
            self.edit_focus = if in_field && edits_in_place(&combined) {
                Some(focus_list.clone())
            } else {
                None
            };
        } else {
            self.edit_focus = None;
        }

        PlanAssessmentInput {
            targets,
            held,
            app,
            screen,
            blind,
            focus: focus_list,
            request: self.task.clone(),
        }
    }

    fn refuses(&self, cmd: &LoopCommand, host: &dyn LoopHost) -> bool {
        let held = host.gate_held_keys();
        if self.refused_turn
            && !self.cfg.guide
            && cmd.lets_go(self.held_at.is_some(), held.contains("mouse"))
        {
            return false;
        }
        let platform = self.cfg.resolved_platform();
        if self.cfg.background
            && !self.releasing
            && (self.refused_turn || is_global_shortcut(cmd, platform, &held))
        {
            return true;
        }
        if self.cfg.private_drive
            && !self.releasing
            && (self.refused_turn || is_private_drive_shortcut(cmd, platform, &held))
        {
            return true;
        }
        if !self.cfg.guide
            && !self.releasing
            && (self.refused_turn || self.type_too_long(cmd, host).is_some())
        {
            return true;
        }
        self.cfg.guide && !cmd.verb.is_guide_allowed()
    }

    fn type_too_long(&self, cmd: &LoopCommand, host: &dyn LoopHost) -> Option<String> {
        let limit = host.max_type_chars()?;
        if cmd.verb != LoopVerb::Type {
            return None;
        }
        let n = cmd.text.chars().count();
        if n > limit {
            Some(format!(
                "type of {n} characters is longer than this client accepts in one line ({limit}); \
                 split it into shorter type lines."
            ))
        } else {
            None
        }
    }

    fn not_run(&mut self, cmd: &LoopCommand) {
        if cmd.moves_focus() {
            self.focus = None;
        }
        if cmd.verb.is_mutating() || matches!(cmd.verb, LoopVerb::Move | LoopVerb::Release) {
            self.acted.push((cmd.clone(), ExecOutcome::err("not run")));
        }
    }

    fn refuse_command(
        &mut self,
        cmd: &LoopCommand,
        mut timing: ActionTiming,
        host: &mut dyn LoopHost,
    ) {
        self.not_run(cmd);
        timing.dispatched_t = Some(host.clock_now());
        timing.verdict = Some(VerdictAction::Deny);
        if !self.cfg.guide {
            if self.refused_turn {
                self.confirmed.push(format!(
                    "{} (skipped: an earlier line was refused)",
                    cmd.as_written
                ));
            } else {
                self.refused_turn = true;
                if let Some(why) = self.type_too_long(cmd, host) {
                    let n = cmd.text.chars().count();
                    self.confirmed.push(format!(
                        "type ({n} characters) (refused: too long for one type line)"
                    ));
                    self.feedback
                        .push(format!("{why} The rest of that turn was skipped."));
                    host.on_log(TelemetryEvent::new(
                        "type_too_long",
                        Some(self.turn_no),
                        format!("chars={n}"),
                    ));
                    self.timings.push(timing);
                    return;
                }
                if self.cfg.private_drive {
                    self.confirmed
                        .push(format!("{} (refused: private mode)", cmd.as_written));
                    let why = if self.cfg.resolved_platform() == Platform::MacOs {
                        "in Private mode keys go only to the shared app, so system shortcuts \
                         (app search, the app switcher) and screenshots do nothing"
                    } else {
                        "in Private mode system shortcuts and screenshots are not sent"
                    };
                    self.feedback.push(format!(
                        "{} refused: {why}. Work inside the shared app. The rest of that turn was skipped.",
                        cmd.as_written
                    ));
                    host.on_log(TelemetryEvent::new(
                        "private_refused",
                        Some(self.turn_no),
                        &cmd.raw,
                    ));
                    self.timings.push(timing);
                    return;
                }
                self.confirmed
                    .push(format!("{} (refused: background mode)", cmd.as_written));
                let can_open =
                    self.cfg.app_client && self.cfg.resolved_platform() == Platform::MacOs;
                let how = if can_open {
                    "To launch or switch to an app write open \"App Name\"."
                } else {
                    "Work inside the app you are given, or click inside one of its windows."
                };
                self.feedback.push(format!(
                    "{} refused: in Background mode keys reach only the app in front, so system \
                     shortcuts (app search, the app switcher) do nothing. {how} The rest of that turn was skipped.",
                    cmd.as_written
                ));
                host.on_log(TelemetryEvent::new(
                    "background_refused",
                    Some(self.turn_no),
                    &cmd.raw,
                ));
            }
            self.timings.push(timing);
            return;
        }
        self.confirmed.push(format!(
            "{} (refused: guide mode never acts)",
            cmd.as_written
        ));
        self.feedback.push(format!(
            "{} refused: Guide mode never acts. Show it with point, circle or arrow and let the user do it.",
            cmd.as_written
        ));
        host.on_log(TelemetryEvent::new(
            "guide_refused",
            Some(self.turn_no),
            &cmd.raw,
        ));
        self.timings.push(timing);
    }

    fn refuses_draw(
        &mut self,
        cmd: &LoopCommand,
        timing: &mut ActionTiming,
        host: &mut dyn LoopHost,
    ) -> bool {
        if !cmd.verb.is_draw() {
            return false;
        }
        timing.draw_checked = true;
        let why = if !self.cfg.draw && !cmd.is_legacy_draw() {
            Some(
                "this client cannot draw that; use say, point, or plain circle, arrow and \
                 highlight lines without labels, ids or options"
                    .to_string(),
            )
        } else {
            host.check_draw_budget(cmd, host.clock_now())
        };
        let Some(why) = why else {
            return false;
        };
        timing.dispatched_t = Some(host.clock_now());
        timing.verdict = Some(VerdictAction::Deny);
        timing.soft = true;
        self.confirmed
            .push(format!("{} (not drawn: {why})", cmd.as_written));
        self.feedback
            .push(format!("{} not drawn: {why}", cmd.as_written));
        host.on_log(TelemetryEvent::new(
            "draw_refused",
            Some(self.turn_no),
            format!("{}: {why}", cmd.raw),
        ));
        true
    }

    fn stroke_limit(&mut self, cmd: &LoopCommand, host: &dyn LoopHost) -> Option<String> {
        let held = self.held_at.is_some() || host.gate_held_keys().contains("mouse");
        if self.stroke_capped {
            if cmd.verb == LoopVerb::Release && (cmd.key.as_deref() != Some("mouse") || held) {
                return None;
            }
            return Some("an earlier line went past the drawing limit".to_string());
        }
        if cmd.verb == LoopVerb::Drag
            || (cmd.verb == LoopVerb::Hold && cmd.key.as_deref() == Some("mouse"))
        {
            if self.turn_strokes >= MAX_STROKES_PER_TURN {
                return Some(format!(
                    "more than {MAX_STROKES_PER_TURN} strokes in one turn"
                ));
            }
            self.turn_strokes += 1;
            if cmd.verb == LoopVerb::Hold {
                self.stroke_points = 0;
            }
        } else if cmd.verb == LoopVerb::Move && held {
            if self.stroke_points >= MAX_STROKE_POINTS {
                return Some(format!(
                    "more than {MAX_STROKE_POINTS} move points in one stroke"
                ));
            }
            self.stroke_points += 1;
        }
        None
    }

    fn skips_past_stroke_limit(
        &mut self,
        cmd: &LoopCommand,
        timing: &mut ActionTiming,
        host: &mut dyn LoopHost,
    ) -> bool {
        timing.stroke_checked = true;
        let Some(why) = self.stroke_limit(cmd, host) else {
            return false;
        };
        let first = !self.stroke_capped;
        self.stroke_capped = true;
        self.not_run(cmd);
        if cmd.verb == LoopVerb::Hold && cmd.key.as_deref() == Some("mouse") {
            self.hold_points.remove(&cmd.index);
            self.planned_held.remove("mouse");
        }
        timing.dispatched_t = Some(host.clock_now());
        timing.verdict = Some(VerdictAction::Deny);
        timing.soft = true;
        timing.stroke_limit = true;
        self.confirmed
            .push(format!("{} (skipped: {why})", cmd.as_written));
        if first {
            self.feedback.push(format!(
                "{} and the rest of that turn were skipped: {why}. One turn draws at most \
                 {MAX_STROKES_PER_TURN} strokes and {MAX_STROKE_POINTS} move points in one stroke; \
                 look at the new screenshot and draw the rest now.",
                cmd.as_written
            ));
            host.on_log(TelemetryEvent::new(
                "stroke_limit",
                Some(self.turn_no),
                format!("{}: {why}", cmd.raw),
            ));
        }
        true
    }

    fn snap_point(&self, cmd: LoopCommand) -> LoopCommand {
        if cmd.verb != LoopVerb::PointAt {
            return cmd;
        }
        let (Some(table), Some(x), Some(y)) = (&self.table, cmd.x, cmd.y) else {
            return cmd;
        };
        let Some((n, el)) = table.hit(x, y) else {
            return cmd;
        };
        let label = cmd
            .label
            .clone()
            .filter(|l| !l.is_empty())
            .unwrap_or_else(|| truncate_chars(&el.element_name(), MAX_LABEL_CHARS));
        let line = if let Some(orig) = &cmd.label {
            format!("point #{n} \"{orig}\"")
        } else {
            format!("point #{n}")
        };
        let mut snapped = LoopCommand::new(LoopVerb::ElPoint, line, cmd.index);
        snapped.el = Some(n);
        snapped.element = Some(el.clone());
        snapped.table_id = Some(table.table_id);
        snapped.label = Some(label);
        snapped.source = Some(cmd.as_written);
        snapped
    }

    fn dispatch_command(
        &mut self,
        cmd: LoopCommand,
        mut timing: ActionTiming,
        frame: &FrameSnapshot,
        plan: Option<PlanAssessmentInput>,
        lines_after: Option<&[LoopCommand]>,
        host: &mut dyn LoopHost,
    ) {
        if self.stopping(host) {
            self.not_run(&cmd);
            self.confirmed
                .push(format!("{} (skipped: interrupted)", cmd.as_written));
            return;
        }
        self.focus_click_target = None;
        self.turn_verbs.insert(cmd.verb);
        self.turn_lines.push(cmd.as_written.clone());
        if cmd.verb == LoopVerb::Wait
            && let Some(ms) = cmd.ms
        {
            self.turn_wait_ms = self.turn_wait_ms.saturating_add(ms);
        }

        // 1. Mode / shortcut / type-length refusals.
        if self.refuses(&cmd, host) {
            let first_refusal = !self.refused_turn && !self.cfg.guide;
            self.refuse_command(&cmd, timing.clone(), host);
            if first_refusal {
                self.release_held_keys(&timing, frame, host);
            }
            return;
        }

        // 2. Draw capability & budget refusal.
        if !timing.draw_checked && self.refuses_draw(&cmd, &mut timing, host) {
            self.timings.push(timing);
            return;
        }

        // 3. Mouse-drawing stroke limit.
        if !timing.stroke_checked && self.skips_past_stroke_limit(&cmd, &mut timing, host) {
            self.timings.push(timing);
            return;
        }

        // 4. Turn-level repeat guard (skips 3rd identical attempt).
        if !self.releasing
            && (cmd.verb.is_mutating() || cmd.verb.is_draw())
            && self.repeats(&cmd, host)
        {
            self.not_run(&cmd);
            if cmd.verb.is_draw() {
                host.release_draw_budget(&cmd);
            }
            let _ = host.finalize_verdict(&cmd, GateVerdict::deny("repeated action"));
            timing.dispatched_t = Some(host.clock_now());
            timing.verdict = Some(VerdictAction::Deny);
            timing.repeat_skipped = true;
            self.repeat_blocked.push(if cmd.verb.is_text_verb() {
                "type [redacted]".to_string()
            } else {
                cmd.as_written.clone()
            });
            self.repeat_tail = Some(cmd.as_written.clone());
            let launch = cmd.verb == LoopVerb::Press && self.opens_app_search(&cmd, host);
            let first = launch && !self.refused_turn;
            if launch {
                self.refused_turn = true;
            }
            let suffix = if launch {
                "; the rest of the reply was skipped"
            } else {
                ""
            };
            self.note_element(
                &cmd,
                &format!("skipped: the same action already ran in the last two turns{suffix}"),
            );
            host.on_log(TelemetryEvent::new(
                "repeat_skipped",
                Some(self.turn_no),
                &cmd.raw,
            ));
            self.timings.push(timing.clone());
            if first {
                self.release_held_keys(&timing, frame, host);
            }
            return;
        }

        // 5. Open-again URL guard (within OPEN_AGAIN_S).
        if cmd.verb == LoopVerb::Open
            && let Some(ago) = self.opened_again(&cmd, host)
        {
            self.not_run(&cmd);
            let _ = host.finalize_verdict(&cmd, GateVerdict::deny("repeated action"));
            timing.dispatched_t = Some(host.clock_now());
            timing.verdict = Some(VerdictAction::Deny);
            timing.repeat_skipped = true;
            self.note_element(
                &cmd,
                &format!("skipped: this address already opened {ago:.0} s ago in this task"),
            );
            self.open_again_skips += 1;
            self.feedback.push(format!(
                "{} already ran {ago:.0} s ago, so it was not opened again: each open makes a \
                     new tab. The page is open (in Background mode it may be behind the window in \
                     front) and may still be loading. If opening it was the task, write done; \
                     otherwise go on with the next step.",
                cmd.as_written
            ));
            host.on_log(TelemetryEvent::new(
                "open_again_skipped",
                Some(self.turn_no),
                format!("seconds={ago:.1}"),
            ));
            self.timings.push(timing);
            return;
        }

        // 6. Same-line-in-one-reply stuck guard.
        if !self.releasing && cmd.verb.is_same_line_verb() && self.same_line_stuck(&cmd, host) {
            let first = !self.refused_turn;
            self.refused_turn = true;
            self.not_run(&cmd);
            let _ = host.finalize_verdict(&cmd, GateVerdict::deny("repeated action"));
            timing.dispatched_t = Some(host.clock_now());
            timing.verdict = Some(VerdictAction::Deny);
            timing.repeat_skipped = true;
            self.same_skipped.push(cmd.as_written.clone());
            self.note_element(
                &cmd,
                &format!(
                    "skipped: it already ran {SAME_LINE_LIMIT} times in a row in this reply and \
                     the screen did not change; the rest of the reply was skipped"
                ),
            );
            host.on_log(TelemetryEvent::new(
                "same_line_skipped",
                Some(self.turn_no),
                &cmd.raw,
            ));
            self.timings.push(timing.clone());
            if first {
                self.release_held_keys(&timing, frame, host);
            }
            return;
        }

        self.repeat_tail = None;
        self.showed = true;
        if cmd.verb == LoopVerb::Inspect {
            self.inspected = true;
        }

        let focused = self
            .focus_at
            .remove(&cmd.index)
            .unwrap_or_else(|| self.focused_elements(host));
        let cmd = self.snap_point(cmd);
        let sends = if self.sends(&cmd, &focused, host) {
            Some(self.send_key(&cmd, &focused, host))
        } else {
            None
        };

        // Side-effect tracking for non-OS meta commands.
        match cmd.verb {
            LoopVerb::Say => {
                self.said.push(cmd.text.clone());
                self.spoke = true;
            }
            LoopVerb::Answer | LoopVerb::ElAnswer => {
                self.said.push(cmd.text.clone());
                self.spoke = true;
                self.answered = true;
            }
            LoopVerb::Done => {
                self.done_summary = Some(if cmd.text.is_empty() {
                    "done".to_string()
                } else {
                    cmd.text.clone()
                });
            }
            _ => {}
        }

        let plan = plan.unwrap_or_else(|| self.plan_command(&cmd, host));
        let recent_start = self.confirmed.len().saturating_sub(4);
        let context = format!(
            "Task: {}\nRecent: {}",
            self.task,
            self.confirmed[recent_start..].join("; ")
        );
        let mouse = matches!(cmd.verb, LoopVerb::Hold | LoopVerb::Release)
            && cmd.key.as_deref() == Some("mouse");
        let hold_at = if mouse && cmd.verb == LoopVerb::Hold {
            self.hold_points.remove(&cmd.index).flatten()
        } else {
            None
        };
        let held_before = host.gate_held_keys();

        // 7. Safety assessment + verdict escalations + finalization.
        let mut verdict = if mouse && cmd.verb == LoopVerb::Hold && hold_at.is_none() {
            self.feedback.push(format!(
                "{} refused: move the pointer to the start point first (move X Y), then hold mouse.",
                cmd.as_written
            ));
            GateVerdict::deny(
                "hold mouse needs a move or click first, so a refused release can let go safely",
            )
        } else {
            let assessed = host.assess_command(&cmd, frame, &context, &plan, true);
            let escalated = self.escalate_verdict(&cmd, assessed, sends.as_ref(), host);
            self.finalize_with_terminal(&cmd, escalated, host)
        };

        timing.verdict = Some(verdict.action);
        if verdict.fast || verdict.risk.is_some() {
            timing.risk_backend = Some(verdict.backend.clone());
        }
        if let Some(r) = verdict.risk {
            timing.risk = Some((r * 1000.0).round() / 1000.0);
            timing.risk_ms = Some(verdict.decision_ms.unwrap_or(0.0));
        }

        // 8. Denial handling (including safe mouse release where pressed).
        if verdict.action == VerdictAction::Deny {
            if cmd.verb.is_draw() {
                host.release_draw_budget(&cmd);
            }
            let resend = Self::is_resend_verdict(&verdict);
            if resend {
                self.feedback.push(format!(
                    "{} was not run: it would send again, and the user did not confirm. A message \
                     was already sent in this task. Do not send it again: write done if it went \
                     through, or say what went wrong.",
                    cmd.as_written
                ));
                host.on_log(TelemetryEvent::new(
                    "resend_refused",
                    Some(self.turn_no),
                    cmd.verb.as_str(),
                ));
            }
            timing.dispatched_t = Some(host.clock_now());
            self.note_element(&cmd, &format!("denied: {}", verdict.reason));
            let lets_go_mouse = cmd.verb == LoopVerb::Release
                && (cmd.key.as_deref() == Some("mouse")
                    || (cmd.key.as_deref() == Some("all") && self.held_at.is_some()));
            let why = if resend {
                "not sent again: the user did not confirm a second send".to_string()
            } else {
                format!("{} denied", cmd.verb.as_str())
            };
            if resend {
                timing.stop_reason = Some(why.clone());
            }
            self.timings.push(timing.clone());
            if lets_go_mouse {
                self.release_where_pressed(&cmd, &timing, frame, host);
            } else if mouse && cmd.verb == LoopVerb::Hold {
                self.planned_held.remove("mouse");
            }
            self.not_run(&cmd);
            self.stop_on_refused(&cmd, &why, host);
            return;
        }

        // 9. Refocus & front-window verification.
        self.send_to = None;
        self.send_to_win = None;
        let mut refocus_error = self
            .after_focus_click(&cmd, host)
            .or_else(|| self.refocus(&cmd, host));
        if self.stopping(host) {
            self.skip_stopped(&cmd, timing, Some(&held_before), host);
            return;
        }
        if refocus_error.is_none() {
            refocus_error = self.still_in_front(&cmd, host);
        }
        if refocus_error.is_none() {
            self.look_planned(&cmd, host);
        }
        let left_click = cmd.is_left_pixel_click();
        let clicked_window = if left_click && refocus_error.is_none() && self.windows_on(host) {
            host.front_app()
                .and_then(|fa| fa.window_at(cmd.x.unwrap_or(0), cmd.y.unwrap_or(0)))
        } else {
            None
        };

        let changes0 = host.ring_changes();
        let seq0 = host.ring_seq();
        let mut kept_open = false;

        // 10. Execute command (with Start-key hold/guard and wait-line early settle).
        let mut res = if let Some(err) = refocus_error {
            host.gate_set_held_keys(held_before.clone());
            ExecOutcome::err(err)
        } else if cmd.verb == LoopVerb::Wait {
            self.execute_wait_line(&cmd, frame, &verdict, lines_after, host)
        } else {
            self.hold_for_start(&cmd, host);
            if self.stopping(host) {
                self.skip_stopped(&cmd, timing, Some(&held_before), host);
                return;
            }
            let start_key = self.starts_windows_search(&cmd, host);
            kept_open = start_key && self.start_open_now(host);
            let outcome = if kept_open {
                host.on_log(TelemetryEvent::new(
                    "start_kept_open",
                    Some(self.turn_no),
                    &cmd.as_written,
                ));
                ExecOutcome::ok(host.clock_now())
            } else {
                host.execute_command(&cmd.with_verdict_flags(&verdict), frame)
            };
            if start_key && outcome.error.is_none() && !kept_open {
                self.start_key = Some((host.monotonic_now(), changes0.unwrap_or(0)));
            }
            outcome
        };

        if res.error.as_deref() == Some(STOPPED_BEFORE_SEND) {
            self.skip_stopped(&cmd, timing, Some(&held_before), host);
            return;
        }

        // 11. Fast-path AX_FOCUS_FAILED fallback: re-assess without fast path, re-finalize, retry.
        if verdict.fast
            && res
                .error
                .as_deref()
                .is_some_and(|e| e.starts_with(AX_FOCUS_FAILED))
        {
            host.on_log(TelemetryEvent::new(
                "fast_path_fallback",
                Some(self.turn_no),
                &cmd.raw,
            ));
            host.gate_set_held_keys(held_before.clone());
            let again = host.assess_command(&cmd, frame, &context, &plan, false);
            let escalated = self.escalate_verdict(&cmd, again, sends.as_ref(), host);
            verdict = self.finalize_with_terminal(&cmd, escalated, host);
            timing.verdict = Some(verdict.action);
            timing.risk_backend = Some(verdict.backend.clone());
            if let Some(r) = verdict.risk {
                timing.risk = Some((r * 1000.0).round() / 1000.0);
            }
            if verdict.action == VerdictAction::Deny {
                res = ExecOutcome::err(format!("denied: {}", verdict.reason));
            } else if self.stopping(host) {
                self.skip_stopped(&cmd, timing, Some(&held_before), host);
                return;
            } else if let Some(err) = self.refocus(&cmd, host) {
                host.gate_set_held_keys(held_before.clone());
                res = ExecOutcome::err(err);
            } else if self.stopping(host) {
                self.skip_stopped(&cmd, timing, Some(&held_before), host);
                return;
            } else if let Some(err) = self.still_in_front(&cmd, host) {
                host.gate_set_held_keys(held_before.clone());
                res = ExecOutcome::err(err);
            } else {
                res = host.execute_command(&cmd.with_verdict_flags(&verdict), frame);
                if res.error.as_deref() == Some(STOPPED_BEFORE_SEND) {
                    self.skip_stopped(&cmd, timing, Some(&held_before), host);
                    return;
                }
            }
        }

        // 12. SECURE_FIELD client refusal: force user confirmation and retry with `confirmed = true`.
        if res
            .error
            .as_deref()
            .is_some_and(|e| e.starts_with(SECURE_FIELD))
            && !verdict.confirmed
        {
            host.on_log(TelemetryEvent::new(
                "secure_field_ask",
                Some(self.turn_no),
                &cmd.raw,
            ));
            self.secure_focus = true;
            host.gate_set_held_keys(held_before.clone());
            let ask = GateVerdict::confirm(SECURE_FOCUS_REASON, true);
            verdict = self.finalize_with_terminal(&cmd, ask, host);
            timing.verdict = Some(verdict.action);
            if verdict.action == VerdictAction::Deny {
                res = ExecOutcome::err(format!("denied: {}", verdict.reason));
            } else if self.stopping(host) {
                self.skip_stopped(&cmd, timing, Some(&held_before), host);
                return;
            } else if let Some(err) = self.refocus(&cmd, host) {
                host.gate_set_held_keys(held_before.clone());
                res = ExecOutcome::err(err);
            } else if self.stopping(host) {
                self.skip_stopped(&cmd, timing, Some(&held_before), host);
                return;
            } else if let Some(err) = self.still_in_front(&cmd, host) {
                host.gate_set_held_keys(held_before.clone());
                res = ExecOutcome::err(err);
            } else {
                res = host.execute_command(&cmd.with_verdict_flags(&verdict), frame);
                if res.error.as_deref() == Some(STOPPED_BEFORE_SEND) {
                    self.skip_stopped(&cmd, timing, Some(&held_before), host);
                    return;
                }
            }
        }

        // 13. Post-execution state updates.
        let dispatched_t = res.posted_t.unwrap_or_else(|| host.clock_now());
        timing.dispatched_t = Some(dispatched_t);
        if cmd.moves_focus()
            && res.error.is_none()
            && !(cmd.verb.is_text_verb() && leaves_field_at(&cmd.text).is_none())
        {
            self.secure_focus = false;
        }
        self.track_planned(&cmd, &res, left_click, clicked_window, host);
        if res.error.is_none() {
            self.retarget(&cmd, host);
        }
        if mouse && res.error.is_none() {
            self.held_at = if cmd.verb == LoopVerb::Hold {
                hold_at
            } else {
                None
            };
        } else if cmd.verb == LoopVerb::Release
            && cmd.key.as_deref() == Some("all")
            && res.error.is_none()
        {
            self.held_at = None;
        }

        if cmd.verb.is_mutating()
            && !kept_open
            && res
                .error
                .as_deref()
                .is_none_or(|e| !host.posted_nothing(&cmd, e))
        {
            self.last_dispatch_t = Some(dispatched_t);
            self.last_dispatch_client_t = res.posted_client_t;
            if res.error.is_none() {
                self.last_mutating_cmd = Some(cmd.clone());
                self.changes_at_mutation = changes0;
                self.seq_at_mutation = seq0;
                self.last_posted_client_t = res.posted_client_t;
            }
        }
        if cmd.verb.is_mutating() || matches!(cmd.verb, LoopVerb::Move | LoopVerb::Release) {
            self.acted.push((cmd.clone(), res.clone()));
        }

        if res.error.is_none() {
            if cmd.verb.is_mutating() {
                self.ran_action = true;
            } else if cmd.verb.is_draw() {
                self.drew = true;
            }
            self.note_typed(&cmd, &focused, sends.is_some(), host);
            if kept_open {
                self.in_opener = "app".to_string();
            }
        } else {
            self.in_opener.clear();
        }
        if let Some(send_key) = sends
            && res
                .error
                .as_deref()
                .is_none_or(|e| host.may_have_sent(&cmd, e))
        {
            self.sent.push((self.turn_no, send_key));
        }

        let mut status = if kept_open {
            self.feedback.push(format!(
                "Start was already open, so {} was not pressed again (a second press closes Start). \
                 Type the search text next; it goes to the Start search.",
                cmd.as_written
            ));
            START_KEPT_OPEN.to_string()
        } else if res.error.is_none() {
            if self.cfg.dry_run && !res.events.is_empty() {
                "ok, simulated".to_string()
            } else {
                "ok".to_string()
            }
        } else if res.error.as_deref() == Some(NO_ACKNOWLEDGEMENT) {
            "sent, no acknowledgement: it may have run".to_string()
        } else {
            format!("error: {}", res.error.as_deref().unwrap_or(""))
        };
        if verdict.action == VerdictAction::Confirm && self.cfg.dry_run {
            status.push_str(", would ask user");
        }
        self.note_element(&cmd, &status);

        if res.error.is_none() && cmd.verb.is_mutating() {
            self.last_open_url = None;
        }
        if cmd.verb == LoopVerb::Open && res.error.is_none() {
            if has_url_scheme(&cmd.text) {
                self.opened = None;
                self.last_open_url = Some((open_address(&cmd.text), host.clock_now()));
            } else {
                self.opened = Some(res.opened_app.clone().unwrap_or_else(|| cmd.text.clone()));
            }
            if self.cfg.background && res.opened_kind.as_deref() == Some("app") {
                self.feedback.push(format!(
                    "{} ran. In Background mode the app opens but stays behind the window in front, \
                     so the screenshot may still show another app in front: that is expected. Keys \
                     and typing now go to it. Do not open it again to bring it forward; carry on \
                     with the task, or write done if opening it was the task.",
                    cmd.as_written
                ));
            }
        }

        if let Some(err) = &res.error {
            timing.error = Some(err.clone());
            self.not_run(&cmd);
            if cmd.verb == LoopVerb::Hold
                && !host.may_have_sent(&cmd, err)
                && let Some(k) = &cmd.key
            {
                let u = unside_key(k);
                if !held_before.contains(&u) {
                    let mut cur = host.gate_held_keys();
                    cur.remove(&u);
                    host.gate_set_held_keys(cur);
                    self.planned_held.remove(&u);
                }
            }
            if cmd.verb.is_draw() {
                host.release_draw_budget(&cmd);
            }
            if err == NO_ACKNOWLEDGEMENT {
                self.feedback.push(format!(
                    "{} was sent but the app did not acknowledge it, so it may have run. \
                     Check the screen before repeating it.",
                    cmd.as_written
                ));
                self.stop_on_refused(
                    &cmd,
                    &format!(
                        "{}: sent, no acknowledgement (it may have run)",
                        cmd.verb.as_str()
                    ),
                    host,
                );
            } else {
                self.feedback
                    .push(format!("{} failed: {err}", cmd.as_written));
                self.stop_on_refused(&cmd, &format!("{} failed: {err}", cmd.verb.as_str()), host);
            }
        }
        self.timings.push(timing);
    }

    fn execute_wait_line(
        &mut self,
        cmd: &LoopCommand,
        frame: &FrameSnapshot,
        verdict: &GateVerdict,
        lines_after: Option<&[LoopCommand]>,
        host: &mut dyn LoopHost,
    ) -> ExecOutcome {
        if !may_end_early(lines_after) {
            return host.execute_command(&cmd.with_verdict_flags(verdict), frame);
        }
        let zero_wait = LoopCommand::wait_ms(0, cmd.index);
        let mut res = host.execute_command(&zero_wait.with_verdict_flags(verdict), frame);
        if res.error.is_some() {
            return res;
        }
        let cap = (cmd.ms.unwrap_or(0) as f64) / 1000.0;
        let now = host.clock_now();
        let since = self
            .last_dispatch_t
            .filter(|&t| t >= self.step_start_t)
            .unwrap_or(now);
        let client_t = if (since - now).abs() > f64::EPSILON {
            self.last_dispatch_client_t
        } else {
            None
        };
        let step = host.settle_wait(since, client_t, wait_line_rule(cap));
        let stopped = step.reason == WaitReason::Stopped;
        self.note_wait("wait_line", step, host);
        if stopped {
            res.error = Some("stopped by kill switch".to_string());
        }
        res.posted_t = Some(host.clock_now());
        res
    }

    fn skip_stopped(
        &mut self,
        cmd: &LoopCommand,
        mut timing: ActionTiming,
        held: Option<&BTreeSet<String>>,
        host: &mut dyn LoopHost,
    ) {
        timing.dispatched_t = Some(host.clock_now());
        timing.skipped = Some("interrupted".to_string());
        if let Some(h) = held {
            host.gate_set_held_keys(h.clone());
        }
        if cmd.verb.is_mutating()
            && self
                .turn_actions
                .last()
                .is_some_and(|a| a == &cmd.as_written)
        {
            self.turn_actions.pop();
        }
        if cmd.verb.is_draw() {
            host.release_draw_budget(cmd);
        }
        if cmd.verb == LoopVerb::Hold && cmd.key.as_deref() == Some("mouse") {
            self.planned_held.remove("mouse");
        }
        self.not_run(cmd);
        self.confirmed
            .push(format!("{} (skipped: interrupted)", cmd.as_written));
        host.on_log(TelemetryEvent::new(
            "stop_skipped",
            Some(self.turn_no),
            &cmd.raw,
        ));
        self.timings.push(timing);
    }

    fn stop_on_refused(&self, cmd: &LoopCommand, why: &str, host: &mut dyn LoopHost) {
        if self.cfg.stops_on_refused_line
            && (cmd.verb.is_mutating() || cmd.verb == LoopVerb::Release)
        {
            host.trigger_killswitch(why);
        }
    }

    // ------------------------------------------------------------------------
    // Safety Escalations (Secure Focus, Resend, Blind Commit)
    // ------------------------------------------------------------------------

    fn escalate_verdict(
        &mut self,
        cmd: &LoopCommand,
        v: GateVerdict,
        sends: Option<&SendKey>,
        host: &mut dyn LoopHost,
    ) -> GateVerdict {
        let v = self.secure_focus_asks(cmd, v);
        let v = self.resend_verdict(cmd, v, sends);
        self.blind_commit_verdict(cmd, v, host)
    }

    fn secure_focus_asks(&self, cmd: &LoopCommand, v: GateVerdict) -> GateVerdict {
        if self.secure_focus
            && v.action != VerdictAction::Deny
            && !v.force
            && cmd.presses_focused()
            && cmd.element.is_none()
        {
            return GateVerdict {
                action: VerdictAction::Confirm,
                reason: SECURE_FOCUS_REASON.to_string(),
                force: true,
                ..v
            };
        }
        v
    }

    fn resend_verdict(
        &self,
        _cmd: &LoopCommand,
        v: GateVerdict,
        sends: Option<&SendKey>,
    ) -> GateVerdict {
        let Some(key) = sends else {
            return v;
        };
        if v.action == VerdictAction::Deny {
            return v;
        }
        let earlier = self.sent.iter().find(|(t, _)| *t < self.turn_no);
        let same = self.sent.iter().find(|(_, k)| k == key);
        let reason = if let Some((t, _)) = same {
            format!("sends again: the same message to the same place was already sent in turn {t}")
        } else if let Some((t, _)) = earlier {
            format!("sends again: a message was already sent in turn {t} of this task")
        } else {
            return v;
        };
        if v.force {
            GateVerdict {
                action: VerdictAction::Confirm,
                reason: format!("{}; {reason}", v.reason),
                ..v
            }
        } else {
            GateVerdict {
                action: VerdictAction::Confirm,
                reason,
                force: true,
                ..v
            }
        }
    }

    fn is_resend_verdict(v: &GateVerdict) -> bool {
        v.reason.contains("sends again: ")
    }

    fn blind_commit_verdict(
        &mut self,
        cmd: &LoopCommand,
        v: GateVerdict,
        host: &dyn LoopHost,
    ) -> GateVerdict {
        if v.action != VerdictAction::Allow
            || !matches!(cmd.verb, LoopVerb::Click | LoopVerb::Double)
            || cmd.x.is_none()
        {
            return v;
        }
        if self.table.as_ref().is_some_and(|t| !t.elements.is_empty()) {
            return v;
        }
        let pays = is_pay_task(&self.task);
        if !pays {
            let typed_here = host.gate_typed_in_task() || !self.typed_since_click.trim().is_empty();
            let notes = host.notes_app();
            let front = host.frontmost_app();
            let apps: Vec<&str> = [notes.as_deref(), front.as_deref(), self.opened.as_deref()]
                .into_iter()
                .flatten()
                .collect();
            let commit = if typed_here {
                None
            } else {
                task_commit_kind(&self.task, &apps)
            };
            if let Some(kind) = commit
                && !self.commits_allowed.contains(kind)
            {
                if !host.gate_confirmations_enabled() {
                    return v;
                }
                self.commits_allowed.insert(kind.to_string());
                return GateVerdict {
                    action: VerdictAction::Confirm,
                    reason: format!("{TASK_COMMIT_ASK}{kind}. Allow Freefall to do it?"),
                    ..v
                };
            }
            let in_app = apps.iter().any(|a| is_chat_app(a) || is_browser_app(a));
            if !(typed_here && (is_commit_task(&self.task) || in_app)) {
                return v;
            }
        }
        if !pays && !host.gate_confirmations_enabled() {
            return v;
        }
        GateVerdict {
            action: VerdictAction::Confirm,
            reason: "no element table: this click may press Send, Submit or Pay".to_string(),
            force: pays,
            ..v
        }
    }

    // ------------------------------------------------------------------------
    // Terminal Confirmation, Refocus & Window Binding (#236, #2997, #3172)
    // ------------------------------------------------------------------------

    fn finalize_with_terminal(
        &mut self,
        cmd: &LoopCommand,
        mut assessed: GateVerdict,
        host: &mut dyn LoopHost,
    ) -> GateVerdict {
        if assessed.action != VerdictAction::Confirm || self.cfg.app_client || self.cfg.dry_run {
            return host.finalize_verdict(cmd, assessed);
        }
        if !assessed.force && !host.gate_confirmations_enabled() {
            return host.finalize_verdict(cmd, assessed);
        }
        let Some(ok) = self.ask_terminal(cmd, &mut assessed, host) else {
            return host.finalize_verdict(cmd, assessed);
        };
        host.on_log(TelemetryEvent::new(
            "confirm_asked",
            Some(self.turn_no),
            format!("{} ok={ok}", cmd.as_written),
        ));
        if ok {
            GateVerdict {
                action: VerdictAction::Allow,
                confirmed: true,
                ..assessed
            }
        } else {
            GateVerdict {
                action: VerdictAction::Deny,
                reason: format!("user declined ({})", assessed.reason),
                ..assessed
            }
        }
    }

    fn ask_terminal(
        &mut self,
        cmd: &LoopCommand,
        verdict: &mut GateVerdict,
        host: &mut dyn LoopHost,
    ) -> Option<bool> {
        self.answering = true;
        self.asked_t = host.monotonic_now();
        self.prompt_click_excused = false;

        let windows_on = self.windows_on(host);
        let at_terminal = host.answers_at_terminal();
        if let Some(fa) = host.front_app() {
            let front = fa.front_pid();
            let kind = front.and_then(|_| fa.transient_front());
            if front.is_none() || front != self.answered_in {
                self.refocus_target = front;
                self.target_kind = kind;
                self.target_pending = false;
            }
            self.bound = None;
            if let Some(fpid) = front
                && windows_on
                && at_terminal
                && let Some(win) = fa.front_window()
                && win.1 == fpid
            {
                self.bound = self.planned_window.at_prompt(Some(win), kind);
            }
            if let Some(bound) = self.bound
                && !bound.replaced
            {
                if let Some(label) = Self::window_label(fa, bound.window) {
                    verdict.into = Some(label);
                } else {
                    self.bound = None;
                }
            }
        }

        let answer = host.confirm_terminal(cmd, verdict);

        self.answering = false;
        self.answered_t = host.monotonic_now();
        if let Some(fa) = host.front_app() {
            self.refocus_due = true;
            self.answered_in = fa.front_pid();
        }
        if answer.is_none() {
            self.prompt_clicked = false;
            self.release_prompt_mouse();
        } else {
            let brought = host.front_app().and_then(|fa| fa.front_pid());
            self.settle_prompt_mouse(brought);
        }
        answer
    }

    fn window_label(fa: &dyn FrontAppReader, window: WindowId) -> Option<String> {
        let (_, pid) = window;
        let app_raw = fa.app_name(pid).or_else(|| fa.bundle_id(pid))?;
        let app = format_prompt_label(&app_raw);
        let title_raw = fa.window_title(window)?;
        if app.is_empty() {
            return None;
        }
        let title = format_prompt_label(&title_raw);
        let title_str = if title.is_empty() {
            "untitled window"
        } else {
            title.as_str()
        };
        Some(format!("{app}, {title_str}"))
    }

    fn windows_on(&self, host: &mut dyn LoopHost) -> bool {
        !self.cfg.app_client
            && host
                .front_app()
                .is_some_and(|fa| fa.supports_window_readers())
    }

    fn look_planned(&mut self, cmd: &LoopCommand, host: &mut dyn LoopHost) {
        if self.planned_window.window.is_none() || !cmd.sends_keys() || !self.windows_on(host) {
            return;
        }
        let front = host.front_app().and_then(|fa| fa.front_window());
        self.planned_window.look(front);
    }

    fn track_planned(
        &mut self,
        cmd: &LoopCommand,
        res: &ExecOutcome,
        left_click: bool,
        clicked: Option<WindowId>,
        host: &mut dyn LoopHost,
    ) {
        if !self.windows_on(host) {
            return;
        }
        if res.error.is_some() {
            if cmd.verb.is_mutating() {
                self.planned_window.drop_binding();
            }
        } else if left_click {
            self.planned_window.clicked(clicked);
        } else {
            self.planned_window.ran(cmd, self.cfg.resolved_platform());
        }
    }

    fn after_focus_click(&mut self, cmd: &LoopCommand, host: &mut dyn LoopHost) -> Option<String> {
        let target = self.focus_click_target.take()?;
        if cmd.sends_keys() || self.stopping(host) {
            return None;
        }
        let kind = self.target_kind;
        let fa = host.front_app()?;
        if let Some(k) = kind {
            let front = fa.front_pid();
            let now = front.and_then(|_| fa.transient_front());
            if front == Some(target) && now == Some(k) {
                return None;
            }
            self.clear_refocus_target();
            return Some(format!(
                "the {} this line was for closed when the user clicked the terminal to answer; \
                 nothing was sent. Open it again, then send the line",
                k.closed_name()
            ));
        }
        if fa.bring_to_front(target).is_some() {
            return None;
        }
        self.clear_refocus_target();
        Some(CLICK_TARGET_GONE.to_string())
    }

    fn refocus(&mut self, cmd: &LoopCommand, host: &mut dyn LoopHost) -> Option<String> {
        if !self.refocus_due || !cmd.sends_keys() || self.stopping(host) {
            return None;
        }
        host.front_app()?;
        if let Some(bound) = self.bound
            && !self.target_pending
        {
            return self.refocus_bound(cmd, bound, host);
        }
        let (Some(target), Some(answered_in)) = (self.refocus_target, self.answered_in) else {
            return Some(TARGET_NOT_IN_FRONT.to_string());
        };
        if target == answered_in {
            return Some(TARGET_NOT_IN_FRONT.to_string());
        }
        let (front, kind) = {
            let fa = host.front_app()?;
            let f = fa.front_pid();
            let k = f.and_then(|_| fa.transient_front());
            (f, k)
        };
        let mut active_target = target;
        if self.target_pending {
            let Some(fpid) = front else {
                return Some(TARGET_NOT_IN_FRONT.to_string());
            };
            if fpid == answered_in || fpid == target {
                return Some(TARGET_NOT_IN_FRONT.to_string());
            }
            if let Some(_why) = self.ask_to_adopt(cmd, fpid, host) {
                return Some(TARGET_NOT_IN_FRONT.to_string());
            }
            if self.stopping(host) {
                return None;
            }
            let (Some(new_target), Some(new_answered)) = (self.refocus_target, self.answered_in)
            else {
                return Some(TARGET_NOT_IN_FRONT.to_string());
            };
            let front_now = host.front_app().and_then(|fa| fa.front_pid());
            if front_now != Some(new_target) && front_now != Some(new_answered) {
                return Some(TARGET_NOT_IN_FRONT.to_string());
            }
            active_target = new_target;
        } else if let Some(expected_kind) = self.target_kind {
            if front != Some(target) || kind != Some(expected_kind) {
                return Some(format!(
                    "the {} this line was for closed when the user clicked the terminal to answer; \
                     nothing was typed. Open it again, then send the line",
                    expected_kind.closed_name()
                ));
            }
        } else if front != Some(target) && front != Some(answered_in) {
            return Some(TARGET_NOT_IN_FRONT.to_string());
        }

        let brought = host
            .front_app()
            .and_then(|fa| fa.bring_to_front(active_target));
        if brought.is_none() {
            return Some(TARGET_NOT_IN_FRONT.to_string());
        }
        self.refocus_due = false;
        self.send_to = Some(active_target);
        None
    }

    fn refocus_bound(
        &mut self,
        _cmd: &LoopCommand,
        bound: WindowBinding,
        host: &mut dyn LoopHost,
    ) -> Option<String> {
        let (_, pid) = bound.window;
        let Some(answered_in) = self.answered_in else {
            return Some(TARGET_NOT_IN_FRONT.to_string());
        };
        if pid == answered_in {
            return Some(PLANNED_IS_TERMINAL.to_string());
        }
        if bound.replaced {
            return Some(PLANNED_REPLACED.to_string());
        }
        let fa = host.front_app()?;
        if !fa.window_alive(bound.window) {
            return Some(PLANNED_CLOSED.to_string());
        }
        let Some(front) = fa.front_window() else {
            return Some(TARGET_NOT_IN_FRONT.to_string());
        };
        if front != bound.window {
            if front.1 == pid {
                return Some(PLANNED_REPLACED.to_string());
            }
            if front.1 != answered_in && Some(front.1) != self.refocus_target {
                return Some(TARGET_NOT_IN_FRONT.to_string());
            }
        }
        if fa.bring_window_to_front(bound.window).is_none() {
            return Some(TARGET_NOT_IN_FRONT.to_string());
        }
        self.refocus_due = false;
        self.send_to = Some(pid);
        self.send_to_win = Some(bound.window);
        None
    }

    fn ask_to_adopt(
        &mut self,
        cmd: &LoopCommand,
        pid: u32,
        host: &mut dyn LoopHost,
    ) -> Option<&'static str> {
        if self.cfg.app_client {
            return Some("adopt_cannot_ask");
        }
        let (bundle, name) = {
            let fa = host.front_app()?;
            let b = fa.bundle_id(pid);
            let n = fa.app_name(pid);
            (b, n)
        };
        let Some(bundle) = bundle else {
            return Some("adopt_bundle_unknown");
        };
        if ADOPT_NEVER.iter().any(|b| bundle.eq_ignore_ascii_case(b)) {
            return Some("adopt_never");
        }
        let display = name.unwrap_or_else(|| bundle.clone());
        let mut verdict = GateVerdict::confirm(
            format!("the click brought \"{display}\" ({bundle}) forward; type into it?"),
            false,
        );
        let ok = self.ask_terminal(cmd, &mut verdict, host);
        if ok != Some(true) {
            self.clear_refocus_target();
            return Some(if ok.is_none() {
                "adopt_cannot_ask"
            } else {
                "adopt_declined"
            });
        }
        let (target, answered_in) = (self.refocus_target, self.answered_in);
        if self.target_pending
            || target != Some(pid)
            || answered_in.is_none()
            || target == answered_in
        {
            self.clear_refocus_target();
            return Some("adopt_changed");
        }
        None
    }

    fn still_in_front(&mut self, _cmd: &LoopCommand, host: &mut dyn LoopHost) -> Option<String> {
        let target = self.send_to?;
        let fa = host.front_app()?;
        if let Some(win) = self.send_to_win {
            if fa.front_window() == Some(win) {
                return None;
            }
            self.refocus_due = true;
            return Some(TARGET_NOT_IN_FRONT.to_string());
        }
        if fa.front_pid() == Some(target) {
            return None;
        }
        self.refocus_due = true;
        Some(TARGET_NOT_IN_FRONT.to_string())
    }

    fn retarget(&mut self, cmd: &LoopCommand, host: &mut dyn LoopHost) {
        if !self.refocus_due || cmd.sends_keys() || !cmd.moves_focus() {
            return;
        }
        self.bound = None;
        let Some(answered_in) = self.answered_in else {
            return;
        };
        if host.front_app().is_none() {
            return;
        }
        let polls = ((RETARGET_WAIT_S / RETARGET_POLL_S).round() as usize).max(1);
        let mut front = None;
        for i in 0..polls {
            if i > 0 {
                host.sleep(RETARGET_POLL_S);
            }
            front = host.front_app().and_then(|fa| fa.front_pid());
            if front.is_some() && front != Some(answered_in) {
                break;
            }
        }
        if front.is_none() || front != Some(answered_in) {
            self.refocus_target = front;
            self.target_kind = if front.is_some() {
                host.front_app().and_then(|fa| fa.transient_front())
            } else {
                None
            };
            self.target_pending = false;
        } else {
            self.target_pending = true;
        }
    }

    fn clear_refocus_target(&mut self) {
        self.refocus_target = None;
        self.target_kind = None;
        self.target_pending = false;
        self.bound = None;
    }

    // ------------------------------------------------------------------------
    // Mouse & Held-Key Cleanup Helpers
    // ------------------------------------------------------------------------

    fn release_held_keys(
        &mut self,
        timing: &ActionTiming,
        frame: &FrameSnapshot,
        host: &mut dyn LoopHost,
    ) {
        let keys: Vec<String> = host
            .gate_held_keys()
            .into_iter()
            .filter(|k| k != "mouse")
            .collect();
        if keys.is_empty() {
            return;
        }
        self.releasing = true;
        for key in keys {
            let rel = LoopCommand::release(key.clone(), timing.index);
            let now = host.clock_now();
            let t = ActionTiming::new(
                timing.turn,
                timing.index,
                format!("{}  [refused shortcut]", rel.raw),
                timing.frame_t,
                now,
                Some(now),
                now,
                now,
            );
            let _ = host.execute_command(&rel, frame);
            self.planned_held.remove(&key);
            self.timings.push(t);
        }
        self.releasing = false;
    }

    fn release_where_pressed(
        &mut self,
        release_cmd: &LoopCommand,
        timing: &ActionTiming,
        frame: &FrameSnapshot,
        host: &mut dyn LoopHost,
    ) {
        let Some((x, y)) = self.held_at.take() else {
            return;
        };
        let back = LoopCommand::move_to(x, y, timing.index);
        self.pointer_at = Some((x, y));
        self.releasing = true;
        for c in [&back, release_cmd] {
            let now = host.clock_now();
            let mut t = ActionTiming::new(
                timing.turn,
                timing.index,
                format!("{}  [release where pressed]", c.raw),
                timing.frame_t,
                now,
                Some(now),
                now,
                now,
            );
            let res = host.execute_command(c, frame);
            t.verdict = Some(VerdictAction::Allow);
            t.dispatched_t = Some(res.posted_t.unwrap_or_else(|| host.clock_now()));
            t.error = res.error.clone();
            self.timings.push(t);
            if res.error.is_some() {
                break;
            }
        }
        self.releasing = false;
    }

    fn let_go_before_exit(&mut self, why: &str, host: &mut dyn LoopHost) {
        if self.held_at.is_none() {
            return;
        }
        let Some(frame) = host.newest_frame() else {
            return;
        };
        let release = LoopCommand::release("mouse", 0);
        let now = host.clock_now();
        let timing = ActionTiming::new(
            0,
            0,
            format!("release mouse  [{why}]"),
            frame.t,
            now,
            Some(now),
            now,
            now,
        );
        self.release_where_pressed(&release, &timing, &frame, host);
    }

    // ------------------------------------------------------------------------
    // Send Detection, Opener Tracking & Windows Start Guards
    // ------------------------------------------------------------------------

    fn opens_app_search(&self, cmd: &LoopCommand, host: &dyn LoopHost) -> bool {
        if !host.gate_held_keys().is_empty() {
            return false;
        }
        let platform = self.cfg.resolved_platform();
        let keys = chord_keys(cmd.keys.iter().map(String::as_str));
        if !app_search_combos(platform).contains(&keys) {
            return false;
        }
        platform != Platform::Linux || linux_desktop_has_launcher()
    }

    fn starts_windows_search(&self, cmd: &LoopCommand, host: &dyn LoopHost) -> bool {
        cmd.verb == LoopVerb::Press
            && !self.cfg.dry_run
            && self.cfg.resolved_platform() == Platform::Windows
            && self.opens_app_search(cmd, host)
    }

    fn start_in_front(&self, fresh: bool, host: &dyn LoopHost) -> bool {
        let front = if fresh {
            host.fresh_front()
        } else {
            host.frontmost_app()
        };
        front.is_some_and(|f| patterns().app_search_windows.is_match(f.trim()))
    }

    fn start_open_now(&self, host: &mut dyn LoopHost) -> bool {
        if self.start_in_front(true, host) {
            return true;
        }
        host.front_app().and_then(|fa| fa.transient_front()) == Some(TransientKind::Search)
    }

    fn hold_for_start(&mut self, cmd: &LoopCommand, host: &mut dyn LoopHost) {
        let Some((sent, changes0)) = self.start_key else {
            return;
        };
        if !cmd.is_key_line() {
            if cmd.verb.is_mutating() {
                self.start_key = None;
            }
            return;
        }
        self.start_key = None;
        let deadline = sent + START_HOLD_S;
        let mut seen =
            host.ring_changes().unwrap_or(0) > changes0 || self.start_in_front(false, host);
        while !seen && !self.stopping(host) {
            let left = deadline - host.monotonic_now();
            if left <= 0.0 {
                break;
            }
            host.sleep(START_HOLD_POLL_S.min(left));
            seen = host.ring_changes().unwrap_or(0) > changes0 || self.start_in_front(false, host);
        }
        let elapsed_ms = ((host.monotonic_now() - sent) * 1000.0).round() as i64;
        host.on_log(TelemetryEvent::new(
            "start_hold",
            Some(self.turn_no),
            format!("{} ms={elapsed_ms} seen={seen}", cmd.verb.as_str()),
        ));
    }

    fn chat_context(&self, host: &dyn LoopHost) -> bool {
        let notes = host.notes_app();
        let front = host.frontmost_app();
        if [notes.as_deref(), front.as_deref(), self.opened.as_deref()]
            .into_iter()
            .flatten()
            .any(is_chat_app)
        {
            return true;
        }
        is_send_task(&self.task)
    }

    fn opener_after(&self, cmd: &LoopCommand, host: &dyn LoopHost) -> String {
        match cmd.verb {
            LoopVerb::Type => {
                let keeps = !has_line_break(&cmd.text) && leaves_field_at(&cmd.text).is_none();
                if keeps {
                    self.in_opener.clone()
                } else {
                    String::new()
                }
            }
            LoopVerb::Press => {
                if !host.gate_held_keys().is_empty() {
                    return String::new();
                }
                let platform = self.cfg.resolved_platform();
                let keys = chord_keys(cmd.keys.iter().map(String::as_str));
                if app_search_combos(platform).contains(&keys) {
                    if platform == Platform::Linux && !linux_desktop_has_launcher() {
                        return String::new();
                    }
                    return if self.in_opener.is_empty() {
                        "app".to_string()
                    } else {
                        String::new()
                    };
                }
                if address_bar_combos(platform).contains(&keys) {
                    let notes = host.notes_app();
                    let front = host.frontmost_app();
                    let apps: Vec<&str> =
                        [notes.as_deref(), front.as_deref(), self.opened.as_deref()]
                            .into_iter()
                            .flatten()
                            .filter(|s| !s.is_empty())
                            .collect();
                    return if !apps.is_empty() && !apps.iter().any(|a| is_chat_app(a)) {
                        "address".to_string()
                    } else {
                        String::new()
                    };
                }
                let is_opener_key =
                    !keys.is_empty() && keys.iter().all(|k| OPENER_KEYS.contains(&k.as_str()));
                let is_opener_combo = keys.len() == 2
                    && (keys.contains("cmd") || keys.contains("control"))
                    && (keys.contains("a") || keys.contains("v"));
                if is_opener_key || is_opener_combo {
                    self.in_opener.clone()
                } else {
                    String::new()
                }
            }
            v if !v.is_mutating() => self.in_opener.clone(),
            _ => String::new(),
        }
    }

    fn opener_seen(&self, focused: &[LoopElement], host: &dyn LoopHost) -> bool {
        if self.in_opener.is_empty() {
            return false;
        }
        let live = self.focused_elements(host);
        if focused
            .iter()
            .chain(live.iter())
            .any(LoopElement::is_search_field)
        {
            return true;
        }
        if self.in_opener != "app" {
            return false;
        }
        let Some(front) = host.frontmost_app() else {
            return false;
        };
        let rx = match self.cfg.resolved_platform() {
            Platform::MacOs => &patterns().app_search_macos,
            Platform::Windows => &patterns().app_search_windows,
            Platform::Linux => &patterns().app_search_linux,
        };
        rx.is_match(front.trim())
    }

    fn return_send(
        &self,
        cmd: &LoopCommand,
        focused: &[LoopElement],
    ) -> Option<(String, Vec<LoopElement>)> {
        match cmd.verb {
            LoopVerb::Press => {
                let keys = chord_keys(cmd.keys.iter().map(String::as_str));
                if keys.iter().any(|k| RETURN_KEYS.contains(&k.as_str())) {
                    Some((self.typed.clone(), focused.to_vec()))
                } else {
                    None
                }
            }
            LoopVerb::Hold => {
                if cmd
                    .key
                    .as_deref()
                    .is_some_and(|k| RETURN_KEYS.contains(&unside_key(k).as_str()))
                {
                    Some((self.typed.clone(), focused.to_vec()))
                } else {
                    None
                }
            }
            LoopVerb::Type | LoopVerb::ElType => {
                if !has_line_break(&cmd.text) {
                    return None;
                }
                let fields = if cmd.verb == LoopVerb::ElType {
                    cmd.element
                        .as_ref()
                        .map(|e| vec![e.clone()])
                        .unwrap_or_else(|| focused.to_vec())
                } else {
                    focused.to_vec()
                };
                let first_line = cmd.text.split(['\r', '\n']).next().unwrap_or("");
                Some((format!("{}{first_line}", self.typed), fields))
            }
            _ => None,
        }
    }

    fn mail_apps(&self, host: &dyn LoopHost) -> Vec<String> {
        [host.notes_app(), host.frontmost_app()]
            .into_iter()
            .flatten()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    }

    fn in_mail_field(&self, fields: &[LoopElement], host: &dyn LoopHost) -> bool {
        if fields.is_empty() {
            return false;
        }
        let pats = patterns();
        let apps = self.mail_apps(host);
        let mut known = apps.clone();
        if let Some(opened) = &self.opened {
            known.push(opened.clone());
        }
        // Any known chat app (stripping mail-app tokens) disqualifies mail-field exemption.
        for a in &known {
            let stripped = strip_mail_tokens(a);
            if pats.chat_apps.is_match(&stripped) {
                return false;
            }
        }
        let in_mail = !apps.is_empty() && apps.iter().all(|a| is_mail_app(a));
        let mail_only = !apps.is_empty() && apps.iter().all(|a| is_mail_only_app(a));

        fields.iter().all(|f| {
            let names = f.shown_names();
            if !names.is_empty() && names.iter().all(|n| pats.mail_field_name.is_match(n)) {
                return true;
            }
            if !in_mail || f.is_message_field() {
                return false;
            }
            if !names.is_empty() {
                return names.iter().all(|n| pats.mail_app_field_name.is_match(n));
            }
            mail_only && MULTILINE_ROLES.contains(&f.role.as_str())
        })
    }

    fn mail_send_shortcut(&self, keys: &[String], host: &dyn LoopHost) -> bool {
        let mut pressed = chord_keys(keys.iter().map(String::as_str));
        for h in host.gate_held_keys() {
            let u = unside_key(&h);
            if u != "fn" && u != "globe" && !u.is_empty() {
                pressed.insert(u);
            }
        }
        if pressed.contains("return") || !host.gate_send_combos().contains(&pressed) {
            return false;
        }
        let apps = self.mail_apps(host);
        !apps.is_empty() && apps.iter().all(|a| is_mail_app(a))
    }

    fn sends(&self, cmd: &LoopCommand, focused: &[LoopElement], host: &dyn LoopHost) -> bool {
        let pats = patterns();
        if cmd.presses_focused()
            && focused
                .iter()
                .filter(|f| !f.takes_text())
                .flat_map(LoopElement::element_names)
                .any(|n| pats.send_target.is_match(n))
        {
            return true;
        }
        if let Some((before, fields)) = self.return_send(cmd, focused) {
            if !fields.is_empty() && fields.iter().all(LoopElement::is_search_field) {
                return false;
            }
            let mut chord = chord_keys(cmd.keys.iter().map(String::as_str));
            for h in host.gate_held_keys() {
                chord.insert(unside_key(&h));
            }
            let has_chord_mod = chord.iter().any(|k| CHORD_MODIFIERS.contains(&k.as_str()));
            if !self.in_opener.is_empty()
                && cmd.verb != LoopVerb::ElType
                && !has_chord_mod
                && !fields.iter().any(LoopElement::is_message_field)
                && self.opener_seen(&fields, host)
            {
                return false;
            }
            if !has_chord_mod && self.in_mail_field(&fields, host) {
                return false;
            }
            if self.chat_context(host) {
                return true;
            }
            return !before.trim().is_empty() && fields.iter().any(LoopElement::is_message_field);
        }
        if matches!(
            cmd.verb,
            LoopVerb::Click | LoopVerb::Double | LoopVerb::ElPress
        ) {
            let els: Vec<LoopElement> = if cmd.verb == LoopVerb::ElPress {
                cmd.element.clone().into_iter().collect()
            } else if let (Some(t), Some(x), Some(y)) = (&self.table, cmd.x, cmd.y) {
                t.gate_hits(x, y)
            } else {
                Vec::new()
            };
            let names: Vec<&str> = els.iter().flat_map(LoopElement::element_names).collect();
            if names.iter().any(|n| pats.send_target.is_match(n)) {
                return true;
            }
            return names.is_empty()
                && !self.typed_since_click.trim().is_empty()
                && self.chat_context(host);
        }
        if cmd.verb == LoopVerb::Press {
            return self.mail_send_shortcut(&cmd.keys, host);
        }
        false
    }

    fn note_typed(
        &mut self,
        cmd: &LoopCommand,
        focused: &[LoopElement],
        sent: bool,
        host: &dyn LoopHost,
    ) {
        match cmd.verb {
            LoopVerb::Type | LoopVerb::ElType => {
                let effective: Vec<LoopElement> = if cmd.verb == LoopVerb::ElType {
                    cmd.element
                        .as_ref()
                        .map(|e| vec![e.clone()])
                        .unwrap_or_else(|| focused.to_vec())
                } else {
                    focused.to_vec()
                };
                if !has_line_break(&cmd.text) {
                    append_capped(&mut self.typed, &cmd.text, TYPED_BUFFER_CAP);
                } else {
                    let last_part = cmd.text.split(['\r', '\n']).next_back().unwrap_or("");
                    self.typed = tail_chars(last_part, TYPED_BUFFER_CAP);
                }
                let in_opener = cmd.verb == LoopVerb::Type && self.opener_seen(&effective, host);
                let in_search =
                    !effective.is_empty() && effective.iter().all(LoopElement::is_search_field);
                if !in_opener && !in_search {
                    append_capped(&mut self.typed_since_click, &cmd.text, TYPED_BUFFER_CAP);
                }
            }
            LoopVerb::Press
                if chord_keys(cmd.keys.iter().map(String::as_str))
                    .iter()
                    .any(|k| RETURN_KEYS.contains(&k.as_str())) =>
            {
                self.typed.clear();
            }
            LoopVerb::Hold
                if cmd
                    .key
                    .as_deref()
                    .is_some_and(|k| RETURN_KEYS.contains(&unside_key(k).as_str())) =>
            {
                self.typed.clear();
            }
            LoopVerb::Click | LoopVerb::Double | LoopVerb::ElPress => {
                self.typed_since_click.clear();
            }
            _ => {}
        }
        if sent {
            self.typed.clear();
            self.typed_since_click.clear();
        }
        self.in_opener = self.opener_after(cmd, host);
    }

    fn send_key(&self, cmd: &LoopCommand, focused: &[LoopElement], host: &dyn LoopHost) -> SendKey {
        let app = host
            .notes_app()
            .or_else(|| host.frontmost_app())
            .or_else(|| self.opened.clone())
            .unwrap_or_default();
        let (how, typed, els): (String, String, Vec<LoopElement>) =
            if let Some((t, fs)) = self.return_send(cmd, focused) {
                ("return".to_string(), t, fs)
            } else {
                let els = if matches!(cmd.verb, LoopVerb::Click | LoopVerb::Double) {
                    if let (Some(table), Some(x), Some(y)) = (&self.table, cmd.x, cmd.y) {
                        table.gate_hits(x, y)
                    } else {
                        Vec::new()
                    }
                } else {
                    cmd.element.clone().into_iter().collect()
                };
                (cmd.as_written.clone(), self.typed_since_click.clone(), els)
            };
        let where_str = els
            .iter()
            .map(LoopElement::describe)
            .collect::<Vec<_>>()
            .join(" ");
        (
            norm_send(&how),
            norm_send(&format!("{app}: {where_str}")),
            norm_send(&typed),
        )
    }

    // ------------------------------------------------------------------------
    // Repeat, Open-Again, Same-Line & No-Progress (Still) Guards
    // ------------------------------------------------------------------------

    fn asked(&self) -> bool {
        self.turn_verbs.contains(&LoopVerb::Say)
            && self
                .turn_verbs
                .iter()
                .all(|v| matches!(v, LoopVerb::Say | LoopVerb::Note | LoopVerb::Task))
    }

    fn opened_again(&self, cmd: &LoopCommand, host: &dyn LoopHost) -> Option<f64> {
        if self.cfg.dry_run || !has_url_scheme(&cmd.text) {
            return None;
        }
        let (last_addr, at) = self.last_open_url.as_ref()?;
        if *last_addr != open_address(&cmd.text) {
            return None;
        }
        let ago = host.clock_now() - *at;
        if (0.0..OPEN_AGAIN_S).contains(&ago) {
            Some(ago)
        } else {
            None
        }
    }

    fn repeats(&mut self, cmd: &LoopCommand, host: &dyn LoopHost) -> bool {
        let idx = self.turn_actions.len();
        self.turn_actions.push(cmd.as_written.clone());
        self.turn_action_verbs.push(cmd.verb);
        if cmd.verb.is_text_verb() {
            self.turn_typed = true;
            self.turn_typed_texts.push(cmd.text.clone());
            self.turn_submits =
                has_line_break(&cmd.text) || cmd.text.contains('\t') || cmd.text.contains('\x19');
        } else if self.turn_typed && cmd.verb == LoopVerb::Press {
            let keys = chord_keys(cmd.keys.iter().map(String::as_str));
            if keys
                .iter()
                .any(|k| RETURN_KEYS.contains(&k.as_str()) || k == "tab")
            {
                self.turn_submits = true;
            }
        }
        if cmd.verb == LoopVerb::Press && self.opens_app_search(cmd, host) {
            self.turn_launches = true;
        }
        if self.repeat_streak < 1 {
            return false;
        }
        let matches_prefix =
            self.prev_actions.len() > idx && self.turn_actions[..] == self.prev_actions[..=idx];
        matches_prefix || self.repeat_tail.as_deref() == Some(cmd.as_written.as_str())
    }

    fn same_line_stuck(&mut self, cmd: &LoopCommand, host: &dyn LoopHost) -> bool {
        if self.cfg.dry_run || self.cfg.guide || self.turn_no < 1 {
            return false;
        }
        let changes = host.ring_changes();
        let now = host.clock_now();
        if self.same_line.as_deref() != Some(cmd.as_written.as_str())
            || changes != self.same_changes
        {
            self.same_line = Some(cmd.as_written.clone());
            self.same_changes = changes;
            self.same_since = now;
            self.same_count = 0;
        }
        if self.same_count >= SAME_LINE_LIMIT && (now - self.same_since) >= SAME_LINE_QUIET_S {
            return true;
        }
        self.same_count += 1;
        false
    }

    fn repeats_typing(&self) -> bool {
        self.turn_typed && !self.turn_submits && self.turn_actions == self.prev_actions
    }

    fn same_text_typed(&self) -> bool {
        !self.turn_typed_texts.is_empty() && self.turn_typed_texts == self.prev_typed_texts
    }

    fn draw_only_done(&self) -> bool {
        if self.cfg.guide || self.cfg.dry_run || !self.drew || self.ran_action {
            return false;
        }
        if is_show_task(&self.task) {
            return false;
        }
        if self.draw_refused && self.answered {
            return false;
        }
        !(self.spoke && is_question_task(&self.task))
    }

    fn after_repeat(
        &mut self,
        changes0: Option<u64>,
        result: &mut RunResult,
        host: &mut dyn LoopHost,
    ) -> bool {
        if self.repeat_check(changes0, result, host) {
            self.prev_turn_lines = Some(self.turn_lines.clone());
            return true;
        }
        self.still_check(changes0, result, host)
    }

    fn repeat_check(
        &mut self,
        changes0: Option<u64>,
        result: &mut RunResult,
        host: &mut dyn LoopHost,
    ) -> bool {
        self.retyped = false;
        if self.turn_actions.is_empty() {
            if self.refused_turn && !self.cfg.guide {
                self.refused_streak += 1;
                if self.refused_streak >= REFUSED_TURNS_LIMIT {
                    result.status = RunStatus::Stuck;
                    result.error = Some(format!(
                        "{REFUSED_STUCK} in {} turns in a row, so nothing ran",
                        self.refused_streak
                    ));
                    return true;
                }
            }
            return false;
        }
        self.refused_streak = 0;
        if self.open_again_skips == self.turn_actions.len() {
            self.open_again_streak += 1;
            if self.open_again_streak >= OPEN_AGAIN_STREAK_LIMIT {
                result.status = RunStatus::Stuck;
                result.error = Some(truncate_chars(
                    &format!(
                        "the page was already open, and opening it again was skipped in 2 turns in a row: {}",
                        self.turn_actions.join("; ")
                    ),
                    300,
                ));
                result.stuck_reason = "the page was already open, and the model kept asking to \
                    open it again instead of finishing."
                    .to_string();
                return true;
            }
            return false;
        }
        self.open_again_streak = 0;

        let moved = changes0.is_some_and(|c0| host.ring_changes().unwrap_or(c0) > c0);
        let done = self.done_summary.is_some();
        let drawn_only = !self.turn_action_verbs.is_empty()
            && self.turn_action_verbs.iter().all(|v| v.is_pure_draw());
        self.retyped = self.repeats_typing();
        let launched = self.turn_launches;
        let counted = self.turn_actions == self.prev_actions
            && (!moved || (self.prev_done && done) || drawn_only || self.retyped || launched);

        if counted {
            self.repeat_streak += 1;
        } else if !self.repeat_blocked.is_empty()
            && self.turn_typed
            && !self.turn_submits
            && self.same_text_typed()
        {
            self.repeat_reworded = true;
        } else {
            self.repeat_streak = 0;
            self.repeat_reworded = false;
        }
        self.prev_actions = self.turn_actions.clone();
        self.prev_typed_texts = self.turn_typed_texts.clone();
        self.prev_done = done;

        if self.repeat_blocked.len() == self.turn_actions.len() {
            result.status = RunStatus::Stuck;
            result.error = Some(truncate_chars(
                &format!(
                    "skipped a third attempt at the same actions: {}",
                    self.repeat_blocked.join("; ")
                ),
                300,
            ));
            if self.turn_typed && self.repeat_reworded {
                result.stuck_reason =
                    "the same text was typed again in several turns, one of them \
                    reworded, without finishing the task, so it was not typed once more (the field \
                    may now hold it more than once). Check the field."
                        .to_string();
            } else if self.turn_typed {
                result.stuck_reason = "the same text was typed in 2 turns in a row without \
                    finishing the task, so it was not typed a third time (the field may now hold \
                    it twice). Check the field."
                    .to_string();
            }
            host.on_log(TelemetryEvent::new(
                "repeat_stuck",
                Some(self.turn_no),
                format!("typed={}", self.turn_typed),
            ));
            return true;
        }
        if counted && self.repeat_streak == 1 {
            self.feedback.push(format!(
                "You wrote exactly the same actions as last turn: {}. They did not finish the \
                 task. Do something different, or say what is blocking you. The same actions again \
                 will be skipped.",
                self.turn_actions.join("; ")
            ));
        }
        false
    }

    fn still_check(
        &mut self,
        changes0: Option<u64>,
        result: &mut RunResult,
        host: &mut dyn LoopHost,
    ) -> bool {
        let prev = self.prev_turn_lines.replace(self.turn_lines.clone());
        if self.cfg.guide {
            return false;
        }
        let took_over = self.interrupted
            && self
                .interrupted_reasons()
                .iter()
                .any(|r| r.starts_with("user"));
        let table_moved = self.table0 != host.latest_element_table().map(|t| t.elements);
        if took_over
            || changes0.is_none()
            || changes0.is_some_and(|c0| host.ring_changes().unwrap_or(c0) > c0)
            || table_moved
        {
            self.still_streak = 0;
            return false;
        }
        let mut has_non_draw = false;
        let mut has_non_still = false;
        for &v in &self.turn_action_verbs {
            if !v.is_draw() {
                has_non_draw = true;
                if !v.is_still_verb() {
                    has_non_still = true;
                    break;
                }
            }
        }
        if has_non_draw && self.cfg.dry_run {
            return false;
        }
        if has_non_still {
            self.still_streak = 0;
            return false;
        }
        let said_again = self.turn_actions.is_empty()
            && self.turn_verbs.contains(&LoopVerb::Say)
            && prev.as_ref() == Some(&self.turn_lines)
            && self.turn_wait_ms < STILL_SAY_WAIT_MS;
        if !has_non_draw && !said_again {
            return false;
        }
        self.still_streak += 1;
        if self.still_streak >= STILL_TURNS_LIMIT {
            result.status = RunStatus::Stuck;
            let what = if self.turn_actions.is_empty() {
                "the same say line again".to_string()
            } else {
                self.turn_actions.join("; ")
            };
            result.error = Some(truncate_chars(
                &format!("{} {STILL_STUCK}: {what}", self.still_streak),
                300,
            ));
            let mut stuck_reason = format!(
                "the last {} turns changed nothing on screen, so the task stopped instead of \
                 trying more of the same. Check the screen, then ask again in other words.",
                self.still_streak
            );
            if let Some(summary) = &self.done_summary {
                result.summary = summary.clone();
                let claim = summary.split_whitespace().collect::<Vec<_>>().join(" ");
                stuck_reason =
                    truncate_chars(&format!("{stuck_reason} Not verified: {claim}"), 280);
            }
            result.stuck_reason = stuck_reason;
            host.on_log(TelemetryEvent::new(
                "still_stuck",
                Some(self.turn_no),
                format!("turns={}", self.still_streak),
            ));
            return true;
        }
        if self.still_streak == STILL_TURNS_LIMIT - 1 {
            self.feedback.push(format!(
                "Your last {} turns changed nothing on screen. Do something that changes the \
                 screen, write done if the task is already finished, or say what is blocking you. \
                 One more turn that changes nothing ends the task as stuck.",
                self.still_streak
            ));
        }
        false
    }

    // ------------------------------------------------------------------------
    // Settle, Frame Hold, Verification & Interrupt Recovery
    // ------------------------------------------------------------------------

    fn note_wait(&mut self, kind: &str, step: StepWaitOutcome, host: &mut dyn LoopHost) {
        let ms = (step.waited_s * 1000.0).round() as i64;
        host.on_log(TelemetryEvent::new(
            "act_or_wait",
            Some(self.turn_no),
            format!("step={kind} waited_ms={ms} reason={:?}", step.reason),
        ));
        self.last_wait = Some(step);
    }

    fn settle(&mut self, host: &mut dyn LoopHost) -> bool {
        let mut no_change = false;
        if !self.cfg.dry_run
            && let Some(dispatch_t) = self.last_dispatch_t
        {
            let step = host.settle_wait(
                dispatch_t,
                self.last_dispatch_client_t,
                settle_rule(self.cfg.app_response_timeout_s),
            );
            let changed_none = step.changed_frame.is_none();
            self.note_wait("settle", step, host);
            let moved = self.moved_since_mutation(self.last_posted_client_t, host);
            if changed_none
                && !moved
                && let Some(cmd) = self.last_mutating_cmd.clone()
            {
                if cmd.verb == LoopVerb::Press
                    && chord_keys(cmd.keys.iter().map(String::as_str)).contains("return")
                {
                    no_change = true;
                    self.feedback.push(format!(
                        "No visible screen change after {}. In web browsers or background \
                                 mode, Return may not submit the form: try clicking the Search or \
                                 Submit button or focusing the field first.",
                        cmd.as_written
                    ));
                } else if matches!(
                    cmd.verb,
                    LoopVerb::Click | LoopVerb::Double | LoopVerb::ElPress
                ) {
                    no_change = true;
                    self.feedback.push(format!(
                        "No visible screen change after {}. Verify the target position or \
                                 try a different control.",
                        cmd.as_written
                    ));
                }
            }
            self.last_mutating_cmd = None;
        }
        no_change
    }

    fn moved_since_mutation(&self, client_t: Option<f64>, host: &dyn LoopHost) -> bool {
        let Some(c0) = self.changes_at_mutation else {
            return false;
        };
        let changes = host.ring_changes().unwrap_or(0);
        if changes <= c0 {
            return false;
        }
        let (Some(ct), Some(seq0)) = (client_t, self.seq_at_mutation) else {
            return true;
        };
        let all = host.latest_frames(1 << 16);
        let new_frames: Vec<&FrameSnapshot> =
            all.iter().filter(|f| f.changed && f.seq > seq0).collect();
        if (new_frames.len() as u64) < changes - c0 {
            return true;
        }
        new_frames
            .iter()
            .any(|f| f.captured_client_t.is_none_or(|cap| cap >= ct))
    }

    fn frames_held_now(&self, host: &dyn LoopHost) -> bool {
        if host.frames_held().is_some() {
            return true;
        }
        host.newest_frame().is_some_and(|f| !host.frame_ready(&f))
    }

    fn wait_frames(&self, host: &mut dyn LoopHost) -> Option<String> {
        let held = host.frames_held();
        if held.is_none() {
            let newest = host.newest_frame();
            if newest.as_ref().is_none_or(|f| host.frame_ready(f)) {
                return None;
            }
        }
        let (mut reason, mut since) = held.unwrap_or_else(|| {
            (
                "waiting for a fresh frame after capture resumed".to_string(),
                host.clock_now(),
            )
        });
        host.on_log(TelemetryEvent::new(
            "frames_held",
            Some(self.turn_no),
            &reason,
        ));
        let deadline = host.clock_now() + self.cfg.frames_held_max_s;
        while let Some((r, s)) = host.frames_held() {
            reason = r;
            since = s;
            if host.clock_now() >= deadline || host.is_killswitch_stopped() {
                return Some(reason);
            }
            host.sleep(0.1);
        }
        let fresh_deadline = host.clock_now() + (deadline - host.clock_now()).max(2.0);
        while !host.is_killswitch_stopped() {
            if host.frames_held().is_none()
                && let Some(f) = host.newest_frame()
                && host.frame_ready(&f)
                && f.t >= since
            {
                return None;
            }
            if host.clock_now() >= fresh_deadline {
                return Some(reason);
            }
            host.sleep(0.1);
        }
        Some(reason)
    }

    fn app_check(&self, host: &dyn LoopHost) -> Option<String> {
        let opened = self.opened.as_deref()?;
        if self.cfg.dry_run || self.cfg.background {
            return None;
        }
        let front = host.frontmost_app()?;
        if front.is_empty() || same_app(opened, &front) {
            return None;
        }
        Some(format!(
            "\"{opened}\" is not in front (the frontmost app is \"{front}\")"
        ))
    }

    fn early_done(&mut self, host: &mut dyn LoopHost) -> (Option<f64>, &'static str) {
        if self.frames_held_now(host) {
            return (None, "step_done");
        }
        let Some(frame) = host.newest_frame() else {
            return (None, "step_done");
        };
        if self.app_check(host).is_some() {
            return (Some(0.0), "step_done");
        }
        if let Some(proof_p) =
            host.try_table_proof(&self.task, self.turn_no, &frame, &self.confirmed)
        {
            return (Some(proof_p), "table_proof");
        }
        let text = format!(
            "Task: {}\nExpected effect: everything the task asks for is complete.",
            self.task
        );
        match self.decide_with_tracking(
            &["step_done", "page_loading", "sheet_opening", "agent_acting"],
            &text,
            &frame,
            host,
        ) {
            Some(answers) if !answers.is_empty() => {
                let p = answers[0].probability;
                if p.is_some() {
                    self.early_wait = wait_reason_from_answers(&answers[1..], WAIT_THRESHOLD);
                }
                (p, "step_done")
            }
            _ => (None, "step_done"),
        }
    }

    fn verify_done(
        &mut self,
        summary: &str,
        retry_until: Option<f64>,
        host: &mut dyn LoopHost,
    ) -> Option<f64> {
        if let Some(why) = self.app_check(host) {
            host.on_log(TelemetryEvent::new("done_check", Some(self.turn_no), &why));
            self.feedback.push(format!(
                "You wrote done, but {why}. Check the screen and continue, or say what went wrong."
            ));
            return Some(0.0);
        }
        self.verify_held = None;
        if self.frames_held_now(host)
            && let Some(why) = self.wait_frames(host)
        {
            self.verify_held = Some(why);
            return None;
        }
        let frame = host.newest_frame()?;
        let text = format!("Task: {}\nExpected effect: {summary}", self.task);
        let answers = self.decide_with_tracking(&["step_done"], &text, &frame, host);
        if answers.is_none()
            && let (Some(raw_wait), Some(until)) = (self.decide_blip, retry_until)
        {
            let wait = if raw_wait >= 0.0 {
                raw_wait.min(DONE_RETRY_MAX_WAIT_S)
            } else {
                BLIP_WAIT_S
            };
            if host.clock_now() + wait + DECIDE_TIMEOUT_S <= until {
                host.on_log(TelemetryEvent::new(
                    "done_check_retry",
                    Some(self.turn_no),
                    format!("wait_s={wait}"),
                ));
                host.sleep(wait);
                if host.is_killswitch_stopped() {
                    return None;
                }
                return self.verify_done(summary, None, host);
            }
        }
        answers.and_then(|a| a.first().and_then(|x| x.probability))
    }

    fn decide_with_tracking(
        &mut self,
        questions: &[&str],
        text: &str,
        frame: &FrameSnapshot,
        host: &mut dyn LoopHost,
    ) -> Option<Vec<DeciderAnswer>> {
        self.decide_blip = None;
        if !host.has_decider() {
            return None;
        }
        match host.decide(questions, text, frame) {
            Ok(answers) => Some(answers),
            Err(err) => {
                self.decide_blip = err.blip_wait_s;
                host.on_log(TelemetryEvent::new(
                    "decision_error",
                    Some(self.turn_no),
                    truncate_chars(&err.message, 160),
                ));
                None
            }
        }
    }

    fn interrupted_reasons(&self) -> Vec<String> {
        if self.interrupt_reasons.is_empty() {
            vec!["user input".to_string()]
        } else {
            self.interrupt_reasons.clone()
        }
    }

    fn after_interrupt(
        &mut self,
        start: f64,
        host: &mut dyn LoopHost,
    ) -> Option<(RunStatus, String, Option<String>)> {
        self.let_go_before_exit("interrupted", host);
        let _ = host.release_all_held();
        let reasons = self.interrupted_reasons();
        let took_over = reasons.iter().any(|r| r.starts_with("user"));
        let rejected = reasons.iter().any(|r| r == "command rejected");
        let deadline = start + self.cfg.max_seconds;

        if took_over {
            while let Some(idle) = host.user_idle_s() {
                if idle >= TAKEOVER_IDLE_S || host.is_killswitch_stopped() {
                    break;
                }
                if host.clock_now() >= deadline {
                    self.interrupted = false;
                    self.interrupt_reasons.clear();
                    return Some((
                        RunStatus::Stopped,
                        "the user took over".to_string(),
                        Some(
                            "the run's time limit passed while waiting for the user to be idle"
                                .to_string(),
                        ),
                    ));
                }
                host.sleep(0.1);
            }
        }

        self.interrupted = false;
        self.interrupt_reasons.clear();
        if rejected
            && !self.feedback.iter().any(|f| f == REJECTED_FEEDBACK)
            && !self.refused_may_have_run
        {
            self.feedback.push(REJECTED_FEEDBACK.to_string());
        }
        self.refused_may_have_run = false;
        if took_over {
            self.in_opener.clear();
            self.feedback
                .push("The user interrupted; re-check the screen before acting.".to_string());
            self.still_streak = 0;
            self.prev_turn_lines = None;
        }
        None
    }

    fn restore_feedback_preserving_new(&mut self, feedback_before: &[String]) {
        let mut combined = Vec::with_capacity(feedback_before.len() + self.feedback.len());
        combined.extend(feedback_before.iter().cloned());
        for f in std::mem::take(&mut self.feedback) {
            if !feedback_before.contains(&f) {
                combined.push(f);
            }
        }
        self.feedback = combined;
    }
}

/// Removes matched mail-app substrings from `name` (mirrors `MAIL_APPS.sub("", a)`).
fn strip_mail_tokens(name: &str) -> String {
    let rx = &patterns().mail_apps;
    let mut out = String::with_capacity(name.len());
    let mut last = 0;
    for m in rx.find_iter(name) {
        out.push_str(&name[last..m.start()]);
        last = m.end();
    }
    out.push_str(&name[last..]);
    out
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ---- Deterministic Mock Host for State-Machine Tests ----

    struct MockFrontApp {
        front_pid: Option<u32>,
        front_window: Option<WindowId>,
        window_under: Option<WindowId>,
        alive_windows: BTreeSet<WindowId>,
        titles: BTreeMap<WindowId, String>,
        app_names: BTreeMap<u32, String>,
        bundle_ids: BTreeMap<u32, String>,
        transient: Option<TransientKind>,
        supports_windows: bool,
        bring_ok: bool,
    }

    impl Default for MockFrontApp {
        fn default() -> Self {
            Self {
                front_pid: Some(100),
                front_window: Some((1, 100)),
                window_under: Some((1, 100)),
                alive_windows: BTreeSet::from([(1, 100)]),
                titles: BTreeMap::from([((1, 100), "Document".to_string())]),
                app_names: BTreeMap::from([
                    (100, "Notes".to_string()),
                    (999, "Terminal".to_string()),
                ]),
                bundle_ids: BTreeMap::from([
                    (100, "com.apple.Notes".to_string()),
                    (999, "com.apple.Terminal".to_string()),
                ]),
                transient: None,
                supports_windows: true,
                bring_ok: true,
            }
        }
    }

    impl FrontAppReader for MockFrontApp {
        fn front_pid(&self) -> Option<u32> {
            self.front_pid
        }
        fn front_window(&self) -> Option<WindowId> {
            self.front_window
        }
        fn window_at(&self, _x: i32, _y: i32) -> Option<WindowId> {
            self.window_under
        }
        fn window_alive(&self, win: WindowId) -> bool {
            self.alive_windows.contains(&win)
        }
        fn window_title(&self, win: WindowId) -> Option<String> {
            self.titles.get(&win).cloned()
        }
        fn app_name(&self, pid: u32) -> Option<String> {
            self.app_names.get(&pid).cloned()
        }
        fn bundle_id(&self, pid: u32) -> Option<String> {
            self.bundle_ids.get(&pid).cloned()
        }
        fn transient_front(&self) -> Option<TransientKind> {
            self.transient
        }
        fn supports_window_readers(&self) -> bool {
            self.supports_windows
        }
        fn bring_to_front(&mut self, pid: u32) -> Option<String> {
            if self.bring_ok {
                self.front_pid = Some(pid);
                Some("activate".to_string())
            } else {
                None
            }
        }
        fn bring_window_to_front(&mut self, win: WindowId) -> Option<String> {
            if self.bring_ok {
                self.front_window = Some(win);
                self.front_pid = Some(win.1);
                Some("raise".to_string())
            } else {
                None
            }
        }
    }

    struct MockHost {
        now: f64,
        frames: Vec<FrameSnapshot>,
        changes: u64,
        plan_queue: Vec<Result<TurnStreamOutcome, PlannerError>>,
        decide_queue: Vec<Result<Vec<DeciderAnswer>, DeciderError>>,
        exec_outcomes: Vec<ExecOutcome>,
        executed: Vec<LoopCommand>,
        logs: Vec<TelemetryEvent>,
        killswitch_stopped: bool,
        killswitch_reason: Option<String>,
        held_keys: BTreeSet<String>,
        frontmost: Option<String>,
        max_type_chars: Option<usize>,
        table: Option<ElementTableSnapshot>,
        settle_changes_frame: bool,
        confirm_answer: Option<bool>,
        confirmations_enabled: bool,
        has_decider: bool,
        table_proof_p: Option<f64>,
        front_app: Option<MockFrontApp>,
        user_idle: Option<f64>,
        frames_held: Option<(String, f64)>,
        fast_assess_once: bool,
    }

    impl MockHost {
        fn new() -> Self {
            let f1 = FrameSnapshot {
                seq: 1,
                t: 1.0,
                width: 1280,
                height: 720,
                changed: true,
                changed_rect: Some(vec![0, 0, 1280, 720]),
                windows: Some(1),
                captured_client_t: Some(1.0),
                verified_t: None,
                label: None,
                byte_len: 1024,
            };
            Self {
                now: 1.0,
                frames: vec![f1],
                changes: 1,
                plan_queue: Vec::new(),
                decide_queue: Vec::new(),
                exec_outcomes: Vec::new(),
                executed: Vec::new(),
                logs: Vec::new(),
                killswitch_stopped: false,
                killswitch_reason: None,
                held_keys: BTreeSet::new(),
                frontmost: Some("Notes".to_string()),
                max_type_chars: None,
                table: None,
                settle_changes_frame: true,
                confirm_answer: None,
                confirmations_enabled: true,
                has_decider: true,
                table_proof_p: None,
                front_app: None,
                user_idle: None,
                frames_held: None,
                fast_assess_once: false,
            }
        }

        fn push_turn(&mut self, cmds: Vec<LoopCommand>) {
            self.plan_queue.push(Ok(TurnStreamOutcome {
                items: cmds.into_iter().map(ParsedLine::Command).collect(),
                saw_text: true,
                provider_name: "mock:planner".to_string(),
                ..TurnStreamOutcome::default()
            }));
        }

        fn push_step_done(&mut self, p: f64) {
            self.decide_queue.push(Ok(vec![DeciderAnswer {
                name: "step_done".to_string(),
                probability: Some(p),
                choice: None,
                latency_ms: 12.0,
                backend: "mock".to_string(),
            }]));
        }

        fn push_changed_frame(&mut self) {
            self.now += 0.2;
            self.changes += 1;
            let next_seq = self.frames.last().map_or(1, |f| f.seq + 1);
            self.frames.push(FrameSnapshot {
                seq: next_seq,
                t: self.now,
                width: 1280,
                height: 720,
                changed: true,
                changed_rect: Some(vec![10, 10, 400, 300]),
                windows: Some(1),
                captured_client_t: Some(self.now),
                verified_t: None,
                label: None,
                byte_len: 1024,
            });
        }
    }

    impl LoopHost for MockHost {
        fn clock_now(&self) -> f64 {
            self.now
        }
        fn sleep(&mut self, seconds: f64) {
            self.now += seconds;
        }
        fn wait_first_frame(&mut self, _timeout_s: f64) -> Option<FrameSnapshot> {
            self.frames.last().cloned()
        }
        fn latest_frames(&self, n: usize) -> Vec<FrameSnapshot> {
            let start = self.frames.len().saturating_sub(n);
            self.frames[start..].to_vec()
        }
        fn ring_changes(&self) -> Option<u64> {
            Some(self.changes)
        }
        fn frames_held(&self) -> Option<(String, f64)> {
            self.frames_held.clone()
        }
        fn element_table_for(&mut self, _frame: &FrameSnapshot) -> Option<ElementTableSnapshot> {
            self.table.clone()
        }
        fn latest_element_table(&self) -> Option<ElementTableSnapshot> {
            self.table.clone()
        }
        fn frontmost_app(&self) -> Option<String> {
            self.frontmost.clone()
        }
        fn front_app(&mut self) -> Option<&mut dyn FrontAppReader> {
            self.front_app
                .as_mut()
                .map(|fa| fa as &mut dyn FrontAppReader)
        }
        fn answers_at_terminal(&self) -> bool {
            self.front_app.is_some()
        }
        fn is_killswitch_stopped(&self) -> bool {
            self.killswitch_stopped
        }
        fn killswitch_reason(&self) -> Option<String> {
            self.killswitch_reason.clone()
        }
        fn trigger_killswitch(&mut self, reason: &str) {
            self.killswitch_stopped = true;
            self.killswitch_reason = Some(reason.to_string());
        }
        fn user_idle_s(&self) -> Option<f64> {
            self.user_idle
        }
        fn max_type_chars(&self) -> Option<usize> {
            self.max_type_chars
        }
        fn gate_held_keys(&self) -> BTreeSet<String> {
            self.held_keys.clone()
        }
        fn gate_set_held_keys(&mut self, held: BTreeSet<String>) {
            self.held_keys = held;
        }
        fn gate_confirmations_enabled(&self) -> bool {
            self.confirmations_enabled
        }
        fn has_decider(&self) -> bool {
            self.has_decider
        }
        fn assess_command(
            &mut self,
            _cmd: &LoopCommand,
            _frame: &FrameSnapshot,
            _context: &str,
            _plan: &PlanAssessmentInput,
            allow_fast: bool,
        ) -> GateVerdict {
            if self.fast_assess_once && allow_fast {
                self.fast_assess_once = false;
                let mut v = GateVerdict::allow("fast path");
                v.fast = true;
                return v;
            }
            GateVerdict::allow("ok")
        }
        fn finalize_verdict(&mut self, _cmd: &LoopCommand, assessed: GateVerdict) -> GateVerdict {
            if assessed.action == VerdictAction::Confirm {
                match self.confirm_answer {
                    Some(true) => GateVerdict {
                        action: VerdictAction::Allow,
                        confirmed: true,
                        ..assessed
                    },
                    Some(false) => GateVerdict {
                        action: VerdictAction::Deny,
                        ..assessed
                    },
                    None => assessed,
                }
            } else {
                assessed
            }
        }
        fn confirm_terminal(&mut self, _cmd: &LoopCommand, _verdict: &GateVerdict) -> Option<bool> {
            self.confirm_answer
        }
        fn execute_command(&mut self, cmd: &LoopCommand, _frame: &FrameSnapshot) -> ExecOutcome {
            self.now += 0.05;
            self.executed.push(cmd.clone());
            if !self.exec_outcomes.is_empty() {
                return self.exec_outcomes.remove(0);
            }
            ExecOutcome::ok(self.now)
        }
        fn settle_wait(
            &mut self,
            _since_t: f64,
            _client_t: Option<f64>,
            _rule: SettleRule,
        ) -> StepWaitOutcome {
            if self.settle_changes_frame {
                self.push_changed_frame();
                StepWaitOutcome::settled(0.1, self.frames.last().cloned())
            } else {
                self.now += 0.1;
                StepWaitOutcome::no_change(0.1)
            }
        }
        fn plan_turn(&mut self, _request: &TurnRequest) -> Result<TurnStreamOutcome, PlannerError> {
            if self.plan_queue.is_empty() {
                return Ok(TurnStreamOutcome {
                    items: vec![ParsedLine::Command(LoopCommand::done("finished", 1))],
                    saw_text: true,
                    provider_name: "mock:planner".to_string(),
                    ..TurnStreamOutcome::default()
                });
            }
            self.plan_queue.remove(0)
        }
        fn decide(
            &mut self,
            _questions: &[&str],
            _text: &str,
            _frame: &FrameSnapshot,
        ) -> Result<Vec<DeciderAnswer>, DeciderError> {
            if self.decide_queue.is_empty() {
                return Ok(vec![DeciderAnswer {
                    name: "step_done".to_string(),
                    probability: Some(0.95),
                    choice: None,
                    latency_ms: 10.0,
                    backend: "mock".to_string(),
                }]);
            }
            self.decide_queue.remove(0)
        }
        fn try_table_proof(
            &mut self,
            _task: &str,
            _turn: usize,
            _frame: &FrameSnapshot,
            _confirmed: &[String],
        ) -> Option<f64> {
            self.table_proof_p
        }
        fn on_log(&mut self, event: TelemetryEvent) {
            self.logs.push(event);
        }
    }

    // ---- Pure Classifier & Helper Tests ----

    #[test]
    fn open_address_normalizes_scheme_host_and_trailing_slash() {
        assert_eq!(
            open_address("https://WWW.YouTube.com/"),
            "https://www.youtube.com"
        );
        assert_eq!(
            open_address("HTTPS://Example.COM/Watch?v=AbCd"),
            "https://example.com/Watch?v=AbCd"
        );
        assert_eq!(open_address("Safari"), "Safari");
        assert!(has_url_scheme("https://example.com"));
        assert!(!has_url_scheme("Downloads"));
    }

    #[test]
    fn send_task_matches_without_lookarounds() {
        assert!(is_send_task("Send an email to Alice"));
        assert!(is_send_task("message Bob on Slack"));
        assert!(!is_send_task("read the error message"));
        assert!(!is_send_task("edit the commit message"));
        assert!(!is_send_task("check the log message"));
        assert!(is_send_task("text Mom I will be late"));
        assert!(!is_send_task("click the text field"));
        assert!(!is_send_task("type into the text box"));
        assert!(is_send_task("tell Sarah we arrived"));
        assert!(!is_send_task("tell me the time"));
        assert!(!is_send_task("ask us later"));
        assert!(is_send_task("envoie un message à Marie"));
        assert!(is_send_task("envía un mensaje a Carlos"));
        assert!(is_send_task("schreib eine Nachricht"));
    }

    #[test]
    fn show_and_question_task_classifiers() {
        assert!(is_show_task("Show me the Save button"));
        assert!(is_show_task("Where is the export menu?"));
        assert!(is_show_task("Mark the Skip button"));
        assert!(!is_show_task("Mark all as read"));
        assert!(is_show_task("Find the settings icon"));
        assert!(!is_show_task("Find the skip button and click it"));
        assert!(is_show_task("montre-moi le bouton"));
        assert!(is_show_task("wo ist die Einstellung?"));
        assert!(is_question_task("Hey, what is the total balance?"));
        assert!(!is_question_task("Can you skip the ad?"));
    }

    #[test]
    fn shortcut_classification_macos_windows_linux() {
        let empty = BTreeSet::new();
        let cmd_space = LoopCommand::press(vec!["cmd".into(), "space".into()], 1);
        assert!(is_global_shortcut(&cmd_space, Platform::MacOs, &empty));
        // cmd+shift+space is NOT matched because cmd+space is in EXACT_COMBOS on macOS.
        let cmd_shift_space =
            LoopCommand::press(vec!["cmd".into(), "shift".into(), "space".into()], 1);
        assert!(!is_global_shortcut(
            &cmd_shift_space,
            Platform::MacOs,
            &empty
        ));

        // Screenshot chord refused in Private Drive on macOS even when built via held keys.
        let held = chord_set(&["cmd", "shift"]);
        let press_3 = LoopCommand::press(vec!["3".into()], 2);
        assert!(!is_global_shortcut(&press_3, Platform::MacOs, &held));
        assert!(is_private_drive_shortcut(&press_3, Platform::MacOs, &held));

        // Windows bare Win key is global, Win+Up is not.
        let win = LoopCommand::press(vec!["win".into()], 1);
        let win_up = LoopCommand::press(vec!["win".into(), "up".into()], 2);
        assert!(is_global_shortcut(&win, Platform::Windows, &empty));
        assert!(!is_global_shortcut(&win_up, Platform::Windows, &empty));
    }

    #[test]
    fn stream_guard_dedup_reorder_and_divergence() {
        let mut g = StreamGuard::new();
        assert_eq!(
            g.feed(StreamChunk::Delta {
                text: "click 10 20\n".into(),
                offset: 0,
                attempt: 0
            }),
            "click 10 20\n"
        );
        // Duplicate dropped.
        assert_eq!(
            g.feed(StreamChunk::Delta {
                text: "click 10 20\n".into(),
                offset: 0,
                attempt: 0
            }),
            ""
        );
        assert_eq!(g.repeats, 1);

        // Out-of-order chunk waits for gap, then drains cleanly.
        assert_eq!(
            g.feed(StreamChunk::Delta {
                text: "done\n".into(),
                offset: 20,
                attempt: 0
            }),
            ""
        );
        assert_eq!(g.missing(), 1);
        assert_eq!(
            g.feed(StreamChunk::Delta {
                text: "wait 500".into(),
                offset: 12,
                attempt: 0
            }),
            "wait 500done\n"
        );
        assert_eq!(g.missing(), 0);

        // Restart that diverges stops the stream.
        assert_eq!(
            g.feed(StreamChunk::Delta {
                text: "click 99 99\n".into(),
                offset: 0,
                attempt: 1
            }),
            ""
        );
        assert!(g.diverged.is_some());
    }

    #[test]
    fn say_so_far_parses_partial_and_rejects_incomplete_escape() {
        assert_eq!(
            say_so_far("say \"Hello world", false),
            Some("Hello world".to_string())
        );
        assert_eq!(say_so_far("say \"Hello\\", false), None);
        assert_eq!(say_so_far("say \"Hello\"", true), None);
        assert_eq!(say_so_far("click 10 20", false), None);
    }

    #[test]
    fn planned_window_tracker_binds_and_detects_replacement() {
        let mut pw = PlannedWindowTracker::default();
        pw.clicked(Some((10, 100)));
        // Not seen yet -> unproven.
        assert_eq!(pw.at_prompt(Some((20, 999)), None), None);
        pw.look(Some((10, 100)));
        assert_eq!(
            pw.at_prompt(Some((20, 999)), None),
            Some(WindowBinding {
                window: (10, 100),
                replaced: false
            })
        );
        // Another window of the same app -> replaced!
        assert_eq!(
            pw.at_prompt(Some((11, 100)), None),
            Some(WindowBinding {
                window: (10, 100),
                replaced: true
            })
        );
        // Menu of the same app -> falls back to prompt record.
        assert_eq!(
            pw.at_prompt(Some((11, 100)), Some(TransientKind::Menu)),
            None
        );
        // Return drops binding.
        pw.ran(
            &LoopCommand::press(vec!["return".into()], 1),
            Platform::Windows,
        );
        assert_eq!(pw.window, None);
    }

    // ---- Full Multi-Step Loop Controller Tests ----

    #[test]
    fn loop_completes_happy_path_with_done_verification() {
        let cfg = BrainConfig {
            dry_run: false,
            early_done_threshold: None,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        host.push_turn(vec![
            LoopCommand::click(200, 300, 1),
            LoopCommand::done("clicked target", 2),
        ]);
        host.push_step_done(0.92);

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("Click the Apply button", &mut host);
        assert_eq!(res.status, RunStatus::Done);
        assert_eq!(res.summary, "clicked target");
        assert_eq!(res.verified_p, Some(0.92));
        assert_eq!(res.turns, 1);
        assert_eq!(host.executed.len(), 2);
    }

    #[test]
    fn loop_retries_when_step_done_below_threshold_then_succeeds() {
        let cfg = BrainConfig {
            dry_run: false,
            early_done_threshold: None,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        host.push_turn(vec![
            LoopCommand::click(100, 100, 1),
            LoopCommand::done("first try", 2),
        ]);
        host.push_step_done(0.2); // too low -> retry!
        host.push_turn(vec![
            LoopCommand::click(200, 200, 1),
            LoopCommand::done("second try", 2),
        ]);
        host.push_step_done(0.9);

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("Submit form", &mut host);
        assert_eq!(res.status, RunStatus::Done);
        assert_eq!(res.turns, 2);
        assert_eq!(res.summary, "second try");
    }

    #[test]
    fn loop_early_done_via_table_proof_skips_second_planner_turn() {
        let cfg = BrainConfig {
            dry_run: false,
            early_done_threshold: Some(0.8),
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        host.push_turn(vec![LoopCommand::click(50, 50, 1)]);
        host.table_proof_p = Some(TABLE_PROOF_P);

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("Toggle switch", &mut host);
        assert_eq!(res.status, RunStatus::Done);
        assert_eq!(res.turns, 1);
        assert_eq!(res.verified_p, Some(TABLE_PROOF_P));
        assert!(res.summary.contains("table_proof"));
    }

    #[test]
    fn loop_retries_once_on_planner_blip_and_unreadable_reply() {
        let cfg = BrainConfig {
            dry_run: false,
            early_done_threshold: None,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        let mut blip = PlannerError::model("openai:test", "503 busy");
        blip.blip_wait_s = Some(0.5);
        host.plan_queue.push(Err(blip));
        let mut unreadable = PlannerError::model("ollama:qwen", "bad tool call xml");
        unreadable.unreadable_reply = true;
        host.plan_queue.push(Err(unreadable));
        host.push_turn(vec![LoopCommand::done("recovered", 1)]);
        host.push_step_done(0.95);

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("Finish task", &mut host);
        assert_eq!(res.status, RunStatus::Done);
        assert_eq!(res.summary, "recovered");
        assert_eq!(res.turns, 1);
    }

    #[test]
    fn loop_stops_as_stuck_after_three_still_turns() {
        let cfg = BrainConfig {
            dry_run: false,
            max_turns: 6,
            early_done_threshold: None,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        host.settle_changes_frame = false;
        host.push_turn(vec![LoopCommand::click(10, 10, 1)]);
        host.push_turn(vec![LoopCommand::click(20, 20, 1)]);
        host.push_turn(vec![LoopCommand::click(30, 30, 1)]);

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("Open panel", &mut host);
        assert_eq!(res.status, RunStatus::Stuck);
        assert_eq!(res.turns, 3);
        assert!(res.error.unwrap_or_default().contains(STILL_STUCK));
    }

    #[test]
    fn loop_skips_third_repeat_attempt_and_marks_stuck() {
        let cfg = BrainConfig {
            dry_run: false,
            max_turns: 5,
            early_done_threshold: None,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        host.settle_changes_frame = false;
        for _ in 0..3 {
            host.push_turn(vec![LoopCommand::type_text("hello", 1)]);
        }

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("Fill greeting", &mut host);
        assert_eq!(res.status, RunStatus::Stuck);
        assert_eq!(res.turns, 3);
        // Only turns 1 and 2 actually executed; turn 3 was skipped by repeat guard.
        assert_eq!(host.executed.len(), 2);
        assert!(res.stuck_reason.contains("2 turns in a row"));
    }

    #[test]
    fn loop_refuses_global_shortcuts_in_background_and_hits_refused_stuck() {
        let cfg = BrainConfig {
            dry_run: false,
            background: true,
            platform: Some(Platform::Windows),
            early_done_threshold: None,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        for _ in 0..REFUSED_TURNS_LIMIT {
            host.push_turn(vec![
                LoopCommand::press(vec!["win".into(), "r".into()], 1),
                LoopCommand::type_text("notepad", 2),
            ]);
        }

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("Open notepad", &mut host);
        assert_eq!(res.status, RunStatus::Stuck);
        assert_eq!(res.turns, REFUSED_TURNS_LIMIT);
        assert!(host.executed.is_empty());
        assert!(res.error.unwrap_or_default().contains(REFUSED_STUCK));
    }

    #[test]
    fn loop_enforces_open_again_url_cooldown() {
        let cfg = BrainConfig {
            dry_run: false,
            early_done_threshold: None,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        host.push_turn(vec![LoopCommand::open("https://WWW.YouTube.com/", 1)]);
        host.push_turn(vec![LoopCommand::open("https://www.youtube.com", 1)]);
        host.push_turn(vec![LoopCommand::open("https://www.youtube.com/", 1)]);

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("Open YouTube", &mut host);
        assert_eq!(res.status, RunStatus::Stuck);
        assert_eq!(host.executed.len(), 1);
    }

    #[test]
    fn loop_enforces_draw_only_done_refusal_on_action_task() {
        let cfg = BrainConfig {
            dry_run: false,
            max_turns: 2,
            early_done_threshold: None,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        host.push_turn(vec![
            LoopCommand::new(LoopVerb::Draw(DrawVerb::Box), "box 10 10 50 50", 1),
            LoopCommand::done("Skipped the ad", 2),
        ]);
        host.push_turn(vec![
            LoopCommand::click(35, 35, 1),
            LoopCommand::done("Actually clicked skip", 2),
        ]);
        host.push_step_done(0.95);

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("Skip the ad", &mut host);
        assert_eq!(res.status, RunStatus::Done);
        assert_eq!(res.turns, 2);
        assert_eq!(res.summary, "Actually clicked skip");
    }

    #[test]
    fn loop_handles_ax_focus_failed_fast_path_fallback_and_secure_field() {
        let cfg = BrainConfig {
            dry_run: false,
            early_done_threshold: None,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        host.fast_assess_once = true;
        host.confirm_answer = Some(true);
        host.exec_outcomes = vec![
            ExecOutcome::err(AX_FOCUS_FAILED),
            ExecOutcome::err(SECURE_FIELD),
            ExecOutcome::ok(2.0),
        ];
        host.push_turn(vec![
            LoopCommand::type_text("hunter2", 1),
            LoopCommand::done("entered secret", 2),
        ]);
        host.push_step_done(0.95);

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("Enter password", &mut host);
        assert_eq!(res.status, RunStatus::Done);
        // 3 attempts for type (ax_only -> normal -> confirmed) + 1 done.
        assert_eq!(host.executed.len(), 4);
        assert!(host.executed[0].ax_only);
        assert!(!host.executed[1].ax_only);
        assert!(host.executed[2].confirmed);
    }

    #[test]
    fn loop_guide_mode_ends_after_showing_and_refuses_mutating_lines() {
        let cfg = BrainConfig {
            guide: true,
            dry_run: false,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        host.push_turn(vec![
            LoopCommand::click(100, 100, 1), // refused in guide mode
            LoopCommand::say("Click the Save button at the top right", 2),
        ]);

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("How do I save?", &mut host);
        assert_eq!(res.status, RunStatus::Done);
        assert_eq!(res.summary, "Click the Save button at the top right");
        assert_eq!(host.executed.len(), 1);
        assert_eq!(host.executed[0].verb, LoopVerb::Say);
    }

    #[test]
    fn loop_say_only_turn_returns_asked() {
        let cfg = BrainConfig {
            dry_run: false,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        host.push_turn(vec![LoopCommand::say("Which account should I use?", 1)]);

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("Send invoice", &mut host);
        assert_eq!(res.status, RunStatus::Asked);
        assert_eq!(res.summary, "Which account should I use?");
    }

    #[test]
    fn loop_stroke_limit_caps_excess_drags_in_one_turn() {
        let cfg = BrainConfig {
            dry_run: false,
            max_turns: 1,
            early_done_threshold: None,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        let mut cmds = Vec::new();
        for i in 1..=(MAX_STROKES_PER_TURN + 2) {
            cmds.push(LoopCommand::drag(0, 0, 10, 10, i));
        }
        cmds.push(LoopCommand::done("drawn", 99));
        host.push_turn(cmds);

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("Draw lines", &mut host);
        assert_eq!(res.status, RunStatus::MaxTurns);
        // Only MAX_STROKES_PER_TURN drags executed; excess drags and trailing done skipped.
        assert_eq!(host.executed.len(), MAX_STROKES_PER_TURN);
        assert!(brain.feedback.iter().any(|f| f.contains("strokes")));
    }

    #[test]
    fn loop_blind_commit_asks_once_per_task_for_submit_and_always_for_pay() {
        let cfg = BrainConfig {
            dry_run: false,
            early_done_threshold: None,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        host.confirm_answer = Some(false);
        host.push_turn(vec![LoopCommand::click(500, 500, 1)]);

        let mut brain = BrainLoop::new(cfg.clone());
        let res = brain.run("Pay $49 for the order", &mut host);
        assert_eq!(res.status, RunStatus::Stopped);
        assert!(host.executed.is_empty());

        // For a submit task with no element table, the first click asks once about the task.
        let mut host2 = MockHost::new();
        host2.confirm_answer = Some(true);
        host2.push_turn(vec![
            LoopCommand::click(100, 100, 1),
            LoopCommand::done("submitted", 2),
        ]);
        host2.push_step_done(0.95);
        let mut brain2 = BrainLoop::new(cfg);
        let res2 = brain2.run("Submit the registration form", &mut host2);
        assert_eq!(res2.status, RunStatus::Done);
        assert!(brain2.commits_allowed.contains("submit a form"));
    }

    #[test]
    fn loop_resend_protection_asks_on_second_send_and_stops_when_declined() {
        let cfg = BrainConfig {
            dry_run: false,
            early_done_threshold: None,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        host.frontmost = Some("WhatsApp".to_string());
        host.confirm_answer = Some(false);
        host.push_turn(vec![
            LoopCommand::type_text("hi", 1),
            LoopCommand::press(vec!["return".into()], 2),
        ]);
        host.push_turn(vec![
            LoopCommand::type_text("hi", 1),
            LoopCommand::press(vec!["return".into()], 2),
        ]);

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("Send hi on WhatsApp", &mut host);
        assert_eq!(res.status, RunStatus::Stopped);
        assert!(res.summary.contains("second send"));
    }

    #[test]
    fn loop_windows_start_kept_open_avoids_double_toggle() {
        let cfg = BrainConfig {
            dry_run: false,
            platform: Some(Platform::Windows),
            early_done_threshold: None,
            ..BrainConfig::default()
        };
        let mut host = MockHost::new();
        host.frontmost = Some("SearchHost.exe".to_string());
        host.push_turn(vec![
            LoopCommand::press(vec!["win".into()], 1),
            LoopCommand::done("start ready", 2),
        ]);
        host.push_step_done(0.95);

        let mut brain = BrainLoop::new(cfg);
        let res = brain.run("Open Start", &mut host);
        assert_eq!(res.status, RunStatus::Done);
        // Win key was NOT sent because Start was already in front!
        assert!(host.executed.iter().all(|c| c.verb != LoopVerb::Press));
    }

    #[test]
    fn loop_replan_candidate_filters_small_outside_and_already_changing() {
        let cfg = BrainConfig::default();
        let mut brain = BrainLoop::new(cfg);
        let mut host = MockHost::new();
        let base = FrameSnapshot {
            seq: 1,
            t: 1.0,
            width: 1000,
            height: 1000,
            changed: false,
            changed_rect: None,
            windows: Some(2),
            captured_client_t: None,
            verified_t: None,
            label: None,
            byte_len: 100,
        };
        // Small caret change (< 2% of 1000x1000 = 20_000 px^2) is ignored.
        let small = FrameSnapshot {
            seq: 2,
            t: 3.0,
            changed: true,
            changed_rect: Some(vec![10, 10, 5, 20]),
            ..base.clone()
        };
        assert!(!brain.evaluate_replan_candidate(
            &mut host,
            1.5,
            &small,
            Some(&base),
            Some("Notes"),
            None,
            None,
            true
        ));
        // Change outside target window is ignored.
        let outside = FrameSnapshot {
            seq: 3,
            t: 3.5,
            changed: true,
            changed_rect: Some(vec![800, 800, 150, 150]),
            ..base.clone()
        };
        let wins = [[0, 0, 500, 500]];
        assert!(!brain.evaluate_replan_candidate(
            &mut host,
            1.5,
            &outside,
            Some(&base),
            Some("Notes"),
            Some(&wins),
            Some(&wins),
            true
        ));
    }

    #[test]
    fn loop_answers_prompt_respects_grace_window_and_prompt_mouse() {
        let cfg = BrainConfig {
            platform: Some(Platform::Windows),
            ..BrainConfig::default()
        };
        let mut brain = BrainLoop::new(cfg);
        brain.asked_t = 10.0;
        brain.answered_t = 12.0;
        brain.answering = false;
        // Key pressed before prompt opened -> takeover, not answer.
        assert!(!brain.answers_prompt(Some(0x0D), 9.5));
        // Key pressed while open -> answer.
        assert!(brain.answers_prompt(Some(0x41), 11.0));
        // Return pressed within ANSWER_GRACE_S -> answer.
        assert!(brain.answers_prompt(Some(0x0D), 12.05));
        // Non-Return key right after close -> takeover.
        assert!(!brain.answers_prompt(Some(0x41), 12.02));
    }
}
