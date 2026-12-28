//! Freefall-inspired expandable conversation & action history drawer with 6-clock telemetry,
//! typed-text redaction, day grouping, search filtering, and 1-click replay in pure Rust `egui`.
//!
//! Styled for PWDS 2026 Dark-Studio glass surfaces (`#0d1017` / `#131722`) with Strike Orange
//! (`#f97316`) primary accents, Telemetry Sky (`#38bdf8`), and Amber (`#fbbf24`) confirmation-wait
//! hatching.

use std::fmt::Write as _;
use std::time::{SystemTime, UNIX_EPOCH};

use eframe::egui::{
    self, Align, Color32, CornerRadius, FontId, Layout, Margin, Pos2, Rect, RichText, Sense,
    Stroke, StrokeKind, Vec2,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::session::SessionTurnRecord;
use crate::theme::{self, Palette};

/// Default preferred width of the expanded Freefall history split view (in logical points).
pub const HISTORY_WINDOW_WIDTH: f32 = 780.0;
/// Default preferred height of the expanded Freefall history split view (in logical points).
pub const HISTORY_WINDOW_HEIGHT: f32 = 520.0;
/// Default width of the left task-list sidebar (in logical points).
pub const HISTORY_SIDEBAR_WIDTH: f32 = 230.0;
/// Maximum width of the stacked 6-clock timing bar in each action row (in logical points).
pub const HISTORY_CLOCK_BAR_WIDTH: f32 = 230.0;
/// Maximum number of completed/stale task records retained in persisted history.
pub const MAX_RETAINED_HISTORY: usize = 200;

/// Names of the six per-action telemetry clocks, matching Freefall's HistoryView order.
pub const CLOCK_NAMES: [&str; 6] = ["See", "Send", "Think", "Act", "App", "Check"];

/// Visual status of an individual step or task glyph.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoryStepStatus {
    Done,
    Active,
    Waiting,
    #[default]
    Todo,
    Failed,
}

/// Lifecycle state of a task record in history.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum HistoryTaskState {
    Active,
    Queued,
    #[default]
    Done,
    Stopped,
    Interrupted,
    Other(String),
}

impl HistoryTaskState {
    /// Parses a Freefall history state string into a typed enum.
    pub fn from_label(raw: &str) -> Self {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("active") {
            Self::Active
        } else if trimmed.eq_ignore_ascii_case("queued") {
            Self::Queued
        } else if trimmed.eq_ignore_ascii_case("done") {
            Self::Done
        } else if trimmed.eq_ignore_ascii_case("stopped") {
            Self::Stopped
        } else if trimmed.eq_ignore_ascii_case("interrupted") {
            Self::Interrupted
        } else {
            Self::Other(raw.to_owned())
        }
    }

    /// Canonical wire/persistence string for this task state.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Active => "active",
            Self::Queued => "queued",
            Self::Done => "done",
            Self::Stopped => "stopped",
            Self::Interrupted => "interrupted",
            Self::Other(other) => other.as_str(),
        }
    }

    /// Maps the task state to its sidebar glyph status and accessible label.
    pub fn history_status(&self) -> (HistoryStepStatus, &'static str) {
        match self {
            Self::Active => (HistoryStepStatus::Active, "In progress"),
            Self::Queued => (HistoryStepStatus::Todo, "Queued"),
            Self::Done => (HistoryStepStatus::Done, "Completed"),
            Self::Stopped => (HistoryStepStatus::Failed, "Stopped"),
            Self::Interrupted => (HistoryStepStatus::Failed, "Interrupted"),
            Self::Other(_) => (HistoryStepStatus::Todo, "Unknown status"),
        }
    }
}

impl Serialize for HistoryTaskState {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for HistoryTaskState {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Ok(Self::from_label(&raw))
    }
}

/// The six execution clocks (in milliseconds) for a single action step, plus optional
/// confirmation wait time inside the `Act` phase.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SixClocks {
    #[serde(alias = "see")]
    pub see_ms: Option<f64>,
    #[serde(alias = "send")]
    pub send_ms: Option<f64>,
    #[serde(alias = "think")]
    pub think_ms: Option<f64>,
    #[serde(alias = "act")]
    pub act_ms: Option<f64>,
    #[serde(alias = "app")]
    pub app_ms: Option<f64>,
    #[serde(alias = "check")]
    pub check_ms: Option<f64>,
    /// Confirmation wait duration (ms) folded inside `act_ms`.
    #[serde(alias = "waitedMs")]
    pub waited_ms: Option<f64>,
}

impl SixClocks {
    /// Returns `[see, send, think, act, app, check]` in ms, clamped to `>= 0.0`.
    pub fn values(&self) -> [f64; 6] {
        [
            sanitize_ms(self.see_ms),
            sanitize_ms(self.send_ms),
            sanitize_ms(self.think_ms),
            sanitize_ms(self.act_ms),
            sanitize_ms(self.app_ms),
            sanitize_ms(self.check_ms),
        ]
    }

    /// Total elapsed milliseconds across all six clocks.
    pub fn total_ms(&self) -> f64 {
        self.values().into_iter().sum()
    }

    /// Sanitized confirmation-wait duration in milliseconds (`0.0` if absent).
    pub fn waited_ms(&self) -> f64 {
        sanitize_ms(self.waited_ms)
    }

    /// Tooltip string matching Freefall's `See 12 ms  Send 4 ms  ...` format.
    pub fn tooltip_text(&self) -> String {
        let vals = self.values();
        let mut out = String::with_capacity(80);
        for (idx, (name, ms)) in CLOCK_NAMES.iter().zip(vals).enumerate() {
            if idx > 0 {
                out.push_str("  ");
            }
            let _ = write!(out, "{name} {} ms", ms.round() as i64);
        }
        out
    }
}

fn sanitize_ms(value: Option<f64>) -> f64 {
    match value {
        Some(v) if v.is_finite() && v > 0.0 => v,
        _ => 0.0,
    }
}

/// One executed action step and its six timing clocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HistoryStep {
    /// Command identifier (`cmd_id`).
    pub id: String,
    /// Raw command DSL line (e.g. `click_el #4` or `type "hello"`).
    pub line: String,
    /// Plain-language description (e.g. `Clicked Save` or `Typed "hello"`).
    pub text: String,
    /// Step glyph status.
    pub status: HistoryStepStatus,
    /// Whether the step succeeded.
    pub ok: bool,
    /// Execution route/mechanism tag (e.g. `uia`, `fast-path`, `win32`).
    pub via: String,
    /// Six-clock latency breakdown + confirmation wait.
    #[serde(flatten)]
    pub clocks: SixClocks,
}

impl Default for HistoryStep {
    fn default() -> Self {
        Self {
            id: String::new(),
            line: String::new(),
            text: String::new(),
            status: HistoryStepStatus::Done,
            ok: true,
            via: String::new(),
            clocks: SixClocks::default(),
        }
    }
}

impl HistoryStep {
    /// Total duration of this step in milliseconds.
    pub fn total_ms(&self) -> f64 {
        self.clocks.total_ms()
    }

    /// Extracts the typed payload if this step is a `type` / `type #<el>` / `type_el #<el>` command.
    ///
    /// Returns `None` if the line is not a typing command or is already redacted (`[typed ...]`).
    pub fn typed_text(&self) -> Option<String> {
        parse_type_command(&self.line).map(|(_, payload)| payload)
    }

    /// Returns a privacy-safe copy where typed text is replaced with its character length.
    pub fn persisted(&self) -> Self {
        let Some((prefix, payload)) = parse_type_command(&self.line) else {
            return self.clone();
        };
        let n = payload.chars().count();
        let unit = if n == 1 { "char" } else { "chars" };
        Self {
            id: self.id.clone(),
            line: format!("{prefix} [typed {n} {unit}]"),
            text: format!("Typed {n} {unit}"),
            status: self.status,
            ok: self.ok,
            via: self.via.clone(),
            clocks: self.clocks,
        }
    }
}

/// A recorded conversation / automation task with its notes and action steps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HistoryTaskRecord {
    /// Unique record ID (UUID or stable turn ID).
    pub id: String,
    /// Optional `"<session>/<task_id>"` key disambiguating session-local task numbers.
    pub run: Option<String>,
    /// User prompt or task title.
    pub title: String,
    /// Lifecycle state (`active`, `queued`, `done`, `stopped`, `interrupted`).
    pub state: HistoryTaskState,
    /// Start timestamp in Unix epoch milliseconds.
    pub started_unix_ms: i64,
    /// Completion timestamp in Unix epoch milliseconds (`None` if still running).
    pub ended_unix_ms: Option<i64>,
    /// Execution mode label (`dry-run`, `background`, `drive`, `guide`, etc.).
    pub mode: String,
    /// Assistant prose replies or task notes displayed in the detail header card.
    pub notes: Vec<String>,
    /// Chronological action steps executed during this task.
    pub steps: Vec<HistoryStep>,
}

impl Default for HistoryTaskRecord {
    fn default() -> Self {
        Self {
            id: String::new(),
            run: None,
            title: String::new(),
            state: HistoryTaskState::Done,
            started_unix_ms: 0,
            ended_unix_ms: None,
            mode: "guide".to_owned(),
            notes: Vec::new(),
            steps: Vec::new(),
        }
    }
}

impl HistoryTaskRecord {
    /// Elapsed wall-clock duration of the task in seconds.
    pub fn duration_secs(&self, now_unix_ms: i64) -> f64 {
        let end = self.ended_unix_ms.unwrap_or(now_unix_ms);
        ((end - self.started_unix_ms).max(0) as f64) / 1000.0
    }

    /// Returns `true` when the task finished cleanly (`state == Done`).
    pub fn landed(&self) -> bool {
        self.state == HistoryTaskState::Done
    }

    /// Sidebar glyph status and accessible status label.
    pub fn history_status(&self) -> (HistoryStepStatus, &'static str) {
        self.state.history_status()
    }

    /// Total milliseconds spent waiting on user confirmation across all steps.
    pub fn waited_ms_total(&self) -> f64 {
        self.steps.iter().map(|s| s.clocks.waited_ms()).sum()
    }

    /// Returns `true` when the task title was redacted as a typed-length placeholder,
    /// meaning 1-click Replay has no original prompt to run.
    pub fn title_is_redacted(&self) -> bool {
        self.title.contains("[typed ")
    }

    /// Returns a privacy-safe persisted copy matching Freefall's `TaskRecord.persisted`:
    /// - typing steps store only their character length
    /// - typed values (>= 3 chars, longest first) are scrubbed from other steps and notes
    /// - a title that was itself a typing request (`type ...` / `write ...`) is redacted when
    ///   one of its steps typed that exact value.
    pub fn persisted(&self) -> Self {
        let typed_values: Vec<String> = self
            .steps
            .iter()
            .filter_map(HistoryStep::typed_text)
            .collect();
        if typed_values.is_empty() {
            return self.clone();
        }

        let candidates = prepare_scrub_candidates(&typed_values);

        let steps = self
            .steps
            .iter()
            .map(|step| {
                if let Some((prefix, payload)) = parse_type_command(&step.line) {
                    let n = payload.chars().count();
                    let unit = if n == 1 { "char" } else { "chars" };
                    HistoryStep {
                        id: step.id.clone(),
                        line: format!("{prefix} [typed {n} {unit}]"),
                        text: format!("Typed {n} {unit}"),
                        status: step.status,
                        ok: step.ok,
                        via: step.via.clone(),
                        clocks: step.clocks,
                    }
                } else {
                    HistoryStep {
                        id: step.id.clone(),
                        line: scrub_with_candidates(&step.line, &candidates),
                        text: scrub_with_candidates(&step.text, &candidates),
                        status: step.status,
                        ok: step.ok,
                        via: step.via.clone(),
                        clocks: step.clocks,
                    }
                }
            })
            .collect();

        let notes = self
            .notes
            .iter()
            .map(|note| scrub_with_candidates(note, &candidates))
            .collect();

        let title = if let Some(value) = extract_typed_request(&self.title)
            && typed_values.iter().any(|typed| typed == &value)
            && let Some(verb) = self.title.split_whitespace().next()
        {
            format!("{verb} {}", redacted_length_tag(&value))
        } else {
            self.title.clone()
        };

        Self {
            id: self.id.clone(),
            run: self.run.clone(),
            title,
            state: self.state.clone(),
            started_unix_ms: self.started_unix_ms,
            ended_unix_ms: self.ended_unix_ms,
            mode: self.mode.clone(),
            notes,
            steps,
        }
    }

    /// Builds the clipboard-safe tab-separated action log matching Freefall's `HistoryView.copyLog`:
    /// one redacted line per step with its total duration in seconds (`"{line}\t{secs:.2} s"`).
    pub fn copy_log(&self) -> String {
        let persisted = self.persisted();
        let mut out = String::with_capacity(persisted.steps.len() * 48);
        for (idx, step) in persisted.steps.iter().enumerate() {
            if idx > 0 {
                out.push('\n');
            }
            let _ = write!(out, "{}\t{:.2} s", step.line, step.total_ms() / 1000.0);
        }
        out
    }

    /// Converts an existing SkyStrike `SessionTurnRecord` into a `HistoryTaskRecord`
    /// so live voice/text turns plug directly into the Freefall history drawer.
    pub fn from_session_turn(
        turn: &SessionTurnRecord,
        started_unix_ms: i64,
        mode: impl Into<String>,
    ) -> Self {
        let e2e_ms = turn.latency.e2e_ms.max(0.0);
        let ended_unix_ms = Some(started_unix_ms.saturating_add(e2e_ms.round() as i64));
        let mut notes = Vec::new();
        if let Some(reply) = &turn.spoken_reply {
            let trimmed = reply.trim();
            if !trimmed.is_empty() {
                notes.push(trimmed.to_owned());
            }
        }
        if !turn.attribution_line.trim().is_empty() {
            notes.push(turn.attribution_line.trim().to_owned());
        }

        let see_ms = (turn.latency.uia_ms > 0.0).then_some(turn.latency.uia_ms);
        let send_ms = (turn.latency.stt_ms > 0.0).then_some(turn.latency.stt_ms);
        let think_ms = (turn.latency.wire_ms > 0.0).then_some(turn.latency.wire_ms);
        let accounted = sanitize_ms(see_ms) + sanitize_ms(send_ms) + sanitize_ms(think_ms);
        let act_residual = (e2e_ms - accounted).max(0.0);
        let act_ms = (act_residual > 0.0).then_some(act_residual);

        let step = HistoryStep {
            id: format!("turn-{}-step-1", turn.id),
            line: if turn.action_summary.trim().is_empty() {
                turn.transcript.clone()
            } else {
                turn.action_summary.clone()
            },
            text: if turn.commands_executed > 0 {
                format!(
                    "{} ({} {})",
                    turn.path_summary,
                    turn.commands_executed,
                    if turn.commands_executed == 1 {
                        "action"
                    } else {
                        "actions"
                    }
                )
            } else {
                turn.path_summary.clone()
            },
            status: HistoryStepStatus::Done,
            ok: true,
            via: turn.latency.engine_used.clone(),
            clocks: SixClocks {
                see_ms,
                send_ms,
                think_ms,
                act_ms,
                app_ms: None,
                check_ms: None,
                waited_ms: None,
            },
        };

        Self {
            id: format!("turn-{}", turn.id),
            run: None,
            title: turn.transcript.clone(),
            state: HistoryTaskState::Done,
            started_unix_ms,
            ended_unix_ms,
            mode: mode.into(),
            notes,
            steps: vec![step],
        }
    }
}

/// Day bucket used to group tasks in the history sidebar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryDayBucket {
    Today,
    Yesterday,
    Earlier,
}

impl HistoryDayBucket {
    pub fn label(self) -> &'static str {
        match self {
            Self::Today => "Today",
            Self::Yesterday => "Yesterday",
            Self::Earlier => "Earlier",
        }
    }

    fn upper_label(self) -> &'static str {
        match self {
            Self::Today => "TODAY",
            Self::Yesterday => "YESTERDAY",
            Self::Earlier => "EARLIER",
        }
    }
}

/// Interactive state for the expandable history drawer / split view.
#[derive(Debug, Clone, PartialEq)]
pub struct HistoryDrawerState {
    /// Whether the expandable drawer is currently open.
    pub expanded: bool,
    /// Currently selected task record ID.
    pub selection: Option<String>,
    /// Current sidebar search query.
    pub query: String,
    /// Optional expanded step ID showing inline full command + clock breakdown.
    pub expanded_step_id: Option<String>,
    /// Local timezone offset from UTC in seconds (for Today/Yesterday/clock formatting).
    pub tz_offset_secs: i32,
    /// `egui` wall time (`ctx.input(|i| i.time)`) until which `"Copied"` feedback is shown.
    copied_feedback_until: Option<f64>,
}

impl Default for HistoryDrawerState {
    fn default() -> Self {
        Self::new()
    }
}

impl HistoryDrawerState {
    /// Creates a collapsed drawer state ready to tuck under the command bar.
    pub fn new() -> Self {
        Self {
            expanded: false,
            selection: None,
            query: String::new(),
            expanded_step_id: None,
            tz_offset_secs: 0,
            copied_feedback_until: None,
        }
    }

    /// Creates an already-expanded drawer state (ideal for a dedicated History window).
    pub fn expanded() -> Self {
        Self {
            expanded: true,
            ..Self::new()
        }
    }

    /// Toggles the drawer open/closed.
    pub fn toggle(&mut self) {
        self.expanded = !self.expanded;
    }

    /// Initializes `selection` using Freefall's default priority when currently `None`.
    pub fn ensure_selection(&mut self, tasks: &[HistoryTaskRecord]) {
        if self.selection.is_none() {
            self.selection = detail_task(tasks, &self.query, None).map(|record| record.id.clone());
        }
    }
}

/// User actions emitted by the history drawer during a frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HistoryDrawerAction {
    /// 1-click safe replay in Dry-run mode (never mutates the desktop).
    ReplayDryRun { task_id: String, prompt: String },
    /// 1-click replay in the task's original (or caller's active) mode.
    Replay {
        task_id: String,
        prompt: String,
        mode: String,
    },
    /// User copied the redacted step log to the clipboard.
    CopyLog { task_id: String, log: String },
    /// User selected a task in the sidebar.
    SelectTask { task_id: String },
    /// User toggled the drawer expanded/collapsed state.
    ToggleExpanded(bool),
}

/// Frame result returned by [`show_history_drawer`] and [`show_history_split_view`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HistoryDrawerResponse {
    pub actions: Vec<HistoryDrawerAction>,
    pub selected_task_id: Option<String>,
    pub visible_count: usize,
}

/// PWDS 2026 Dark-Studio & Light color tokens specialized for the History drawer.
#[derive(Debug, Clone, Copy)]
pub struct HistoryVisuals {
    pub glass_bg: Color32,
    pub sidebar_bg: Color32,
    pub detail_bg: Color32,
    pub notes_bg: Color32,
    pub row_hover_bg: Color32,
    pub row_selected_bg: Color32,
    pub hairline: Color32,
    pub hairline_strong: Color32,
    pub ink: Color32,
    pub ink2: Color32,
    pub ink3: Color32,
    pub accent: Color32,
    pub accent_soft: Color32,
    pub accent_text: Color32,
    pub ok: Color32,
    pub ok_soft: Color32,
    pub fail: Color32,
    pub fail_soft: Color32,
    pub hold: Color32,
    pub clock_colors: [Color32; 6],
}

impl HistoryVisuals {
    /// Builds history color tokens harmonized with `crate::theme::Palette`.
    pub fn for_dark(dark: bool) -> Self {
        let p: &Palette = theme::palette::for_dark(dark);
        if dark {
            Self {
                glass_bg: Color32::from_rgba_unmultiplied(0x0D, 0x10, 0x17, 244),
                sidebar_bg: Color32::from_rgba_unmultiplied(0x13, 0x17, 0x22, 238),
                detail_bg: Color32::from_rgba_unmultiplied(0x0D, 0x10, 0x17, 240),
                notes_bg: Color32::from_rgb(0x13, 0x17, 0x22),
                row_hover_bg: Color32::from_rgba_unmultiplied(0x23, 0x29, 0x36, 170),
                row_selected_bg: Color32::from_rgba_unmultiplied(0xF9, 0x73, 0x16, 38),
                hairline: Color32::from_rgb(0x22, 0x28, 0x36),
                hairline_strong: Color32::from_rgb(0x31, 0x3A, 0x4C),
                ink: p.text,
                ink2: p.text_secondary,
                ink3: p.weak_text,
                accent: p.accent,
                accent_soft: p.accent_soft,
                accent_text: p.accent_text,
                ok: p.ok_dot,
                ok_soft: Color32::from_rgba_unmultiplied(0x22, 0xC5, 0x5E, 36),
                fail: p.error_text,
                fail_soft: Color32::from_rgba_unmultiplied(0xF8, 0x71, 0x71, 36),
                hold: p.warn_text,
                clock_colors: [
                    Color32::from_rgb(0x8B, 0x95, 0xA7),                    // See
                    Color32::from_rgba_unmultiplied(0x8B, 0x95, 0xA7, 130), // Send
                    Color32::from_rgb(0xF9, 0x73, 0x16),                    // Think (Strike Orange)
                    Color32::from_rgba_unmultiplied(0xFB, 0x92, 0x3C, 178), // Act
                    Color32::from_rgb(0x38, 0xBD, 0xF8),                    // App (Telemetry Sky)
                    Color32::from_rgba_unmultiplied(0x38, 0xBD, 0xF8, 128), // Check
                ],
            }
        } else {
            Self {
                glass_bg: Color32::from_rgba_unmultiplied(0xF8, 0xF9, 0xFB, 248),
                sidebar_bg: p.panel,
                detail_bg: p.surface,
                notes_bg: p.panel,
                row_hover_bg: p.control,
                row_selected_bg: p.accent_soft,
                hairline: p.border,
                hairline_strong: Color32::from_rgb(0x9C, 0xA3, 0xAF),
                ink: p.text,
                ink2: p.text_secondary,
                ink3: p.weak_text,
                accent: p.accent,
                accent_soft: p.accent_soft,
                accent_text: p.accent_text,
                ok: p.ok_dot,
                ok_soft: Color32::from_rgba_unmultiplied(0x14, 0x7A, 0x38, 28),
                fail: p.error_text,
                fail_soft: Color32::from_rgba_unmultiplied(0xB9, 0x1C, 0x1C, 26),
                hold: Color32::from_rgb(0xD9, 0x77, 0x06),
                clock_colors: [
                    Color32::from_rgb(0x64, 0x74, 0x8B),                    // See
                    Color32::from_rgba_unmultiplied(0x64, 0x74, 0x8B, 130), // Send
                    Color32::from_rgb(0xC2, 0x41, 0x0C),                    // Think
                    Color32::from_rgba_unmultiplied(0xEA, 0x58, 0x0C, 160), // Act
                    Color32::from_rgb(0x03, 0x69, 0xA1),                    // App
                    Color32::from_rgba_unmultiplied(0x02, 0x84, 0xC7, 120), // Check
                ],
            }
        }
    }
}

/// Returns the current wall-clock time in Unix epoch milliseconds.
pub fn system_now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis().min(i64::MAX as u128) as i64)
        .unwrap_or(0)
}

/// Trims surrounding whitespace from a history search query.
pub fn search_term(query: &str) -> &str {
    query.trim()
}

/// Case-insensitive title filter matching Freefall's `HistoryView.filter(_:matching:)`.
pub fn filter_tasks<'a>(tasks: &'a [HistoryTaskRecord], query: &str) -> Vec<&'a HistoryTaskRecord> {
    let term = search_term(query);
    if term.is_empty() {
        return tasks.iter().collect();
    }
    let needle = term.to_lowercase();
    let needle_is_ascii = needle.is_ascii();
    tasks
        .iter()
        .filter(|task| contains_case_insensitive(&task.title, &needle, needle_is_ascii))
        .collect()
}

fn contains_case_insensitive(haystack: &str, needle_lower: &str, needle_is_ascii: bool) -> bool {
    if needle_lower.is_empty() {
        return true;
    }
    if needle_is_ascii && haystack.is_ascii() {
        let needle_bytes = needle_lower.as_bytes();
        haystack
            .as_bytes()
            .windows(needle_bytes.len())
            .any(|window| window.eq_ignore_ascii_case(needle_bytes))
    } else {
        haystack.to_lowercase().contains(needle_lower)
    }
}

fn pick_detail_task<'a>(
    visible: &[&'a HistoryTaskRecord],
    selection: Option<&str>,
) -> Option<&'a HistoryTaskRecord> {
    if let Some(selected_id) = selection
        && let Some(found) = visible.iter().copied().find(|t| t.id == selected_id)
    {
        return Some(found);
    }
    visible
        .iter()
        .copied()
        .find(|t| t.state != HistoryTaskState::Active)
        .or_else(|| visible.first().copied())
}

/// Resolves the task shown in the detail pane using Freefall's selection fallback order:
/// 1. The visible task matching `selection`
/// 2. The first visible non-active task
/// 3. The first visible task
pub fn detail_task<'a>(
    tasks: &'a [HistoryTaskRecord],
    query: &str,
    selection: Option<&str>,
) -> Option<&'a HistoryTaskRecord> {
    let term = search_term(query);
    let needle = (!term.is_empty()).then(|| term.to_lowercase());
    let needle_is_ascii = needle.as_deref().is_some_and(str::is_ascii);

    let mut first_visible: Option<&'a HistoryTaskRecord> = None;
    let mut first_non_active: Option<&'a HistoryTaskRecord> = None;

    for task in tasks {
        if let Some(needle_lower) = needle.as_deref()
            && !contains_case_insensitive(&task.title, needle_lower, needle_is_ascii)
        {
            continue;
        }
        if selection == Some(task.id.as_str()) {
            return Some(task);
        }
        if first_visible.is_none() {
            first_visible = Some(task);
        }
        if first_non_active.is_none() && task.state != HistoryTaskState::Active {
            first_non_active = Some(task);
            if selection.is_none() {
                return first_non_active;
            }
        }
    }

    first_non_active.or(first_visible)
}

/// Groups filtered tasks into non-empty `Today`, `Yesterday`, and `Earlier` sections.
pub fn group_tasks_by_day<'a>(
    tasks: &[&'a HistoryTaskRecord],
    now_unix_ms: i64,
    tz_offset_secs: i32,
) -> Vec<(HistoryDayBucket, Vec<&'a HistoryTaskRecord>)> {
    let now_day = local_day_number(now_unix_ms, tz_offset_secs);
    let mut today = Vec::new();
    let mut yesterday = Vec::new();
    let mut earlier = Vec::new();

    for &task in tasks {
        let task_day = local_day_number(task.started_unix_ms, tz_offset_secs);
        if task_day == now_day {
            today.push(task);
        } else if task_day == now_day - 1 {
            yesterday.push(task);
        } else {
            earlier.push(task);
        }
    }

    let mut groups = Vec::with_capacity(3);
    if !today.is_empty() {
        groups.push((HistoryDayBucket::Today, today));
    }
    if !yesterday.is_empty() {
        groups.push((HistoryDayBucket::Yesterday, yesterday));
    }
    if !earlier.is_empty() {
        groups.push((HistoryDayBucket::Earlier, earlier));
    }
    groups
}

/// Retains the newest [`MAX_RETAINED_HISTORY`] finished/stale records plus all active/queued
/// records belonging to `active_session` (mirroring Freefall's `TaskBook.retainingHistory`).
pub fn retain_history(
    mut tasks: Vec<HistoryTaskRecord>,
    active_session: Option<&str>,
) -> Vec<HistoryTaskRecord> {
    let session = active_session.unwrap_or("");
    let mut kept_finished = 0usize;
    tasks.retain(|task| {
        let is_live_in_session = matches!(
            task.state,
            HistoryTaskState::Active | HistoryTaskState::Queued
        ) && task.run.as_deref().is_some_and(|run| {
            run.strip_prefix(session)
                .is_some_and(|rest| rest.starts_with('/'))
        });
        if is_live_in_session {
            return true;
        }
        kept_finished += 1;
        kept_finished <= MAX_RETAINED_HISTORY
    });
    tasks
}

/// Formats a compact human-readable duration matching Freefall's `formatDuration`.
pub fn format_duration(seconds: f64) -> String {
    let s = if seconds.is_finite() && seconds > 0.0 {
        seconds
    } else {
        0.0
    };
    if s < 10.0 {
        format!("{s:.1} s")
    } else if s < 60.0 {
        format!("{s:.0} s")
    } else if s < 3600.0 {
        format!("{:.0} min", s / 60.0)
    } else {
        format!("{:.0} h", s / 3600.0)
    }
}

/// Formats a local shortened clock time such as `"2:05 PM"` or `"12:00 AM"`.
pub fn format_short_time(unix_ms: i64, tz_offset_secs: i32) -> String {
    let local_secs = unix_ms.div_euclid(1000) + i64::from(tz_offset_secs);
    let sec_of_day = local_secs.rem_euclid(86_400);
    let hour24 = (sec_of_day / 3600) as u32;
    let minute = ((sec_of_day % 3600) / 60) as u32;
    let (hour12, meridiem) = match hour24 {
        0 => (12, "AM"),
        1..=11 => (hour24, "AM"),
        12 => (12, "PM"),
        _ => (hour24 - 12, "PM"),
    };
    format!("{hour12}:{minute:02} {meridiem}")
}

/// Formats the day header for a task: `"Today"`, `"Yesterday"`, or `"12 Apr"`.
pub fn format_day_label(unix_ms: i64, now_unix_ms: i64, tz_offset_secs: i32) -> String {
    let task_day = local_day_number(unix_ms, tz_offset_secs);
    let now_day = local_day_number(now_unix_ms, tz_offset_secs);
    if task_day == now_day {
        "Today".to_owned()
    } else if task_day == now_day - 1 {
        "Yesterday".to_owned()
    } else {
        let (_year, month, day) = civil_from_days(task_day);
        const MONTHS: [&str; 12] = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ];
        let month_name = MONTHS[(month.saturating_sub(1) as usize).min(11)];
        format!("{day} {month_name}")
    }
}

/// Formats the metadata subtitle line under a selected task title.
///
/// Example: `"Today 2:05 PM · Dry-run · 4 actions · 3.2 s, 1.1 s of it waiting for you"`.
pub fn format_task_meta(task: &HistoryTaskRecord, now_unix_ms: i64, tz_offset_secs: i32) -> String {
    let day = format_day_label(task.started_unix_ms, now_unix_ms, tz_offset_secs);
    let time = format_short_time(task.started_unix_ms, tz_offset_secs);
    let trimmed_mode = task.mode.trim();
    let mode = capitalize_first(if trimmed_mode.is_empty() {
        "guide"
    } else {
        trimmed_mode
    });
    let action_word = if task.steps.len() == 1 {
        "action"
    } else {
        "actions"
    };
    let duration = task.duration_secs(now_unix_ms);
    let waited_ms = task.waited_ms_total();

    let mut summary = format!(
        "{day} {time} · {mode} · {} {action_word} · {duration:.1} s",
        task.steps.len()
    );
    if waited_ms > 0.0 {
        let _ = write!(
            summary,
            ", {:.1} s of it waiting for you",
            waited_ms / 1000.0
        );
    }
    summary
}

/// Formats a redacted length placeholder: `"[typed 1 char]"` or `"[typed 12 chars]"`.
pub fn redacted_length_tag(value: &str) -> String {
    let n = value.chars().count();
    let unit = if n == 1 { "char" } else { "chars" };
    format!("[typed {n} {unit}]")
}

/// Extracts the typed payload from a user request like `type hello` or `write "hello"`.
pub fn extract_typed_request(title: &str) -> Option<String> {
    let trimmed = title.trim();
    let (verb, rest) = trimmed.split_once(char::is_whitespace)?;
    if !verb.eq_ignore_ascii_case("type") && !verb.eq_ignore_ascii_case("write") {
        return None;
    }
    let rest = rest.trim_start();
    if rest.is_empty() {
        return None;
    }
    let unquoted = strip_matching_outer_quotes(rest);
    if unquoted.is_empty() {
        None
    } else {
        Some(unquoted.to_owned())
    }
}

fn prepare_scrub_candidates(values: &[String]) -> Vec<(&str, usize)> {
    let mut candidates: Vec<(&str, usize)> = values
        .iter()
        .filter_map(|v| {
            let char_len = v.chars().count();
            (char_len >= 3).then_some((v.as_str(), char_len))
        })
        .collect();
    candidates.sort_by_key(|&(_, len)| std::cmp::Reverse(len));
    candidates.dedup_by(|a, b| a.0 == b.0);
    candidates
}

fn scrub_with_candidates(input: &str, candidates: &[(&str, usize)]) -> String {
    let mut out = input.to_owned();
    for &(secret, char_len) in candidates {
        if out.contains(secret) {
            let unit = if char_len == 1 { "char" } else { "chars" };
            let tag = format!("[typed {char_len} {unit}]");
            out = out.replace(secret, &tag);
        }
    }
    out
}

/// Replaces every typed value (`>= 3` Unicode scalar chars, longest first) inside `input`
/// with its `[typed N chars]` length placeholder.
pub fn scrub_typed_values(input: &str, values: &[String]) -> String {
    if values.is_empty() {
        return input.to_owned();
    }
    let candidates = prepare_scrub_candidates(values);
    scrub_with_candidates(input, &candidates)
}

/// Renders the expandable conversation & action history drawer.
///
/// - When `state.expanded == false`, renders a sleek obsidian glass summary bar showing the
///   most recent task, its glyph, duration, 1-click quick Replay button, and an Expand toggle.
/// - When `state.expanded == true`, renders the full glass drawer header + Freefall split view
///   (sidebar with search and day groups, detail pane with notes, 6-clock breakdown bars,
///   hatched confirmation wait, 1-click Replay in Dry-run, Replay, and Copy log).
pub fn show_history_drawer(
    ui: &mut egui::Ui,
    state: &mut HistoryDrawerState,
    tasks: &[HistoryTaskRecord],
    now_unix_ms: i64,
) -> HistoryDrawerResponse {
    let visuals = HistoryVisuals::for_dark(ui.visuals().dark_mode);
    let mut response = HistoryDrawerResponse::default();
    let time_secs = ui.ctx().input(|i| i.time);

    if !state.expanded {
        render_collapsed_bar(
            ui,
            state,
            tasks,
            now_unix_ms,
            &visuals,
            time_secs,
            &mut response,
        );
        return response;
    }

    egui::Frame::new()
        .fill(visuals.glass_bg)
        .stroke(Stroke::new(1.0, visuals.hairline_strong))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(0))
        .show(ui, |ui| {
            // Drawer top bar
            egui::Frame::new()
                .fill(visuals.sidebar_bg)
                .inner_margin(Margin::symmetric(14, 9))
                .corner_radius(CornerRadius {
                    nw: 12,
                    ne: 12,
                    sw: 0,
                    se: 0,
                })
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("History")
                                .font(ui_font_semibold(ui, 14.5))
                                .color(visuals.ink),
                        );

                        // Task count pill
                        egui::Frame::new()
                            .fill(visuals.accent_soft)
                            .corner_radius(CornerRadius::same(99))
                            .inner_margin(Margin::symmetric(8, 2))
                            .show(ui, |ui| {
                                let label = if tasks.len() == 1 {
                                    "1 task".to_owned()
                                } else {
                                    format!("{} tasks", tasks.len())
                                };
                                ui.label(
                                    RichText::new(label)
                                        .font(theme::font_mono(11.0))
                                        .color(visuals.accent_text),
                                );
                            });

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let collapse_btn = studio_secondary_button("Collapse", &visuals, ui);
                            if ui
                                .add(collapse_btn)
                                .on_hover_text("Collapse history drawer")
                                .clicked()
                            {
                                state.expanded = false;
                                response
                                    .actions
                                    .push(HistoryDrawerAction::ToggleExpanded(false));
                            }
                        });
                    });
                });

            paint_horizontal_hairline(ui, visuals.hairline);

            let split_response = show_history_split_view(ui, state, tasks, now_unix_ms);
            response.actions.extend(split_response.actions);
            response.selected_task_id = split_response.selected_task_id;
            response.visible_count = split_response.visible_count;
        });

    response
}

/// Renders the full Freefall-style History split view directly inside `ui`
/// (sidebar on the left, scrollable 6-clock action breakdown + 1-click Replay on the right).
pub fn show_history_split_view(
    ui: &mut egui::Ui,
    state: &mut HistoryDrawerState,
    tasks: &[HistoryTaskRecord],
    now_unix_ms: i64,
) -> HistoryDrawerResponse {
    let filtered = filter_tasks(tasks, &state.query);
    if state.selection.is_none() {
        state.selection = pick_detail_task(&filtered, None).map(|record| record.id.clone());
    }

    let visuals = HistoryVisuals::for_dark(ui.visuals().dark_mode);
    let time_secs = ui.ctx().input(|i| i.time);
    let groups = group_tasks_by_day(&filtered, now_unix_ms, state.tz_offset_secs);
    let active_detail = pick_detail_task(&filtered, state.selection.as_deref());
    let active_detail_id = active_detail.map(|t| t.id.as_str());

    if tasks.iter().any(|t| {
        t.state == HistoryTaskState::Active
            || t.steps
                .iter()
                .any(|s| s.status == HistoryStepStatus::Active)
    }) {
        ui.ctx().request_repaint();
    }

    let mut response = HistoryDrawerResponse {
        actions: Vec::new(),
        selected_task_id: active_detail_id.map(str::to_owned),
        visible_count: filtered.len(),
    };

    let avail = ui.available_size();
    let total_width = avail.x.max(460.0);
    let total_height = if avail.y.is_finite() && avail.y >= 220.0 {
        avail.y
    } else {
        HISTORY_WINDOW_HEIGHT
    };
    let sidebar_width = HISTORY_SIDEBAR_WIDTH.min((total_width * 0.34).max(180.0));
    let detail_width = (total_width - sidebar_width - 1.0).max(260.0);

    let mut query_changed = false;

    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing = Vec2::ZERO;

        // Left sidebar: search bar + day-grouped task list
        ui.allocate_ui_with_layout(
            Vec2::new(sidebar_width, total_height),
            Layout::top_down(Align::Min),
            |ui| {
                egui::Frame::new()
                    .fill(visuals.sidebar_bg)
                    .inner_margin(Margin::symmetric(10, 10))
                    .show(ui, |ui| {
                        ui.set_min_size(Vec2::new(
                            (sidebar_width - 20.0).max(140.0),
                            (total_height - 20.0).max(180.0),
                        ));
                        query_changed = render_sidebar_search(ui, state, &visuals);
                        ui.add_space(8.0);

                        egui::ScrollArea::vertical()
                            .id_salt("ff_history_sidebar_scroll")
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                if groups.is_empty() {
                                    ui.add_space(16.0);
                                    let msg = if search_term(&state.query).is_empty() {
                                        "No tasks yet"
                                    } else {
                                        "No matching tasks"
                                    };
                                    ui.label(
                                        RichText::new(msg)
                                            .font(theme::font_body(12.5))
                                            .color(visuals.ink3),
                                    );
                                } else {
                                    for (bucket, records) in &groups {
                                        ui.add_space(4.0);
                                        ui.label(
                                            RichText::new(bucket.upper_label())
                                                .font(ui_font_semibold(ui, 10.5))
                                                .color(visuals.ink3),
                                        );
                                        ui.add_space(4.0);

                                        for &task in records {
                                            let is_selected =
                                                active_detail_id == Some(task.id.as_str());
                                            if render_sidebar_row(
                                                ui,
                                                task,
                                                is_selected,
                                                now_unix_ms,
                                                state.tz_offset_secs,
                                                &visuals,
                                                time_secs,
                                            ) {
                                                state.selection = Some(task.id.clone());
                                                state.expanded_step_id = None;
                                                response.selected_task_id = Some(task.id.clone());
                                                response.actions.push(
                                                    HistoryDrawerAction::SelectTask {
                                                        task_id: task.id.clone(),
                                                    },
                                                );
                                            }
                                            ui.add_space(3.0);
                                        }
                                        ui.add_space(6.0);
                                    }
                                }
                            });
                    });
            },
        );

        // Vertical hairline divider
        let (sep_rect, _) = ui.allocate_exact_size(Vec2::new(1.0, total_height), Sense::hover());
        ui.painter()
            .rect_filled(sep_rect, CornerRadius::ZERO, visuals.hairline);

        // Right detail pane
        ui.allocate_ui_with_layout(
            Vec2::new(detail_width, total_height),
            Layout::top_down(Align::Min),
            |ui| {
                egui::Frame::new()
                    .fill(visuals.detail_bg)
                    .inner_margin(Margin::same(20))
                    .show(ui, |ui| {
                        ui.set_min_size(Vec2::new(
                            (detail_width - 40.0).max(200.0),
                            (total_height - 40.0).max(180.0),
                        ));
                        let selected = if query_changed {
                            detail_task(tasks, &state.query, state.selection.as_deref())
                        } else {
                            pick_detail_task(&filtered, state.selection.as_deref())
                        };
                        match selected {
                            Some(task) => {
                                render_detail_pane(
                                    ui,
                                    state,
                                    task,
                                    now_unix_ms,
                                    &visuals,
                                    time_secs,
                                    &mut response,
                                );
                            }
                            None => {
                                render_empty_detail(ui, &state.query, &visuals);
                            }
                        }
                    });
            },
        );
    });

    response
}

fn render_collapsed_bar(
    ui: &mut egui::Ui,
    state: &mut HistoryDrawerState,
    tasks: &[HistoryTaskRecord],
    now_unix_ms: i64,
    visuals: &HistoryVisuals,
    time_secs: f64,
    response: &mut HistoryDrawerResponse,
) {
    let latest = tasks.first();
    response.visible_count = tasks.len();
    response.selected_task_id = latest.map(|t| t.id.clone());

    egui::Frame::new()
        .fill(visuals.glass_bg)
        .stroke(Stroke::new(1.0, visuals.hairline_strong))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;

                if let Some(task) = latest {
                    let (glyph_status, status_label) = task.history_status();
                    let (glyph_rect, glyph_resp) =
                        ui.allocate_exact_size(Vec2::new(16.0, 16.0), Sense::hover());
                    paint_step_glyph(
                        ui.painter(),
                        glyph_rect.center(),
                        glyph_status,
                        visuals,
                        time_secs,
                    );
                    glyph_resp.on_hover_text(status_label);

                    let title_width = (ui.available_width() - 215.0).max(80.0);
                    ui.add_sized(
                        [title_width, 18.0],
                        egui::Label::new(
                            RichText::new(&task.title)
                                .font(theme::font_body(13.0))
                                .color(visuals.ink),
                        )
                        .truncate(),
                    );

                    ui.label(
                        RichText::new(format_duration(task.duration_secs(now_unix_ms)))
                            .font(theme::font_mono(11.5))
                            .color(visuals.ink3),
                    );
                } else {
                    ui.label(
                        RichText::new("No task history yet")
                            .font(theme::font_body(12.5))
                            .color(visuals.ink3),
                    );
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let expand_label = format!("History ({})", tasks.len());
                    let expand_btn = studio_accent_button(&expand_label, visuals, ui);
                    if ui
                        .add(expand_btn)
                        .on_hover_text("Expand conversation & action history drawer")
                        .clicked()
                    {
                        state.expanded = true;
                        state.ensure_selection(tasks);
                        response
                            .actions
                            .push(HistoryDrawerAction::ToggleExpanded(true));
                    }

                    if let Some(task) = latest {
                        let redacted = task.title_is_redacted();
                        let replay_btn = studio_secondary_button("Replay", visuals, ui);
                        let resp =
                            ui.add_enabled(!redacted, replay_btn)
                                .on_hover_text(if redacted {
                                    "Typing request was redacted — nothing to replay"
                                } else {
                                    "1-click safe replay in Dry-run mode"
                                });
                        if resp.clicked() {
                            response.actions.push(HistoryDrawerAction::ReplayDryRun {
                                task_id: task.id.clone(),
                                prompt: task.title.clone(),
                            });
                        }
                    }
                });
            });
        });
}

fn render_sidebar_search(
    ui: &mut egui::Ui,
    state: &mut HistoryDrawerState,
    visuals: &HistoryVisuals,
) -> bool {
    let mut changed = false;
    egui::Frame::new()
        .fill(visuals.glass_bg)
        .stroke(Stroke::new(1.0, visuals.hairline_strong))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let has_query = !state.query.is_empty();
                let edit_w = (ui.available_width() - if has_query { 22.0 } else { 0.0 }).max(80.0);
                let edit_resp = ui.add_sized(
                    [edit_w, 20.0],
                    egui::TextEdit::singleline(&mut state.query)
                        .frame(egui::Frame::NONE)
                        .hint_text("Search tasks")
                        .font(theme::font_body(12.5))
                        .text_color(visuals.ink),
                );
                if edit_resp.changed() {
                    changed = true;
                }
                if has_query {
                    let clear = ui.add(
                        egui::Button::new(
                            RichText::new("×")
                                .font(ui_font_semibold(ui, 13.0))
                                .color(visuals.ink3),
                        )
                        .frame(false),
                    );
                    if clear.on_hover_text("Clear search").clicked() {
                        state.query.clear();
                        changed = true;
                    }
                }
            });
        });
    changed
}

fn render_sidebar_row(
    ui: &mut egui::Ui,
    task: &HistoryTaskRecord,
    selected: bool,
    now_unix_ms: i64,
    tz_offset_secs: i32,
    visuals: &HistoryVisuals,
    time_secs: f64,
) -> bool {
    let row_height = 38.0;
    let width = ui.available_width().max(120.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, row_height), Sense::click());

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let bg = if selected {
            visuals.row_selected_bg
        } else if resp.hovered() {
            visuals.row_hover_bg
        } else {
            Color32::TRANSPARENT
        };
        let border = if selected {
            Stroke::new(1.0, visuals.accent)
        } else {
            Stroke::NONE
        };
        painter.rect(rect, CornerRadius::same(8), bg, border, StrokeKind::Inside);

        if selected {
            let accent_bar = Rect::from_min_max(
                Pos2::new(rect.left() + 1.5, rect.top() + 7.0),
                Pos2::new(rect.left() + 4.0, rect.bottom() - 7.0),
            );
            painter.rect_filled(accent_bar, CornerRadius::same(2), visuals.accent);
        }

        let (glyph_status, status_label) = task.history_status();
        let glyph_center = Pos2::new(rect.left() + 16.0, rect.center().y);
        paint_step_glyph(painter, glyph_center, glyph_status, visuals, time_secs);

        // Right-aligned compact duration
        let dur_text = format_duration(task.duration_secs(now_unix_ms));
        let dur_galley = painter.layout_no_wrap(
            dur_text,
            theme::font_mono(11.0),
            if selected { visuals.ink2 } else { visuals.ink3 },
        );
        let dur_x = rect.right() - 8.0 - dur_galley.size().x;
        let dur_pos = Pos2::new(dur_x, rect.center().y - dur_galley.size().y * 0.5);
        painter.galley(dur_pos, dur_galley, visuals.ink3);

        // Title + short timestamp stacked cleanly
        let text_left = rect.left() + 30.0;
        let max_text_w = (dur_x - text_left - 8.0).max(24.0);
        let title_rect = Rect::from_min_max(
            Pos2::new(text_left, rect.top() + 4.0),
            Pos2::new(text_left + max_text_w, rect.top() + 20.0),
        );
        ui.put(
            title_rect,
            egui::Label::new(
                RichText::new(&task.title)
                    .font(if selected {
                        ui_font_semibold(ui, 12.5)
                    } else {
                        theme::font_body(12.5)
                    })
                    .color(visuals.ink),
            )
            .truncate()
            .selectable(false),
        );

        let time_text = format_short_time(task.started_unix_ms, tz_offset_secs);
        let painter = ui.painter();
        let time_galley = painter.layout_no_wrap(time_text, theme::font_body(10.5), visuals.ink3);
        painter.galley(
            Pos2::new(text_left, rect.top() + 21.0),
            time_galley,
            visuals.ink3,
        );

        resp.clone()
            .on_hover_text(format!("{} — {}", status_label, task.title));
    }

    resp.clicked()
}

fn render_empty_detail(ui: &mut egui::Ui, query: &str, visuals: &HistoryVisuals) {
    let message = if search_term(query).is_empty() {
        "No tasks yet"
    } else {
        "No tasks match your search"
    };
    ui.centered_and_justified(|ui| {
        ui.label(
            RichText::new(message)
                .font(theme::font_body(14.0))
                .color(visuals.ink2),
        );
    });
}

fn render_detail_pane(
    ui: &mut egui::Ui,
    state: &mut HistoryDrawerState,
    task: &HistoryTaskRecord,
    now_unix_ms: i64,
    visuals: &HistoryVisuals,
    time_secs: f64,
    response: &mut HistoryDrawerResponse,
) {
    let scale = task
        .steps
        .iter()
        .map(HistoryStep::total_ms)
        .fold(1.0_f64, f64::max);

    egui::ScrollArea::vertical()
        .id_salt("ff_history_detail_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 12.0;

            // Title + status badge + metadata subtitle
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 4.0;
                ui.horizontal_wrapped(|ui| {
                    let (glyph_status, status_label) = task.history_status();
                    let (glyph_rect, _) =
                        ui.allocate_exact_size(Vec2::new(16.0, 16.0), Sense::hover());
                    paint_step_glyph(
                        ui.painter(),
                        glyph_rect.center(),
                        glyph_status,
                        visuals,
                        time_secs,
                    );

                    ui.label(
                        RichText::new(&task.title)
                            .font(ui_font_semibold(ui, 17.5))
                            .color(visuals.ink),
                    );

                    egui::Frame::new()
                        .fill(status_badge_fill(glyph_status, visuals))
                        .corner_radius(CornerRadius::same(99))
                        .inner_margin(Margin::symmetric(8, 2))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(status_label)
                                    .font(theme::font_body(11.0))
                                    .color(status_badge_ink(glyph_status, visuals)),
                            );
                        });
                });

                ui.label(
                    RichText::new(format_task_meta(task, now_unix_ms, state.tz_offset_secs))
                        .font(theme::font_body(12.0))
                        .color(visuals.ink2),
                );
            });

            // Conversation / assistant notes card
            if !task.notes.is_empty() {
                egui::Frame::new()
                    .fill(visuals.notes_bg)
                    .stroke(Stroke::new(1.0, visuals.hairline))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        ui.set_width((ui.available_width()).max(160.0));
                        ui.label(
                            RichText::new(task.notes.join(" "))
                                .font(theme::font_body(13.0))
                                .color(visuals.ink2),
                        );
                    });
            }

            // Six-clock + confirmation-wait legend
            render_clock_legend(ui, visuals);

            // Steps list with 6-clock timing bars
            if task.steps.is_empty() {
                egui::Frame::new()
                    .fill(visuals.notes_bg)
                    .stroke(Stroke::new(1.0, visuals.hairline))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new("No action steps recorded for this task.")
                                .font(theme::font_body(12.5))
                                .color(visuals.ink3),
                        );
                    });
            } else {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    for (idx, step) in task.steps.iter().enumerate() {
                        let is_expanded =
                            state.expanded_step_id.as_deref() == Some(step.id.as_str());
                        if render_action_row(ui, idx + 1, step, scale, is_expanded, visuals) {
                            state.expanded_step_id = if is_expanded {
                                None
                            } else {
                                Some(step.id.clone())
                            };
                        }
                        if idx + 1 < task.steps.len() {
                            paint_horizontal_hairline(ui, visuals.hairline);
                        }
                    }
                });
            }

            // Footer: 1-click Replay in Dry-run, Replay, and Copy log
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let redacted = task.title_is_redacted();

                let dry_run_btn = studio_accent_button("Replay in Dry-run", visuals, ui);
                let dry_run_resp =
                    ui.add_enabled(!redacted, dry_run_btn)
                        .on_hover_text(if redacted {
                            "Typing request was saved as its length — nothing to replay."
                        } else {
                            "Re-run this task safely in Dry-run mode without clicking anything."
                        });
                if dry_run_resp.clicked() {
                    response.actions.push(HistoryDrawerAction::ReplayDryRun {
                        task_id: task.id.clone(),
                        prompt: task.title.clone(),
                    });
                }

                let replay_btn = studio_secondary_button("Replay", visuals, ui);
                let replay_resp =
                    ui.add_enabled(!redacted, replay_btn)
                        .on_hover_text(if redacted {
                            "Typing request was saved as its length — nothing to replay."
                        } else {
                            "1-click replay in the task's mode."
                        });
                if replay_resp.clicked() {
                    response.actions.push(HistoryDrawerAction::Replay {
                        task_id: task.id.clone(),
                        prompt: task.title.clone(),
                        mode: task.mode.clone(),
                    });
                }

                let copied_active = state
                    .copied_feedback_until
                    .is_some_and(|until| time_secs < until);
                let copy_label = if copied_active { "Copied" } else { "Copy log" };
                let copy_btn = studio_secondary_button(copy_label, visuals, ui);
                if ui
                    .add(copy_btn)
                    .on_hover_text("Copy redacted action log (typed values replaced by length)")
                    .clicked()
                {
                    let log = task.copy_log();
                    ui.ctx().copy_text(log.clone());
                    state.copied_feedback_until = Some(time_secs + 1.8);
                    response.actions.push(HistoryDrawerAction::CopyLog {
                        task_id: task.id.clone(),
                        log,
                    });
                }
            });
        });
}

fn render_clock_legend(ui: &mut egui::Ui, visuals: &HistoryVisuals) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(12.0, 4.0);
        for (idx, name) in CLOCK_NAMES.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let (swatch_rect, _) = ui.allocate_exact_size(Vec2::new(8.0, 8.0), Sense::hover());
                ui.painter().rect_filled(
                    swatch_rect,
                    CornerRadius::same(2),
                    visuals.clock_colors[idx],
                );
                ui.label(
                    RichText::new(*name)
                        .font(theme::font_body(11.5))
                        .color(visuals.ink2),
                );
            });
        }
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            let (swatch_rect, _) = ui.allocate_exact_size(Vec2::new(8.0, 8.0), Sense::hover());
            paint_hatch_bar(ui.painter(), swatch_rect, visuals.hold);
            ui.label(
                RichText::new("Waited for you")
                    .font(theme::font_body(11.5))
                    .color(visuals.ink2),
            );
        });
    });
}

fn render_action_row(
    ui: &mut egui::Ui,
    step_number: usize,
    step: &HistoryStep,
    scale_ms: f64,
    expanded: bool,
    visuals: &HistoryVisuals,
) -> bool {
    let mut toggled = false;
    let bar_width = (ui.available_width() - 285.0).clamp(90.0, HISTORY_CLOCK_BAR_WIDTH);

    let frame_resp = egui::Frame::new()
        .inner_margin(Margin::symmetric(4, 9))
        .corner_radius(CornerRadius::same(6))
        .fill(if expanded {
            visuals.notes_bg
        } else {
            Color32::TRANSPARENT
        })
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;

                    // 1. Step index
                    ui.add_sized(
                        [18.0, 16.0],
                        egui::Label::new(
                            RichText::new(step_number.to_string())
                                .font(theme::font_mono(11.5))
                                .color(visuals.ink3),
                        )
                        .selectable(false),
                    );

                    // 2. Command line + plain-language description
                    ui.allocate_ui_with_layout(
                        Vec2::new(164.0, 32.0),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ui.spacing_mut().item_spacing.y = 2.0;
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&step.line)
                                        .font(theme::font_mono(12.0))
                                        .color(visuals.ink),
                                )
                                .truncate(),
                            );
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&step.text)
                                        .font(theme::font_body(11.0))
                                        .color(visuals.ink3),
                                )
                                .truncate(),
                            );
                        },
                    );

                    // 3. Vector check / X status indicator
                    let (mark_rect, _) =
                        ui.allocate_exact_size(Vec2::new(12.0, 12.0), Sense::hover());
                    paint_ok_mark(ui.painter(), mark_rect.center(), step.ok, visuals);

                    // 4. Stacked 6-clock timing bar + confirmation wait caption
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 3.0;
                        let (bar_rect, bar_resp) =
                            ui.allocate_exact_size(Vec2::new(bar_width, 10.0), Sense::hover());
                        paint_six_clock_bar(
                            ui.painter(),
                            bar_rect,
                            &step.clocks,
                            scale_ms,
                            visuals,
                        );
                        bar_resp.on_hover_text(step.clocks.tooltip_text());

                        let waited = step.clocks.waited_ms();
                        if waited > 0.0 {
                            ui.label(
                                RichText::new(format!("waited {:.1} s for you", waited / 1000.0))
                                    .font(theme::font_body(10.0))
                                    .color(visuals.hold),
                            );
                        }
                    });

                    // 5. Right-aligned total duration
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.add_sized(
                            [56.0, 16.0],
                            egui::Label::new(
                                RichText::new(format!("{:.2} s", step.total_ms() / 1000.0))
                                    .font(theme::font_mono(12.0))
                                    .color(visuals.ink),
                            )
                            .selectable(false),
                        );
                    });
                });

                // Optional expanded step inspection strip
                if expanded {
                    ui.add_space(6.0);
                    egui::Frame::new()
                        .fill(visuals.glass_bg)
                        .stroke(Stroke::new(1.0, visuals.hairline))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 3.0;
                                ui.label(
                                    RichText::new(&step.line)
                                        .font(theme::font_mono(11.5))
                                        .color(visuals.ink),
                                );
                                if !step.via.trim().is_empty() {
                                    ui.label(
                                        RichText::new(format!("Route: {}", step.via))
                                            .font(theme::font_body(11.0))
                                            .color(visuals.ink2),
                                    );
                                }
                                ui.label(
                                    RichText::new(step.clocks.tooltip_text())
                                        .font(theme::font_mono(10.5))
                                        .color(visuals.ink3),
                                );
                            });
                        });
                }
            });
        })
        .response;

    let click = ui.interact(
        frame_resp.rect,
        ui.make_persistent_id(("ff_history_step_row", step_number, &step.id)),
        Sense::click(),
    );
    if click.clicked() {
        toggled = true;
    }
    toggled
}

/// Paints the stacked 6-clock horizontal timing bar for a single action step, including
/// amber diagonal hatching for confirmation wait time inside the `Act` segment.
pub fn paint_six_clock_bar(
    painter: &egui::Painter,
    bar_rect: Rect,
    clocks: &SixClocks,
    scale_ms: f64,
    visuals: &HistoryVisuals,
) {
    let scale = scale_ms.max(1.0);
    let values = clocks.values();
    let total_w = f64::from(bar_rect.width());
    let mut cursor_x = bar_rect.left();
    let max_x = bar_rect.right();

    for (idx, val_ms) in values.into_iter().enumerate() {
        if val_ms <= 0.0 || cursor_x >= max_x {
            continue;
        }
        let raw_w = ((val_ms / scale) * total_w).max(0.0);
        if raw_w <= 0.0 {
            continue;
        }
        let seg_w = (raw_w.max(1.5) as f32).min(max_x - cursor_x);
        if seg_w <= 0.0 {
            continue;
        }

        let seg_rect = Rect::from_min_max(
            Pos2::new(cursor_x, bar_rect.top()),
            Pos2::new(cursor_x + seg_w, bar_rect.bottom()),
        );

        let waited = clocks.waited_ms();
        if idx == 3 && waited > 0.0 {
            let wait_w = (((waited / scale) * total_w).min(raw_w) as f32).min(seg_w);
            let act_w = (seg_w - wait_w).max(0.0);
            if act_w >= 1.0 {
                let act_rect = Rect::from_min_max(
                    seg_rect.min,
                    Pos2::new(seg_rect.left() + act_w, seg_rect.bottom()),
                );
                painter.rect_filled(act_rect, CornerRadius::same(2), visuals.clock_colors[3]);
            }
            if wait_w > 0.0 {
                let hatch_rect = Rect::from_min_max(
                    Pos2::new(seg_rect.left() + act_w, seg_rect.top()),
                    seg_rect.max,
                );
                paint_hatch_bar(painter, hatch_rect, visuals.hold);
            }
        } else {
            painter.rect_filled(seg_rect, CornerRadius::same(2), visuals.clock_colors[idx]);
        }

        cursor_x += seg_w + 1.0;
    }
}

/// Paints Freefall's 16pt vector status glyph (`Done`, `Active`, `Waiting`, `Todo`, `Failed`).
pub fn paint_step_glyph(
    painter: &egui::Painter,
    center: Pos2,
    status: HistoryStepStatus,
    visuals: &HistoryVisuals,
    time_secs: f64,
) {
    let radius = 7.5;
    match status {
        HistoryStepStatus::Done => {
            painter.circle_filled(center, radius, visuals.ok_soft);
            let stroke = Stroke::new(1.6, visuals.ok);
            let p1 = Pos2::new(center.x - 3.2, center.y + 0.2);
            let p2 = Pos2::new(center.x - 0.8, center.y + 2.6);
            let p3 = Pos2::new(center.x + 3.4, center.y - 2.4);
            painter.line_segment([p1, p2], stroke);
            painter.line_segment([p2, p3], stroke);
        }
        HistoryStepStatus::Active => {
            painter.circle_filled(center, radius, visuals.accent_soft);
            let pulse = (0.5 + 0.5 * (time_secs * 4.0).cos()) as f32;
            let alpha = (110.0 + 145.0 * pulse).round().clamp(0.0, 255.0) as u8;
            let dot = Color32::from_rgba_unmultiplied(
                visuals.accent.r(),
                visuals.accent.g(),
                visuals.accent.b(),
                alpha,
            );
            painter.circle_filled(center, 3.2, dot);
        }
        HistoryStepStatus::Waiting => {
            painter.circle_stroke(center, 5.5, Stroke::new(2.0, visuals.hold));
        }
        HistoryStepStatus::Todo => {
            painter.circle_stroke(center, 5.8, Stroke::new(1.1, visuals.ink3));
        }
        HistoryStepStatus::Failed => {
            painter.circle_filled(center, radius, visuals.fail_soft);
            let stroke = Stroke::new(1.6, visuals.fail);
            let d = 2.7;
            painter.line_segment(
                [
                    Pos2::new(center.x - d, center.y - d),
                    Pos2::new(center.x + d, center.y + d),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x + d, center.y - d),
                    Pos2::new(center.x - d, center.y + d),
                ],
                stroke,
            );
        }
    }
}

/// Paints amber diagonal hatching for time spent waiting on a user confirmation
/// (matching Freefall's `Hatch` SwiftUI canvas).
pub fn paint_hatch_bar(painter: &egui::Painter, rect: Rect, hold_color: Color32) {
    if rect.width() <= 0.0 || rect.height() <= 0.0 {
        return;
    }
    let fill = Color32::from_rgba_unmultiplied(hold_color.r(), hold_color.g(), hold_color.b(), 64);
    painter.rect_filled(rect, CornerRadius::same(2), fill);

    let clipped = painter.with_clip_rect(rect);
    let stripe_stroke = Stroke::new(1.6, hold_color);
    let h = rect.height();
    let mut x = rect.left() - h;
    while x < rect.right() {
        clipped.line_segment(
            [Pos2::new(x, rect.bottom()), Pos2::new(x + h, rect.top())],
            stripe_stroke,
        );
        x += 4.0;
    }
}

fn paint_ok_mark(painter: &egui::Painter, center: Pos2, ok: bool, visuals: &HistoryVisuals) {
    if ok {
        let stroke = Stroke::new(1.7, visuals.ok);
        let p1 = Pos2::new(center.x - 3.6, center.y + 0.3);
        let p2 = Pos2::new(center.x - 1.0, center.y + 3.0);
        let p3 = Pos2::new(center.x + 3.8, center.y - 2.8);
        painter.line_segment([p1, p2], stroke);
        painter.line_segment([p2, p3], stroke);
    } else {
        let stroke = Stroke::new(1.7, visuals.fail);
        let d = 3.0;
        painter.line_segment(
            [
                Pos2::new(center.x - d, center.y - d),
                Pos2::new(center.x + d, center.y + d),
            ],
            stroke,
        );
        painter.line_segment(
            [
                Pos2::new(center.x + d, center.y - d),
                Pos2::new(center.x - d, center.y + d),
            ],
            stroke,
        );
    }
}

fn paint_horizontal_hairline(ui: &mut egui::Ui, color: Color32) {
    let width = ui.available_width().max(1.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 1.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::ZERO, color);
}

fn status_badge_fill(status: HistoryStepStatus, visuals: &HistoryVisuals) -> Color32 {
    match status {
        HistoryStepStatus::Done => visuals.ok_soft,
        HistoryStepStatus::Active => visuals.accent_soft,
        HistoryStepStatus::Waiting => Color32::from_rgba_unmultiplied(
            visuals.hold.r(),
            visuals.hold.g(),
            visuals.hold.b(),
            36,
        ),
        HistoryStepStatus::Failed => visuals.fail_soft,
        HistoryStepStatus::Todo => visuals.row_hover_bg,
    }
}

fn status_badge_ink(status: HistoryStepStatus, visuals: &HistoryVisuals) -> Color32 {
    match status {
        HistoryStepStatus::Done => visuals.ok,
        HistoryStepStatus::Active => visuals.accent_text,
        HistoryStepStatus::Waiting => visuals.hold,
        HistoryStepStatus::Failed => visuals.fail,
        HistoryStepStatus::Todo => visuals.ink2,
    }
}

fn studio_secondary_button<'a>(
    label: &'a str,
    visuals: &HistoryVisuals,
    ui: &egui::Ui,
) -> egui::Button<'a> {
    egui::Button::new(
        RichText::new(label)
            .font(ui_font_semibold(ui, 12.5))
            .color(visuals.ink),
    )
    .fill(visuals.notes_bg)
    .stroke(Stroke::new(1.0, visuals.hairline_strong))
    .corner_radius(CornerRadius::same(7))
}

fn studio_accent_button<'a>(
    label: &'a str,
    visuals: &HistoryVisuals,
    ui: &egui::Ui,
) -> egui::Button<'a> {
    egui::Button::new(
        RichText::new(label)
            .font(ui_font_semibold(ui, 12.5))
            .color(visuals.accent_text),
    )
    .fill(visuals.accent_soft)
    .stroke(Stroke::new(1.0, visuals.accent))
    .corner_radius(CornerRadius::same(7))
}

fn ui_font_semibold(ui: &egui::Ui, size: f32) -> FontId {
    if theme::active_fonts_ready(ui) {
        theme::font_semibold(size)
    } else {
        FontId::proportional(size)
    }
}

fn capitalize_first(input: &str) -> String {
    let mut chars = input.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
        None => String::new(),
    }
}

/// Parses `type <text>`, `type #<el> <text>`, or `type_el #<el> <text>`.
/// Returns `(normalized_prefix, payload)` unless already redacted (`[typed ...]`).
fn parse_type_command(line: &str) -> Option<(String, String)> {
    let trimmed = line.trim();
    let (cmd, rest) = trimmed.split_once(char::is_whitespace)?;
    let canonical_cmd = if cmd.eq_ignore_ascii_case("type") {
        "type"
    } else if cmd.eq_ignore_ascii_case("type_el") {
        "type_el"
    } else {
        return None;
    };
    let rest = rest.trim_start();
    if rest.is_empty() {
        return None;
    }

    let (prefix, payload_raw) = if let Some(after_hash) = rest.strip_prefix('#') {
        let (el_id, after_el) = after_hash.split_once(char::is_whitespace)?;
        if el_id.is_empty() || !el_id.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        (format!("{canonical_cmd} #{el_id}"), after_el.trim_start())
    } else if canonical_cmd == "type_el" {
        return None;
    } else {
        ("type".to_owned(), rest)
    };

    if payload_raw.is_empty() || payload_raw.starts_with("[typed ") {
        return None;
    }

    let payload = unescape_if_quoted(payload_raw);
    if payload.is_empty() {
        return None;
    }
    Some((prefix, payload))
}

fn unescape_if_quoted(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        let inner = &trimmed[1..trimmed.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('r') => out.push('\r'),
                    Some('"') => out.push('"'),
                    Some('\'') => out.push('\''),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(c);
            }
        }
        return out;
    }
    strip_matching_outer_quotes(trimmed).to_owned()
}

fn strip_matching_outer_quotes(raw: &str) -> &str {
    let mut chars = raw.chars();
    let Some(first) = chars.next() else {
        return raw;
    };
    let Some(last) = chars.next_back() else {
        return raw;
    };
    let opening = matches!(first, '"' | '\'' | '“' | '‘');
    let closing = matches!(last, '"' | '\'' | '”' | '’');
    if opening && closing {
        &raw[first.len_utf8()..raw.len() - last.len_utf8()]
    } else {
        raw
    }
}

fn local_day_number(unix_ms: i64, tz_offset_secs: i32) -> i64 {
    let local_secs = unix_ms.div_euclid(1000) + i64::from(tz_offset_secs);
    local_secs.div_euclid(86_400)
}

/// Converts days since 1970-01-01 to Gregorian `(year, month, day)` using Hinnant's algorithm.
fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{SpeechState, TurnLatencyMetrics};

    const DAY_MS: i64 = 86_400_000;
    // 2026-04-12 14:05:00 UTC -> 1_776_002_700_000 ms
    const SAMPLE_NOW_MS: i64 = 1_776_002_700_000;

    fn sample_step(id: &str, line: &str, text: &str, think_ms: f64, act_ms: f64) -> HistoryStep {
        HistoryStep {
            id: id.to_owned(),
            line: line.to_owned(),
            text: text.to_owned(),
            status: HistoryStepStatus::Done,
            ok: true,
            via: "uia".to_owned(),
            clocks: SixClocks {
                see_ms: Some(25.0),
                send_ms: Some(15.0),
                think_ms: Some(think_ms),
                act_ms: Some(act_ms),
                app_ms: Some(40.0),
                check_ms: Some(20.0),
                waited_ms: None,
            },
        }
    }

    fn sample_task(
        id: &str,
        title: &str,
        state: HistoryTaskState,
        started_unix_ms: i64,
        duration_ms: i64,
    ) -> HistoryTaskRecord {
        HistoryTaskRecord {
            id: id.to_owned(),
            run: Some(format!("sess-1/{id}")),
            title: title.to_owned(),
            state,
            started_unix_ms,
            ended_unix_ms: Some(started_unix_ms + duration_ms),
            mode: "dry-run".to_owned(),
            notes: vec!["Completed cleanly.".to_owned()],
            steps: vec![sample_step(
                "cmd-1",
                "click_el #4",
                "Clicked Send",
                420.0,
                180.0,
            )],
        }
    }

    #[test]
    fn filter_and_detail_task_follow_freefall_priority() {
        let tasks = vec![
            sample_task(
                "t-active",
                "Open Spotify and play jazz",
                HistoryTaskState::Active,
                SAMPLE_NOW_MS - 1_000,
                1_000,
            ),
            sample_task(
                "t-done",
                "Draft weekly status email",
                HistoryTaskState::Done,
                SAMPLE_NOW_MS - 60_000,
                3_200,
            ),
            sample_task(
                "t-older",
                "Open Spotify settings",
                HistoryTaskState::Stopped,
                SAMPLE_NOW_MS - 120_000,
                2_100,
            ),
        ];

        // Case-insensitive trimmed search
        let filtered = filter_tasks(&tasks, "  SPOTIFY  ");
        assert_eq!(filtered.len(), 2);
        assert_eq!(filtered[0].id, "t-active");
        assert_eq!(filtered[1].id, "t-older");

        // No explicit selection skips active task in favor of first non-active visible task
        let picked = detail_task(&tasks, "", None).expect("detail task");
        assert_eq!(picked.id, "t-done");

        // Explicit selection wins when visible
        let explicit = detail_task(&tasks, "", Some("t-active")).expect("explicit task");
        assert_eq!(explicit.id, "t-active");

        // Falls back to active if it's the only visible match
        let only_active = detail_task(&tasks, "jazz", Some("t-done")).expect("fallback active");
        assert_eq!(only_active.id, "t-active");

        // Empty when nothing matches
        assert!(detail_task(&tasks, "nonexistent", None).is_none());
    }

    #[test]
    fn groups_tasks_into_today_yesterday_and_earlier() {
        let tasks = [
            sample_task(
                "1",
                "Today task",
                HistoryTaskState::Done,
                SAMPLE_NOW_MS - 10_000,
                1_500,
            ),
            sample_task(
                "2",
                "Yesterday task",
                HistoryTaskState::Done,
                SAMPLE_NOW_MS - DAY_MS,
                2_000,
            ),
            sample_task(
                "3",
                "Older task",
                HistoryTaskState::Done,
                SAMPLE_NOW_MS - 5 * DAY_MS,
                4_000,
            ),
        ];
        let refs: Vec<&HistoryTaskRecord> = tasks.iter().collect();
        let groups = group_tasks_by_day(&refs, SAMPLE_NOW_MS, 0);

        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0].0, HistoryDayBucket::Today);
        assert_eq!(groups[0].1[0].id, "1");
        assert_eq!(groups[1].0, HistoryDayBucket::Yesterday);
        assert_eq!(groups[1].1[0].id, "2");
        assert_eq!(groups[2].0, HistoryDayBucket::Earlier);
        assert_eq!(groups[2].1[0].id, "3");
    }

    #[test]
    fn persisted_and_copy_log_redact_typed_secrets_and_disable_replay() {
        let mut task = sample_task(
            "secret-task",
            "type \"hunter2pass\"",
            HistoryTaskState::Done,
            SAMPLE_NOW_MS - 5_000,
            1_800,
        );
        task.notes = vec!["Confirmed typing hunter2pass into login box.".to_owned()];
        task.steps = vec![
            sample_step(
                "s1",
                "type #7 \"hunter2pass\"",
                "Typed \"hunter2pass\"",
                300.0,
                100.0,
            ),
            sample_step(
                "s2",
                "say \"I typed hunter2pass\"",
                "Said \"I typed hunter2pass\"",
                100.0,
                50.0,
            ),
        ];

        let persisted = task.persisted();
        assert_eq!(persisted.title, "type [typed 11 chars]");
        assert!(persisted.title_is_redacted());
        assert_eq!(persisted.steps[0].line, "type #7 [typed 11 chars]");
        assert_eq!(persisted.steps[0].text, "Typed 11 chars");
        assert_eq!(persisted.steps[1].line, "say \"I typed [typed 11 chars]\"");
        assert_eq!(
            persisted.notes[0],
            "Confirmed typing [typed 11 chars] into login box."
        );

        // Idempotent: persisting again must not re-redact [typed 11 chars]
        let persisted_twice = persisted.persisted();
        assert_eq!(persisted_twice, persisted);

        // Copy log carries only redacted lines + 2-decimal seconds
        let log = task.copy_log();
        assert!(!log.contains("hunter2pass"));
        assert_eq!(
            log,
            "type #7 [typed 11 chars]\t0.50 s\nsay \"I typed [typed 11 chars]\"\t0.25 s"
        );
    }

    #[test]
    fn retain_history_keeps_200_finished_plus_active_session_runs() {
        let mut tasks = Vec::new();
        // 2 live tasks in current session
        let mut active = sample_task(
            "live-1",
            "Running",
            HistoryTaskState::Active,
            SAMPLE_NOW_MS,
            0,
        );
        active.run = Some("cur/1".to_owned());
        let mut queued = sample_task(
            "live-2",
            "Queued",
            HistoryTaskState::Queued,
            SAMPLE_NOW_MS,
            0,
        );
        queued.run = Some("cur/2".to_owned());
        tasks.push(active);
        tasks.push(queued);

        // 210 finished tasks (including an orphaned active task from an older session)
        for i in 0..210 {
            let mut t = sample_task(
                &format!("old-{i}"),
                &format!("Task {i}"),
                if i == 0 {
                    HistoryTaskState::Active
                } else {
                    HistoryTaskState::Done
                },
                SAMPLE_NOW_MS - (i as i64) * 1_000,
                500,
            );
            t.run = Some(format!("stale/{i}"));
            tasks.push(t);
        }

        let retained = retain_history(tasks, Some("cur"));
        assert_eq!(retained.len(), MAX_RETAINED_HISTORY + 2);
        assert_eq!(retained[0].id, "live-1");
        assert_eq!(retained[1].id, "live-2");
    }

    #[test]
    fn duration_time_meta_and_civil_date_formatting() {
        assert_eq!(format_duration(0.0), "0.0 s");
        assert_eq!(format_duration(4.26), "4.3 s");
        assert_eq!(format_duration(27.4), "27 s");
        assert_eq!(format_duration(180.0), "3 min");
        assert_eq!(format_duration(7_200.0), "2 h");

        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_782), (2024, 2, 29));
        assert_eq!(format_short_time(SAMPLE_NOW_MS, 0), "2:05 PM");
        assert_eq!(format_day_label(SAMPLE_NOW_MS, SAMPLE_NOW_MS, 0), "Today");
        assert_eq!(
            format_day_label(SAMPLE_NOW_MS - DAY_MS, SAMPLE_NOW_MS, 0),
            "Yesterday"
        );
        assert_eq!(
            format_day_label(SAMPLE_NOW_MS - 3 * DAY_MS, SAMPLE_NOW_MS, 0),
            "9 Apr"
        );

        let mut task = sample_task(
            "m1",
            "Check mail",
            HistoryTaskState::Done,
            SAMPLE_NOW_MS,
            3_400,
        );
        task.steps[0].clocks.waited_ms = Some(1_200.0);
        let meta = format_task_meta(&task, SAMPLE_NOW_MS, 0);
        assert_eq!(
            meta,
            "Today 2:05 PM · Dry-run · 1 action · 3.4 s, 1.2 s of it waiting for you"
        );
    }

    #[test]
    fn session_turn_record_converts_cleanly_to_history_task() {
        let turn = SessionTurnRecord {
            transcript: "Open Calculator".to_owned(),
            action_summary: "launch calc.exe".to_owned(),
            path_summary: "Instant launch".to_owned(),
            commands_executed: 1,
            latency: TurnLatencyMetrics {
                stt_ms: 85.0,
                uia_ms: 22.0,
                wire_ms: 140.0,
                e2e_ms: 310.0,
                fast_path: true,
                engine_used: "moonshine".to_owned(),
            },
            spoken_reply: Some("Opening Calculator.".to_owned()),
            speech: SpeechState::Spoken,
            served_model: Some("local".to_owned()),
            attribution_line: "moonshine · Instant launch · 140 ms".to_owned(),
            id: 42,
        };

        let record = HistoryTaskRecord::from_session_turn(&turn, SAMPLE_NOW_MS, "background");
        assert_eq!(record.id, "turn-42");
        assert_eq!(record.title, "Open Calculator");
        assert_eq!(record.mode, "background");
        assert_eq!(record.notes.len(), 2);
        assert_eq!(record.steps.len(), 1);
        assert!((record.steps[0].total_ms() - 310.0).abs() < 0.01);
    }

    #[test]
    fn egui_renders_collapsed_and_expanded_drawer_without_panicking() {
        let ctx = egui::Context::default();
        theme::apply_studio_visuals(&ctx);

        let mut task_with_wait = sample_task(
            "t1",
            "Send invoice PDF",
            HistoryTaskState::Done,
            SAMPLE_NOW_MS - 30_000,
            4_500,
        );
        task_with_wait.steps[0].clocks.waited_ms = Some(1_400.0);
        task_with_wait.steps.push(HistoryStep {
            id: "cmd-2".to_owned(),
            line: "press Enter".to_owned(),
            text: "Pressed Enter".to_owned(),
            status: HistoryStepStatus::Failed,
            ok: false,
            via: "win32".to_owned(),
            clocks: SixClocks {
                think_ms: Some(180.0),
                act_ms: Some(60.0),
                ..SixClocks::default()
            },
        });
        let tasks = vec![
            task_with_wait,
            sample_task(
                "t2",
                "type [typed 8 chars]",
                HistoryTaskState::Stopped,
                SAMPLE_NOW_MS - DAY_MS,
                1_200,
            ),
        ];

        // 1. Render collapsed drawer
        let mut state = HistoryDrawerState::new();
        let mut collapsed_resp = HistoryDrawerResponse::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            collapsed_resp = show_history_drawer(ui, &mut state, &tasks, SAMPLE_NOW_MS);
        });
        out.textures_delta.clear();
        assert_eq!(collapsed_resp.visible_count, 2);
        assert_eq!(collapsed_resp.selected_task_id.as_deref(), Some("t1"));

        // 2. Render expanded full split-view drawer
        state.expanded = true;
        let mut expanded_resp = HistoryDrawerResponse::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            expanded_resp = show_history_drawer(ui, &mut state, &tasks, SAMPLE_NOW_MS);
        });
        out.textures_delta.clear();
        assert_eq!(expanded_resp.visible_count, 2);
        assert_eq!(expanded_resp.selected_task_id.as_deref(), Some("t1"));
        assert_eq!(state.selection.as_deref(), Some("t1"));

        // 3. Render empty search state
        state.query = "definitely-not-found".to_owned();
        let mut empty_resp = HistoryDrawerResponse::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            empty_resp = show_history_split_view(ui, &mut state, &tasks, SAMPLE_NOW_MS);
        });
        out.textures_delta.clear();
        assert_eq!(empty_resp.visible_count, 0);
        assert!(empty_resp.selected_task_id.is_none());
    }

    #[test]
    fn json_roundtrip_preserves_freefall_state_and_clock_fields() {
        let task = sample_task(
            "rt-1",
            "Open Notes",
            HistoryTaskState::Interrupted,
            SAMPLE_NOW_MS,
            950,
        );
        let json = serde_json::to_string(&task).expect("serialize");
        assert!(json.contains("\"interrupted\""));
        let decoded: HistoryTaskRecord = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded, task);
        assert_eq!(
            decoded.history_status(),
            (HistoryStepStatus::Failed, "Interrupted")
        );
    }
}
