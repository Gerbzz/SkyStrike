//! Freefall menu-bar PopoverView rewritten cleanly in pure Rust `egui` 2024.
//!
//! Clean-room port of `freefall/app/Sources/FreefallApp/PopoverView.swift` (with its
//! directly referenced helpers from `Components.swift`, `AppState.swift`, and
//! `DiagnosticReport.swift`):
//! - Fixed `360 pt` menu-bar popover with pre-placement preferred-size calculation
//!   (`compute_preferred_size` / `PopoverViewState::preferred_size`) so the box grows
//!   naturally until the screen limit (`maximum_height`), scrolls only the activity
//!   region (`Answer` / `Now` / `Recent`) while keeping controls and footer pinned,
//!   and shrinks back when a long task ends (#854, #1007).
//! - Default keyboard focus on the Ask field on appear so typing never falls through
//!   to buttons or the Settings gear.
//! - Complete section parity: header (`DropMark`, brand, live status dot, Settings gear),
//!   `brainProblem` (spinner vs warning + Retry), `sending` stream indicator + remote brain
//!   note, `modelOffer` readiness card (with one-shot ChatGPT plan check on appear),
//!   `askField` (mic toggle + single-line ask input), `talkHint` (keycap + instant command
//!   tooltip), `shortcutNotice` (dismissable moved note vs conflict Change action),
//!   `updateNotice` (`Download…` / `Later`), `liveToggle` (with persistent error subtitle),
//!   `ModeSegments` (`Dry-run | Background | Drive | Guide` with Drive consent gate & Demo
//!   model override), `answerCard` (`Answer` vs `What happened`, `Copy`, `Insert` /
//!   `Copy a report`), `now` active task timeline (vertical spine, 16 pt animated step
//!   glyphs, `0:00` elapsed clock, waiting countdown, Stop capsule), `recent` feed
//!   (middle-truncated titles, compact duration, relative `m` / `h` / weekday `ago`),
//!   and `footer` (`History`, `Settings`, `Quit`).

use std::time::Duration;

use egui::{
    Align, Align2, Color32, CornerRadius, Id, Key, Layout, Margin, Order, Pos2, Rect, RichText,
    ScrollArea, Sense, Shadow, Shape, Stroke, StrokeKind, Ui, Vec2,
};
use serde::{Deserialize, Serialize};
use skystrike_core::AgentMode;

use crate::theme::{Palette, font_body, font_mono, font_semibold, palette};

// ---------------------------------------------------------------------------
// Layout Metrics & Copy Constants (mirrors PopoverView.swift + Theme.swift)
// ---------------------------------------------------------------------------

/// Fixed logical width of the Freefall menu-bar popover (`PopoverView.body`).
pub const POPOVER_WIDTH: f32 = 360.0;

/// Standard horizontal margin applied to popover sections (`14 pt`).
pub const POPOVER_HORIZONTAL_PADDING: f32 = 14.0;

/// Outer corner radius of the popover surface (`Theme.Radius.popover`).
pub const POPOVER_RADIUS: u8 = 14;

/// Corner radius of sunken cards (`modelOffer`, `answerCard`, `now`).
pub const CARD_RADIUS: u8 = 10;

/// Corner radius of the Ask input capsule (`Theme.Radius.field`).
pub const FIELD_RADIUS: u8 = 8;

/// Corner radius of primary and secondary buttons (`Theme.Radius.button`).
pub const BUTTON_RADIUS: u8 = 7;

/// Corner radius of the selected segment inside `ModeSegments` (`Theme.Radius.segment`).
pub const SEGMENT_RADIUS: u8 = 7;

/// Corner radius of the `ModeSegments` sunken track.
pub const SEGMENT_TRACK_RADIUS: u8 = 9;

/// Corner radius of inline shortcut keycaps (`Keycap`).
pub const KEYCAP_RADIUS: u8 = 5;

/// Fixed height of the Ask field container (`40 pt`).
pub const ASK_FIELD_HEIGHT: f32 = 40.0;

/// Diameter of the circular microphone button inside `askField` (`28 pt`).
pub const MIC_BUTTON_SIZE: f32 = 28.0;

/// Hit target size of the header Settings gear button (`24 pt`).
pub const GEAR_BUTTON_SIZE: f32 = 24.0;

/// Size of the header brand `DropMark` (`16 pt`).
pub const DROP_MARK_SIZE: f32 = 16.0;

/// Size of each `StepGlyph` circle (`16 pt`).
pub const STEP_GLYPH_SIZE: f32 = 16.0;

/// Fixed height of each row in the active `Now` step timeline (`24 pt`).
pub const STEP_ROW_HEIGHT: f32 = 24.0;

/// Fixed height of each row in the `Recent` feed (`26 pt`).
pub const RECENT_ROW_HEIGHT: f32 = 26.0;

/// Height of the `Stop` capsule inside the `Now` header (`22 pt`).
pub const STOP_BUTTON_HEIGHT: f32 = 22.0;

/// Maximum number of recent completed tasks displayed in the popover (`AppState.recent`).
pub const RECENT_VISIBLE_LIMIT: usize = 3;

/// Maximum lines shown inside the popover `answerCard` (`lineLimit(6)`).
pub const ANSWER_CARD_MAX_LINES: usize = 6;

/// Periodic refresh cadence for the active `Now` task timeline (`0.25 s`).
pub const TIMELINE_TICK_SECS: f64 = 0.25;

/// Built-in instant command examples matching `Freefall.instantExamples`.
pub const INSTANT_EXAMPLES: &[&str] =
    &["scroll down", "next tab", "zoom in", "open Safari", "again"];

/// Tooltip prefix shown on the `"Instant: “scroll down”"` hint.
pub const INSTANT_HELP_PREFIX: &str = "Instant commands need no model: ";

/// Mode description override when the scripted Demo provider is active outside Guide mode.
pub const DEMO_MODE_NOTE: &str =
    "The Demo model always runs as a dry run (or Guide): it plans and clicks nothing.";

/// Tooltip shown on the `Insert` button of a non-problem `answerCard`.
pub const INSERT_ANSWER_HELP: &str =
    "Types the answer into the field you were in, through the safety checks, in the current mode.";

/// Tooltip shown on `"Copy a report"` (`DiagnosticReport.contents`).
pub const DIAGNOSTIC_REPORT_HELP: &str = "Copies the app and OS versions, mode, model name, \
    which permissions are on, whether a key is saved, the last task's state, and error lines from \
    the brain logs, for a GitHub issue. No keys, no request text and nothing seen on screen.";

/// Tooltip shown on the disabled `Drive` segment before Drive consent is enabled.
pub const DRIVE_DISABLED_HELP: &str = "Turn on Allow Drive mode in Settings first";

/// Default subtitle under the `Live` toggle when Live is active with no custom detail.
pub const DEFAULT_LIVE_ON_SUBTITLE: &str = "Listening and watching";

/// Default subtitle under the `Live` toggle when Live is off with no error.
pub const DEFAULT_LIVE_OFF_SUBTITLE: &str = "Talk while it watches and acts";

/// Placeholder line shown in `Recent` when no completed tasks exist yet.
pub const EMPTY_RECENT_TEXT: &str = "Nothing yet. Ask for something above.";

// ---------------------------------------------------------------------------
// Palette & Accessibility Tokens (mirrors Theme.Palette + Theme.Accessibility)
// ---------------------------------------------------------------------------

/// Accessibility flags honored by the popover (`Theme.Accessibility` + `Theme.Motion`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PopoverAccessibility {
    /// Forces opaque `surface` fill (`opacity = 1.0`) instead of translucent material.
    pub reduce_transparency: bool,
    /// Strengthens borders and hairline separators for higher legibility.
    pub increase_contrast: bool,
    /// Disables pulsing step dot animation (`alpha = 1.0`).
    pub reduce_motion: bool,
}

/// Resolved color palette for [`show_popover`], harmonized with [`crate::theme::Palette`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PopoverPalette {
    pub surface: Color32,
    pub surface_sunken: Color32,
    pub hairline: Color32,
    pub hairline_strong: Color32,
    pub ink: Color32,
    pub ink2: Color32,
    pub ink3: Color32,
    pub canopy: Color32,
    pub canopy_hi: Color32,
    pub canopy_deep: Color32,
    pub canopy_soft: Color32,
    pub sky: Color32,
    pub hold: Color32,
    pub cutaway: Color32,
    pub landed: Color32,
    pub on_canopy: Color32,
    pub shadow: Color32,
}

impl PopoverPalette {
    /// Resolves dark or light popover tokens from `crate::theme::Palette` and accessibility flags.
    pub fn resolve(dark: bool, a11y: PopoverAccessibility) -> Self {
        let p: &Palette = palette::for_dark(dark);
        let solid = a11y.reduce_transparency || a11y.increase_contrast;
        if dark {
            Self {
                surface: if solid {
                    Color32::from_rgb(0x13, 0x17, 0x22)
                } else {
                    Color32::from_rgba_unmultiplied(0x13, 0x17, 0x22, 236)
                },
                surface_sunken: if solid {
                    Color32::from_rgb(0x0D, 0x10, 0x17)
                } else {
                    Color32::from_rgba_unmultiplied(0x0D, 0x10, 0x17, 244)
                },
                hairline: if a11y.increase_contrast {
                    Color32::from_rgba_unmultiplied(0xF3, 0xF5, 0xF8, 84)
                } else {
                    Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 23)
                },
                hairline_strong: if a11y.increase_contrast {
                    Color32::from_rgba_unmultiplied(0xF3, 0xF5, 0xF8, 128)
                } else {
                    Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 41)
                },
                ink: p.text,
                ink2: p.text_secondary,
                ink3: p.weak_text,
                canopy: p.accent,
                canopy_hi: Color32::from_rgb(0xFF, 0x8F, 0x47),
                canopy_deep: Color32::from_rgb(0xC2, 0x41, 0x0C),
                canopy_soft: with_alpha(p.accent, 41),
                sky: p.sky_accent,
                hold: p.warn_text,
                cutaway: p.error_text,
                landed: p.ok_dot,
                on_canopy: Color32::WHITE,
                shadow: Color32::from_rgba_unmultiplied(0x00, 0x00, 0x00, 120),
            }
        } else {
            Self {
                surface: if solid {
                    Color32::WHITE
                } else {
                    Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 240)
                },
                surface_sunken: Color32::from_rgb(0xF2, 0xF3, 0xF5),
                hairline: if a11y.increase_contrast {
                    Color32::from_rgba_unmultiplied(0x15, 0x17, 0x1C, 90)
                } else {
                    Color32::from_rgba_unmultiplied(0x15, 0x17, 0x1C, 26)
                },
                hairline_strong: if a11y.increase_contrast {
                    Color32::from_rgba_unmultiplied(0x15, 0x17, 0x1C, 128)
                } else {
                    Color32::from_rgba_unmultiplied(0x15, 0x17, 0x1C, 41)
                },
                ink: p.text,
                ink2: p.text_secondary,
                ink3: p.weak_text,
                canopy: p.accent,
                canopy_hi: Color32::from_rgb(0xEA, 0x58, 0x0C),
                canopy_deep: Color32::from_rgb(0x9A, 0x34, 0x12),
                canopy_soft: with_alpha(p.accent, 31),
                sky: p.sky_accent,
                hold: p.warn_text,
                cutaway: p.error_text,
                landed: p.ok_dot,
                on_canopy: Color32::WHITE,
                shadow: Color32::from_rgba_unmultiplied(0x00, 0x00, 0x00, 46),
            }
        }
    }

    /// Surface alpha scalar honoring `reduce_transparency` (`1.0` when reduced, else translucent).
    pub fn surface_alpha(&self) -> f32 {
        f32::from(self.surface.a()) / 255.0
    }
}

// ---------------------------------------------------------------------------
// State Models (mirrors AppState, MenuBarActivity, ModelChoice.Offer, Step, TaskRecord)
// ---------------------------------------------------------------------------

/// Brain connection lifecycle matching `ConnectionStatus` in `AppState.swift`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PopoverConnectionStatus {
    #[default]
    Off,
    Connecting,
    Connected,
    Unreachable(String),
}

impl PopoverConnectionStatus {
    pub const fn is_connected(&self) -> bool {
        matches!(self, Self::Connected)
    }

    pub const fn is_unreachable(&self) -> bool {
        matches!(self, Self::Unreachable(_))
    }
}

/// Companion activity state matching `BuddyState` in `Theme.swift`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PopoverBuddyActivity {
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

impl PopoverBuddyActivity {
    /// Human-readable label shown in the status pill (`BuddyState.word`).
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

    /// Indicator dot color for this activity state (`BuddyState.dot`).
    pub const fn dot_color(self, pal: &PopoverPalette) -> Color32 {
        match self {
            Self::Waiting | Self::Paused => pal.hold,
            Self::Error => pal.cutaway,
            Self::Done => pal.landed,
            Self::Idle | Self::Listening | Self::Thinking | Self::Working => pal.canopy,
        }
    }
}

/// Reconciles protocol `Listening` state with whether the client microphone is actually open
/// (`MenuBarActivity` in `AppState.swift`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MenuBarActivity {
    pub label: PopoverBuddyActivity,
    pub microphone_open: bool,
}

impl MenuBarActivity {
    /// The label shown in the popover header while connected.
    pub const fn display_label(self) -> PopoverBuddyActivity {
        match self.label {
            PopoverBuddyActivity::Idle | PopoverBuddyActivity::Listening => {
                if self.microphone_open {
                    PopoverBuddyActivity::Listening
                } else {
                    PopoverBuddyActivity::Idle
                }
            }
            other => other,
        }
    }

    /// Whether the companion is actively listening or running a task.
    pub const fn is_active(self) -> bool {
        self.microphone_open
            || matches!(
                self.label,
                PopoverBuddyActivity::Thinking
                    | PopoverBuddyActivity::Working
                    | PopoverBuddyActivity::Waiting
            )
    }
}

/// Readiness state of the optional ChatGPT/Codex CLI sign-in check (`ChatGPTPlan.SignIn`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatGptSignInState {
    #[default]
    Unchecked,
    SignedIn,
    Missing,
    NotInstalled,
}

/// One-click offer shown when the selected model cannot do real work (`ModelChoice.Offer`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PopoverModelOffer {
    /// Provider to switch to immediately, or `None` when the user must open Settings > Models.
    pub provider: Option<String>,
    /// Primary CTA button label (e.g. `"Use my ChatGPT plan"`, `"Use OpenAI"`, `"Pick a real model"`).
    pub title: String,
    /// Plain-English explanation displayed above the CTA button(s).
    pub note: String,
}

/// Push-to-talk shortcut rendered in the ask tooltip, `Keycap`, and accessibility label.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TalkShortcutDisplay {
    /// Short glyph or keycap display (e.g. `"Ctrl+Shift+Space"` or `"Right Alt"`).
    pub display: String,
    /// Spoken words for screen readers (e.g. `"Control Shift Space"`).
    pub words: String,
}

impl Default for TalkShortcutDisplay {
    fn default() -> Self {
        Self {
            display: "Ctrl+Shift+Space".to_owned(),
            words: "Control Shift Space".to_owned(),
        }
    }
}

impl TalkShortcutDisplay {
    pub fn new(display: impl Into<String>, words: impl Into<String>) -> Self {
        Self {
            display: display.into(),
            words: words.into(),
        }
    }

    /// Tooltip string shown on the microphone button (`"Talk: hold <display>"`).
    pub fn talk_help(&self) -> String {
        format!("Talk: hold {}", self.display)
    }

    /// Combined accessibility label for the `talkHint` row.
    pub fn accessibility_label(&self) -> String {
        format!("Talk shortcut: hold {}, from any app", self.words)
    }
}

/// Status of an individual step in the `Now` timeline or glyph in `Recent` (`Step.Status`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PopoverStepStatus {
    Done,
    Active,
    Waiting,
    #[default]
    Todo,
    Failed,
}

impl PopoverStepStatus {
    /// Raw string value matching Swift `Step.Status.rawValue`.
    pub const fn raw_value(self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Active => "active",
            Self::Waiting => "waiting",
            Self::Todo => "todo",
            Self::Failed => "failed",
        }
    }
}

/// One step inside the active `Now` task (`Step` in `AppState.swift`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PopoverStep {
    pub id: String,
    pub text: String,
    pub status: PopoverStepStatus,
    pub total_ms: f64,
}

impl PopoverStep {
    pub fn new(
        id: impl Into<String>,
        text: impl Into<String>,
        status: PopoverStepStatus,
        total_ms: f64,
    ) -> Self {
        Self {
            id: id.into(),
            text: text.into(),
            status,
            total_ms,
        }
    }

    /// Accessibility value matching `PopoverView.stepRow` (`"<status>, <secs:.1> seconds"`).
    pub fn accessibility_value(&self) -> String {
        let secs = if self.total_ms.is_finite() && self.total_ms > 0.0 {
            self.total_ms / 1000.0
        } else {
            0.0
        };
        format!("{}, {:.1} seconds", self.status.raw_value(), secs)
    }
}

/// Lifecycle state of a `PopoverTaskRecord` (`TaskRecord.state` in `AppState.swift`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PopoverTaskState {
    Active,
    Queued,
    #[default]
    Done,
    Stopped,
    Interrupted,
    Unknown(String),
}

impl PopoverTaskState {
    /// Maps a task state to its `Recent` glyph and accessibility label (`TaskRecord.historyStatus`).
    pub fn history_status(&self) -> (PopoverStepStatus, &'static str) {
        match self {
            Self::Active => (PopoverStepStatus::Active, "In progress"),
            Self::Queued => (PopoverStepStatus::Todo, "Queued"),
            Self::Done => (PopoverStepStatus::Done, "Completed"),
            Self::Stopped => (PopoverStepStatus::Failed, "Stopped"),
            Self::Interrupted => (PopoverStepStatus::Failed, "Interrupted"),
            Self::Unknown(_) => (PopoverStepStatus::Todo, "Unknown status"),
        }
    }
}

/// Active or completed task displayed in `Now` or `Recent` (`TaskRecord` in `AppState.swift`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PopoverTaskRecord {
    pub id: String,
    pub title: String,
    pub state: PopoverTaskState,
    /// Unix epoch timestamp (seconds) when the task began.
    pub started_unix_secs: f64,
    /// Unix epoch timestamp (seconds) when the task finished, or `None` while active.
    pub ended_unix_secs: Option<f64>,
    pub steps: Vec<PopoverStep>,
}

impl PopoverTaskRecord {
    /// Elapsed wall-clock duration in seconds (`(ended ?? now) - started`, clamped `>= 0.0`).
    pub fn duration(&self, now_unix_secs: f64) -> f64 {
        let end = self.ended_unix_secs.unwrap_or(now_unix_secs);
        let delta = end - self.started_unix_secs;
        if delta.is_finite() && delta > 0.0 {
            delta
        } else {
            0.0
        }
    }

    /// Returns `(glyph_status, accessible_label)` for the `Recent` row.
    pub fn history_status(&self) -> (PopoverStepStatus, &'static str) {
        self.state.history_status()
    }
}

/// Resolved subtitle variant for the `Live` toggle row (`PopoverView.liveToggle`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveSubtitle<'a> {
    /// Persistent failure reason shown in `cutaway` red while Live is switched off.
    Error(&'a str),
    /// Active session detail (or `"Listening and watching"`).
    Active(&'a str),
    /// Idle explanation (`"Talk while it watches and acts"`).
    Idle(&'a str),
}

/// Complete domain state consumed by [`show_popover`] (mirrors `AppState` bindings in `PopoverView.swift`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PopoverState {
    /// Brand title shown in the header and ask placeholder (defaults to `"Freefall"`).
    pub brand_name: String,
    pub status: PopoverConnectionStatus,
    pub activity_label: PopoverBuddyActivity,
    pub brain_note: Option<String>,
    pub sending_text: String,
    pub connected_remote_note: Option<String>,
    pub model_offer: Option<PopoverModelOffer>,
    pub chatgpt_sign_in: ChatGptSignInState,
    pub draft: String,
    pub listening: bool,
    pub talk_shortcut: TalkShortcutDisplay,
    pub instant_examples: Vec<String>,
    pub talk_moved_note: Option<String>,
    pub shortcut_note: Option<String>,
    pub update_note: Option<String>,
    pub live: bool,
    pub live_detail: Option<String>,
    pub live_error: Option<String>,
    pub mode: AgentMode,
    pub drive_consent: bool,
    /// True when the active provider is scripted (e.g. Demo model), forcing the Demo mode note
    /// whenever `mode != AgentMode::Guide`.
    pub provider_scripted: bool,
    pub answer: Option<String>,
    pub answer_is_problem: bool,
    pub answer_note: Option<String>,
    pub diagnostic_report_help: String,
    /// Confirmation countdown seconds displayed on `Waiting` steps (`"in {countdown} s"`).
    pub countdown_secs: u32,
    pub current: Option<PopoverTaskRecord>,
    pub recent: Vec<PopoverTaskRecord>,
    pub accessibility: PopoverAccessibility,
}

impl Default for PopoverState {
    fn default() -> Self {
        Self {
            brand_name: "Freefall".to_owned(),
            status: PopoverConnectionStatus::Off,
            activity_label: PopoverBuddyActivity::Idle,
            brain_note: None,
            sending_text: String::new(),
            connected_remote_note: None,
            model_offer: None,
            chatgpt_sign_in: ChatGptSignInState::Unchecked,
            draft: String::new(),
            listening: false,
            talk_shortcut: TalkShortcutDisplay::default(),
            instant_examples: INSTANT_EXAMPLES.iter().map(|s| (*s).to_owned()).collect(),
            talk_moved_note: None,
            shortcut_note: None,
            update_note: None,
            live: false,
            live_detail: None,
            live_error: None,
            mode: AgentMode::Background,
            drive_consent: false,
            provider_scripted: false,
            answer: None,
            answer_is_problem: false,
            answer_note: None,
            diagnostic_report_help: DIAGNOSTIC_REPORT_HELP.to_owned(),
            countdown_secs: 3,
            current: None,
            recent: Vec::new(),
            accessibility: PopoverAccessibility::default(),
        }
    }
}

impl PopoverState {
    /// Computes [`MenuBarActivity`] matching `AppState.menuBarActivity`.
    pub fn menu_bar_activity(&self) -> MenuBarActivity {
        MenuBarActivity {
            label: if self.status.is_connected() {
                self.activity_label
            } else {
                PopoverBuddyActivity::Idle
            },
            microphone_open: self.listening || self.live,
        }
    }

    /// Computes header status text and dot color (`PopoverView.statusText`).
    pub fn status_text(&self, pal: &PopoverPalette) -> (&'static str, Color32) {
        match &self.status {
            PopoverConnectionStatus::Off => ("Not connected", pal.ink3),
            PopoverConnectionStatus::Connecting => ("Connecting", pal.hold),
            PopoverConnectionStatus::Unreachable(_) => ("Not reachable", pal.cutaway),
            PopoverConnectionStatus::Connected => {
                let s = self.menu_bar_activity().display_label();
                if s == PopoverBuddyActivity::Idle {
                    ("Ready", pal.landed)
                } else {
                    (s.word(), s.dot_color(pal))
                }
            }
        }
    }

    /// Whether the `brainProblem` banner is shown (`brainNote != nil && status != .connected`).
    pub fn shows_brain_problem(&self) -> bool {
        self.brain_note.is_some() && !self.status.is_connected()
    }

    /// Whether the `sending` stream banner is shown (`status == .connected`).
    pub fn shows_sending(&self) -> bool {
        self.status.is_connected()
    }

    /// Active shortcut notice under `talkHint`: `talk_moved_note` takes precedence over
    /// `shortcut_note`, and only `talk_moved_note` is dismissable (`"OK"` vs `"Change"`).
    pub fn active_shortcut_notice(&self) -> Option<(&str, bool)> {
        if let Some(note) = self.talk_moved_note.as_deref() {
            Some((note, true))
        } else {
            self.shortcut_note.as_deref().map(|note| (note, false))
        }
    }

    /// Subtitle displayed beneath `"Live"` (`PopoverView.liveToggle`).
    pub fn live_subtitle(&self) -> LiveSubtitle<'_> {
        if !self.live {
            if let Some(err) = self.live_error.as_deref() {
                return LiveSubtitle::Error(err);
            }
            return LiveSubtitle::Idle(DEFAULT_LIVE_OFF_SUBTITLE);
        }
        LiveSubtitle::Active(
            self.live_detail
                .as_deref()
                .unwrap_or(DEFAULT_LIVE_ON_SUBTITLE),
        )
    }

    /// Plain-English mode description shown beneath `ModeSegments` (`PopoverView.mode`).
    pub const fn mode_description(&self) -> &'static str {
        if self.provider_scripted && !matches!(self.mode, AgentMode::Guide) {
            DEMO_MODE_NOTE
        } else {
            mode_note(self.mode)
        }
    }

    /// Placeholder text inside the Ask input (`"Ask <brand> to do something"`).
    pub fn ask_placeholder(&self) -> String {
        format!("Ask {} to do something", self.brand_name)
    }

    /// Up to [`RECENT_VISIBLE_LIMIT`] recent items displayed in the popover `Recent` section.
    pub fn recent_items(&self) -> &[PopoverTaskRecord] {
        let end = self.recent.len().min(RECENT_VISIBLE_LIMIT);
        &self.recent[..end]
    }

    /// Attempts to switch to `mode`, refusing `Drive` when `drive_consent` is false.
    pub fn try_set_mode(&mut self, mode: AgentMode) -> bool {
        if matches!(mode, AgentMode::Drive) && !self.drive_consent {
            return false;
        }
        self.mode = mode;
        true
    }
}

// ---------------------------------------------------------------------------
// View-Local State, Sizing Plan & Actions (mirrors @ViewState, @FocusState, makeController)
// ---------------------------------------------------------------------------

/// Measured and clamped popover size before window/popover placement (`makeController()`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PopoverSizePlan {
    /// Final popover bounding size (`width == POPOVER_WIDTH`, `height <= maximum_height`).
    pub size: Vec2,
    /// Height allocated to the activity section (scrolled when `scrolls == true`).
    pub activity_viewport_height: f32,
    /// True when the activity region overflows the remaining space inside `maximum_height`.
    pub scrolls: bool,
}

/// Computes the popover's preferred size and activity scroll height (`#854`, `#1007`).
///
/// - Width is always [`POPOVER_WIDTH`] (`360 pt`).
/// - When `maximum_height` is `None` (previews / screenshots), the popover grows to its full
///   natural height (`chrome_height + activity_height`) without scrolling.
/// - When `maximum_height` is `Some(limit)`, the popover grows naturally while
///   `chrome_height + activity_height <= limit`, then clamps at `limit` so only `activity`
///   scrolls while header, controls, and footer remain fixed on screen.
pub fn compute_preferred_size(
    chrome_height: f32,
    activity_height: f32,
    maximum_height: Option<f32>,
) -> PopoverSizePlan {
    let chrome = if chrome_height.is_finite() && chrome_height > 0.0 {
        chrome_height
    } else {
        0.0
    };
    let activity = if activity_height.is_finite() && activity_height > 0.0 {
        activity_height
    } else {
        0.0
    };
    let natural = chrome + activity;

    match maximum_height {
        Some(limit) if limit.is_finite() && limit > 0.0 => {
            if natural > limit {
                let viewport = (limit - chrome).max(0.0);
                PopoverSizePlan {
                    size: Vec2::new(POPOVER_WIDTH, limit),
                    activity_viewport_height: viewport,
                    scrolls: true,
                }
            } else {
                PopoverSizePlan {
                    size: Vec2::new(POPOVER_WIDTH, natural),
                    activity_viewport_height: activity,
                    scrolls: false,
                }
            }
        }
        _ => PopoverSizePlan {
            size: Vec2::new(POPOVER_WIDTH, natural),
            activity_viewport_height: activity,
            scrolls: false,
        },
    }
}

/// View-local layout and focus state preserved across frames (`@ViewState` / `@FocusState`).
#[derive(Debug, Clone, PartialEq)]
pub struct PopoverViewState {
    /// Tallest the box may be on the screen it opens on (`CommandBox.maxHeight`); `None` for
    /// previews and screenshot renders.
    pub maximum_height: Option<f32>,
    /// Measured natural height of the scrollable `activity` stack (`@ViewState activityHeight`).
    pub activity_height: f32,
    /// Measured height of non-scrolling chrome (header, banners, ask, mode, dividers, footer).
    pub chrome_height: f32,
    /// Whether the Ask input currently holds keyboard focus (`@FocusState askFocused`).
    pub ask_focused: bool,
    /// Requests Ask field focus on the next frame (`.defaultFocus` + `.onAppear`).
    pub focus_ask_pending: bool,
    /// Tracks whether the one-shot `CheckChatGptPlan` trigger fired for the current model offer.
    pub offer_check_dispatched: bool,
    /// Local timezone offset from UTC in seconds (for weekday formatting in [`format_ago`]).
    pub tz_offset_secs: i32,
}

impl Default for PopoverViewState {
    fn default() -> Self {
        Self::new(None)
    }
}

impl PopoverViewState {
    /// Creates view state for a popover with an optional screen height cap.
    pub fn new(maximum_height: Option<f32>) -> Self {
        Self {
            maximum_height,
            activity_height: 0.0,
            chrome_height: 0.0,
            ask_focused: false,
            focus_ask_pending: true,
            offer_check_dispatched: false,
            tz_offset_secs: 0,
        }
    }

    /// Call whenever the popover opens/re-appears: focuses the Ask field and re-arms the
    /// model-offer `.onAppear` ChatGPT plan check.
    pub fn on_appear(&mut self) {
        self.focus_ask_pending = true;
        self.offer_check_dispatched = false;
    }

    /// Preferred content size and scroll plan derived from the latest measured heights.
    pub fn preferred_size(&self) -> PopoverSizePlan {
        compute_preferred_size(
            self.chrome_height,
            self.activity_height,
            self.maximum_height,
        )
    }
}

/// User and lifecycle intents emitted by [`show_popover`] during a frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PopoverAction {
    /// `"Retry"` on `brainProblem` (`state.connect()`).
    Connect,
    /// Primary CTA button on `modelOffer` (`state.acceptModelOffer()`; falls back to Settings if
    /// `provider` is `None` or the host rejects).
    AcceptModelOffer { provider: Option<String> },
    /// One-shot `.onAppear` hook when `modelOffer` shows while `chatgpt_sign_in == Unchecked`.
    CheckChatGptPlan,
    /// Header gear, `modelOffer` `"Other models"`, `shortcutNotice` `"Change"`, or footer `"Settings"`.
    OpenSettings,
    /// `recent` `"See all"` or footer `"History"`.
    OpenHistory,
    /// Mic button clicked while idle (`state.startListening()`).
    StartListening,
    /// Mic button clicked while listening (`state.stopListening()`).
    StopListening,
    /// Ask field submitted via Enter (`state.ask(draft)`).
    Ask(String),
    /// `"OK"` clicked on a dismissable `talk_moved_note`.
    DismissTalkMovedNote,
    /// `"Download…"` clicked on `updateNotice` (`state.openUpdate()`).
    OpenUpdate,
    /// `"Later"` clicked on `updateNotice` (`state.updateNote = nil`).
    DismissUpdateNote,
    /// `Live` toggle switched (`state.setLive(on)`).
    SetLive(bool),
    /// Mode segment selected (`state.mode = mode`).
    SetMode(AgentMode),
    /// `"Dismiss"` clicked on `answerCard` (`state.answer = nil`).
    DismissAnswer,
    /// `"Copy"` clicked on `answerCard` (`state.copyAnswer()`).
    CopyAnswer,
    /// `"Insert"` clicked on a non-problem `answerCard` (`state.insertAnswer()`).
    InsertAnswer,
    /// `"Copy a report"` clicked on a problem `answerCard` (`state.copyReport()`).
    CopyReport,
    /// `"Stop"` clicked on the active `Now` task (`state.stop()`).
    StopTask,
    /// `"Quit"` clicked in the footer (`NSApp.terminate(nil)`).
    QuitApp,
}

/// Frame output returned by [`show_popover`] and [`show_floating_popover`].
#[derive(Debug, Clone, PartialEq)]
pub struct PopoverResponse {
    pub actions: Vec<PopoverAction>,
    pub rect: Rect,
    pub size_plan: PopoverSizePlan,
    pub ask_focused: bool,
}

// ---------------------------------------------------------------------------
// Pure Formatting & Helper Functions (exact parity with PopoverView + Components)
// ---------------------------------------------------------------------------

/// Short title for each [`AgentMode`] segment (`InputMode.title` in `Components.swift`).
pub const fn mode_title(mode: AgentMode) -> &'static str {
    match mode {
        AgentMode::DryRun => "Dry-run",
        AgentMode::Background => "Background",
        AgentMode::Drive => "Drive",
        AgentMode::Guide => "Guide",
    }
}

/// Plain-English explanation for each [`AgentMode`] (`InputMode.note` in `Components.swift`).
pub const fn mode_note(mode: AgentMode) -> &'static str {
    match mode {
        AgentMode::DryRun => "Shows what it would do. Nothing is clicked.",
        AgentMode::Background => {
            "Acts in your apps while you keep working. Your pointer stays put."
        }
        AgentMode::Drive => "Uses your real mouse and keyboard. Move to take over.",
        AgentMode::Guide => "Explains, points and draws. You do the clicking; it never acts.",
    }
}

/// Canonical segment order matching `InputMode.allCases`.
pub const MODE_SEGMENTS_ORDER: [AgentMode; 4] = [
    AgentMode::DryRun,
    AgentMode::Background,
    AgentMode::Drive,
    AgentMode::Guide,
];

/// Tooltip string for the instant-commands hint (`PopoverView.talkHint`).
pub fn instant_commands_help(examples: &[String]) -> String {
    format!("{INSTANT_HELP_PREFIX}{}", examples.join(", "))
}

/// Formats active task elapsed seconds as `"m:ss"` (`PopoverView.elapsed`).
pub fn format_elapsed(seconds: f64) -> String {
    let clamped = if seconds.is_finite() && seconds > 0.0 {
        seconds as u64
    } else {
        0
    };
    format!("{}:{:02}", clamped / 60, clamped % 60)
}

/// Formats a task duration compactly (`formatDuration` in `Components.swift`).
///
/// - `< 10 s` -> `"%.1f s"`
/// - `< 60 s` -> `"%.0f s"`
/// - `< 3600 s` -> `"%.0f min"`
/// - `>= 3600 s` -> `"%.0f h"`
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

/// Formats a 3-letter weekday (`"Sun"`, `"Mon"`, ..., `"Sat"`) from a Unix timestamp and local
/// timezone offset in seconds, matching Swift `DateFormatter` with `dateFormat = "EEE"`.
pub fn weekday_short_from_unix(unix_secs: f64, tz_offset_secs: i32) -> &'static str {
    const WEEKDAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    let secs = if unix_secs.is_finite() {
        unix_secs.floor() as i64
    } else {
        0
    };
    let local_secs = secs.saturating_add(i64::from(tz_offset_secs));
    let days = local_secs.div_euclid(86_400);
    // 1970-01-01 (day 0) was Thursday (index 4).
    let idx = (days + 4).rem_euclid(7) as usize;
    WEEKDAYS[idx]
}

/// Formats a relative timestamp for the `Recent` feed (`PopoverView.ago`).
///
/// - `< 3600 s` -> `"<max(1, floor(s / 60))> m"`
/// - `< 86400 s` -> `"<floor(s / 3600)> h"`
/// - `>= 86400 s` -> 3-letter weekday (`"Mon"`, `"Tue"`, ...)
pub fn format_ago(started_unix_secs: f64, now_unix_secs: f64, tz_offset_secs: i32) -> String {
    let delta = now_unix_secs - started_unix_secs;
    let s = if delta.is_finite() && delta > 0.0 {
        delta
    } else {
        0.0
    };
    if s < 3600.0 {
        let mins = ((s / 60.0) as u64).max(1);
        format!("{mins} m")
    } else if s < 86_400.0 {
        format!("{} h", (s / 3600.0) as u64)
    } else {
        weekday_short_from_unix(started_unix_secs, tz_offset_secs).to_owned()
    }
}

/// Cosine opacity pulse for an active `StepGlyph` dot (`Components.swift`: `0.5 + 0.5 * cos(t * 4)`).
pub fn step_pulse_alpha(time_secs: f64, reduce_motion: bool) -> f32 {
    if reduce_motion || !time_secs.is_finite() {
        return 1.0;
    }
    (0.5 + 0.5 * (time_secs * 4.0).cos()).clamp(0.0, 1.0) as f32
}

/// Middle-truncates `text` to at most `max_chars` Unicode characters (`truncationMode(.middle)`).
pub fn truncate_middle(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars || max_chars < 4 {
        return text.to_owned();
    }
    let keep = max_chars - 1;
    let head_len = keep.div_ceil(2);
    let tail_len = keep / 2;
    let tail_start_char = count.saturating_sub(tail_len);
    let mut head_end = 0;
    let mut tail_start = text.len();
    for (idx, (byte_pos, _)) in text.char_indices().enumerate() {
        if idx == head_len {
            head_end = byte_pos;
        }
        if idx == tail_start_char {
            tail_start = byte_pos;
            break;
        }
    }
    let head = &text[..head_end];
    let tail = &text[tail_start..];
    let mut out = String::with_capacity(head.len() + '…'.len_utf8() + tail.len());
    out.push_str(head);
    out.push('…');
    out.push_str(tail);
    out
}

/// Clamps `text` to at most `max_lines` explicit lines (preserving `lineLimit(6)` on `answerCard`).
pub fn clamp_display_lines(text: &str, max_lines: usize) -> String {
    if max_lines == 0 {
        return String::new();
    }
    let normalized: std::borrow::Cow<'_, str> = if text.contains("\r\n") {
        std::borrow::Cow::Owned(text.replace("\r\n", "\n"))
    } else {
        std::borrow::Cow::Borrowed(text)
    };
    let mut newline_count = 0usize;
    for (idx, b) in normalized.bytes().enumerate() {
        if b == b'\n' {
            newline_count += 1;
            if newline_count == max_lines {
                let prefix = &normalized[..idx];
                let mut out = String::with_capacity(prefix.len() + '…'.len_utf8());
                out.push_str(prefix);
                if !out.ends_with('…') {
                    out.push('…');
                }
                return out;
            }
        }
    }
    normalized.into_owned()
}

// ---------------------------------------------------------------------------
// Top-Level Rendering Entry Points
// ---------------------------------------------------------------------------

/// Renders the popover inside an `egui::Area` anchored at `origin`.
pub fn show_floating_popover(
    ctx: &egui::Context,
    origin: Pos2,
    state: &mut PopoverState,
    view: &mut PopoverViewState,
    now_unix_secs: f64,
) -> PopoverResponse {
    let mut response = PopoverResponse {
        actions: Vec::new(),
        rect: Rect::from_min_size(origin, Vec2::ZERO),
        size_plan: view.preferred_size(),
        ask_focused: view.ask_focused,
    };
    egui::Area::new(Id::new("skystrike-ff-popover-view-area"))
        .order(Order::Foreground)
        .fixed_pos(origin)
        .movable(false)
        .show(ctx, |ui| {
            response = show_popover(ui, state, view, now_unix_secs);
        });
    response
}

/// Renders the complete 360 pt Freefall `PopoverView` inside `ui`.
pub fn show_popover(
    ui: &mut Ui,
    state: &mut PopoverState,
    view: &mut PopoverViewState,
    now_unix_secs: f64,
) -> PopoverResponse {
    let dark = ui.visuals().dark_mode;
    let pal = PopoverPalette::resolve(dark, state.accessibility);
    let time_secs = ui.input(|i| i.time);
    let mut actions = Vec::new();

    // Schedule periodic repaints while a task is active (0.25 s timeline clock, or smoother
    // 60 ms cadence when an active step dot is pulsing without reduced motion).
    if let Some(task) = &state.current {
        let has_pulsing_step = !state.accessibility.reduce_motion
            && task
                .steps
                .iter()
                .any(|s| s.status == PopoverStepStatus::Active);
        let interval = if has_pulsing_step {
            Duration::from_millis(60)
        } else {
            Duration::from_secs_f64(TIMELINE_TICK_SECS)
        };
        ui.ctx().request_repaint_after(interval);
    }

    // One-shot `.onAppear` check for ChatGPT plan when `modelOffer` is displayed.
    if state.model_offer.is_some() {
        if !view.offer_check_dispatched && state.chatgpt_sign_in == ChatGptSignInState::Unchecked {
            view.offer_check_dispatched = true;
            actions.push(PopoverAction::CheckChatGptPlan);
        }
    } else {
        view.offer_check_dispatched = false;
    }

    let stroke_width = if state.accessibility.increase_contrast {
        1.0
    } else {
        0.5
    };
    let shadow = Shadow {
        offset: [0, 6],
        blur: 18,
        spread: 0,
        color: pal.shadow,
    };

    let mut measured_top_chrome = 0.0f32;
    let mut measured_activity = 0.0f32;
    let mut measured_footer = 0.0f32;

    let frame_resp = egui::Frame::new()
        .fill(pal.surface)
        .stroke(Stroke::new(stroke_width, pal.hairline))
        .corner_radius(CornerRadius::same(POPOVER_RADIUS))
        .shadow(shadow)
        .inner_margin(Margin::ZERO)
        .show(ui, |ui| {
            ui.set_width(POPOVER_WIDTH);
            if let Some(max_h) = view.maximum_height {
                ui.set_max_height(max_h);
            }
            ui.spacing_mut().item_spacing = Vec2::ZERO;

            // --- Top non-scrolling chrome (header through mode) ---
            let top_start_y = ui.cursor().min.y;
            render_header(ui, state, &pal, &mut actions);

            if state.shows_brain_problem()
                && let Some(note) = state.brain_note.as_deref()
            {
                render_brain_problem(ui, &state.status, note, &pal, &mut actions);
            }

            if state.shows_sending() {
                render_sending(ui, state, &pal);
            }

            if let Some(offer) = state.model_offer.as_ref() {
                render_model_offer(ui, offer, &pal, &mut actions);
            }

            render_ask_field(ui, state, view, &pal, &mut actions);
            render_talk_hint(ui, state, &pal);

            let dismiss_talk_moved =
                if let Some((note, dismissable)) = state.active_shortcut_notice() {
                    render_shortcut_notice(ui, note, dismissable, &pal, &mut actions)
                } else {
                    false
                };
            if dismiss_talk_moved {
                state.talk_moved_note = None;
            }

            if let Some(note) = state.update_note.as_deref()
                && render_update_notice(ui, note, &pal, &mut actions)
            {
                state.update_note = None;
            }

            render_mode_section(ui, state, &pal, &mut actions);
            measured_top_chrome = (ui.cursor().min.y - top_start_y).max(0.0);

            // --- Activity region (scrolled only when maximum_height is set) ---
            // Reserve space for the bottom divider + footer (measured on previous pass, else 36 pt).
            let footer_reserve = if view.chrome_height > measured_top_chrome {
                (view.chrome_height - measured_top_chrome).max(32.0)
            } else {
                36.0
            };

            if let Some(max_h) = view.maximum_height {
                let avail_for_activity = (max_h - measured_top_chrome - footer_reserve).max(0.0);
                let ideal = if view.activity_height > 0.0 {
                    view.activity_height.min(avail_for_activity)
                } else {
                    avail_for_activity
                };
                ScrollArea::vertical()
                    .id_salt("skystrike-ff-popover-activity-scroll")
                    .max_height(ideal)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        let act_start_y = ui.cursor().min.y;
                        render_activity(
                            ui,
                            state,
                            &pal,
                            time_secs,
                            now_unix_secs,
                            view.tz_offset_secs,
                            &mut actions,
                        );
                        measured_activity = (ui.cursor().min.y - act_start_y).max(0.0);
                    });
            } else {
                let act_start_y = ui.cursor().min.y;
                render_activity(
                    ui,
                    state,
                    &pal,
                    time_secs,
                    now_unix_secs,
                    view.tz_offset_secs,
                    &mut actions,
                );
                measured_activity = (ui.cursor().min.y - act_start_y).max(0.0);
            }

            // --- Footer (always pinned at the bottom) ---
            let footer_start_y = ui.cursor().min.y;
            paint_hairline_divider(ui, pal.hairline);
            render_footer(ui, &pal, &mut actions);
            measured_footer = (ui.cursor().min.y - footer_start_y).max(0.0);
        });

    view.activity_height = measured_activity;
    view.chrome_height = measured_top_chrome + measured_footer;
    let size_plan = view.preferred_size();

    PopoverResponse {
        actions,
        rect: frame_resp.response.rect,
        size_plan,
        ask_focused: view.ask_focused,
    }
}

// ---------------------------------------------------------------------------
// Popover Sections (1-to-1 with PopoverView.swift)
// ---------------------------------------------------------------------------

fn render_header(
    ui: &mut Ui,
    state: &PopoverState,
    pal: &PopoverPalette,
    actions: &mut Vec<PopoverAction>,
) {
    egui::Frame::new()
        .inner_margin(Margin {
            left: POPOVER_HORIZONTAL_PADDING as i8,
            right: POPOVER_HORIZONTAL_PADDING as i8,
            top: 12,
            bottom: 10,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                paint_drop_mark(ui, DROP_MARK_SIZE, pal);
                ui.label(
                    RichText::new(&state.brand_name)
                        .font(font_semibold(13.0))
                        .color(pal.ink),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if render_gear_button(ui, pal)
                        .on_hover_text("Settings")
                        .clicked()
                    {
                        actions.push(PopoverAction::OpenSettings);
                    }
                    let (word, dot) = state.status_text(pal);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        paint_dot(ui, 6.0, dot);
                        ui.label(RichText::new(word).font(font_body(11.0)).color(pal.ink2));
                    });
                });
            });
        });
}

fn render_brain_problem(
    ui: &mut Ui,
    status: &PopoverConnectionStatus,
    note: &str,
    pal: &PopoverPalette,
    actions: &mut Vec<PopoverAction>,
) {
    let failed = status.is_unreachable();
    egui::Frame::new()
        .inner_margin(Margin {
            left: POPOVER_HORIZONTAL_PADDING as i8,
            right: POPOVER_HORIZONTAL_PADDING as i8,
            top: 0,
            bottom: 10,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if failed {
                    paint_warning_triangle(ui, 12.0, pal.cutaway);
                } else {
                    ui.add(egui::Spinner::new().size(12.0).color(pal.ink2));
                }
                let reserve = if failed { 44.0 } else { 4.0 };
                let text_w = (ui.available_width() - reserve).max(80.0);
                ui.allocate_ui_with_layout(
                    Vec2::new(text_w, 0.0),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(note).font(font_body(12.0)).color(pal.ink2),
                            )
                            .wrap()
                            .selectable(true),
                        );
                    },
                );
                if failed {
                    ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
                        if render_link_button(ui, "Retry", pal.ink2).clicked() {
                            actions.push(PopoverAction::Connect);
                        }
                    });
                }
            });
        });
}

fn render_sending(ui: &mut Ui, state: &PopoverState, pal: &PopoverPalette) {
    egui::Frame::new()
        .inner_margin(Margin {
            left: POPOVER_HORIZONTAL_PADDING as i8,
            right: POPOVER_HORIZONTAL_PADDING as i8,
            top: 0,
            bottom: 10,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                paint_dot(ui, 6.0, pal.canopy);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.add(
                        egui::Label::new(
                            RichText::new(clamp_display_lines(&state.sending_text, 2))
                                .font(font_body(12.0))
                                .color(pal.ink2),
                        )
                        .wrap(),
                    );
                    if let Some(remote) = state.connected_remote_note.as_deref() {
                        ui.add(
                            egui::Label::new(
                                RichText::new(clamp_display_lines(remote, 2))
                                    .font(font_body(12.0))
                                    .color(pal.ink),
                            )
                            .wrap(),
                        );
                    }
                });
            });
        });
}

fn render_model_offer(
    ui: &mut Ui,
    offer: &PopoverModelOffer,
    pal: &PopoverPalette,
    actions: &mut Vec<PopoverAction>,
) {
    egui::Frame::new()
        .inner_margin(Margin {
            left: POPOVER_HORIZONTAL_PADDING as i8,
            right: POPOVER_HORIZONTAL_PADDING as i8,
            top: 0,
            bottom: 10,
        })
        .show(ui, |ui| {
            egui::Frame::new()
                .fill(pal.surface_sunken)
                .stroke(Stroke::new(1.0, with_alpha(pal.hold, 153)))
                .corner_radius(CornerRadius::same(CARD_RADIUS))
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 8.0;
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            paint_warning_triangle(ui, 12.0, pal.hold);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&offer.note)
                                        .font(font_body(12.0))
                                        .color(pal.ink),
                                )
                                .wrap(),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 10.0;
                            if render_primary_button(ui, &offer.title, pal).clicked() {
                                if offer.provider.is_some() {
                                    actions.push(PopoverAction::AcceptModelOffer {
                                        provider: offer.provider.clone(),
                                    });
                                } else {
                                    actions.push(PopoverAction::OpenSettings);
                                }
                            }
                            if offer.provider.is_some()
                                && render_link_button(ui, "Other models", pal.ink2).clicked()
                            {
                                actions.push(PopoverAction::OpenSettings);
                            }
                        });
                    });
                });
        });
}

fn render_ask_field(
    ui: &mut Ui,
    state: &mut PopoverState,
    view: &mut PopoverViewState,
    pal: &PopoverPalette,
    actions: &mut Vec<PopoverAction>,
) {
    let ask_id = Id::new("skystrike-ff-popover-ask-field");
    let currently_focused = ui.memory(|m| m.has_focus(ask_id));
    let stroke = if currently_focused {
        Stroke::new(1.5, with_alpha(pal.canopy, 153))
    } else {
        Stroke::new(0.5, pal.hairline)
    };

    egui::Frame::new()
        .inner_margin(Margin::symmetric(POPOVER_HORIZONTAL_PADDING as i8, 0))
        .show(ui, |ui| {
            egui::Frame::new()
                .fill(pal.surface_sunken)
                .stroke(stroke)
                .corner_radius(CornerRadius::same(FIELD_RADIUS))
                .inner_margin(Margin {
                    left: 6,
                    right: 8,
                    top: 6,
                    bottom: 6,
                })
                .show(ui, |ui| {
                    ui.set_min_height(ASK_FIELD_HEIGHT - 12.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let mic_resp = render_mic_button(ui, state.listening, pal)
                            .on_hover_text(state.talk_shortcut.talk_help());
                        if mic_resp.clicked() {
                            if state.listening {
                                state.listening = false;
                                actions.push(PopoverAction::StopListening);
                            } else {
                                state.listening = true;
                                actions.push(PopoverAction::StartListening);
                            }
                        }

                        let edit_w = (ui.available_width() - 4.0).max(80.0);
                        let placeholder = state.ask_placeholder();
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut state.draft)
                                .id(ask_id)
                                .frame(egui::Frame::NONE)
                                .font(font_body(13.0))
                                .text_color(pal.ink)
                                .hint_text(
                                    RichText::new(placeholder)
                                        .font(font_body(13.0))
                                        .color(pal.ink3),
                                )
                                .desired_width(edit_w),
                        );

                        if std::mem::take(&mut view.focus_ask_pending) {
                            resp.request_focus();
                        }
                        view.ask_focused = resp.has_focus();

                        let submitted =
                            resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                        if submitted {
                            let text = state.draft.clone();
                            actions.push(PopoverAction::Ask(text));
                            resp.request_focus();
                            view.ask_focused = true;
                        }
                    });
                });
        });
}

fn render_talk_hint(ui: &mut Ui, state: &PopoverState, pal: &PopoverPalette) {
    let instant_tip = instant_commands_help(&state.instant_examples);
    egui::Frame::new()
        .inner_margin(Margin {
            left: POPOVER_HORIZONTAL_PADDING as i8,
            right: POPOVER_HORIZONTAL_PADDING as i8,
            top: 6,
            bottom: 0,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(RichText::new("Hold").font(font_body(11.0)).color(pal.ink2));
                render_keycap(ui, &state.talk_shortcut.display, state.listening, pal);
                ui.label(
                    RichText::new("to talk from any app")
                        .font(font_body(11.0))
                        .color(pal.ink2),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new("Instant: \u{201C}scroll down\u{201D}")
                                .font(font_body(11.0))
                                .color(pal.ink3),
                        )
                        .truncate(),
                    )
                    .on_hover_text(instant_tip);
                });
            });
        });
}

fn render_shortcut_notice(
    ui: &mut Ui,
    note: &str,
    dismissable: bool,
    pal: &PopoverPalette,
    actions: &mut Vec<PopoverAction>,
) -> bool {
    let mut dismissed = false;
    egui::Frame::new()
        .inner_margin(Margin {
            left: POPOVER_HORIZONTAL_PADDING as i8,
            right: POPOVER_HORIZONTAL_PADDING as i8,
            top: 6,
            bottom: 0,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                paint_keyboard_icon(ui, 12.0, pal.hold);
                let reserve = if dismissable { 32.0 } else { 54.0 };
                let text_w = (ui.available_width() - reserve).max(80.0);
                ui.allocate_ui_with_layout(
                    Vec2::new(text_w, 0.0),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(note).font(font_body(11.0)).color(pal.ink2),
                            )
                            .wrap(),
                        );
                    },
                );
                ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
                    if dismissable {
                        if render_link_button(ui, "OK", pal.ink2).clicked() {
                            dismissed = true;
                            actions.push(PopoverAction::DismissTalkMovedNote);
                        }
                    } else if render_link_button(ui, "Change", pal.ink2).clicked() {
                        actions.push(PopoverAction::OpenSettings);
                    }
                });
            });
        });
    dismissed
}

fn render_update_notice(
    ui: &mut Ui,
    note: &str,
    pal: &PopoverPalette,
    actions: &mut Vec<PopoverAction>,
) -> bool {
    let mut dismissed = false;
    egui::Frame::new()
        .inner_margin(Margin {
            left: POPOVER_HORIZONTAL_PADDING as i8,
            right: POPOVER_HORIZONTAL_PADDING as i8,
            top: 6,
            bottom: 0,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                paint_download_circle_icon(ui, 12.0, pal.sky);
                let text_w = (ui.available_width() - 118.0).max(80.0);
                ui.allocate_ui_with_layout(
                    Vec2::new(text_w, 0.0),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(note).font(font_body(11.0)).color(pal.ink2),
                            )
                            .wrap(),
                        );
                    },
                );
                ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    if render_link_button(ui, "Later", pal.ink2).clicked() {
                        dismissed = true;
                        actions.push(PopoverAction::DismissUpdateNote);
                    }
                    if render_link_button(ui, "Download…", pal.ink2).clicked() {
                        actions.push(PopoverAction::OpenUpdate);
                    }
                });
            });
        });
    dismissed
}

fn render_live_toggle(
    ui: &mut Ui,
    state: &mut PopoverState,
    pal: &PopoverPalette,
    actions: &mut Vec<PopoverAction>,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        paint_dot(ui, 6.0, if state.live { pal.canopy } else { pal.ink3 });
        let text_w = (ui.available_width() - 48.0).max(100.0);
        ui.allocate_ui_with_layout(Vec2::new(text_w, 0.0), Layout::top_down(Align::Min), |ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            ui.label(
                RichText::new("Live")
                    .font(font_semibold(12.0))
                    .color(pal.ink),
            );
            match state.live_subtitle() {
                LiveSubtitle::Error(err) => {
                    ui.add(
                        egui::Label::new(
                            RichText::new(err).font(font_body(11.0)).color(pal.cutaway),
                        )
                        .wrap()
                        .selectable(true),
                    );
                }
                LiveSubtitle::Active(detail) | LiveSubtitle::Idle(detail) => {
                    ui.add(
                        egui::Label::new(
                            RichText::new(detail).font(font_body(11.0)).color(pal.ink2),
                        )
                        .truncate(),
                    );
                }
            }
        });
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if render_canopy_switch(ui, state.live, pal)
                .on_hover_text("Live mode")
                .clicked()
            {
                let next = !state.live;
                state.live = next;
                actions.push(PopoverAction::SetLive(next));
            }
        });
    });
}

fn render_mode_section(
    ui: &mut Ui,
    state: &mut PopoverState,
    pal: &PopoverPalette,
    actions: &mut Vec<PopoverAction>,
) {
    egui::Frame::new()
        .inner_margin(Margin {
            left: POPOVER_HORIZONTAL_PADDING as i8,
            right: POPOVER_HORIZONTAL_PADDING as i8,
            top: 10,
            bottom: 12,
        })
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 7.0;
                render_live_toggle(ui, state, pal, actions);
                ui.add_space(3.0);
                render_mode_segments(ui, state, pal, actions);
                ui.add(
                    egui::Label::new(
                        RichText::new(state.mode_description())
                            .font(font_body(12.0))
                            .color(pal.ink2),
                    )
                    .wrap(),
                );
            });
        });
}

fn render_mode_segments(
    ui: &mut Ui,
    state: &mut PopoverState,
    pal: &PopoverPalette,
    actions: &mut Vec<PopoverAction>,
) {
    egui::Frame::new()
        .fill(pal.surface_sunken)
        .corner_radius(CornerRadius::same(SEGMENT_TRACK_RADIUS))
        .inner_margin(Margin::same(2))
        .show(ui, |ui| {
            let total_w = ui.available_width();
            let seg_w = ((total_w - 6.0) / 4.0).max(40.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for m in MODE_SEGMENTS_ORDER {
                    let selected = state.mode == m;
                    let disabled = matches!(m, AgentMode::Drive) && !state.drive_consent;
                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::new(seg_w, 24.0), Sense::click());
                    let painter = ui.painter();
                    if selected {
                        painter.rect_filled(rect, CornerRadius::same(SEGMENT_RADIUS), pal.surface);
                        painter.rect_stroke(
                            rect,
                            CornerRadius::same(SEGMENT_RADIUS),
                            Stroke::new(0.5, pal.hairline),
                            StrokeKind::Inside,
                        );
                    }
                    let text_color = if disabled { pal.ink3 } else { pal.ink };
                    let font = if selected {
                        font_semibold(12.0)
                    } else {
                        font_body(12.0)
                    };
                    painter.text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        mode_title(m),
                        font,
                        text_color,
                    );
                    let tip = if disabled {
                        DRIVE_DISABLED_HELP
                    } else {
                        mode_note(m)
                    };
                    let resp = resp.on_hover_text(tip);
                    if resp.clicked() && !disabled && state.mode != m {
                        state.mode = m;
                        actions.push(PopoverAction::SetMode(m));
                    }
                }
            });
        });
}

fn render_activity(
    ui: &mut Ui,
    state: &mut PopoverState,
    pal: &PopoverPalette,
    time_secs: f64,
    now_unix_secs: f64,
    tz_offset_secs: i32,
    actions: &mut Vec<PopoverAction>,
) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 0.0;
        if let Some(answer) = state.answer.as_deref() {
            paint_hairline_divider(ui, pal.hairline);
            let mut dismissed = false;
            egui::Frame::new()
                .inner_margin(Margin::same(POPOVER_HORIZONTAL_PADDING as i8))
                .show(ui, |ui| {
                    dismissed = render_answer_card(
                        ui,
                        answer,
                        state.answer_is_problem,
                        &state.diagnostic_report_help,
                        state.answer_note.as_deref(),
                        pal,
                        actions,
                    );
                });
            if dismissed {
                state.answer = None;
            }
        }
        if let Some(task) = state.current.as_ref() {
            paint_hairline_divider(ui, pal.hairline);
            egui::Frame::new()
                .inner_margin(Margin::same(POPOVER_HORIZONTAL_PADDING as i8))
                .show(ui, |ui| {
                    render_now_card(
                        ui,
                        task,
                        state.countdown_secs,
                        state.accessibility.reduce_motion,
                        pal,
                        time_secs,
                        now_unix_secs,
                        actions,
                    );
                });
        }
        paint_hairline_divider(ui, pal.hairline);
        egui::Frame::new()
            .inner_margin(Margin::same(POPOVER_HORIZONTAL_PADDING as i8))
            .show(ui, |ui| {
                render_recent_section(ui, state, pal, now_unix_secs, tz_offset_secs, actions);
            });
    });
}

fn render_answer_card(
    ui: &mut Ui,
    text: &str,
    answer_is_problem: bool,
    diagnostic_report_help: &str,
    answer_note: Option<&str>,
    pal: &PopoverPalette,
    actions: &mut Vec<PopoverAction>,
) -> bool {
    let mut dismissed = false;
    let header_title = if answer_is_problem {
        "What happened"
    } else {
        "Answer"
    };
    egui::Frame::new()
        .fill(pal.surface_sunken)
        .corner_radius(CornerRadius::same(CARD_RADIUS))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 8.0;
                render_section_header(ui, header_title, pal, |ui| {
                    if render_link_button(ui, "Dismiss", pal.ink2).clicked() {
                        dismissed = true;
                        actions.push(PopoverAction::DismissAnswer);
                    }
                });

                let clamped = clamp_display_lines(text, ANSWER_CARD_MAX_LINES);
                ui.add(
                    egui::Label::new(RichText::new(clamped).font(font_body(13.0)).color(pal.ink))
                        .wrap()
                        .selectable(true),
                );

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if render_secondary_button(ui, "Copy", pal).clicked() {
                        actions.push(PopoverAction::CopyAnswer);
                    }
                    if !answer_is_problem {
                        if render_secondary_button(ui, "Insert", pal)
                            .on_hover_text(INSERT_ANSWER_HELP)
                            .clicked()
                        {
                            actions.push(PopoverAction::InsertAnswer);
                        }
                    } else if render_secondary_button(ui, "Copy a report", pal)
                        .on_hover_text(diagnostic_report_help)
                        .clicked()
                    {
                        actions.push(PopoverAction::CopyReport);
                    }

                    if let Some(note) = answer_note {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(RichText::new(note).font(font_body(11.0)).color(pal.ink2));
                        });
                    }
                });
            });
        });
    dismissed
}

#[allow(clippy::too_many_arguments)]
fn render_now_card(
    ui: &mut Ui,
    task: &PopoverTaskRecord,
    countdown_secs: u32,
    reduce_motion: bool,
    pal: &PopoverPalette,
    time_secs: f64,
    now_unix_secs: f64,
    actions: &mut Vec<PopoverAction>,
) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 8.0;
        render_section_header(ui, "Now", pal, |_| {});

        egui::Frame::new()
            .fill(pal.surface_sunken)
            .corner_radius(CornerRadius::same(CARD_RADIUS))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let title_w = (ui.available_width() - 102.0).max(80.0);
                        ui.allocate_ui_with_layout(
                            Vec2::new(title_w, 22.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&task.title)
                                            .font(font_semibold(13.0))
                                            .color(pal.ink),
                                    )
                                    .truncate(),
                                );
                            },
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            if render_stop_capsule(ui, pal)
                                .on_hover_text("Stop task")
                                .clicked()
                            {
                                actions.push(PopoverAction::StopTask);
                            }
                            ui.label(
                                RichText::new(format_elapsed(task.duration(now_unix_secs)))
                                    .font(font_mono(11.0))
                                    .color(pal.ink2),
                            );
                        });
                    });

                    ui.add_space(8.0);

                    // Paint vertical connector spine behind step rows when >= 2 steps exist.
                    let spine_origin = ui.cursor().min;
                    let step_count = task.steps.len();
                    if step_count >= 2 {
                        let total_steps_h = (step_count as f32) * STEP_ROW_HEIGHT;
                        let spine_x = spine_origin.x + 8.0;
                        let spine_top = spine_origin.y + 8.0;
                        let spine_bot = (spine_origin.y + total_steps_h - 8.0).max(spine_top);
                        ui.painter().line_segment(
                            [Pos2::new(spine_x, spine_top), Pos2::new(spine_x, spine_bot)],
                            Stroke::new(1.0, pal.hairline_strong),
                        );
                    }

                    for step in &task.steps {
                        render_step_row(ui, step, countdown_secs, reduce_motion, pal, time_secs);
                    }
                });
            });
    });
}

fn render_step_row(
    ui: &mut Ui,
    step: &PopoverStep,
    countdown_secs: u32,
    reduce_motion: bool,
    pal: &PopoverPalette,
    time_secs: f64,
) {
    let row_w = ui.available_width();
    let resp = ui.allocate_ui_with_layout(
        Vec2::new(row_w, STEP_ROW_HEIGHT),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            paint_step_glyph(ui, step.status, time_secs, reduce_motion, true, pal);

            let is_highlighted = matches!(
                step.status,
                PopoverStepStatus::Active | PopoverStepStatus::Waiting
            );
            let font = if is_highlighted {
                font_semibold(13.0)
            } else {
                font_body(13.0)
            };
            let color = if step.status == PopoverStepStatus::Todo {
                pal.ink3
            } else {
                pal.ink
            };
            let trailing_reserve =
                if step.status == PopoverStepStatus::Waiting || step.total_ms > 0.0 {
                    54.0
                } else {
                    4.0
                };
            let label_w = (ui.available_width() - trailing_reserve).max(60.0);
            ui.allocate_ui_with_layout(
                Vec2::new(label_w, STEP_ROW_HEIGHT),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.add(
                        egui::Label::new(RichText::new(&step.text).font(font).color(color))
                            .truncate(),
                    );
                },
            );

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if step.status == PopoverStepStatus::Waiting {
                    ui.label(
                        RichText::new(format!("in {countdown_secs} s"))
                            .font(font_mono(11.0))
                            .color(pal.hold),
                    );
                } else if step.total_ms > 0.0 && step.total_ms.is_finite() {
                    ui.label(
                        RichText::new(format!("{:.1} s", step.total_ms / 1000.0))
                            .font(font_mono(11.0))
                            .color(pal.ink3),
                    );
                }
            });
        },
    );
    let _ = resp.response.on_hover_text(step.accessibility_value());
}

fn render_recent_section(
    ui: &mut Ui,
    state: &PopoverState,
    pal: &PopoverPalette,
    now_unix_secs: f64,
    tz_offset_secs: i32,
    actions: &mut Vec<PopoverAction>,
) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 6.0;
        render_section_header(ui, "Recent", pal, |ui| {
            if render_link_button(ui, "See all", pal.ink2).clicked() {
                actions.push(PopoverAction::OpenHistory);
            }
        });

        let items = state.recent_items();
        if items.is_empty() {
            ui.allocate_ui_with_layout(
                Vec2::new(ui.available_width(), RECENT_ROW_HEIGHT),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.label(
                        RichText::new(EMPTY_RECENT_TEXT)
                            .font(font_body(12.0))
                            .color(pal.ink2),
                    );
                },
            );
            return;
        }

        for task in items {
            let (glyph_status, status_label) = task.history_status();
            let row_w = ui.available_width();
            let row_resp = ui.allocate_ui_with_layout(
                Vec2::new(row_w, RECENT_ROW_HEIGHT),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    paint_step_glyph(
                        ui,
                        glyph_status,
                        0.0,
                        state.accessibility.reduce_motion,
                        false,
                        pal,
                    );

                    let title_w = (ui.available_width() - 96.0).max(80.0);
                    ui.allocate_ui_with_layout(
                        Vec2::new(title_w, RECENT_ROW_HEIGHT),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(truncate_middle(&task.title, 30))
                                        .font(font_body(13.0))
                                        .color(pal.ink),
                                )
                                .truncate(),
                            );
                        },
                    );

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.allocate_ui_with_layout(
                            Vec2::new(34.0, RECENT_ROW_HEIGHT),
                            Layout::right_to_left(Align::Center),
                            |ui| {
                                ui.label(
                                    RichText::new(format_ago(
                                        task.started_unix_secs,
                                        now_unix_secs,
                                        tz_offset_secs,
                                    ))
                                    .font(font_body(11.0))
                                    .color(pal.ink3),
                                );
                            },
                        );
                        ui.label(
                            RichText::new(format_duration(task.duration(now_unix_secs)))
                                .font(font_mono(11.0))
                                .color(pal.ink3),
                        );
                    });
                },
            );
            let _ = row_resp.response.on_hover_text(status_label);
        }
    });
}

fn render_footer(ui: &mut Ui, pal: &PopoverPalette, actions: &mut Vec<PopoverAction>) {
    egui::Frame::new()
        .inner_margin(Margin::symmetric(POPOVER_HORIZONTAL_PADDING as i8, 9))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 14.0;
                if render_link_button(ui, "History", pal.ink2).clicked() {
                    actions.push(PopoverAction::OpenHistory);
                }
                if render_link_button(ui, "Settings", pal.ink2).clicked() {
                    actions.push(PopoverAction::OpenSettings);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if render_link_button(ui, "Quit", pal.ink2).clicked() {
                        actions.push(PopoverAction::QuitApp);
                    }
                });
            });
        });
}

// ---------------------------------------------------------------------------
// Reusable Components & Custom Vector Painting (mirrors Components.swift)
// ---------------------------------------------------------------------------

fn render_section_header(
    ui: &mut Ui,
    text: &str,
    pal: &PopoverPalette,
    trailing: impl FnOnce(&mut Ui),
) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(text).font(font_body(11.0)).color(pal.ink3));
        ui.with_layout(Layout::right_to_left(Align::Center), trailing);
    });
}

fn render_primary_button(ui: &mut Ui, label: &str, pal: &PopoverPalette) -> egui::Response {
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font_semibold(12.5), pal.on_canopy);
    let desired = Vec2::new((galley.size().x + 24.0).max(56.0), 28.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let fill = if resp.is_pointer_button_down_on() {
        pal.canopy_deep
    } else if resp.hovered() {
        pal.canopy_hi
    } else {
        pal.canopy
    };
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(BUTTON_RADIUS), fill);
    painter.galley(
        Pos2::new(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        pal.on_canopy,
    );
    resp
}

fn render_secondary_button(ui: &mut Ui, label: &str, pal: &PopoverPalette) -> egui::Response {
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font_body(12.5), pal.ink);
    let desired = Vec2::new((galley.size().x + 24.0).max(52.0), 28.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let fill = if resp.is_pointer_button_down_on() {
        with_alpha(pal.surface, 180)
    } else {
        pal.surface
    };
    let painter = ui.painter();
    painter.rect(
        rect,
        CornerRadius::same(BUTTON_RADIUS),
        fill,
        Stroke::new(0.5, pal.hairline_strong),
        StrokeKind::Inside,
    );
    painter.galley(
        Pos2::new(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        pal.ink,
    );
    resp
}

fn render_link_button(ui: &mut Ui, label: &str, color: Color32) -> egui::Response {
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font_body(12.0), color);
    let desired = Vec2::new(galley.size().x + 2.0, galley.size().y.max(18.0));
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let draw_color = if resp.is_pointer_button_down_on() {
        with_alpha(color, 153)
    } else {
        color
    };
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        font_body(12.0),
        draw_color,
    );
    resp
}

fn render_keycap(ui: &mut Ui, text: &str, lit: bool, pal: &PopoverPalette) {
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), font_mono(11.0), pal.ink2);
    let desired = Vec2::new(galley.size().x + 12.0, 20.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let stroke = if lit {
        Stroke::new(1.5, pal.canopy)
    } else {
        Stroke::new(0.5, pal.hairline_strong)
    };
    let painter = ui.painter();
    painter.rect(
        rect,
        CornerRadius::same(KEYCAP_RADIUS),
        pal.surface,
        stroke,
        StrokeKind::Inside,
    );
    painter.galley(
        Pos2::new(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        pal.ink2,
    );
}

fn render_canopy_switch(ui: &mut Ui, is_on: bool, pal: &PopoverPalette) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(32.0, 19.0), Sense::click());
    let painter = ui.painter();
    let track_fill = if is_on {
        pal.canopy
    } else {
        with_alpha(pal.ink, 31)
    };
    painter.rect_filled(rect, CornerRadius::same(10), track_fill);
    let knob_r = 8.5;
    let knob_x = if is_on {
        rect.max.x - 1.0 - knob_r
    } else {
        rect.min.x + 1.0 + knob_r
    };
    painter.circle_filled(Pos2::new(knob_x, rect.center().y), knob_r, Color32::WHITE);
    resp
}

fn render_mic_button(ui: &mut Ui, listening: bool, pal: &PopoverPalette) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(MIC_BUTTON_SIZE), Sense::click());
    let painter = ui.painter();
    let center = rect.center();
    let radius = MIC_BUTTON_SIZE * 0.5;
    if listening {
        painter.circle_filled(center, radius, pal.canopy);
    } else {
        painter.circle_stroke(center, radius - 0.6, Stroke::new(1.2, pal.canopy));
    }
    let icon_color = if listening {
        Color32::WHITE
    } else {
        pal.canopy
    };
    // Minimal capsule microphone glyph centered inside the 28 pt circle.
    let body = Rect::from_center_size(Pos2::new(center.x, center.y - 2.0), Vec2::new(5.0, 8.0));
    painter.rect_filled(body, CornerRadius::same(3), icon_color);
    painter.line_segment(
        [
            Pos2::new(center.x - 4.0, center.y + 1.5),
            Pos2::new(center.x - 4.0, center.y + 3.5),
        ],
        Stroke::new(1.2, icon_color),
    );
    painter.line_segment(
        [
            Pos2::new(center.x + 4.0, center.y + 1.5),
            Pos2::new(center.x + 4.0, center.y + 3.5),
        ],
        Stroke::new(1.2, icon_color),
    );
    painter.line_segment(
        [
            Pos2::new(center.x - 4.0, center.y + 3.5),
            Pos2::new(center.x + 4.0, center.y + 3.5),
        ],
        Stroke::new(1.2, icon_color),
    );
    painter.line_segment(
        [
            Pos2::new(center.x, center.y + 3.5),
            Pos2::new(center.x, center.y + 6.0),
        ],
        Stroke::new(1.2, icon_color),
    );
    painter.line_segment(
        [
            Pos2::new(center.x - 2.5, center.y + 6.0),
            Pos2::new(center.x + 2.5, center.y + 6.0),
        ],
        Stroke::new(1.2, icon_color),
    );
    resp
}

fn render_gear_button(ui: &mut Ui, pal: &PopoverPalette) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(GEAR_BUTTON_SIZE), Sense::click());
    let painter = ui.painter();
    let c = rect.center();
    let color = if resp.hovered() { pal.ink } else { pal.ink2 };
    painter.circle_stroke(c, 4.2, Stroke::new(1.4, color));
    for i in 0..8 {
        let angle = (i as f32) * std::f32::consts::FRAC_PI_4;
        let (sin, cos) = angle.sin_cos();
        painter.line_segment(
            [
                Pos2::new(c.x + cos * 4.8, c.y + sin * 4.8),
                Pos2::new(c.x + cos * 6.5, c.y + sin * 6.5),
            ],
            Stroke::new(1.5, color),
        );
    }
    resp
}

fn render_stop_capsule(ui: &mut Ui, pal: &PopoverPalette) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(50.0, STOP_BUTTON_HEIGHT), Sense::click());
    let painter = ui.painter();
    painter.rect(
        rect,
        CornerRadius::same(11),
        pal.surface,
        Stroke::new(0.5, pal.hairline_strong),
        StrokeKind::Inside,
    );
    let sq = Rect::from_center_size(
        Pos2::new(rect.min.x + 11.5, rect.center().y),
        Vec2::splat(7.0),
    );
    painter.rect_filled(sq, CornerRadius::same(2), pal.cutaway);
    painter.text(
        Pos2::new(rect.min.x + 19.0, rect.center().y),
        Align2::LEFT_CENTER,
        "Stop",
        font_semibold(12.0),
        pal.ink,
    );
    resp
}

fn paint_drop_mark(ui: &mut Ui, size: f32, pal: &PopoverPalette) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    let painter = ui.painter();
    let tip = Pos2::new(rect.min.x + size * 0.12, rect.min.y + size * 0.12);
    let center = Pos2::new(rect.min.x + size * 0.58, rect.min.y + size * 0.58);
    let radius = size * 0.38;
    // Teardrop beak polygon + main body circle + crisp white rim.
    let beak = vec![
        tip,
        Pos2::new(center.x + radius * 0.55, center.y - radius * 0.65),
        Pos2::new(center.x - radius * 0.65, center.y + radius * 0.55),
    ];
    painter.add(Shape::convex_polygon(beak, pal.canopy, Stroke::NONE));
    painter.circle_filled(center, radius, pal.canopy);
    painter.circle_stroke(
        center,
        radius,
        Stroke::new(1.0, with_alpha(Color32::WHITE, 230)),
    );
}

fn paint_step_glyph(
    ui: &mut Ui,
    status: PopoverStepStatus,
    time_secs: f64,
    reduce_motion: bool,
    mask_spine: bool,
    pal: &PopoverPalette,
) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(STEP_GLYPH_SIZE), Sense::hover());
    let painter = ui.painter();
    let c = rect.center();
    let r = STEP_GLYPH_SIZE * 0.5;
    if mask_spine {
        painter.circle_filled(c, r, pal.surface_sunken);
    }
    match status {
        PopoverStepStatus::Done => {
            painter.circle_filled(c, r, pal.canopy_soft);
            painter.line_segment(
                [
                    Pos2::new(c.x - 3.2, c.y + 0.2),
                    Pos2::new(c.x - 0.8, c.y + 2.6),
                ],
                Stroke::new(1.5, pal.canopy),
            );
            painter.line_segment(
                [
                    Pos2::new(c.x - 0.8, c.y + 2.6),
                    Pos2::new(c.x + 3.4, c.y - 2.4),
                ],
                Stroke::new(1.5, pal.canopy),
            );
        }
        PopoverStepStatus::Active => {
            painter.circle_filled(c, r, pal.canopy_soft);
            let alpha = (step_pulse_alpha(time_secs, reduce_motion) * 255.0).round() as u8;
            painter.circle_filled(c, 3.0, with_alpha(pal.canopy, alpha));
        }
        PopoverStepStatus::Waiting => {
            painter.circle_stroke(c, r - 2.0, Stroke::new(2.0, pal.hold));
        }
        PopoverStepStatus::Todo => {
            painter.circle_stroke(c, r - 1.5, Stroke::new(1.0, pal.ink3));
        }
        PopoverStepStatus::Failed => {
            painter.circle_filled(c, r, with_alpha(pal.cutaway, 36));
            painter.line_segment(
                [
                    Pos2::new(c.x - 2.6, c.y - 2.6),
                    Pos2::new(c.x + 2.6, c.y + 2.6),
                ],
                Stroke::new(1.5, pal.cutaway),
            );
            painter.line_segment(
                [
                    Pos2::new(c.x + 2.6, c.y - 2.6),
                    Pos2::new(c.x - 2.6, c.y + 2.6),
                ],
                Stroke::new(1.5, pal.cutaway),
            );
        }
    }
}

fn paint_dot(ui: &mut Ui, diameter: f32, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(diameter), Sense::hover());
    ui.painter()
        .circle_filled(rect.center(), diameter * 0.5, color);
}

fn paint_warning_triangle(ui: &mut Ui, size: f32, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    let pts = vec![
        Pos2::new(rect.center().x, rect.min.y + 1.0),
        Pos2::new(rect.max.x - 1.0, rect.max.y - 1.0),
        Pos2::new(rect.min.x + 1.0, rect.max.y - 1.0),
    ];
    ui.painter()
        .add(Shape::convex_polygon(pts, color, Stroke::NONE));
}

fn paint_keyboard_icon(ui: &mut Ui, size: f32, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(size + 2.0, size), Sense::hover());
    let kb = Rect::from_center_size(rect.center(), Vec2::new(size + 1.0, size * 0.68));
    ui.painter().rect_stroke(
        kb,
        CornerRadius::same(2),
        Stroke::new(1.1, color),
        StrokeKind::Inside,
    );
}

fn paint_download_circle_icon(ui: &mut Ui, size: f32, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    let c = rect.center();
    let painter = ui.painter();
    painter.circle_stroke(c, size * 0.45, Stroke::new(1.1, color));
    painter.line_segment(
        [Pos2::new(c.x, c.y - 2.5), Pos2::new(c.x, c.y + 2.5)],
        Stroke::new(1.1, color),
    );
    painter.line_segment(
        [Pos2::new(c.x - 2.2, c.y + 0.5), Pos2::new(c.x, c.y + 2.6)],
        Stroke::new(1.1, color),
    );
    painter.line_segment(
        [Pos2::new(c.x + 2.2, c.y + 0.5), Pos2::new(c.x, c.y + 2.6)],
        Stroke::new(1.1, color),
    );
}

fn paint_hairline_divider(ui: &mut Ui, color: Color32) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 1.0), Sense::hover());
    ui.painter().line_segment(
        [
            Pos2::new(rect.min.x, rect.center().y),
            Pos2::new(rect.max.x, rect.center().y),
        ],
        Stroke::new(1.0, color),
    );
}

const fn with_alpha(color: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied_const(color.r(), color.g(), color.b(), alpha)
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::apply_studio_visuals;

    #[test]
    fn status_text_covers_all_connection_and_activity_states() {
        let pal = PopoverPalette::resolve(true, PopoverAccessibility::default());
        let mut state = PopoverState {
            status: PopoverConnectionStatus::Off,
            ..Default::default()
        };
        assert_eq!(state.status_text(&pal), ("Not connected", pal.ink3));

        state.status = PopoverConnectionStatus::Connecting;
        assert_eq!(state.status_text(&pal), ("Connecting", pal.hold));

        state.status = PopoverConnectionStatus::Unreachable("refused".into());
        assert_eq!(state.status_text(&pal), ("Not reachable", pal.cutaway));

        // Connected + idle + mic closed => Ready / landed.
        state.status = PopoverConnectionStatus::Connected;
        state.activity_label = PopoverBuddyActivity::Idle;
        state.listening = false;
        state.live = false;
        assert_eq!(state.status_text(&pal), ("Ready", pal.landed));

        // Brain says Listening between tasks while mic is closed => still Ready.
        state.activity_label = PopoverBuddyActivity::Listening;
        assert_eq!(state.status_text(&pal), ("Ready", pal.landed));

        // Mic opens => Listening / canopy.
        state.listening = true;
        assert_eq!(state.status_text(&pal), ("Listening", pal.canopy));

        // Working / Waiting / Error / Done take precedence.
        state.listening = false;
        state.activity_label = PopoverBuddyActivity::Waiting;
        assert_eq!(state.status_text(&pal), ("Waiting for you", pal.hold));

        state.activity_label = PopoverBuddyActivity::Error;
        assert_eq!(state.status_text(&pal), ("Error", pal.cutaway));

        state.activity_label = PopoverBuddyActivity::Done;
        assert_eq!(state.status_text(&pal), ("Done", pal.landed));
    }

    #[test]
    fn mode_description_respects_scripted_demo_override_except_guide() {
        let mut state = PopoverState {
            provider_scripted: true,
            mode: AgentMode::Background,
            ..Default::default()
        };
        assert_eq!(state.mode_description(), DEMO_MODE_NOTE);

        state.mode = AgentMode::DryRun;
        assert_eq!(state.mode_description(), DEMO_MODE_NOTE);

        state.mode = AgentMode::Drive;
        assert_eq!(state.mode_description(), DEMO_MODE_NOTE);

        state.mode = AgentMode::Guide;
        assert_eq!(state.mode_description(), mode_note(AgentMode::Guide));

        state.provider_scripted = false;
        state.mode = AgentMode::Drive;
        assert_eq!(state.mode_description(), mode_note(AgentMode::Drive));
    }

    #[test]
    fn drive_consent_gates_mode_switching() {
        let mut state = PopoverState {
            drive_consent: false,
            mode: AgentMode::Background,
            ..Default::default()
        };
        assert!(!state.try_set_mode(AgentMode::Drive));
        assert_eq!(state.mode, AgentMode::Background);

        state.drive_consent = true;
        assert!(state.try_set_mode(AgentMode::Drive));
        assert_eq!(state.mode, AgentMode::Drive);
    }

    #[test]
    fn shortcut_notice_prefers_talk_moved_note_as_dismissable() {
        let mut state = PopoverState {
            shortcut_note: Some("Shortcut held by another app".into()),
            ..Default::default()
        };
        assert_eq!(
            state.active_shortcut_notice(),
            Some(("Shortcut held by another app", false))
        );

        state.talk_moved_note = Some("Talk shortcut moved to Ctrl+Shift+Space".into());
        assert_eq!(
            state.active_shortcut_notice(),
            Some(("Talk shortcut moved to Ctrl+Shift+Space", true))
        );
    }

    #[test]
    fn live_subtitle_shows_persistent_error_only_when_live_is_off() {
        let mut state = PopoverState {
            live: false,
            live_error: Some("Missing API key".into()),
            live_detail: Some("Connected to Realtime".into()),
            ..Default::default()
        };
        assert_eq!(
            state.live_subtitle(),
            LiveSubtitle::Error("Missing API key")
        );

        state.live = true;
        assert_eq!(
            state.live_subtitle(),
            LiveSubtitle::Active("Connected to Realtime")
        );

        state.live_detail = None;
        assert_eq!(
            state.live_subtitle(),
            LiveSubtitle::Active(DEFAULT_LIVE_ON_SUBTITLE)
        );

        state.live = false;
        state.live_error = None;
        assert_eq!(
            state.live_subtitle(),
            LiveSubtitle::Idle(DEFAULT_LIVE_OFF_SUBTITLE)
        );
    }

    #[test]
    fn format_elapsed_duration_and_ago_match_popover_rules() {
        assert_eq!(format_elapsed(-5.0), "0:00");
        assert_eq!(format_elapsed(0.0), "0:00");
        assert_eq!(format_elapsed(9.9), "0:09");
        assert_eq!(format_elapsed(65.0), "1:05");
        assert_eq!(format_elapsed(600.0), "10:00");

        assert_eq!(format_duration(0.42), "0.4 s");
        assert_eq!(format_duration(9.94), "9.9 s");
        assert_eq!(format_duration(14.2), "14 s");
        assert_eq!(format_duration(180.0), "3 min");
        assert_eq!(format_duration(7200.0), "2 h");

        // Relative ago: < 60s clamps to "1 m", < 3600s is minutes, < 86400s is hours, >= 86400s is weekday.
        let now = 1_704_240_000.0; // 2024-01-03 00:00:00 UTC (Wednesday)
        assert_eq!(format_ago(now - 10.0, now, 0), "1 m");
        assert_eq!(format_ago(now - 900.0, now, 0), "15 m");
        assert_eq!(format_ago(now - 7200.0, now, 0), "2 h");
        // 2024-01-01 00:00:00 UTC was Monday.
        assert_eq!(format_ago(1_704_067_200.0, now, 0), "Mon");
        // 1970-01-01 00:00:00 UTC was Thursday.
        assert_eq!(weekday_short_from_unix(0.0, 0), "Thu");
    }

    #[test]
    fn preferred_size_grows_clamps_scrolls_and_shrinks_within_screen_limit() {
        let limit = Some(937.0);
        let idle = compute_preferred_size(260.0, 120.0, limit);
        assert_eq!(idle.size, Vec2::new(POPOVER_WIDTH, 380.0));
        assert!(!idle.scrolls);
        assert_eq!(idle.activity_viewport_height, 120.0);

        let tall = compute_preferred_size(260.0, 1440.0, limit);
        assert_eq!(tall.size, Vec2::new(POPOVER_WIDTH, 937.0));
        assert!(tall.scrolls);
        assert_eq!(tall.activity_viewport_height, 677.0);

        let shrunk = compute_preferred_size(260.0, 120.0, limit);
        assert_eq!(shrunk, idle);

        // Unbounded preview/screenshot mode never scrolls.
        let preview = compute_preferred_size(260.0, 1440.0, None);
        assert_eq!(preview.size, Vec2::new(POPOVER_WIDTH, 1700.0));
        assert!(!preview.scrolls);
    }

    #[test]
    fn step_pulse_and_accessibility_helpers() {
        assert_eq!(step_pulse_alpha(1.25, true), 1.0);
        let animated = step_pulse_alpha(0.0, false);
        assert!((animated - 1.0).abs() < 1e-6);
        let trough = step_pulse_alpha(std::f64::consts::PI / 4.0, false);
        assert!(trough.abs() < 1e-5);

        let step = PopoverStep::new("c1", "Click Save", PopoverStepStatus::Done, 420.0);
        assert_eq!(step.accessibility_value(), "done, 0.4 seconds");

        let shortcut = TalkShortcutDisplay::new("⌃⇧Space", "Control Shift Space");
        assert_eq!(shortcut.talk_help(), "Talk: hold ⌃⇧Space");
        assert_eq!(
            shortcut.accessibility_label(),
            "Talk shortcut: hold Control Shift Space, from any app"
        );
    }

    #[test]
    fn reduce_transparency_forces_opaque_surface() {
        let translucent = PopoverPalette::resolve(true, PopoverAccessibility::default());
        assert!(translucent.surface_alpha() < 1.0);

        let opaque = PopoverPalette::resolve(
            true,
            PopoverAccessibility {
                reduce_transparency: true,
                increase_contrast: false,
                reduce_motion: false,
            },
        );
        assert_eq!(opaque.surface_alpha(), 1.0);
    }

    #[test]
    fn headless_popover_renders_both_themes_focuses_ask_and_dispatches_offer_check_once() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let now = 1_704_240_000.0;
        let mut state = PopoverState {
            status: PopoverConnectionStatus::Connected,
            sending_text: "Sending screen to OpenAI".into(),
            connected_remote_note: Some("Brain running on workstation.local".into()),
            model_offer: Some(PopoverModelOffer {
                provider: Some("OpenAI".into()),
                title: "Use OpenAI".into(),
                note: "Your OpenAI key is already saved.".into(),
            }),
            chatgpt_sign_in: ChatGptSignInState::Unchecked,
            talk_moved_note: Some("Talk shortcut moved to Ctrl+Shift+Space".into()),
            update_note: Some("Version 0.4.0 is available".into()),
            answer: Some("Done. I clicked the Save button.".into()),
            answer_note: Some("Copied".into()),
            current: Some(PopoverTaskRecord {
                id: "t1".into(),
                title: "Export quarterly summary".into(),
                state: PopoverTaskState::Active,
                started_unix_secs: now - 14.0,
                ended_unix_secs: None,
                steps: vec![
                    PopoverStep::new("s1", "Focused spreadsheet", PopoverStepStatus::Done, 310.0),
                    PopoverStep::new(
                        "s2",
                        "Opening Export dialog",
                        PopoverStepStatus::Active,
                        0.0,
                    ),
                    PopoverStep::new("s3", "Confirm overwrite", PopoverStepStatus::Waiting, 0.0),
                    PopoverStep::new("s4", "Verify file saved", PopoverStepStatus::Todo, 0.0),
                ],
            }),
            recent: vec![
                PopoverTaskRecord {
                    id: "r1".into(),
                    title: "Mute music and open release notes".into(),
                    state: PopoverTaskState::Done,
                    started_unix_secs: now - 180.0,
                    ended_unix_secs: Some(now - 178.4),
                    steps: Vec::new(),
                },
                PopoverTaskRecord {
                    id: "r2".into(),
                    title: "Send draft message".into(),
                    state: PopoverTaskState::Stopped,
                    started_unix_secs: now - 7200.0,
                    ended_unix_secs: Some(now - 7188.0),
                    steps: Vec::new(),
                },
            ],
            ..Default::default()
        };
        let mut view = PopoverViewState::new(Some(620.0));

        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 900.0))),
            ..Default::default()
        };

        // Pass 1 (Dark): requests Ask focus and emits CheckChatGptPlan once.
        ctx.set_theme(egui::ThemePreference::Dark);
        let mut first_resp = None;
        let mut out = ctx.run_ui(raw.clone(), |ui| {
            first_resp = Some(show_floating_popover(
                ui.ctx(),
                Pos2::new(24.0, 24.0),
                &mut state,
                &mut view,
                now,
            ));
        });
        out.textures_delta.clear();
        let first = first_resp.expect("popover rendered");
        assert!((first.rect.width() - POPOVER_WIDTH).abs() <= 2.0);
        assert!(first.actions.contains(&PopoverAction::CheckChatGptPlan));
        assert!(view.chrome_height > 0.0);
        assert!(view.activity_height > 0.0);

        // Pass 2 (Light): Ask field now holds focus, and CheckChatGptPlan is not re-emitted.
        ctx.set_theme(egui::ThemePreference::Light);
        let mut second_resp = None;
        let mut out = ctx.run_ui(raw, |ui| {
            second_resp = Some(show_floating_popover(
                ui.ctx(),
                Pos2::new(24.0, 24.0),
                &mut state,
                &mut view,
                now,
            ));
        });
        out.textures_delta.clear();
        let second = second_resp.expect("popover rendered in light mode");
        assert!(second.ask_focused);
        assert!(!second.actions.contains(&PopoverAction::CheckChatGptPlan));
    }

    #[test]
    fn long_task_overflows_into_scroll_within_maximum_height_then_shrinks_back() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let now = 1_704_240_000.0;
        let mut state = PopoverState {
            status: PopoverConnectionStatus::Connected,
            sending_text: "Ready".into(),
            ..Default::default()
        };
        let mut view = PopoverViewState::new(Some(640.0));
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 900.0))),
            ..Default::default()
        };

        // Settle idle state.
        let mut idle_plan = view.preferred_size();
        for _ in 0..3 {
            let mut out = ctx.run_ui(raw.clone(), |ui| {
                idle_plan = show_popover(ui, &mut state, &mut view, now).size_plan;
            });
            out.textures_delta.clear();
        }
        assert!(!idle_plan.scrolls);
        assert!(idle_plan.size.y < 640.0);

        // Add a 60-step active task (mirrors PopoverLayoutTests.swift).
        state.current = Some(PopoverTaskRecord {
            id: "1".into(),
            title: "Test".into(),
            state: PopoverTaskState::Active,
            started_unix_secs: now - 5.0,
            ended_unix_secs: None,
            steps: (1..=60)
                .map(|i| {
                    PopoverStep::new(
                        i.to_string(),
                        format!("Step {i}"),
                        PopoverStepStatus::Done,
                        100.0,
                    )
                })
                .collect(),
        });
        let mut tall_plan = view.preferred_size();
        for _ in 0..3 {
            let mut out = ctx.run_ui(raw.clone(), |ui| {
                tall_plan = show_popover(ui, &mut state, &mut view, now).size_plan;
            });
            out.textures_delta.clear();
        }
        assert!(tall_plan.scrolls);
        assert_eq!(tall_plan.size.y, 640.0);

        // End the task and confirm the popover shrinks back to idle height.
        state.current = None;
        let mut shrunk_plan = view.preferred_size();
        for _ in 0..3 {
            let mut out = ctx.run_ui(raw.clone(), |ui| {
                shrunk_plan = show_popover(ui, &mut state, &mut view, now).size_plan;
            });
            out.textures_delta.clear();
        }
        assert!(!shrunk_plan.scrolls);
        assert!((shrunk_plan.size.y - idle_plan.size.y).abs() <= 1.0);
    }

    #[test]
    fn truncate_middle_and_clamp_display_lines_preserve_bounds() {
        assert_eq!(truncate_middle("short", 10), "short");
        let truncated = truncate_middle("Open quarterly revenue spreadsheet", 15);
        assert_eq!(truncated.chars().count(), 15);
        assert!(truncated.contains('…'));

        assert_eq!(clamp_display_lines("a\nb\nc", 6), "a\nb\nc");
        assert_eq!(
            clamp_display_lines("1\n2\n3\n4\n5\n6\n7\n8", 6),
            "1\n2\n3\n4\n5\n6…"
        );
    }

    #[test]
    fn problem_answer_and_brain_problem_states_render_cleanly() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let now = 1_704_240_000.0;
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 900.0))),
            ..Default::default()
        };

        for status in [
            PopoverConnectionStatus::Connecting,
            PopoverConnectionStatus::Unreachable("connection refused".into()),
        ] {
            let mut state = PopoverState {
                status,
                brain_note: Some("Starting the local brain...".into()),
                answer: Some("Could not reach the model.".into()),
                answer_is_problem: true,
                live: false,
                live_error: Some("Voice stays local: Live is off".into()),
                shortcut_note: Some("Another app holds Ctrl+Shift+Space".into()),
                ..Default::default()
            };
            assert!(state.shows_brain_problem());
            assert!(!state.shows_sending());
            let mut view = PopoverViewState::new(None);
            let mut rect = Rect::NOTHING;
            let mut out = ctx.run_ui(raw.clone(), |ui| {
                rect = show_popover(ui, &mut state, &mut view, now).rect;
            });
            out.textures_delta.clear();
            assert!((rect.width() - POPOVER_WIDTH).abs() <= 2.0);
            assert!(rect.height() > 100.0);
        }
    }
}
