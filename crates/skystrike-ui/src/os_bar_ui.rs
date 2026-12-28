//! Floating command bar, reply/notice sheet, live audio ridge wave, and IPC state machine
//! in pure Rust `egui`.
//!
//! Clean-room port of OpenSky's `app/bar.js`, `app/bar.css`, and the companion `app/wave.js`
//! mountain-ridge loudness visualizer used directly by the bar, styled with PWDS 2026
//! Dark-Studio / Light tokens harmonized with `crate::theme::Palette`:
//! - Single-row floating command bar (`42 px` tall, `240 px` compact idle, `320 px` typing,
//!   `190 px` listening-empty, `352 px` sheet/settings, `220..=400 px` dynamic transcript width).
//! - Grow-before-expand / deferred-shrink (`430 ms`) transparent-window resize controller
//!   ([`BarSizeController`]) so rounded edges never clip during animations.
//! - Declarative IPC boundary ([`MainEvent`] inbound, [`BarCommand`] outbound) covering every
//!   bar lifecycle transition, lesson/workflow editing, deferred offers, update progress,
//!   voice session versioning, display-capture epochs, and monitor-scroll sampling.
//! - Safe reply markdown-lite parser ([`parse_reply`]) allowing only `**bold**`, bullet and
//!   1–2 digit numbered lists (years stay plain text), stripped headings, and `https://` links
//!   (never `http://`, `javascript:`, or `file:`), plus incremental block merging that keeps
//!   unchanged blocks intact while streaming.
//! - Two-layer ice + primary-ink mountain-ridge audio wave ([`WaveState`], [`paint_wave`])
//!   driven by PCM16 microphone loudness with `prefers-reduced-motion` support.

use std::time::Duration;

use egui::{
    Align, Color32, CornerRadius, CursorIcon, Id, Key, Layout, Margin, Mesh, Order, Pos2, Rect,
    RichText, ScrollArea, Sense, Shadow, Stroke, StrokeKind, Ui, Vec2,
};
use serde::{Deserialize, Serialize};

use crate::theme::{Palette, font_body, font_semibold, palette};

// ---------------------------------------------------------------------------
// Layout, Motion & Timing Constants (mirrors bar.css / bar.js / tokens.css)
// ---------------------------------------------------------------------------

/// Default compact width of the idle command bar (logical px).
pub const COMPACT_BAR_WIDTH: f32 = 240.0;
/// Bar width when the user is typing in the idle prompt field (logical px).
pub const TYPING_BAR_WIDTH: f32 = 320.0;
/// Bar width while listening before any words have been heard (logical px).
pub const LISTENING_EMPTY_WIDTH: f32 = 190.0;
/// Bar width when a reply/notice/offer/update sheet or settings panel is open (logical px).
pub const SHEET_BAR_WIDTH: f32 = 352.0;
/// Minimum dynamic width when measuring status, hint, paused, or transcript text (logical px).
pub const MIN_DYNAMIC_WIDTH: f32 = 220.0;
/// Maximum dynamic width when measuring status, hint, paused, or transcript text (logical px).
pub const MAX_DYNAMIC_WIDTH: f32 = 400.0;
/// Fixed height of the single-row command bar (`--command-height: 42px`).
pub const COMMAND_HEIGHT: f32 = 42.0;
/// Fallback available screen height when the host reports zero (logical px).
pub const DEFAULT_AVAILABLE_HEIGHT: f32 = 800.0;
/// Vertical margin reserved outside the bar/sheet inside the screen work area (logical px).
pub const ROOM_MARGIN: f32 = 24.0;
/// Minimum sheet room even on very short displays (logical px).
pub const MIN_SHEET_ROOM: f32 = 160.0;
/// Maximum height of the scrollable `.reply` region (logical px).
pub const REPLY_MAX_HEIGHT: f32 = 262.0;

/// Full width of the live `#wave` canvas when no words have been heard yet.
pub const WAVE_WIDTH_WIDE: f32 = 104.0;
/// Compact width of the live `#wave` canvas once transcript text appears (`.heard #wave`).
pub const WAVE_WIDTH_HEARD: f32 = 56.0;
/// Height of the `#wave` canvas (logical px).
pub const WAVE_HEIGHT: f32 = 26.0;
/// Diameter of the `#rec` recording indicator dot (logical px).
pub const REC_DOT_SIZE: f32 = 9.0;
/// Diameter of round bar action buttons (`.rnd`, `#gear`, `#close-reply`, `#go`, `#stop`).
pub const ICON_BUTTON_SIZE: f32 = 30.0;
/// Size of the leading draggable app mark inside `#command`.
pub const APP_ICON_SIZE: f32 = 28.0;
/// Diameter of the `.st` working/done status circle.
pub const STATUS_MARK_SIZE: f32 = 20.0;
/// Horizontal gap between command row items (`gap: 9px`).
pub const COMMAND_GAP: f32 = 9.0;
/// Leading padding inside `#command` (`padding: 0 6px 0 7px`).
pub const COMMAND_PAD_LEFT: u8 = 7;
/// Trailing padding inside `#command`.
pub const COMMAND_PAD_RIGHT: u8 = 6;
/// Padding around `#sheet` (`padding: 4px 16px 16px`).
pub const SHEET_PAD_TOP: u8 = 4;
/// Horizontal padding around `#sheet` and `#settings`.
pub const SHEET_PAD_X: u8 = 16;
/// Bottom padding inside `#sheet`.
pub const SHEET_PAD_BOTTOM: u8 = 16;
/// Bottom padding inside `#settings`.
pub const SETTINGS_PAD_BOTTOM: u8 = 8;
/// Estimated width of the `Carry on` button when no rendered measurement is supplied.
pub const DEFAULT_CARRY_BUTTON_WIDTH: f32 = 84.0;

/// Extra width added to measured transcript text while listening (mirrors `extra.listening`).
pub const EXTRA_WIDTH_LISTENING: f32 = 180.0;
/// Base extra width added to measured paused text alongside the `Carry on` button width.
pub const EXTRA_WIDTH_PAUSED_BASE: f32 = 88.0;
/// Default extra width added to measured hint/status/done text.
pub const EXTRA_WIDTH_DEFAULT: f32 = 118.0;

/// Delay before shrinking the transparent OS window after the bar narrows (`430 ms`).
pub const RESIZE_SHRINK_DELAY_MS: f64 = 430.0;
/// Duration a missed/note hint remains visible before reverting (`5000 ms`).
pub const HINT_TIMEOUT_MS: f64 = 5000.0;
/// Duration the done check mark remains visible before reverting (`2000 ms`).
pub const DONE_TIMEOUT_MS: f64 = 2000.0;
/// Delay before displaying a voice startup error so `stop` can clear it cleanly (`60 ms`).
pub const START_ERROR_DELAY_MS: f64 = 60.0;
/// Microphone block silence/stall watchdog timeout (`5000 ms`).
pub const AUDIO_WATCHDOG_MS: f64 = 5000.0;
/// Interval between recording elapsed-time label updates (`500 ms`).
pub const RECORD_TICK_MS: f64 = 500.0;
/// Default PCM sample rate for voice sessions when unspecified.
pub const DEFAULT_SAMPLE_RATE: u32 = 24_000;
/// Maximum wait for monitor frame callbacks before taking a fallback snapshot (`120 ms`).
pub const MONITOR_WAIT_TIMEOUT_MS: f64 = 120.0;
/// Quick UI transition duration (`--motion-quick: 200ms`).
pub const MOTION_QUICK_MS: u64 = 200;
/// Panel resize/movement transition duration (`--motion-move: 400ms`).
pub const MOTION_MOVE_MS: u64 = 400;
/// Maximum number of workflow-learning steps displayed in the prompt placeholder.
pub const LESSON_STEP_TOTAL: u8 = 8;

/// Error message surfaced when Windows refuses screen capture (`NotReadableError`).
pub const SCREEN_REFUSED_WINDOWS_MSG: &str =
    "SkyStrike couldn’t see the screen. Check screen capture in Windows Settings.";
/// Error message surfaced when generic screen capture fails.
pub const SCREEN_FAILED_MSG: &str = "SkyStrike couldn’t see the screen.";
/// Error message surfaced when a window-only capture receives a non-window display surface.
pub const WINDOW_ONLY_MSG: &str =
    "Focus the window, open the bar with your shortcut and type “use this window”.";
/// Sentinel message used when a cancelled async capture attempt aborts.
pub const SCREEN_CANCELLED_MSG: &str = "Cancelled";

// ---------------------------------------------------------------------------
// Corner Radius & Visual Style Tokens (tokens.css + bar.css + ui.css)
// ---------------------------------------------------------------------------

/// Corner radius tokens matching OpenSky's round macOS/Linux defaults vs `.win` compact radii.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BarRadiusTokens {
    pub sheet: u8,
    pub control: u8,
    pub small: u8,
    pub pill: u8,
}

impl BarRadiusTokens {
    /// Rounded pill/sheet geometry used on macOS and Linux.
    #[must_use]
    pub const fn round() -> Self {
        Self {
            sheet: 22,
            control: 10,
            small: 6,
            pill: 255,
        }
    }

    /// Crisper Windows geometry matching `.win` in `tokens.css`.
    #[must_use]
    pub const fn windows() -> Self {
        Self {
            sheet: 12,
            control: 6,
            small: 4,
            pill: 8,
        }
    }

    /// Selects platform-appropriate radius tokens.
    #[must_use]
    pub const fn for_platform(is_windows: bool) -> Self {
        if is_windows {
            Self::windows()
        } else {
            Self::round()
        }
    }
}

/// Accessibility preferences honored by the floating bar (`prefers-reduced-*`, `prefers-contrast`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BarAccessibility {
    pub reduce_transparency: bool,
    pub increase_contrast: bool,
    pub reduce_motion: bool,
}

/// Resolved visual tokens for rendering the floating bar and attached sheets.
#[derive(Debug, Clone, Copy)]
pub struct BarStyleTokens {
    pub surface_top: Color32,
    pub surface_bottom: Color32,
    pub surface_solid: Color32,
    pub line: Color32,
    pub fill: Color32,
    pub fill_hover: Color32,
    pub text: Color32,
    pub text_2: Color32,
    pub text_3: Color32,
    pub primary: Color32,
    pub on_primary: Color32,
    pub ice: Color32,
    pub sky: Color32,
    pub accent_top: Color32,
    pub accent_bottom: Color32,
    pub ok: Color32,
    pub warn: Color32,
    pub stop: Color32,
    pub outline: Color32,
    pub shadow: Shadow,
    pub border_width: f32,
    pub radii: BarRadiusTokens,
}

impl BarStyleTokens {
    /// Derives cohesive bar tokens from the active PWDS 2026 `Palette` and accessibility flags.
    #[must_use]
    pub fn resolve(dark: bool, p: &Palette, a11y: BarAccessibility, is_windows: bool) -> Self {
        let solid = a11y.reduce_transparency || a11y.increase_contrast;
        let border_width = if a11y.increase_contrast { 1.5 } else { 1.0 };
        let radii = BarRadiusTokens::for_platform(is_windows);

        if dark {
            let (surface_top, surface_bottom, surface_solid) = if solid {
                (
                    Color32::from_rgb(0x16, 0x1A, 0x24),
                    Color32::from_rgb(0x11, 0x14, 0x1C),
                    Color32::from_rgb(0x14, 0x18, 0x22),
                )
            } else {
                (
                    Color32::from_rgba_unmultiplied(0x1D, 0x24, 0x34, 245),
                    Color32::from_rgba_unmultiplied(0x10, 0x14, 0x20, 248),
                    Color32::from_rgb(0x14, 0x18, 0x22),
                )
            };
            let line = if a11y.increase_contrast {
                Color32::from_rgba_unmultiplied(0xF3, 0xF5, 0xF8, 108)
            } else {
                Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 31)
            };
            Self {
                surface_top,
                surface_bottom,
                surface_solid,
                line,
                fill: Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 28),
                fill_hover: Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 48),
                text: p.text,
                text_2: p.text_secondary,
                text_3: p.weak_text,
                primary: Color32::WHITE,
                on_primary: Color32::from_rgb(0x0B, 0x0D, 0x11),
                ice: Color32::from_rgb(0x66, 0xD7, 0xFF),
                sky: p.sky_accent,
                accent_top: Color32::from_rgb(0x66, 0xD7, 0xFF),
                accent_bottom: Color32::from_rgb(0x38, 0x44, 0xDF),
                ok: Color32::from_rgb(0x4F, 0xE0, 0xB0),
                warn: Color32::from_rgb(0xFF, 0xC8, 0x61),
                stop: Color32::from_rgb(0xFF, 0x8D, 0x85),
                outline: Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 128),
                shadow: Shadow {
                    offset: [0, 8],
                    blur: 20,
                    spread: 0,
                    color: Color32::from_rgba_unmultiplied(0x02, 0x07, 0x15, 166),
                },
                border_width,
                radii,
            }
        } else {
            let (surface_top, surface_bottom, surface_solid) = if solid {
                (p.surface, p.panel, p.surface)
            } else {
                (
                    Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 246),
                    Color32::from_rgba_unmultiplied(0xF3, 0xF4, 0xF6, 248),
                    p.surface,
                )
            };
            let line = if a11y.increase_contrast {
                Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 96)
            } else {
                p.border
            };
            Self {
                surface_top,
                surface_bottom,
                surface_solid,
                line,
                fill: p.control,
                fill_hover: p.control_hover,
                text: p.text,
                text_2: p.text_secondary,
                text_3: p.weak_text,
                primary: p.accent,
                on_primary: p.accent_ink,
                ice: p.sky_accent,
                sky: p.sky_accent,
                accent_top: p.sky_accent,
                accent_bottom: p.accent,
                ok: p.ok_dot,
                warn: p.warn_text,
                stop: p.danger_fill,
                outline: p.border,
                shadow: Shadow {
                    offset: [0, 6],
                    blur: 18,
                    spread: 0,
                    color: Color32::from_rgba_unmultiplied(0x0F, 0x17, 0x2A, 48),
                },
                border_width,
                radii,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Core Domain Types
// ---------------------------------------------------------------------------

/// High-level activity mode of the floating bar (mirrors `mode` in `bar.js`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BarMode {
    #[default]
    Idle,
    Listening,
    Working,
    Waiting,
    Paused,
    Recording,
    Done,
}

impl BarMode {
    /// Returns `true` for modes considered actively running inside `refresh()`.
    #[must_use]
    pub const fn is_active_mode(self) -> bool {
        matches!(self, Self::Listening | Self::Working | Self::Waiting)
    }
}

/// Microphone permission state reported in [`BarPrefs`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MicPermission {
    Ready,
    Test,
    Denied,
    #[default]
    Unknown,
}

impl MicPermission {
    /// Mirrors `["ready", "test"].includes(prefs.permissions.mic)`.
    #[must_use]
    pub const fn allows_auto_listen(self) -> bool {
        matches!(self, Self::Ready | Self::Test)
    }
}

/// Subset of host preferences controlling bar affordances and auto-listen gating.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BarPrefs {
    pub one_window: bool,
    pub wayland: bool,
    pub voice_enabled: bool,
    pub onboarded: bool,
    pub configured: bool,
    pub auto_listen: bool,
    pub mic_permission: MicPermission,
    pub platform_windows: bool,
    pub platform_linux: bool,
    pub lang: String,
}

impl Default for BarPrefs {
    fn default() -> Self {
        Self {
            one_window: false,
            wayland: false,
            voice_enabled: true,
            onboarded: true,
            configured: true,
            auto_listen: false,
            mic_permission: MicPermission::Unknown,
            platform_windows: cfg!(target_os = "windows"),
            platform_linux: cfg!(target_os = "linux"),
            lang: "en".to_owned(),
        }
    }
}

/// Active workflow-learning session metadata displayed inside the prompt bar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LessonState {
    pub count: u8,
    pub editor: bool,
    pub draft: String,
}

/// Button descriptor attached to a [`NoticeSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoticeButton {
    pub label: String,
    pub action: String,
    pub page: Option<String>,
}

impl NoticeButton {
    /// Creates a button triggering an IPC action.
    #[must_use]
    pub fn new(label: impl Into<String>, action: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            action: action.into(),
            page: None,
        }
    }

    /// Creates a button that opens a specific Settings sub-page.
    #[must_use]
    pub fn settings(label: impl Into<String>, page: Option<String>) -> Self {
        Self {
            label: label.into(),
            action: "settings".to_owned(),
            page,
        }
    }
}

/// Structured problem, confirmation, offer, or update download notice rendered in `#sheet`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoticeSpec {
    pub title: String,
    pub text: String,
    pub left: Option<NoticeButton>,
    pub right: Option<NoticeButton>,
    pub progress: Option<f32>,
    pub update_request: Option<u64>,
    pub close_action: Option<String>,
    pub seen_action: Option<String>,
}

impl NoticeSpec {
    /// Builds a simple error/failure notice with an `OK` dismiss button (mirrors `fail(e)`).
    #[must_use]
    pub fn failure(reason_text: impl Into<String>) -> Self {
        Self {
            title: "That didn’t work".to_owned(),
            text: reason_text.into(),
            left: None,
            right: Some(NoticeButton::new("OK", "dismiss")),
            progress: None,
            update_request: None,
            close_action: None,
            seen_action: None,
        }
    }
}

/// Kind of content currently displayed in the dropdown `#sheet`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SheetKind {
    Reply,
    Notice,
    Offer,
    Update,
}

/// Active dropdown sheet state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SheetState {
    pub kind: SheetKind,
    pub reply_text: String,
    pub reply_blocks: Vec<ReplyBlock>,
    pub notice: Option<NoticeSpec>,
    pub scroll_y: f32,
}

/// Screen-reader practice cue delivered from the main process (`case "practice"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PracticeCue {
    pub title: String,
    pub text: String,
    pub button: String,
}

impl PracticeCue {
    /// Builds the combined accessible description matching `bar.js`.
    #[must_use]
    pub fn aria_description(&self) -> String {
        format!(
            "{} {} Press Shift+Tab for {}.",
            self.title, self.text, self.button
        )
    }
}

/// Payload variant for `MainEvent::End` (mirrors `finish({ kind, text, notice })`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EndKind {
    Notice,
    Paused,
    Missed,
    Note,
    Reply,
    Done,
}

/// Completion payload sent by the main process when a turn ends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EndPayload {
    pub kind: EndKind,
    pub text: String,
    pub notice: Option<NoticeSpec>,
}

/// Download progress update for the `update` sheet (`case "update"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpdateProgress {
    pub percent: f32,
    pub initial_notice: Option<NoticeSpec>,
}

/// Voice session parameters returned by the main process when starting voice capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceSession {
    pub rate: u32,
    pub capture: bool,
}

impl Default for VoiceSession {
    fn default() -> Self {
        Self {
            rate: DEFAULT_SAMPLE_RATE,
            capture: false,
        }
    }
}

/// Normalized crop rectangle (`0..=1000` per axis, matching `bar.js` `media("crop", r)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CropRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

/// Kind of screen media request (`case "media"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MediaKind {
    Frame,
    Zoom,
    Crop,
    Record,
}

/// Media capture request from the main process.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaRequest {
    pub id: u64,
    pub kind: MediaKind,
    pub arg_str: Option<String>,
    pub crop: Option<CropRect>,
    pub record_secs: Option<u32>,
    pub fresh: bool,
    pub window_only: bool,
}

/// Focusable endpoint inside the command bar for Tab crossover (`case "focus"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FocusTarget {
    Input,
    LastBarButton,
}

/// Modifier key snapshot for `type_instead` and `handle_tab`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeyMods {
    pub ctrl: bool,
    pub alt: bool,
    pub meta: bool,
    pub shift: bool,
}

impl KeyMods {
    /// Returns `true` when any command modifier (Ctrl, Alt, or Meta/Super) is held.
    #[must_use]
    pub const fn has_shortcut_mod(self) -> bool {
        self.ctrl || self.alt || self.meta
    }
}

/// Inbound UI events sent from the main process to the bar (`sky.on("ui", ...)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MainEvent {
    Prefs(BarPrefs),
    OpenSettings(Option<String>),
    Practice(Option<PracticeCue>),
    Focus(FocusTarget),
    Opened,
    Draft(String),
    Lesson(Option<LessonState>),
    Listen { trial_id: Option<String> },
    Review(bool),
    Status(String),
    Listening,
    Answering(String),
    Partial(String),
    Record(u32),
    End(EndPayload),
    Busy(bool),
    Offer(Option<NoticeSpec>),
    Update(UpdateProgress),
    Reset,
    Release,
    Cancel,
    Media(MediaRequest),
}

/// Declarative outbound commands emitted by [`BarState`] and the `egui` renderer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BarCommand {
    Resize {
        width: f32,
        height: f32,
    },
    SubmitCommand {
        text: String,
        editor: bool,
    },
    Warm,
    Stop {
        reason: Option<String>,
    },
    Next {
        action: String,
        update_request: Option<u64>,
    },
    Hide,
    OpenLink {
        url: String,
    },
    RequestPermission {
        kind: String,
    },
    StartVoice {
        automatic: bool,
        trial_id: Option<String>,
    },
    OpenSettings {
        page: Option<String>,
    },
    CloseSettings,
    SettingsBack,
    AudioChunk {
        data: Vec<u8>,
    },
    ReleaseDisplay,
    RequestCapture,
    StartRecorder {
        seconds: u32,
    },
    StopRecorder,
    MediaResult {
        id: u64,
        error: Option<String>,
    },
    Announce {
        text: String,
    },
    FocusChanged {
        target: FocusTarget,
    },
}

// ---------------------------------------------------------------------------
// Safe Reply Markdown-Lite Parser & Incremental Block Diff
// ---------------------------------------------------------------------------

/// Inline span inside a parsed AI reply paragraph or list item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReplyInline {
    Text(String),
    Bold(String),
    /// Guaranteed to begin with `https://` and have trailing sentence punctuation stripped.
    Link(String),
}

/// Block element inside a parsed AI reply (`.reply` in `bar.js`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReplyBlock {
    Paragraph(Vec<ReplyInline>),
    List {
        ordered: bool,
        /// Starting ordinal for ordered lists (preserved across blank lines / bullet breaks).
        start: Option<u32>,
        items: Vec<Vec<ReplyInline>>,
    },
}

/// Strips `**bold**` markers and leading markdown heading hashes (`#..######`) for screen readers.
#[must_use]
pub fn without_marks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (idx, line) in text.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let stripped = strip_heading_prefix(line);
        push_stripped_bold_marks(stripped, &mut out);
    }
    out
}

fn strip_heading_prefix(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
        i += 1;
    }
    let hash_start = i;
    while i < bytes.len() && bytes[i] == b'#' {
        i += 1;
    }
    let hashes = i - hash_start;
    if (1..=6).contains(&hashes) && i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
        while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
            i += 1;
        }
        return &line[i..];
    }
    line
}

fn push_stripped_bold_marks(line: &str, out: &mut String) {
    let mut rest = line;
    while let Some(start) = rest.find("**") {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + 2..];
        if let Some(end) = after_start.find("**")
            && end > 0
            && !after_start[..end].contains('*')
        {
            out.push_str(&after_start[..end]);
            rest = &after_start[end + 2..];
        } else {
            out.push_str("**");
            rest = after_start;
        }
    }
    out.push_str(rest);
}

/// Parses inline `**bold**` and `https://...` spans (mirrors `inline()` in `bar.js`).
///
/// Only `https://` URLs are promoted to links; `http://`, `javascript:`, `file:`, etc. remain
/// inert plain text. Trailing `.,;:!?` punctuation and delimiters `<>"”)]` are excluded.
#[must_use]
pub fn parse_inline(text: &str) -> Vec<ReplyInline> {
    let mut spans = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut plain_start = 0;
    let mut i = 0;

    while i < len {
        if bytes[i] != b'*' && bytes[i] != b'h' {
            i += 1;
            continue;
        }

        let rest = &text[i..];

        // **bold** (no newlines, no nested asterisks, non-empty inner text)
        if bytes[i] == b'*'
            && rest.starts_with("**")
            && let Some(end_rel) = rest[2..].find("**")
        {
            let inner = &rest[2..2 + end_rel];
            if !inner.is_empty() && !inner.contains('*') && !inner.contains('\n') {
                if plain_start < i {
                    spans.push(ReplyInline::Text(text[plain_start..i].to_owned()));
                }
                spans.push(ReplyInline::Bold(inner.to_owned()));
                i += 4 + end_rel;
                plain_start = i;
                continue;
            }
        }

        // https:// link (excludes whitespace and <>"”)], trims trailing .,;:!?)
        if bytes[i] == b'h' && rest.starts_with("https://") {
            let body_start = "https://".len();
            let mut end_rel = body_start;
            for (offset, ch) in rest[body_start..].char_indices() {
                if ch.is_whitespace() || matches!(ch, '<' | '>' | '"' | '”' | ')' | ']') {
                    break;
                }
                end_rel = body_start + offset + ch.len_utf8();
            }
            let url = rest[..end_rel].trim_end_matches(['.', ',', ';', ':', '!', '?']);
            if url.len() > body_start {
                if plain_start < i {
                    spans.push(ReplyInline::Text(text[plain_start..i].to_owned()));
                }
                spans.push(ReplyInline::Link(url.to_owned()));
                i += url.len();
                plain_start = i;
                continue;
            }
        }

        i += 1;
    }

    if plain_start < len {
        spans.push(ReplyInline::Text(text[plain_start..len].to_owned()));
    }
    spans
}

/// Parses a line as either an unordered bullet (`-`, `*`, `•`) or a 1–2 digit numbered item.
/// Four-digit years like `2026. Launch` deliberately remain plain paragraph text.
fn parse_list_line(line: &str) -> Option<(bool, Option<u32>, &str)> {
    let trimmed = line.trim_start();
    let mut chars = trimmed.char_indices();
    let (_, first) = chars.next()?;

    // Unordered bullet
    if matches!(first, '-' | '*' | '•') {
        let after_bullet = &trimmed[first.len_utf8()..];
        let content = after_bullet.strip_prefix([' ', '\t'])?.trim_start();
        if !content.is_empty() {
            return Some((false, None, content));
        }
        return None;
    }

    // Ordered 1..=2 digit item followed by '.' or ')' and whitespace
    if first.is_ascii_digit() {
        let mut digit_end = first.len_utf8();
        let mut digits = 1;
        for (idx, ch) in trimmed[digit_end..].char_indices() {
            if ch.is_ascii_digit() {
                digits += 1;
                if digits > 2 {
                    return None;
                }
                digit_end += ch.len_utf8();
            } else {
                let delim_pos = digit_end + idx;
                if matches!(ch, '.' | ')') {
                    let after_delim = &trimmed[delim_pos + ch.len_utf8()..];
                    let content = after_delim.strip_prefix([' ', '\t'])?.trim_start();
                    if !content.is_empty() {
                        let start = trimmed[..digit_end].parse::<u32>().ok()?;
                        return Some((true, Some(start), content));
                    }
                }
                return None;
            }
        }
    }

    None
}

/// Parses an untrusted AI reply into safe structured blocks (mirrors `reply()` in `bar.js`).
#[must_use]
pub fn parse_reply(text: &str) -> Vec<ReplyBlock> {
    let mut blocks: Vec<ReplyBlock> = Vec::new();
    let mut in_list_kind: Option<bool> = None;

    for line in text.split('\n') {
        if let Some((ordered, start, content)) = parse_list_line(line) {
            let parsed_items = parse_inline(content);
            if in_list_kind == Some(ordered)
                && let Some(ReplyBlock::List { items, .. }) = blocks.last_mut()
            {
                items.push(parsed_items);
                continue;
            }
            in_list_kind = Some(ordered);
            blocks.push(ReplyBlock::List {
                ordered,
                start: if ordered { start } else { None },
                items: vec![parsed_items],
            });
            continue;
        }

        in_list_kind = None;
        let trimmed = line.trim();
        let plain = strip_heading_prefix(trimmed);
        if !plain.is_empty() {
            blocks.push(ReplyBlock::Paragraph(parse_inline(plain)));
        }
    }

    blocks
}

/// Truncates or updates `current` in place to match `next`, returning exact mutation count.
/// Unchanged blocks stay in place so streaming updates preserve selection and scroll stability
/// (mirrors the incremental child diff in `showReply()`).
pub fn sync_reply_blocks(current: &mut Vec<ReplyBlock>, next: Vec<ReplyBlock>) -> usize {
    let next_len = next.len();
    let mut changes = 0;
    let mut iter = next.into_iter();
    let common = current.len().min(next_len);

    for slot in current.iter_mut().take(common) {
        if let Some(candidate) = iter.next()
            && *slot != candidate
        {
            *slot = candidate;
            changes += 1;
        }
    }

    if next_len > current.len() {
        changes += next_len - current.len();
        current.extend(iter);
    } else if current.len() > next_len {
        changes += current.len() - next_len;
        current.truncate(next_len);
    }

    changes
}

// ---------------------------------------------------------------------------
// Window Resize Controller (grow-before, shrink-after-430ms)
// ---------------------------------------------------------------------------

/// Scheduled delayed shrink target matching `shrink = setTimeout(..., 430)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PendingShrink {
    pub width: f32,
    pub height: f32,
    pub due_ms: f64,
}

/// Manages transparent-window resizing so edges never clip during width/height transitions.
#[derive(Debug, Clone, PartialEq)]
pub struct BarSizeController {
    pub current_width: f32,
    pub current_height: f32,
    pub room: f32,
    pub pending_shrink: Option<PendingShrink>,
}

impl Default for BarSizeController {
    fn default() -> Self {
        Self::new()
    }
}

impl BarSizeController {
    /// Initializes at the compact `240 x 42` resting bar size with default screen room.
    #[must_use]
    pub fn new() -> Self {
        Self {
            current_width: COMPACT_BAR_WIDTH,
            current_height: COMMAND_HEIGHT,
            room: compute_sheet_room(DEFAULT_AVAILABLE_HEIGHT),
            pending_shrink: None,
        }
    }

    /// Recomputes `--room` from `screen.availHeight` (falls back to `800 px` if `<= 0`).
    pub fn set_screen_avail_height(&mut self, avail_height: f32) -> f32 {
        self.room = compute_sheet_room(avail_height);
        self.room
    }

    /// Applies an immediate grow to `max(target, current)` and schedules a shrink for `now_ms + 430`.
    /// Returns the immediate resize tuple if dimensions changed.
    pub fn fit(
        &mut self,
        wanted_width: f32,
        measured_height: f32,
        now_ms: f64,
    ) -> Option<(f32, f32)> {
        if measured_height <= 0.0 || !measured_height.is_finite() {
            return None;
        }
        let target_w = wanted_width.max(1.0);
        let target_h = measured_height.max(1.0);
        let grow_w = target_w.max(self.current_width);
        let grow_h = target_h.max(self.current_height);

        let immediate = self.apply_resize(grow_w, grow_h);
        if target_w < self.current_width || target_h < self.current_height {
            self.pending_shrink = Some(PendingShrink {
                width: target_w,
                height: target_h,
                due_ms: now_ms + RESIZE_SHRINK_DELAY_MS,
            });
        } else {
            self.pending_shrink = None;
        }
        immediate
    }

    /// Fires a pending shrink once `now_ms >= due_ms`.
    pub fn poll(&mut self, now_ms: f64) -> Option<(f32, f32)> {
        let pending = self.pending_shrink?;
        if now_ms >= pending.due_ms {
            self.pending_shrink = None;
            return self.apply_resize(pending.width, pending.height);
        }
        None
    }

    fn apply_resize(&mut self, width: f32, height: f32) -> Option<(f32, f32)> {
        if (width - self.current_width).abs() < f32::EPSILON
            && (height - self.current_height).abs() < f32::EPSILON
        {
            return None;
        }
        self.current_width = width;
        self.current_height = height;
        Some((width, height))
    }
}

/// Computes available vertical room for sheets/settings: `max(160, (avail || 800) - 24)`.
#[must_use]
pub fn compute_sheet_room(avail_height: f32) -> f32 {
    let base = if avail_height > 0.0 && avail_height.is_finite() {
        avail_height
    } else {
        DEFAULT_AVAILABLE_HEIGHT
    };
    (base - ROOM_MARGIN).max(MIN_SHEET_ROOM)
}

// ---------------------------------------------------------------------------
// Monitor Sampling & Media Geometry Helpers (from bar.js)
// ---------------------------------------------------------------------------

/// Last video-playback quality sample taken during listening to detect live scrolling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonitorSample {
    pub track_id: u64,
    pub at_ms: f64,
    pub frame_count: u64,
    pub moving: bool,
}

/// Records a monitor playback sample when live & unmuted on a `"monitor"` display surface.
/// Marks `moving = true` when at least 8 frames arrived over `800..=1500 ms` on the same track.
#[must_use]
pub fn note_monitor_sample(
    display_surface: &str,
    live: bool,
    muted: bool,
    track_id: u64,
    frame_count: u64,
    at_ms: f64,
    previous: Option<MonitorSample>,
) -> Option<MonitorSample> {
    if display_surface != "monitor" || !live || muted || frame_count < 1 {
        return None;
    }
    let moving = previous.is_some_and(|prev| {
        let elapsed = at_ms - prev.at_ms;
        prev.track_id == track_id
            && (800.0..=1500.0).contains(&elapsed)
            && frame_count.saturating_sub(prev.frame_count) >= 8
    });
    Some(MonitorSample {
        track_id,
        at_ms,
        frame_count,
        moving,
    })
}

/// Computes source `(sx, sy, sw, sh)` and clamped destination `(dw, dh)` for a `0..=1000` crop.
#[must_use]
pub fn compute_crop_pixels(
    video_w: u32,
    video_h: u32,
    crop: CropRect,
) -> (f32, f32, f32, f32, u32, u32) {
    let wf = video_w as f32;
    let hf = video_h as f32;
    let sx = (wf * crop.x) / 1000.0;
    let sy = (hf * crop.y) / 1000.0;
    let sw = (wf * crop.w) / 1000.0;
    let sh = (hf * crop.h) / 1000.0;
    let dw = (sw.round().max(1.0)) as u32;
    let dh = (sh.round().max(1.0)) as u32;
    (sx, sy, sw, sh, dw, dh)
}

/// Validates that an incoming PCM16 mono audio block is exactly `20 ms` (`rate / 25` bytes).
#[must_use]
pub const fn check_audio_block_size(byte_len: usize, sample_rate: u32) -> bool {
    sample_rate > 0 && byte_len == (sample_rate / 25) as usize
}

/// Validates that a window-only capture request actually selected a `"window"` surface.
pub fn validate_window_only(display_surface: Option<&str>) -> Result<(), &'static str> {
    if display_surface == Some("window") {
        Ok(())
    } else {
        Err(WINDOW_ONLY_MSG)
    }
}

/// Formats seconds as `m:ss` (mirrors `clock(s)` in `record()`).
#[must_use]
pub fn format_clock(seconds: u32) -> String {
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

/// Formats the live recording status label (`Recording, m:ss of m:ss`).
#[must_use]
pub fn format_recording_label(elapsed_secs: u32, total_secs: u32) -> String {
    let clamped = elapsed_secs.min(total_secs);
    format!(
        "Recording, {}:{:02} of {}:{:02}",
        clamped / 60,
        clamped % 60,
        total_secs / 60,
        total_secs % 60
    )
}

/// Estimates text width when no `egui::Painter` galley measurement is available yet.
#[must_use]
pub fn approximate_text_width(text: &str) -> f32 {
    text.chars().count() as f32 * 7.6
}

// ---------------------------------------------------------------------------
// Mountain-Ridge Audio Wave (companion port of opensky/app/wave.js)
// ---------------------------------------------------------------------------

/// Hash function matching `wave.js`.
#[inline]
fn wave_hash(n: f32) -> f32 {
    let s = (n * 127.1).sin() * 43_758.547;
    s - s.floor()
}

/// Smoothstep value noise matching `wave.js`.
#[inline]
fn wave_noise(x: f32) -> f32 {
    let i = x.floor();
    let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    wave_hash(i) * (1.0 - u) + wave_hash(i + 1.0) * u
}

/// 6-octave ridged multifractal used to sculpt the listening voice shape.
#[must_use]
pub fn ridge_noise(x: f32, seed: f32) -> f32 {
    let mut value = 0.0_f32;
    let mut size = 0.56_f32;
    let mut rate = 1.0_f32;
    for octave in 0..6 {
        let sample = wave_noise(x * rate + seed + (octave as f32) * 17.0);
        value += size * (1.0 - (2.0 * sample - 1.0).abs());
        size *= 0.46;
        rate *= 2.07;
    }
    value
}

/// Measures mean-square power and normalized `[0.0, 1.0]` ridge loudness of little-endian PCM16 bytes.
/// Maps roughly `-52 dB .. -16 dB` into `0.0 .. 1.0` matching `measureAudio()` in `wave.js`.
#[must_use]
pub fn measure_audio_pcm16(bytes: &[u8]) -> (f64, f32) {
    let count = bytes.len() / 2;
    if count == 0 {
        return (0.0, 0.0);
    }
    let mut power = 0.0_f64;
    for chunk in bytes.as_chunks::<2>().0 {
        let sample = f64::from(i16::from_le_bytes([chunk[0], chunk[1]]));
        power += sample * sample;
    }
    let mean = power / (count as f64);
    let norm = mean / f64::from(1_u32 << 30) + 1e-9;
    let db = 10.0 * norm.log10();
    let level = ((db + 52.0) / 36.0).clamp(0.0, 1.0) as f32;
    (mean, level)
}

/// Convenience wrapper returning only the normalized `[0.0, 1.0]` loudness level.
#[must_use]
pub fn loudness_pcm16(bytes: &[u8]) -> f32 {
    measure_audio_pcm16(bytes).1
}

/// Smoothed voice-ridge animation state mirroring `class Wave` in `wave.js`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WaveState {
    pub level: f32,
    pub target: f32,
    pub active: bool,
}

impl WaveState {
    /// Creates an idle wave visualizer at level `0.0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            level: 0.0,
            target: 0.0,
            active: false,
        }
    }

    /// Sets the target microphone loudness, clamped to `0.0..=1.0`.
    pub fn set_target(&mut self, level: f32) {
        self.target = if level.is_finite() {
            level.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Activates the wave while listening.
    pub fn start(&mut self) {
        self.active = true;
    }

    /// Stops the wave and resets smoothed levels back to silence.
    pub fn stop(&mut self) {
        self.active = false;
        self.level = 0.0;
        self.target = 0.0;
    }

    /// Advances one animation step (`level += (target - level) * 0.22`).
    pub fn step(&mut self) -> f32 {
        if !self.active {
            return 0.0;
        }
        self.level += (self.target - self.level) * 0.22;
        self.level
    }
}

// ---------------------------------------------------------------------------
// Computed Bar Presentation (mirrors refresh() in bar.js)
// ---------------------------------------------------------------------------

/// Pure derived view-model controlling every widget's visibility, sizing, and labels.
#[derive(Debug, Clone, PartialEq)]
pub struct BarPresentation {
    pub typed: bool,
    pub idle: bool,
    pub running: bool,
    pub recording: bool,
    pub wide: bool,
    pub paged: bool,
    pub listening: bool,
    pub heard: bool,
    pub input_visible: bool,
    pub placeholder: String,
    pub close_reply_visible: bool,
    pub words_visible: bool,
    pub rec_visible: bool,
    pub wave_visible: bool,
    pub wave_width: f32,
    pub gear_visible: bool,
    pub gear_is_close: bool,
    pub gear_expanded: bool,
    pub carry_visible: bool,
    pub mark_visible: bool,
    pub mark_is_ok: bool,
    pub stop_visible: bool,
    pub voice_off: bool,
    pub go_visible: bool,
    pub go_is_send: bool,
    pub go_title: &'static str,
    pub wanted_width: f32,
    pub sheet_room: f32,
    pub last_bar_button: FocusTarget,
}

// ---------------------------------------------------------------------------
// Bar State Machine (mirrors all state & handlers in bar.js)
// ---------------------------------------------------------------------------

/// Recording clock state for `record(seconds)` / `recordTimer`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct RecordingClock {
    started_ms: f64,
    total_secs: u32,
    last_tick_ms: f64,
}

/// Complete sans-IO state machine for OpenSky's floating bar.
#[derive(Debug, Clone)]
pub struct BarState {
    pub prefs: BarPrefs,
    pub lesson: Option<LessonState>,
    pub mode: BarMode,
    pub draft: String,
    pub said: String,
    pub hint: String,
    pub over: bool,
    pub gear_focused: bool,
    pub voice: bool,
    pub audio_ready: bool,
    pub busy: bool,
    pub waiting: bool,
    pub opened: bool,
    pub settled: bool,
    pub settings_open: bool,
    pub settings_page: Option<String>,
    pub settings_paged: bool,
    pub sheet: Option<SheetState>,
    pub offered: Option<NoticeSpec>,
    pub offer_close_action: Option<String>,
    pub update_request: Option<u64>,
    pub practice: Option<PracticeCue>,
    pub last_announcement: String,
    pub accessibility: BarAccessibility,
    pub size: BarSizeController,
    pub wave: WaveState,
    pub focus_input_requested: bool,
    pub focus_last_button_requested: bool,
    pub carry_button_width: f32,
    pub sample_rate: u32,
    pub version: u64,
    pub starting_version: Option<u64>,
    pub display_version: u64,
    pub capture_epoch: u64,
    pub display_open: bool,
    pub display_opening: bool,
    pub recording_active: bool,
    pub last_sample: Option<MonitorSample>,
    pub pending_frame_waiting: bool,
    done_timer_due_ms: Option<f64>,
    start_error_due_ms: Option<(f64, String)>,
    audio_last_block_ms: Option<f64>,
    recording_clock: Option<RecordingClock>,
    now_ms: f64,
}

impl Default for BarState {
    fn default() -> Self {
        Self::new()
    }
}

impl BarState {
    /// Creates a compact idle bar ready to receive preferences and events.
    #[must_use]
    pub fn new() -> Self {
        Self {
            prefs: BarPrefs::default(),
            lesson: None,
            mode: BarMode::Idle,
            draft: String::new(),
            said: String::new(),
            hint: String::new(),
            over: false,
            gear_focused: false,
            voice: false,
            audio_ready: false,
            busy: false,
            waiting: false,
            opened: false,
            settled: false,
            settings_open: false,
            settings_page: None,
            settings_paged: false,
            sheet: None,
            offered: None,
            offer_close_action: None,
            update_request: None,
            practice: None,
            last_announcement: String::new(),
            accessibility: BarAccessibility::default(),
            size: BarSizeController::new(),
            wave: WaveState::new(),
            focus_input_requested: false,
            focus_last_button_requested: false,
            carry_button_width: DEFAULT_CARRY_BUTTON_WIDTH,
            sample_rate: DEFAULT_SAMPLE_RATE,
            version: 0,
            starting_version: None,
            display_version: 0,
            capture_epoch: 0,
            display_open: false,
            display_opening: false,
            recording_active: false,
            last_sample: None,
            pending_frame_waiting: false,
            done_timer_due_ms: None,
            start_error_due_ms: None,
            audio_last_block_ms: None,
            recording_clock: None,
            now_ms: 0.0,
        }
    }

    /// Updates the monotonic clock (in milliseconds) used by timers and resize scheduling.
    pub fn set_clock_ms(&mut self, now_ms: f64) {
        self.now_ms = now_ms;
    }

    /// Computes the full declarative presentation snapshot (`refresh()` + `wantedWidth()`).
    #[must_use]
    pub fn presentation(&self, measured_text_width: f32) -> BarPresentation {
        let typed = !self.draft.trim().is_empty();
        let idle = self.mode == BarMode::Idle;
        let running = self.voice || self.busy || self.mode.is_active_mode();
        let recording = self.mode == BarMode::Recording;
        let has_reply = self
            .sheet
            .as_ref()
            .is_some_and(|s| s.kind == SheetKind::Reply);
        let wide = idle && (self.over || typed || self.settings_open);
        let listening = self.mode == BarMode::Listening;
        let heard = listening && !self.said.is_empty();

        let placeholder = if let Some(lesson) = &self.lesson {
            if lesson.editor {
                "Edit workflow…".to_owned()
            } else {
                format!("Learning · {}/{}", lesson.count, LESSON_STEP_TOTAL)
            }
        } else if has_reply {
            "Ask a follow-up…".to_owned()
        } else if !self.hint.is_empty() {
            self.hint.clone()
        } else if self.prefs.one_window {
            "One window only".to_owned()
        } else {
            "Ask SkyStrike…".to_owned()
        };

        let gear_visible = idle && !self.prefs.wayland;
        let voice_off = self.lesson.is_some()
            || self.prefs.one_window
            || self.prefs.wayland
            || !self.prefs.voice_enabled;

        let go_visible =
            if running || recording || matches!(self.mode, BarMode::Paused | BarMode::Done) {
                false
            } else {
                !(voice_off && !typed)
            };

        let wanted_width = self.wanted_width(measured_text_width);
        let wave_width = if heard {
            WAVE_WIDTH_HEARD
        } else {
            WAVE_WIDTH_WIDE
        };

        BarPresentation {
            typed,
            idle,
            running,
            recording,
            wide,
            paged: self.settings_open && self.settings_paged,
            listening,
            heard,
            input_visible: idle,
            placeholder,
            close_reply_visible: self.lesson.is_none() && has_reply && idle && !running,
            words_visible: !idle && !(listening && self.said.is_empty()),
            rec_visible: recording,
            wave_visible: listening,
            wave_width,
            gear_visible,
            gear_is_close: self.settings_open,
            gear_expanded: wide || self.gear_focused,
            carry_visible: self.mode == BarMode::Paused,
            mark_visible: matches!(self.mode, BarMode::Working | BarMode::Done),
            mark_is_ok: self.mode == BarMode::Done,
            stop_visible: running || recording || self.lesson.is_some(),
            voice_off,
            go_visible,
            go_is_send: typed,
            go_title: if typed { "Send" } else { "Start listening" },
            wanted_width,
            sheet_room: self.size.room,
            last_bar_button: if go_visible || gear_visible {
                FocusTarget::LastBarButton
            } else {
                FocusTarget::Input
            },
        }
    }

    /// Computes desired bar width mirroring `wantedWidth()` in `bar.js`.
    #[must_use]
    pub fn wanted_width(&self, measured_text_width: f32) -> f32 {
        if self.sheet.is_some() || self.settings_open {
            return SHEET_BAR_WIDTH;
        }
        if self.mode == BarMode::Idle && (self.hint.is_empty() || !self.draft.is_empty()) {
            return if self.draft.is_empty() {
                COMPACT_BAR_WIDTH
            } else {
                TYPING_BAR_WIDTH
            };
        }
        if self.mode == BarMode::Listening && self.said.is_empty() {
            return LISTENING_EMPTY_WIDTH;
        }
        let extra = match self.mode {
            BarMode::Listening => EXTRA_WIDTH_LISTENING,
            BarMode::Paused => EXTRA_WIDTH_PAUSED_BASE + self.carry_button_width,
            _ => EXTRA_WIDTH_DEFAULT,
        };
        (measured_text_width.ceil() + extra).clamp(MIN_DYNAMIC_WIDTH, MAX_DYNAMIC_WIDTH)
    }

    /// Sets screen-reader live region text if it changed (mirrors `announce(text)`).
    pub fn announce(&mut self, text: impl Into<String>, out: &mut Vec<BarCommand>) {
        let next = text.into();
        if self.last_announcement != next {
            self.last_announcement = next.clone();
            out.push(BarCommand::Announce { text: next });
        }
    }

    /// Switches bar mode, clears pending hint/done/record timers, and updates wave state.
    pub fn show(&mut self, next: BarMode, text: impl Into<String>, out: &mut Vec<BarCommand>) {
        let text = text.into();
        self.done_timer_due_ms = None;
        self.recording_clock = None;
        self.mode = next;
        self.hint.clear();
        if !matches!(next, BarMode::Idle | BarMode::Listening) {
            self.close_sheet(out);
        }
        if next == BarMode::Listening {
            self.said = text;
            self.wave.start();
            self.announce("Listening", out);
        } else {
            self.said = text.clone();
            self.wave.stop();
            self.announce(text, out);
        }
    }

    /// Answers a pending update prompt if one is active (mirrors `answerUpdate(action)`).
    pub fn answer_update(&mut self, action: &str, out: &mut Vec<BarCommand>) {
        if let Some(req) = self.update_request.take() {
            out.push(BarCommand::Next {
                action: action.to_owned(),
                update_request: Some(req),
            });
        }
    }

    /// Closes the current sheet and dismisses any unanswered update prompt.
    pub fn close_sheet(&mut self, out: &mut Vec<BarCommand>) {
        self.answer_update("dismiss", out);
        self.sheet = None;
        self.offer_close_action = None;
    }

    /// Opens a reply sheet or updates the existing reply in place to preserve scroll/selection.
    pub fn show_reply(&mut self, text: impl Into<String>) {
        let text = text.into();
        let next_blocks = parse_reply(&text);
        if let Some(sheet) = &mut self.sheet
            && sheet.kind == SheetKind::Reply
        {
            sync_reply_blocks(&mut sheet.reply_blocks, next_blocks);
            sheet.reply_text = text;
            return;
        }
        if self.settings_open {
            self.settings_open = false;
            self.settings_page = None;
            self.settings_paged = false;
        }
        self.sheet = Some(SheetState {
            kind: SheetKind::Reply,
            reply_text: text,
            reply_blocks: next_blocks,
            notice: None,
            scroll_y: 0.0,
        });
    }

    /// Displays a notice sheet (error, confirmation, offer, or update) and announces it.
    pub fn show_notice(&mut self, notice: NoticeSpec, kind: SheetKind, out: &mut Vec<BarCommand>) {
        self.answer_update("dismiss", out);
        if self.settings_open {
            self.settings_open = false;
            self.settings_page = None;
            self.settings_paged = false;
        }
        self.mode = BarMode::Idle;
        self.said.clear();
        self.wave.stop();
        let announcement = format!("{}. {}", notice.title, notice.text);
        let req = notice.update_request;
        self.offer_close_action = if kind == SheetKind::Offer {
            notice.close_action.clone()
        } else {
            None
        };
        self.sheet = Some(SheetState {
            kind,
            reply_text: String::new(),
            reply_blocks: Vec::new(),
            notice: Some(notice),
            scroll_y: 0.0,
        });
        self.update_request = req;
        self.announce(announcement, out);
    }

    /// Displays a failure notice (mirrors `fail(e)`).
    pub fn fail(&mut self, reason: impl Into<String>, out: &mut Vec<BarCommand>) {
        self.show_notice(NoticeSpec::failure(reason), SheetKind::Notice, out);
    }

    /// Handles a notice button click matching the guard & routing logic in `bar.js`.
    pub fn click_notice_button(&mut self, is_right: bool) -> Vec<BarCommand> {
        let mut out = Vec::new();
        let (btn, sheet_req) = {
            let Some(sheet) = &self.sheet else {
                return out;
            };
            let Some(notice) = &sheet.notice else {
                return out;
            };
            let btn = if is_right {
                notice.right.clone()
            } else {
                notice.left.clone()
            };
            (btn, notice.update_request)
        };
        let Some(btn) = btn else {
            return out;
        };

        if let Some(req) = sheet_req {
            if Some(req) != self.update_request {
                return out;
            }
            self.answer_update(&btn.action, &mut out);
        }
        self.close_sheet(&mut out);
        if sheet_req.is_some() {
            return out;
        }

        match btn.action.as_str() {
            "settings" => self.open_settings(btn.page, &mut out),
            "mic" => out.push(BarCommand::RequestPermission {
                kind: "mic".to_owned(),
            }),
            other => out.push(BarCommand::Next {
                action: other.to_owned(),
                update_request: None,
            }),
        }
        out
    }

    /// Opens the settings page (closing any active sheet).
    pub fn open_settings(&mut self, page: Option<String>, out: &mut Vec<BarCommand>) {
        self.close_sheet(out);
        self.settings_open = true;
        self.settings_page = page.clone();
        self.settings_paged = page.is_some();
        out.push(BarCommand::OpenSettings { page });
    }

    /// Closes the settings page and returns to the command bar.
    pub fn close_settings(&mut self, out: &mut Vec<BarCommand>) {
        if self.settings_open {
            self.settings_open = false;
            self.settings_page = None;
            self.settings_paged = false;
            out.push(BarCommand::CloseSettings);
        }
    }

    /// Attempts to show a deferred offer when the bar is completely idle and unobstructed.
    pub fn try_show_offer(&mut self, data: Option<NoticeSpec>, out: &mut Vec<BarCommand>) {
        if let Some(d) = data {
            self.offered = Some(d);
        }
        if !self.settled {
            return;
        }
        if self.lesson.is_some()
            || self.voice
            || self.busy
            || self.starting_version.is_some()
            || self.mode != BarMode::Idle
            || self.settings_open
            || self.sheet.is_some()
            || !self.draft.trim().is_empty()
        {
            return;
        }
        let Some(offer) = self.offered.take() else {
            return;
        };
        let seen = offer.seen_action.clone();
        self.show_notice(offer, SheetKind::Offer, out);
        if let Some(action) = seen {
            out.push(BarCommand::Next {
                action,
                update_request: None,
            });
        }
    }

    /// Evaluates auto-listen when the bar opens (mirrors `listenOnOpen()` in `bar.js`).
    pub fn listen_on_open(&mut self) -> Vec<BarCommand> {
        let mut out = Vec::new();
        if !self.opened || !self.settled {
            return out;
        }
        self.opened = false;
        if self.lesson.is_some()
            || self.prefs.one_window
            || !self.prefs.onboarded
            || !self.prefs.configured
            || !self.prefs.auto_listen
            || !self.prefs.mic_permission.allows_auto_listen()
            || self.voice
            || self.busy
            || self.mode != BarMode::Idle
            || !self.draft.is_empty()
            || self.settings_open
            || self.sheet.is_some()
        {
            return out;
        }
        self.waiting = true;
        self.begin_voice(true, None, &mut out);
        out
    }

    /// Guards and initiates an async voice session (prevents double-opening mic streams).
    pub fn begin_voice(
        &mut self,
        automatic: bool,
        trial_id: Option<String>,
        out: &mut Vec<BarCommand>,
    ) {
        if self.lesson.is_some() || self.starting_version == Some(self.version) {
            return;
        }
        self.start_error_due_ms = None;
        if self
            .sheet
            .as_ref()
            .is_some_and(|s| s.kind == SheetKind::Offer)
        {
            self.close_sheet(out);
        }
        self.starting_version = Some(self.version);
        out.push(BarCommand::StartVoice {
            automatic,
            trial_id,
        });
    }

    /// Completes a voice session handshake if its `request_version` matches the active generation.
    pub fn on_voice_session_ready(
        &mut self,
        request_version: u64,
        session: Option<VoiceSession>,
    ) -> Vec<BarCommand> {
        let mut out = Vec::new();
        if self.starting_version == Some(request_version) {
            self.starting_version = None;
        }
        if request_version != self.version {
            return out;
        }
        let Some(session) = session else {
            return out;
        };
        self.voice = true;
        self.sample_rate = if session.rate > 0 {
            session.rate
        } else {
            DEFAULT_SAMPLE_RATE
        };
        self.audio_last_block_ms = Some(self.now_ms);
        self.show(BarMode::Listening, "", &mut out);
        if session.capture {
            out.push(BarCommand::RequestCapture);
        }
        out
    }

    /// Handles a voice startup error with the 60 ms delay so Stop clears it cleanly.
    pub fn on_voice_start_error(
        &mut self,
        request_version: u64,
        error: impl Into<String>,
    ) -> Vec<BarCommand> {
        let mut out = Vec::new();
        if self.starting_version == Some(request_version) {
            self.starting_version = None;
        }
        if request_version != self.version {
            return out;
        }
        out.push(BarCommand::Stop { reason: None });
        self.start_error_due_ms = Some((self.now_ms + START_ERROR_DELAY_MS, error.into()));
        out
    }

    /// Processes an incoming microphone PCM16 block and updates wave loudness + watchdog.
    pub fn on_audio_block(&mut self, request_version: u64, data: &[u8]) -> Vec<BarCommand> {
        let mut out = Vec::new();
        if !self.voice || request_version != self.version {
            return out;
        }
        if !check_audio_block_size(data.len(), self.sample_rate) {
            self.audio_failed(request_version, &mut out);
            return out;
        }
        self.audio_last_block_ms = Some(self.now_ms);
        if !self.audio_ready {
            self.audio_ready = true;
        }
        self.wave.set_target(loudness_pcm16(data));
        out.push(BarCommand::AudioChunk {
            data: data.to_vec(),
        });
        out
    }

    /// Fires microphone failure cleanup if the active audio stream ends or stalls.
    pub fn audio_failed(&mut self, request_version: u64, out: &mut Vec<BarCommand>) {
        if request_version != self.version {
            return;
        }
        out.push(BarCommand::Stop {
            reason: Some("microphone".to_owned()),
        });
        self.reset(out);
    }

    /// Releases active display capture, bumps `display_version`, and stops recording if active.
    pub fn release_display(&mut self, out: &mut Vec<BarCommand>) {
        self.display_version = self.display_version.wrapping_add(1);
        self.last_sample = None;
        self.pending_frame_waiting = false;
        if self.recording_active {
            self.recording_active = false;
            out.push(BarCommand::StopRecorder);
        }
        self.display_open = false;
        self.display_opening = false;
        out.push(BarCommand::ReleaseDisplay);
    }

    /// Tears down voice, display, and timers (mirrors `reset()` in `bar.js`).
    pub fn reset(&mut self, out: &mut Vec<BarCommand>) {
        self.version = self.version.wrapping_add(1);
        self.starting_version = None;
        self.release_display(out);
        self.audio_last_block_ms = None;
        self.voice = false;
        self.audio_ready = false;
        self.busy = false;
        self.waiting = false;
        if !matches!(self.mode, BarMode::Idle | BarMode::Done | BarMode::Paused) {
            self.show(BarMode::Idle, "", out);
        }
    }

    /// Submits the current prompt or toggles voice (mirrors `command.onsubmit` in `bar.js`).
    pub fn submit(&mut self) -> Vec<BarCommand> {
        let mut out = Vec::new();
        if !self.draft.trim().is_empty() {
            self.start_error_due_ms = None;
            self.close_sheet(&mut out);
            let editor = self.lesson.as_ref().is_some_and(|l| l.editor);
            let text = if editor {
                self.draft.clone()
            } else {
                std::mem::take(&mut self.draft)
            };
            out.push(BarCommand::SubmitCommand { text, editor });
            return out;
        }
        if self.lesson.is_some() || self.prefs.wayland || !self.prefs.voice_enabled {
            return out;
        }
        if self.voice {
            out.push(BarCommand::Stop { reason: None });
        } else {
            self.begin_voice(false, None, &mut out);
        }
        out
    }

    /// Updates `draft` text and fires `Warm` when the first character is typed outside lesson/Wayland.
    pub fn set_draft(&mut self, next: String) -> Vec<BarCommand> {
        let mut out = Vec::new();
        let became_len_one =
            self.draft.chars().take(2).count() != 1 && next.chars().take(2).count() == 1;
        self.draft = next;
        if became_len_one && self.lesson.is_none() && !self.prefs.wayland {
            out.push(BarCommand::Warm);
        }
        out
    }

    /// Intercepts single-character typing during `waiting`, `paused`, or empty `listening`
    /// so the user can smoothly type instead of speaking.
    pub fn type_instead(
        &mut self,
        text: &str,
        mods: KeyMods,
        on_button: bool,
    ) -> Option<Vec<BarCommand>> {
        let paused = self.mode == BarMode::Paused;
        let listening_empty = self.mode == BarMode::Listening && self.said.is_empty();
        if !self.waiting && !paused && !listening_empty {
            return None;
        }
        if mods.has_shortcut_mod() || text.chars().take(2).count() != 1 {
            return None;
        }
        if text == " " && on_button {
            return None;
        }
        let mut out = Vec::new();
        if paused {
            self.show(BarMode::Idle, "", &mut out);
        }
        if !paused || self.voice {
            self.reset(&mut out);
            out.push(BarCommand::Stop { reason: None });
        }
        self.draft.push_str(text);
        self.focus_input_requested = true;
        Some(out)
    }

    /// Handles `Escape` precedence: Settings back -> Stop lesson -> Dismiss sheet -> Hide bar.
    pub fn handle_escape(&mut self) -> Vec<BarCommand> {
        let mut out = Vec::new();
        if self.settings_open {
            out.push(BarCommand::SettingsBack);
            return out;
        }
        if self.lesson.is_some() {
            out.push(BarCommand::Stop { reason: None });
            return out;
        }
        if let Some(sheet) = &self.sheet {
            let kind = sheet.kind;
            if kind == SheetKind::Notice && self.update_request.is_none() {
                out.push(BarCommand::Next {
                    action: "dismiss".to_owned(),
                    update_request: None,
                });
            }
            if kind == SheetKind::Offer
                && let Some(close_action) = self.offer_close_action.take()
            {
                out.push(BarCommand::Next {
                    action: close_action,
                    update_request: None,
                });
            }
            self.close_sheet(&mut out);
            return out;
        }
        out.push(BarCommand::Hide);
        out
    }

    /// Handles `Tab`/`Shift+Tab` practice-window boundary crossing when the bar is idle.
    pub fn handle_tab(&mut self, mods: KeyMods, focused: FocusTarget) -> Option<BarCommand> {
        if self.practice.is_none()
            || mods.has_shortcut_mod()
            || self.mode != BarMode::Idle
            || self.voice
            || self.busy
            || self.settings_open
            || self.sheet.is_some()
        {
            return None;
        }
        let target_edge = if mods.shift {
            FocusTarget::Input
        } else {
            FocusTarget::LastBarButton
        };
        if focused != target_edge {
            return None;
        }
        Some(BarCommand::Next {
            action: if mods.shift {
                "practice:last".to_owned()
            } else {
                "practice".to_owned()
            },
            update_request: None,
        })
    }

    /// Suppresses held `Enter` repeat on the input field or microphone/send button so clearing
    /// the prompt after submit never immediately toggles voice recording.
    #[must_use]
    pub const fn should_ignore_enter_repeat(is_repeat: bool, on_input_or_go: bool) -> bool {
        is_repeat && on_input_or_go
    }

    /// Handles clicking the close button on a reply sheet.
    pub fn click_close_reply(&mut self) -> Vec<BarCommand> {
        let mut out = Vec::new();
        let can_close = self.lesson.is_none()
            && self.mode == BarMode::Idle
            && !self.voice
            && !self.busy
            && self
                .sheet
                .as_ref()
                .is_some_and(|s| s.kind == SheetKind::Reply);
        if can_close {
            self.close_sheet(&mut out);
            out.push(BarCommand::Hide);
        }
        out
    }

    /// Starts the recording countdown display (`record(seconds)` in `bar.js`).
    pub fn start_recording_timer(&mut self, seconds: u32, out: &mut Vec<BarCommand>) {
        self.show(BarMode::Recording, "", out);
        self.recording_clock = Some(RecordingClock {
            started_ms: self.now_ms,
            total_secs: seconds,
            last_tick_ms: self.now_ms,
        });
        let label = format_recording_label(0, seconds);
        self.said = label.clone();
        self.announce(label, out);
    }

    /// Handles turn completion (`finish({ kind, text, notice })` in `bar.js`).
    pub fn finish(&mut self, payload: EndPayload, out: &mut Vec<BarCommand>) {
        self.start_error_due_ms = None;
        match payload.kind {
            EndKind::Notice => {
                if let Some(problem) = payload.notice {
                    self.show_notice(problem, SheetKind::Notice, out);
                }
            }
            EndKind::Paused => {
                self.show(BarMode::Paused, payload.text, out);
            }
            EndKind::Missed if payload.text.is_empty() => {
                let next = if self.voice {
                    BarMode::Listening
                } else {
                    BarMode::Idle
                };
                self.show(next, "", out);
            }
            EndKind::Missed | EndKind::Note => {
                self.show(BarMode::Idle, "", out);
                self.hint = payload.text.clone();
                self.announce(payload.text, out);
                self.done_timer_due_ms = Some(self.now_ms + HINT_TIMEOUT_MS);
            }
            EndKind::Reply => {
                let next = if self.voice {
                    BarMode::Listening
                } else {
                    BarMode::Idle
                };
                self.show(next, "", out);
                self.show_reply(&payload.text);
                self.announce(without_marks(&payload.text), out);
            }
            EndKind::Done => {
                self.show(BarMode::Done, payload.text, out);
                self.done_timer_due_ms = Some(self.now_ms + DONE_TIMEOUT_MS);
            }
        }
    }

    /// Applies an inbound main-process event (`sky.on("ui", ...)`).
    pub fn apply_event(&mut self, event: MainEvent) -> Vec<BarCommand> {
        let mut out = Vec::new();
        match event {
            MainEvent::Prefs(prefs) => {
                self.prefs = prefs;
                self.settled = true;
                self.try_show_offer(None, &mut out);
                let listen = self.listen_on_open();
                out.extend(listen);
            }
            MainEvent::OpenSettings(page) => {
                self.open_settings(page, &mut out);
            }
            MainEvent::Practice(cue) => match cue {
                None => {
                    if let Some(prev) = self.practice.take()
                        && self.last_announcement == prev.aria_description()
                    {
                        self.announce("", &mut out);
                    }
                }
                Some(cue) => {
                    let desc = cue.aria_description();
                    self.practice = Some(cue);
                    self.announce(desc, &mut out);
                }
            },
            MainEvent::Focus(target) => {
                if !self.settings_open {
                    if self.practice.is_some() && target == FocusTarget::LastBarButton {
                        self.focus_last_button_requested = true;
                    } else {
                        self.focus_input_requested = true;
                    }
                    out.push(BarCommand::FocusChanged { target });
                }
            }
            MainEvent::Opened => {
                if self.mode == BarMode::Paused {
                    self.show(BarMode::Idle, "", &mut out);
                }
                self.opened = true;
                let listen = self.listen_on_open();
                out.extend(listen);
            }
            MainEvent::Draft(draft) => {
                self.draft = draft;
            }
            MainEvent::Lesson(lesson) => {
                if lesson.is_none() {
                    if self.lesson.as_ref().is_some_and(|l| l.editor) {
                        self.draft.clear();
                    }
                    if self
                        .sheet
                        .as_ref()
                        .is_some_and(|s| s.kind == SheetKind::Reply)
                    {
                        self.close_sheet(&mut out);
                    }
                }
                self.lesson = lesson;
                if let Some(l) = &self.lesson
                    && l.editor
                {
                    self.draft = l.draft.clone();
                    self.focus_input_requested = true;
                }
            }
            MainEvent::Listen { trial_id } => {
                if !self.voice {
                    self.begin_voice(false, trial_id, &mut out);
                } else if self.mode == BarMode::Paused {
                    self.show(BarMode::Listening, "", &mut out);
                }
            }
            MainEvent::Review(waiting_for_user) => {
                if waiting_for_user {
                    self.show(BarMode::Waiting, "Waiting for you", &mut out);
                } else if self.mode == BarMode::Waiting {
                    let next = if self.voice {
                        BarMode::Listening
                    } else {
                        BarMode::Working
                    };
                    self.show(next, "", &mut out);
                }
            }
            MainEvent::Status(text) => {
                self.start_error_due_ms = None;
                if !matches!(self.mode, BarMode::Waiting | BarMode::Recording) {
                    if self.voice {
                        self.waiting = false;
                    }
                    self.show(BarMode::Working, text, &mut out);
                }
            }
            MainEvent::Listening => {
                if self.voice {
                    self.show(BarMode::Listening, "", &mut out);
                }
            }
            MainEvent::Answering(text) => {
                self.start_error_due_ms = None;
                self.mode = BarMode::Working;
                self.said = "Answering".to_owned();
                self.wave.stop();
                self.show_reply(text);
            }
            MainEvent::Partial(text) => {
                if self.mode == BarMode::Listening {
                    self.waiting = false;
                    self.said = text;
                }
            }
            MainEvent::Record(seconds) => {
                self.start_recording_timer(seconds, &mut out);
            }
            MainEvent::End(payload) => {
                self.finish(payload, &mut out);
            }
            MainEvent::Busy(busy) => {
                self.busy = busy;
                if !busy
                    && matches!(
                        self.mode,
                        BarMode::Working | BarMode::Recording | BarMode::Waiting
                    )
                {
                    let next = if self.voice {
                        BarMode::Listening
                    } else {
                        BarMode::Idle
                    };
                    self.show(next, "", &mut out);
                }
            }
            MainEvent::Offer(offer) => match offer {
                None => {
                    self.offered = None;
                    if self
                        .sheet
                        .as_ref()
                        .is_some_and(|s| s.kind == SheetKind::Offer)
                    {
                        self.close_sheet(&mut out);
                    }
                }
                Some(offer) => {
                    self.try_show_offer(Some(offer), &mut out);
                }
            },
            MainEvent::Update(progress) => {
                let pct = progress.percent.clamp(0.0, 100.0);
                if let Some(sheet) = &mut self.sheet
                    && sheet.kind == SheetKind::Update
                {
                    if let Some(notice) = &mut sheet.notice {
                        notice.progress = Some(pct);
                    }
                } else if pct <= 0.0
                    && let Some(mut notice) = progress.initial_notice
                {
                    notice.progress = Some(0.0);
                    self.show_notice(notice, SheetKind::Update, &mut out);
                }
            }
            MainEvent::Reset => {
                self.reset(&mut out);
            }
            MainEvent::Release => {
                self.release_display(&mut out);
            }
            MainEvent::Cancel => {
                self.capture_epoch = self.capture_epoch.wrapping_add(1);
                self.pending_frame_waiting = false;
                if self.display_opening {
                    self.release_display(&mut out);
                } else if self.recording_active {
                    self.recording_active = false;
                    out.push(BarCommand::StopRecorder);
                }
            }
            MainEvent::Media(req) => {
                if req.fresh {
                    self.release_display(&mut out);
                }
                if !self.display_open && !self.display_opening {
                    self.display_opening = true;
                    out.push(BarCommand::RequestCapture);
                }
                if req.kind == MediaKind::Record
                    && let Some(secs) = req.record_secs
                {
                    self.recording_active = true;
                    out.push(BarCommand::StartRecorder { seconds: secs });
                }
                if req.fresh {
                    self.release_display(&mut out);
                }
            }
        }
        out
    }

    /// Advances all bar timers (hint/done revert, startup error delay, recording clock,
    /// audio watchdog, and deferred window shrink) to `now_ms`.
    pub fn tick(&mut self, now_ms: f64) -> Vec<BarCommand> {
        self.now_ms = now_ms;
        let mut out = Vec::new();

        // Delayed startup error notice (60 ms)
        if let Some((due, msg)) = self.start_error_due_ms.take() {
            if now_ms >= due {
                self.fail(msg, &mut out);
            } else {
                self.start_error_due_ms = Some((due, msg));
            }
        }

        // Missed / note hint (5000 ms) or done check (2000 ms)
        if let Some(due) = self.done_timer_due_ms
            && now_ms >= due
        {
            self.done_timer_due_ms = None;
            let revert = if !self.hint.is_empty() || self.mode == BarMode::Done {
                Some(if self.voice {
                    BarMode::Listening
                } else {
                    BarMode::Idle
                })
            } else {
                None
            };
            if let Some(next) = revert {
                self.show(next, "", &mut out);
            }
        }

        // Recording elapsed-time ticker (every 500 ms)
        if let Some(mut clk) = self.recording_clock {
            if now_ms - clk.last_tick_ms >= RECORD_TICK_MS {
                clk.last_tick_ms = now_ms;
                let elapsed = ((now_ms - clk.started_ms).max(0.0) / 1000.0).floor() as u32;
                self.said = format_recording_label(elapsed, clk.total_secs);
            }
            self.recording_clock = Some(clk);
        }

        // Microphone stall watchdog (5000 ms)
        if self.voice
            && let Some(last) = self.audio_last_block_ms
            && now_ms - last >= AUDIO_WATCHDOG_MS
        {
            self.audio_failed(self.version, &mut out);
        }

        // Deferred transparent-window shrink (430 ms)
        if let Some((width, height)) = self.size.poll(now_ms) {
            out.push(BarCommand::Resize { width, height });
        }

        out
    }

    /// Returns whether any timer currently requires periodic UI repaints.
    #[must_use]
    pub const fn needs_animation_tick(&self) -> bool {
        self.wave.active
            || matches!(self.mode, BarMode::Working | BarMode::Recording)
            || self.done_timer_due_ms.is_some()
            || self.start_error_due_ms.is_some()
            || self.size.pending_shrink.is_some()
    }
}

// ---------------------------------------------------------------------------
// egui Rendering (bar.css + ui.css + wave.js)
// ---------------------------------------------------------------------------

/// Result emitted by [`show_bar`] / [`show_floating_bar`] each frame.
#[derive(Debug, Clone)]
pub struct BarRenderOutput {
    pub commands: Vec<BarCommand>,
    pub rect: Rect,
    pub input_has_focus: bool,
    pub presentation: BarPresentation,
}

/// Renders the floating bar anchored at `origin` inside an `Order::Foreground` `egui::Area`.
pub fn show_floating_bar(
    ctx: &egui::Context,
    state: &mut BarState,
    origin: Pos2,
    time_secs: f64,
) -> BarRenderOutput {
    let mut output = None;
    egui::Area::new(Id::new("skystrike-os-bar-area"))
        .order(Order::Foreground)
        .fixed_pos(origin)
        .movable(false)
        .show(ctx, |ui| {
            output = Some(show_bar(ui, state, time_secs));
        });
    output.unwrap_or_else(|| BarRenderOutput {
        commands: Vec::new(),
        rect: Rect::from_min_size(origin, Vec2::ZERO),
        input_has_focus: false,
        presentation: state.presentation(approximate_text_width(&state.said)),
    })
}

/// Renders the floating OpenSky command bar and any open sheet (`Reply`, `Notice`, `Offer`,
/// `Update`) inside `ui`.
pub fn show_bar(ui: &mut Ui, state: &mut BarState, time_secs: f64) -> BarRenderOutput {
    show_bar_with_settings(ui, state, time_secs, |_ui, _state, _cmds| {})
}

/// Renders the floating OpenSky command bar with an optional caller-supplied settings view.
pub fn show_bar_with_settings<F>(
    ui: &mut Ui,
    state: &mut BarState,
    time_secs: f64,
    mut render_settings: F,
) -> BarRenderOutput
where
    F: FnMut(&mut Ui, &mut BarState, &mut Vec<BarCommand>),
{
    let dark = ui.visuals().dark_mode;
    let p = palette::for_dark(dark);
    let tokens =
        BarStyleTokens::resolve(dark, p, state.accessibility, state.prefs.platform_windows);

    let now_ms = time_secs * 1000.0;
    let mut commands = state.tick(now_ms);
    if state.wave.active {
        state.wave.step();
    }
    if state.needs_animation_tick() {
        ui.ctx().request_repaint_after(Duration::from_millis(33));
    }

    // Measure active display string using egui's font metrics for exact wantedWidth().
    let measure_source = if state.said.is_empty() {
        &state.hint
    } else {
        &state.said
    };
    let measured_w = if measure_source.is_empty() || state.sheet.is_some() || state.settings_open {
        0.0
    } else {
        ui.painter()
            .layout_no_wrap(measure_source.clone(), font_body(14.0), tokens.text)
            .size()
            .x
    };
    let pres = state.presentation(measured_w);

    let can_type_instead = state.waiting
        || state.mode == BarMode::Paused
        || (state.mode == BarMode::Listening && state.said.is_empty());

    // Handle keyboard events before drawing widgets.
    let (esc_pressed, enter_repeat, tab_mods, typed_chars) = ui.input(|i| {
        let esc = i.key_pressed(Key::Escape);
        let repeat_enter = i.events.iter().any(|ev| {
            matches!(
                ev,
                egui::Event::Key {
                    key: Key::Enter,
                    pressed: true,
                    repeat: true,
                    ..
                }
            )
        });
        let tab = if i.key_pressed(Key::Tab) {
            Some(KeyMods {
                ctrl: i.modifiers.ctrl,
                alt: i.modifiers.alt,
                meta: i.modifiers.command,
                shift: i.modifiers.shift,
            })
        } else {
            None
        };
        let mut chars = Vec::new();
        if can_type_instead {
            let mods = KeyMods {
                ctrl: i.modifiers.ctrl,
                alt: i.modifiers.alt,
                meta: i.modifiers.command,
                shift: i.modifiers.shift,
            };
            for ev in &i.events {
                if let egui::Event::Text(t) = ev {
                    chars.push((t.clone(), mods));
                }
            }
        }
        (esc, repeat_enter, tab, chars)
    });

    let input_id = Id::new("skystrike-os-bar-prompt");
    let gear_id = Id::new("skystrike-os-bar-gear");
    let go_id = Id::new("skystrike-os-bar-go");
    let focused_input = ui.memory(|m| m.has_focus(input_id));
    let focused_gear = ui.memory(|m| m.has_focus(gear_id));
    let focused_go = ui.memory(|m| m.has_focus(go_id));
    state.gear_focused = focused_gear;

    if esc_pressed {
        commands.extend(state.handle_escape());
    }
    if let Some(mods) = tab_mods {
        let target = if focused_input {
            FocusTarget::Input
        } else if focused_go || (!pres.go_visible && focused_gear) {
            FocusTarget::LastBarButton
        } else {
            FocusTarget::Input
        };
        if let Some(cmd) = state.handle_tab(mods, target) {
            commands.push(cmd);
        }
    }
    for (text, mods) in typed_chars {
        if let Some(cmds) = state.type_instead(&text, mods, focused_go || focused_gear) {
            commands.extend(cmds);
        }
    }

    let width = pres.wanted_width;
    let sheet_radius = CornerRadius::same(tokens.radii.sheet);
    let mut input_has_focus = focused_input;

    let frame_resp = egui::Frame::new()
        .fill(tokens.surface_bottom)
        .stroke(Stroke::new(tokens.border_width, tokens.line))
        .corner_radius(sheet_radius)
        .shadow(tokens.shadow)
        .inner_margin(Margin::ZERO)
        .show(ui, |ui| {
            ui.set_width(width);
            ui.set_max_height(state.size.room);

            // Subtle vertical surface gradient backdrop matching --surface in ui.css.
            let full_bg = Rect::from_min_size(ui.cursor().min, Vec2::new(width, COMMAND_HEIGHT));
            if !state.accessibility.reduce_transparency && !state.accessibility.increase_contrast {
                let grad_radius = if state.sheet.is_some() || state.settings_open {
                    CornerRadius {
                        nw: tokens.radii.sheet,
                        ne: tokens.radii.sheet,
                        sw: 0,
                        se: 0,
                    }
                } else {
                    sheet_radius
                };
                paint_vertical_gradient(
                    ui.painter(),
                    full_bg,
                    tokens.surface_top,
                    tokens.surface_bottom,
                    grad_radius,
                );
            }

            if !pres.paged {
                let row_out = render_command_row(
                    ui,
                    state,
                    &pres,
                    &tokens,
                    time_secs,
                    input_id,
                    gear_id,
                    go_id,
                    enter_repeat,
                    &mut commands,
                );
                input_has_focus = row_out;
            }

            let body_max_h =
                (state.size.room - if pres.paged { 0.0 } else { COMMAND_HEIGHT }).max(80.0);

            if state.settings_open {
                egui::Frame::new()
                    .inner_margin(Margin {
                        left: SHEET_PAD_X as i8,
                        right: SHEET_PAD_X as i8,
                        top: SHEET_PAD_TOP as i8,
                        bottom: SETTINGS_PAD_BOTTOM as i8,
                    })
                    .show(ui, |ui| {
                        ScrollArea::vertical()
                            .id_salt("os-bar-settings-scroll")
                            .max_height(body_max_h)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                render_settings(ui, state, &mut commands);
                            });
                    });
            } else if state.sheet.is_some() {
                render_sheet(ui, state, &tokens, body_max_h, &mut commands);
            }
        });

    let rect = frame_resp.response.rect;
    state.over = ui.rect_contains_pointer(rect);

    if let Some((w, h)) = state.size.fit(width, rect.height(), now_ms) {
        commands.push(BarCommand::Resize {
            width: w,
            height: h,
        });
    }

    BarRenderOutput {
        commands,
        rect,
        input_has_focus,
        presentation: pres,
    }
}

#[allow(clippy::too_many_arguments)]
fn render_command_row(
    ui: &mut Ui,
    state: &mut BarState,
    pres: &BarPresentation,
    tokens: &BarStyleTokens,
    time_secs: f64,
    input_id: Id,
    gear_id: Id,
    go_id: Id,
    enter_repeat: bool,
    commands: &mut Vec<BarCommand>,
) -> bool {
    let mut input_has_focus = false;
    let mut carry_measured = state.carry_button_width;

    egui::Frame::new()
        .inner_margin(Margin {
            left: COMMAND_PAD_LEFT as i8,
            right: COMMAND_PAD_RIGHT as i8,
            top: 0,
            bottom: 0,
        })
        .show(ui, |ui| {
            ui.set_height(COMMAND_HEIGHT);
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(COMMAND_GAP, 0.0);

                // Leading app drag icon (28x28)
                paint_app_mark(ui, tokens);

                // Listening mountain-ridge wave (#wave)
                if pres.wave_visible {
                    let wave_w = if pres.heard {
                        pres.wave_width
                    } else {
                        (ui.available_width()
                            - if pres.stop_visible {
                                ICON_BUTTON_SIZE + COMMAND_GAP
                            } else {
                                0.0
                            })
                        .max(pres.wave_width)
                    };
                    let (wave_rect, _) =
                        ui.allocate_exact_size(Vec2::new(wave_w, WAVE_HEIGHT), Sense::hover());
                    paint_wave(
                        ui.painter(),
                        wave_rect,
                        state.wave.level,
                        if state.accessibility.reduce_motion {
                            0.0
                        } else {
                            time_secs * 1000.0
                        },
                        tokens.ice,
                        tokens.text,
                    );
                }

                // Recording red dot (#rec)
                if pres.rec_visible {
                    let (dot_rect, _) = ui.allocate_exact_size(
                        Vec2::new(REC_DOT_SIZE + 4.0, REC_DOT_SIZE),
                        Sense::hover(),
                    );
                    let pulse = if state.accessibility.reduce_motion {
                        1.0
                    } else {
                        0.65 + 0.35 * ((time_secs * 3.8).sin() as f32 * 0.5 + 0.5)
                    };
                    ui.painter().circle_filled(
                        dot_rect.center(),
                        REC_DOT_SIZE * 0.5,
                        tokens.stop.gamma_multiply(pulse),
                    );
                }

                // Compute trailing buttons width so the flex input / words slot fills exact space.
                let mut trailing_w = 0.0;
                if pres.mark_visible {
                    trailing_w += STATUS_MARK_SIZE + COMMAND_GAP;
                }
                if pres.carry_visible {
                    trailing_w += state.carry_button_width + COMMAND_GAP;
                }
                if pres.gear_visible && pres.gear_expanded {
                    trailing_w += ICON_BUTTON_SIZE + COMMAND_GAP;
                }
                if pres.close_reply_visible {
                    trailing_w += ICON_BUTTON_SIZE + COMMAND_GAP;
                }
                if pres.go_visible {
                    trailing_w += ICON_BUTTON_SIZE + COMMAND_GAP;
                }
                if pres.stop_visible {
                    trailing_w += ICON_BUTTON_SIZE + COMMAND_GAP;
                }
                let flex_w = (ui.available_width() - trailing_w).max(24.0);

                // Prompt input (#prompt) or live words (#words)
                if pres.input_visible {
                    let prev_was_len_one = state.draft.chars().take(2).count() == 1;
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut state.draft)
                            .id(input_id)
                            .frame(egui::Frame::NONE)
                            .font(font_body(14.0))
                            .text_color(tokens.text)
                            .hint_text(
                                RichText::new(&pres.placeholder)
                                    .font(font_body(14.0))
                                    .color(tokens.text_3),
                            )
                            .desired_width(flex_w),
                    );
                    if std::mem::take(&mut state.focus_input_requested) {
                        resp.request_focus();
                    }
                    input_has_focus = resp.has_focus();
                    if !prev_was_len_one
                        && state.draft.chars().take(2).count() == 1
                        && state.lesson.is_none()
                        && !state.prefs.wayland
                    {
                        commands.push(BarCommand::Warm);
                    }
                    let submitted = resp.lost_focus()
                        && ui.input(|i| i.key_pressed(Key::Enter))
                        && !BarState::should_ignore_enter_repeat(enter_repeat, true);
                    if submitted {
                        commands.extend(state.submit());
                        resp.request_focus();
                    }
                } else if pres.words_visible {
                    let (words_rect, _) =
                        ui.allocate_exact_size(Vec2::new(flex_w, 22.0), Sense::hover());
                    let galley = ui.painter().layout_no_wrap(
                        state.said.clone(),
                        font_body(14.0),
                        tokens.text,
                    );
                    let pos = Pos2::new(
                        words_rect.left(),
                        words_rect.center().y - galley.size().y * 0.5,
                    );
                    ui.painter()
                        .with_clip_rect(words_rect)
                        .galley(pos, galley, tokens.text);
                }

                // Trailing controls aligned right-to-left (mirrors #command DOM order)
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(COMMAND_GAP, 0.0);

                    if pres.stop_visible
                        && round_icon_button(
                            ui,
                            Id::new("skystrike-os-bar-stop"),
                            BarIcon::Stop,
                            tokens.primary,
                            tokens.on_primary,
                            "Stop",
                        )
                    {
                        commands.push(BarCommand::Stop { reason: None });
                    }

                    if pres.go_visible {
                        let (fill, fg, icon) = if pres.go_is_send {
                            (tokens.primary, tokens.on_primary, BarIcon::Send)
                        } else {
                            (tokens.sky, Color32::WHITE, BarIcon::Mic)
                        };
                        let resp = round_icon_button_resp(ui, go_id, icon, fill, fg, pres.go_title);
                        if std::mem::take(&mut state.focus_last_button_requested) {
                            resp.request_focus();
                        }
                        if resp.clicked()
                            && !BarState::should_ignore_enter_repeat(enter_repeat, true)
                        {
                            commands.extend(state.submit());
                        }
                    }

                    if pres.close_reply_visible
                        && round_icon_button(
                            ui,
                            Id::new("skystrike-os-bar-close-reply"),
                            BarIcon::Close,
                            tokens.fill,
                            tokens.text,
                            "Close",
                        )
                    {
                        commands.extend(state.click_close_reply());
                    }

                    if pres.gear_visible && pres.gear_expanded {
                        let (icon, tip) = if pres.gear_is_close {
                            (BarIcon::Close, "Close")
                        } else {
                            (BarIcon::Gear, "Settings")
                        };
                        if round_icon_button(ui, gear_id, icon, tokens.fill, tokens.text, tip) {
                            if state.settings_open {
                                state.close_settings(commands);
                            } else {
                                state.open_settings(None, commands);
                            }
                        }
                    }

                    if pres.carry_visible {
                        let (clicked, btn_w) =
                            primary_pill_button(ui, "Carry on", tokens, 30.0, 14.0);
                        carry_measured = btn_w;
                        if clicked {
                            commands.push(BarCommand::Next {
                                action: "carry".to_owned(),
                                update_request: None,
                            });
                        }
                    }

                    if pres.mark_visible {
                        paint_status_mark(
                            ui,
                            pres.mark_is_ok,
                            tokens,
                            time_secs,
                            state.accessibility.reduce_motion,
                        );
                    }
                });
            });
        });

    state.carry_button_width = carry_measured;
    input_has_focus
}

fn render_sheet(
    ui: &mut Ui,
    state: &mut BarState,
    tokens: &BarStyleTokens,
    max_height: f32,
    commands: &mut Vec<BarCommand>,
) {
    let Some(kind) = state.sheet.as_ref().map(|s| s.kind) else {
        return;
    };
    egui::Frame::new()
        .inner_margin(Margin {
            left: SHEET_PAD_X as i8,
            right: SHEET_PAD_X as i8,
            top: SHEET_PAD_TOP as i8,
            bottom: SHEET_PAD_BOTTOM as i8,
        })
        .show(ui, |ui| match kind {
            SheetKind::Reply => {
                let reply_max_h = max_height.min(REPLY_MAX_HEIGHT);
                let scroll = ScrollArea::vertical()
                    .id_salt("skystrike-os-bar-reply-scroll")
                    .max_height(reply_max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 10.0;
                        if let Some(sheet) = &state.sheet {
                            for block in &sheet.reply_blocks {
                                render_reply_block(ui, block, tokens, commands);
                            }
                        }
                    });
                if let Some(sheet) = &mut state.sheet {
                    sheet.scroll_y = scroll.state.offset.y;
                }
            }
            SheetKind::Notice | SheetKind::Offer | SheetKind::Update => {
                let mut clicked_left = false;
                let mut clicked_right = false;
                {
                    let Some(notice) = state.sheet.as_ref().and_then(|s| s.notice.as_ref()) else {
                        return;
                    };
                    ui.label(
                        RichText::new(&notice.title)
                            .font(font_semibold(17.0))
                            .color(tokens.text),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(&notice.text)
                            .font(font_body(14.0))
                            .color(tokens.text_2),
                    );
                    ui.add_space(16.0);

                    if let Some(pct) = notice.progress {
                        paint_progress_bar(ui, pct, tokens);
                        ui.add_space(14.0);
                    }

                    if notice.left.is_some() || notice.right.is_some() {
                        ui.horizontal(|ui| {
                            let count = usize::from(notice.left.is_some())
                                + usize::from(notice.right.is_some());
                            let btn_w = if count == 2 {
                                (ui.available_width() - 9.0) * 0.5
                            } else {
                                ui.available_width()
                            };
                            ui.spacing_mut().item_spacing.x = 9.0;
                            if let Some(left) = &notice.left
                                && sheet_action_button(ui, &left.label, false, btn_w, tokens)
                            {
                                clicked_left = true;
                            }
                            if let Some(right) = &notice.right
                                && sheet_action_button(ui, &right.label, true, btn_w, tokens)
                            {
                                clicked_right = true;
                            }
                        });
                    }
                }
                if clicked_left {
                    commands.extend(state.click_notice_button(false));
                }
                if clicked_right {
                    commands.extend(state.click_notice_button(true));
                }
            }
        });
}

fn render_reply_block(
    ui: &mut Ui,
    block: &ReplyBlock,
    tokens: &BarStyleTokens,
    commands: &mut Vec<BarCommand>,
) {
    match block {
        ReplyBlock::Paragraph(spans) => {
            render_inline_spans(ui, spans, tokens, commands);
        }
        ReplyBlock::List {
            ordered,
            start,
            items,
        } => {
            let mut next_num = start.unwrap_or(1);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 4.0;
                for item in items {
                    let marker = if *ordered {
                        let m = format!("{next_num}.");
                        next_num = next_num.saturating_add(1);
                        m
                    } else {
                        "•".to_owned()
                    };
                    ui.horizontal_top(|ui| {
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new(marker)
                                .font(font_body(14.0))
                                .color(tokens.text_2),
                        );
                        render_inline_spans(ui, item, tokens, commands);
                    });
                }
            });
        }
    }
}

fn render_inline_spans(
    ui: &mut Ui,
    spans: &[ReplyInline],
    tokens: &BarStyleTokens,
    commands: &mut Vec<BarCommand>,
) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::ZERO;
        for span in spans {
            match span {
                ReplyInline::Text(t) => {
                    ui.label(RichText::new(t).font(font_body(14.0)).color(tokens.text));
                }
                ReplyInline::Bold(b) => {
                    ui.label(
                        RichText::new(b)
                            .font(font_semibold(14.0))
                            .color(tokens.text),
                    );
                }
                ReplyInline::Link(url) => {
                    let resp = ui
                        .add(
                            egui::Label::new(
                                RichText::new(url)
                                    .font(font_body(14.0))
                                    .color(tokens.ice)
                                    .underline(),
                            )
                            .sense(Sense::click()),
                        )
                        .on_hover_cursor(CursorIcon::PointingHand);
                    if resp.clicked() {
                        commands.push(BarCommand::OpenLink { url: url.clone() });
                    }
                }
            }
        }
    });
}

/// Renders the two-layer ice + primary mountain-ridge wave inside `rect` (from `wave.js`).
pub fn paint_wave(
    painter: &egui::Painter,
    rect: Rect,
    level: f32,
    time_ms: f64,
    ice: Color32,
    ink: Color32,
) {
    let w = rect.width();
    let h = rect.height();
    if w <= 2.0 || h <= 2.0 {
        return;
    }
    let base_y = rect.bottom() - 1.5;
    let t = time_ms as f32;
    let layers = [
        (ice.gamma_multiply(0.35), 1.7_f32, 1.12_f32),
        (ink.gamma_multiply(0.95), 1.0_f32, 0.85_f32),
    ];

    let steps = ((w / 2.0).ceil() as usize).max(2);
    let inv_steps = 1.0 / steps as f32;
    let amp = (4.0 + level * 19.0) * (h / 26.0);
    let left = rect.left();
    let top_bound = rect.top();

    for (color, pace, stretch) in layers {
        let mut mesh = Mesh::default();
        mesh.vertices.reserve((steps + 1) * 2);
        mesh.indices.reserve(steps * 6);
        let time_phase = t / (900.0 * pace);
        let seed = 5.0 + pace * 9.0;
        for s in 0..=steps {
            let u = s as f32 * inv_steps;
            let x = left + u * w;
            let edge = (std::f32::consts::PI * u).sin();
            let peak = ridge_noise(u * 4.5 + time_phase, seed);
            let y_offset = edge * (2.0 + peak * amp) * stretch;
            let top = Pos2::new(x, (base_y - y_offset).max(top_bound));
            let bot = Pos2::new(x, base_y);
            let idx = (s as u32) * 2;
            mesh.colored_vertex(top, color);
            mesh.colored_vertex(bot, color);
            if s > 0 {
                mesh.add_triangle(idx - 2, idx - 1, idx);
                mesh.add_triangle(idx - 1, idx + 1, idx);
            }
        }
        painter.add(mesh);
    }
}

fn paint_vertical_gradient(
    painter: &egui::Painter,
    rect: Rect,
    top: Color32,
    bottom: Color32,
    corner_radius: CornerRadius,
) {
    let mid = Color32::from_rgba_unmultiplied(
        ((u16::from(top.r()) + u16::from(bottom.r())) / 2) as u8,
        ((u16::from(top.g()) + u16::from(bottom.g())) / 2) as u8,
        ((u16::from(top.b()) + u16::from(bottom.b())) / 2) as u8,
        ((u16::from(top.a()) + u16::from(bottom.a())) / 2) as u8,
    );
    let top_rect = Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.center().y));
    painter.rect_filled(top_rect, corner_radius, top);
    painter.rect_filled(
        Rect::from_min_max(Pos2::new(rect.left(), rect.center().y - 1.0), rect.max),
        CornerRadius::ZERO,
        mid,
    );
}

fn paint_app_mark(ui: &mut Ui, tokens: &BarStyleTokens) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(APP_ICON_SIZE), Sense::hover());
    let cr = CornerRadius::same(tokens.radii.small);
    ui.painter().rect_filled(rect, cr, tokens.accent_bottom);
    let inner = rect.shrink(5.5);
    ui.painter()
        .circle_filled(inner.center(), inner.width() * 0.42, tokens.ice);
    ui.painter().circle_filled(
        Pos2::new(inner.center().x, inner.center().y - 1.0),
        inner.width() * 0.22,
        Color32::WHITE,
    );
}

fn paint_status_mark(
    ui: &mut Ui,
    is_ok: bool,
    tokens: &BarStyleTokens,
    time_secs: f64,
    reduce_motion: bool,
) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(STATUS_MARK_SIZE), Sense::hover());
    let c = rect.center();
    let r = STATUS_MARK_SIZE * 0.5;
    let painter = ui.painter();

    if is_ok {
        painter.circle_filled(c, r, tokens.ok);
        let p0 = Pos2::new(c.x - 4.2, c.y + 0.2);
        let p1 = Pos2::new(c.x - 1.2, c.y + 3.2);
        let p2 = Pos2::new(c.x + 4.4, c.y - 2.8);
        let stroke = Stroke::new(2.2, tokens.on_primary);
        painter.line_segment([p0, p1], stroke);
        painter.line_segment([p1, p2], stroke);
    } else {
        painter.circle_stroke(c, r - 1.5, Stroke::new(1.8, tokens.outline));
        let angle = if reduce_motion {
            ((time_secs / 2.4 * 8.0).floor() / 8.0 * std::f64::consts::TAU) as f32
        } else {
            (time_secs / 0.9 * std::f64::consts::TAU) as f32
        };
        let arc_r = r - 1.5;
        let pts: Vec<Pos2> = (0..=10)
            .map(|k| {
                let a = angle + (k as f32 / 10.0) * std::f32::consts::FRAC_PI_2;
                Pos2::new(c.x + a.cos() * arc_r, c.y + a.sin() * arc_r)
            })
            .collect();
        painter.add(egui::Shape::line(pts, Stroke::new(2.2, tokens.primary)));
    }
}

fn paint_progress_bar(ui: &mut Ui, percent: f32, tokens: &BarStyleTokens) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 4.0), Sense::hover());
    let cr = CornerRadius::same(tokens.radii.small);
    ui.painter().rect_filled(rect, cr, tokens.fill);
    let frac = (percent / 100.0).clamp(0.0, 1.0);
    if frac > 0.0 {
        let filled = Rect::from_min_size(rect.min, Vec2::new(rect.width() * frac, rect.height()));
        ui.painter().rect_filled(filled, cr, tokens.primary);
    }
}

fn primary_pill_button(
    ui: &mut Ui,
    label: &str,
    tokens: &BarStyleTokens,
    height: f32,
    pad_x: f32,
) -> (bool, f32) {
    let galley =
        ui.painter()
            .layout_no_wrap(label.to_owned(), font_semibold(13.0), tokens.on_primary);
    let width = (galley.size().x + pad_x * 2.0).max(52.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);
    let fill = if resp.hovered() {
        tokens.primary.gamma_multiply(0.88)
    } else {
        tokens.primary
    };
    ui.painter()
        .rect_filled(rect, CornerRadius::same(tokens.radii.pill), fill);
    ui.painter().galley(
        Pos2::new(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        tokens.on_primary,
    );
    (resp.clicked(), width)
}

fn sheet_action_button(
    ui: &mut Ui,
    label: &str,
    primary: bool,
    width: f32,
    tokens: &BarStyleTokens,
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width.max(48.0), 36.0), Sense::click());
    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);
    let (fill, fg) = if primary {
        (
            if resp.hovered() {
                tokens.primary.gamma_multiply(0.9)
            } else {
                tokens.primary
            },
            tokens.on_primary,
        )
    } else {
        (
            if resp.hovered() {
                tokens.fill_hover
            } else {
                tokens.fill
            },
            tokens.text,
        )
    };
    ui.painter()
        .rect_filled(rect, CornerRadius::same(tokens.radii.pill), fill);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font_semibold(14.0), fg);
    ui.painter().galley(
        Pos2::new(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        fg,
    );
    resp.clicked()
}

#[derive(Debug, Clone, Copy)]
enum BarIcon {
    Mic,
    Send,
    Stop,
    Gear,
    Close,
}

fn round_icon_button(
    ui: &mut Ui,
    id: Id,
    icon: BarIcon,
    fill: Color32,
    fg: Color32,
    tooltip: &str,
) -> bool {
    round_icon_button_resp(ui, id, icon, fill, fg, tooltip).clicked()
}

fn round_icon_button_resp(
    ui: &mut Ui,
    id: Id,
    icon: BarIcon,
    fill: Color32,
    fg: Color32,
    tooltip: &str,
) -> egui::Response {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(ICON_BUTTON_SIZE), Sense::hover());
    let resp = ui
        .interact(rect, id, Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand)
        .on_hover_text(tooltip);
    let c = rect.center();
    let r = ICON_BUTTON_SIZE * 0.5;
    let bg = if resp.hovered() {
        if fill.a() < 200 {
            Color32::from_rgba_unmultiplied(
                fill.r(),
                fill.g(),
                fill.b(),
                fill.a().saturating_add(20),
            )
        } else {
            fill.gamma_multiply(0.90)
        }
    } else {
        fill
    };
    ui.painter().circle_filled(c, r, bg);
    if resp.has_focus() {
        ui.painter()
            .circle_stroke(c, r + 1.5, Stroke::new(1.5, Color32::WHITE));
    }
    paint_icon(ui.painter(), c, icon, fg);
    resp
}

fn paint_icon(painter: &egui::Painter, c: Pos2, icon: BarIcon, color: Color32) {
    let stroke = Stroke::new(1.8, color);
    match icon {
        BarIcon::Mic => {
            let body = Rect::from_center_size(Pos2::new(c.x, c.y - 1.5), Vec2::new(5.2, 8.6));
            painter.rect_stroke(body, CornerRadius::same(3), stroke, StrokeKind::Inside);
            let arc_pts: Vec<Pos2> = (0..=8)
                .map(|k| {
                    let a = std::f32::consts::PI * (k as f32 / 8.0);
                    Pos2::new(c.x + a.cos() * 4.8, c.y + 0.5 + a.sin() * 4.4)
                })
                .collect();
            painter.add(egui::Shape::line(arc_pts, stroke));
            painter.line_segment(
                [Pos2::new(c.x, c.y + 4.9), Pos2::new(c.x, c.y + 7.2)],
                stroke,
            );
        }
        BarIcon::Send => {
            painter.line_segment(
                [Pos2::new(c.x, c.y + 5.2), Pos2::new(c.x, c.y - 5.2)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(c.x - 4.2, c.y - 1.2), Pos2::new(c.x, c.y - 5.2)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(c.x + 4.2, c.y - 1.2), Pos2::new(c.x, c.y - 5.2)],
                stroke,
            );
        }
        BarIcon::Stop => {
            let sq = Rect::from_center_size(c, Vec2::splat(8.5));
            painter.rect_filled(sq, CornerRadius::same(2), color);
        }
        BarIcon::Gear => {
            painter.circle_stroke(c, 3.0, stroke);
            painter.circle_stroke(c, 5.6, Stroke::new(1.2, color.gamma_multiply(0.8)));
            for k in 0..8 {
                let a = (k as f32 / 8.0) * std::f32::consts::TAU;
                let (sin, cos) = a.sin_cos();
                let p0 = Pos2::new(c.x + cos * 5.2, c.y + sin * 5.2);
                let p1 = Pos2::new(c.x + cos * 7.2, c.y + sin * 7.2);
                painter.line_segment([p0, p1], Stroke::new(1.6, color));
            }
        }
        BarIcon::Close => {
            let d = 4.2;
            painter.line_segment(
                [Pos2::new(c.x - d, c.y - d), Pos2::new(c.x + d, c.y + d)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(c.x + d, c.y - d), Pos2::new(c.x - d, c.y + d)],
                stroke,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_prefs() -> BarPrefs {
        BarPrefs {
            one_window: false,
            wayland: false,
            voice_enabled: true,
            onboarded: true,
            configured: true,
            auto_listen: true,
            mic_permission: MicPermission::Ready,
            platform_windows: true,
            platform_linux: false,
            lang: "en".to_owned(),
        }
    }

    #[test]
    fn wanted_width_matches_opensky_rules() {
        let mut s = BarState::new();
        assert_eq!(s.wanted_width(0.0), COMPACT_BAR_WIDTH);

        s.draft = "hello".to_owned();
        assert_eq!(s.wanted_width(0.0), TYPING_BAR_WIDTH);

        s.draft.clear();
        s.hint = "No speech heard".to_owned();
        assert_eq!(s.wanted_width(120.0), 238.0);
        assert_eq!(s.wanted_width(20.0), MIN_DYNAMIC_WIDTH);
        assert_eq!(s.wanted_width(500.0), MAX_DYNAMIC_WIDTH);

        s.hint.clear();
        s.mode = BarMode::Listening;
        assert_eq!(s.wanted_width(0.0), LISTENING_EMPTY_WIDTH);

        s.said = "open notes".to_owned();
        assert_eq!(s.wanted_width(80.0), 260.0);

        s.mode = BarMode::Paused;
        s.carry_button_width = 72.0;
        assert_eq!(s.wanted_width(100.0), 260.0);

        s.settings_open = true;
        assert_eq!(s.wanted_width(100.0), SHEET_BAR_WIDTH);

        s.settings_open = false;
        s.show_reply("Answer");
        assert_eq!(s.wanted_width(100.0), SHEET_BAR_WIDTH);
    }

    #[test]
    fn size_controller_grows_immediately_and_shrinks_after_delay() {
        let mut sc = BarSizeController::new();
        assert_eq!(sc.set_screen_avail_height(0.0), 776.0);
        assert_eq!(sc.set_screen_avail_height(100.0), MIN_SHEET_ROOM);
        assert_eq!(sc.set_screen_avail_height(900.0), 876.0);

        assert_eq!(sc.fit(352.0, 180.0, 100.0), Some((352.0, 180.0)));
        assert_eq!(sc.fit(240.0, 42.0, 200.0), None);
        assert_eq!(sc.current_width, 352.0);
        assert_eq!(sc.current_height, 180.0);
        assert_eq!(sc.poll(629.0), None);
        assert_eq!(sc.poll(630.0), Some((240.0, 42.0)));
        assert_eq!(sc.poll(700.0), None);
    }

    #[test]
    fn presentation_flags_cover_all_modes_and_prefs() {
        let mut s = BarState::new();
        let p = s.presentation(0.0);
        assert!(p.input_visible);
        assert!(p.gear_visible);
        assert!(!p.gear_expanded);
        assert!(p.go_visible);
        assert!(!p.go_is_send);
        assert!(!p.stop_visible);
        assert_eq!(p.placeholder, "Ask SkyStrike…");

        s.prefs.wayland = true;
        let p = s.presentation(0.0);
        assert!(!p.gear_visible);
        assert!(!p.go_visible);

        s.draft = "hi".to_owned();
        let p = s.presentation(0.0);
        assert!(p.wide);
        assert!(p.go_visible);
        assert!(p.go_is_send);
        assert_eq!(p.go_title, "Send");

        s.draft.clear();
        s.prefs.wayland = false;
        s.prefs.one_window = true;
        assert_eq!(s.presentation(0.0).placeholder, "One window only");
        assert!(s.presentation(0.0).voice_off);

        s.prefs.one_window = false;
        s.lesson = Some(LessonState {
            count: 3,
            editor: false,
            draft: String::new(),
        });
        let p = s.presentation(0.0);
        assert_eq!(p.placeholder, "Learning · 3/8");
        assert!(p.stop_visible);
        assert!(!p.go_visible);

        s.lesson.as_mut().expect("lesson").editor = true;
        assert_eq!(s.presentation(0.0).placeholder, "Edit workflow…");

        s.lesson = None;
        s.show_reply("Done.");
        let p = s.presentation(0.0);
        assert_eq!(p.placeholder, "Ask a follow-up…");
        assert!(p.close_reply_visible);

        s.mode = BarMode::Listening;
        let p = s.presentation(0.0);
        assert!(p.wave_visible);
        assert!(!p.words_visible);
        assert_eq!(p.wave_width, WAVE_WIDTH_WIDE);
        s.said = "hello".to_owned();
        let p = s.presentation(40.0);
        assert!(p.heard);
        assert!(p.words_visible);
        assert_eq!(p.wave_width, WAVE_WIDTH_HEARD);

        s.mode = BarMode::Working;
        assert!(s.presentation(40.0).mark_visible);
        assert!(!s.presentation(40.0).mark_is_ok);
        s.mode = BarMode::Done;
        assert!(s.presentation(40.0).mark_visible);
        assert!(s.presentation(40.0).mark_is_ok);
        assert!(!s.presentation(40.0).go_visible);
        s.mode = BarMode::Paused;
        assert!(s.presentation(40.0).carry_visible);
        s.mode = BarMode::Recording;
        assert!(s.presentation(40.0).rec_visible);
        assert!(s.presentation(40.0).stop_visible);
    }

    #[test]
    fn parse_reply_enforces_safety_and_list_rules() {
        let input = "\
## Title
Check **this** at https://example.com/a(1), not http://insecure.test or javascript:alert(1).
1. First step
2. Second step

3. Continued step
- Bullet one
• Bullet two
2026. Year stays text";
        let blocks = parse_reply(input);
        assert_eq!(blocks.len(), 6);

        assert_eq!(
            blocks[0],
            ReplyBlock::Paragraph(vec![ReplyInline::Text("Title".to_owned())])
        );
        assert_eq!(
            blocks[1],
            ReplyBlock::Paragraph(vec![
                ReplyInline::Text("Check ".to_owned()),
                ReplyInline::Bold("this".to_owned()),
                ReplyInline::Text(" at ".to_owned()),
                ReplyInline::Link("https://example.com/a(1".to_owned()),
                ReplyInline::Text("), not http://insecure.test or javascript:alert(1).".to_owned()),
            ])
        );
        assert!(matches!(
            &blocks[2],
            ReplyBlock::List {
                ordered: true,
                start: Some(1),
                items
            } if items.len() == 2
        ));
        assert!(matches!(
            &blocks[3],
            ReplyBlock::List {
                ordered: true,
                start: Some(3),
                items
            } if items.len() == 1
        ));
        assert!(matches!(
            &blocks[4],
            ReplyBlock::List {
                ordered: false,
                start: None,
                items
            } if items.len() == 2
        ));
        assert_eq!(
            blocks[5],
            ReplyBlock::Paragraph(vec![ReplyInline::Text("2026. Year stays text".to_owned())])
        );

        assert_eq!(without_marks("## **Hello**\nPlain"), "Hello\nPlain");

        let mut cur = parse_reply("Line 1\nLine 2");
        let next = parse_reply("Line 1\nLine 2 updated\nLine 3");
        let changed = sync_reply_blocks(&mut cur, next);
        assert_eq!(changed, 2);
        assert_eq!(cur.len(), 3);
    }

    #[test]
    fn listen_on_open_and_deferred_offer_respect_guards() {
        let mut s = BarState::new();
        let offer = NoticeSpec {
            title: "Tip".to_owned(),
            text: "Try voice".to_owned(),
            left: None,
            right: Some(NoticeButton::new("OK", "dismiss")),
            progress: None,
            update_request: None,
            close_action: Some("offer:close".to_owned()),
            seen_action: Some("offer:seen".to_owned()),
        };

        // Offer arrives before prefs settle -> stays deferred.
        assert!(
            s.apply_event(MainEvent::Offer(Some(offer.clone())))
                .is_empty()
        );
        assert!(s.sheet.is_none());

        // Prefs settle while draft is non-empty -> offer still deferred, no auto-listen.
        s.draft = "typing".to_owned();
        let cmds = s.apply_event(MainEvent::Prefs(test_prefs()));
        assert!(
            !cmds
                .iter()
                .any(|c| matches!(c, BarCommand::StartVoice { .. }))
        );
        assert!(s.sheet.is_none());

        // Clear draft and re-apply offer -> offer displays & emits seen.
        s.draft.clear();
        let cmds = s.apply_event(MainEvent::Offer(None));
        assert!(cmds.is_empty());
        let cmds = s.apply_event(MainEvent::Offer(Some(offer)));
        assert_eq!(s.sheet.as_ref().map(|x| x.kind), Some(SheetKind::Offer));
        assert!(cmds.contains(&BarCommand::Next {
            action: "offer:seen".to_owned(),
            update_request: None,
        }));

        // Escape on offer emits its close action.
        let esc = s.handle_escape();
        assert!(esc.contains(&BarCommand::Next {
            action: "offer:close".to_owned(),
            update_request: None,
        }));
        assert!(s.sheet.is_none());

        // Opening bar now triggers auto-listen.
        let cmds = s.apply_event(MainEvent::Opened);
        assert!(s.waiting);
        assert!(cmds.contains(&BarCommand::StartVoice {
            automatic: true,
            trial_id: None,
        }));
    }

    #[test]
    fn type_instead_escape_tab_and_enter_repeat_guards() {
        let mut s = BarState::new();
        s.voice = true;
        s.mode = BarMode::Listening;
        s.waiting = true;

        assert!(
            s.type_instead(
                "a",
                KeyMods {
                    ctrl: true,
                    ..Default::default()
                },
                false
            )
            .is_none()
        );
        assert!(s.type_instead(" ", KeyMods::default(), true).is_none());
        let cmds = s
            .type_instead("h", KeyMods::default(), false)
            .expect("intercept");
        assert_eq!(s.draft, "h");
        assert!(s.focus_input_requested);
        assert!(!s.voice);
        assert!(cmds.contains(&BarCommand::Stop { reason: None }));

        // Practice Tab crossover
        s.mode = BarMode::Idle;
        s.draft.clear();
        s.practice = Some(PracticeCue {
            title: "Try".to_owned(),
            text: "Say hi".to_owned(),
            button: "Skip".to_owned(),
        });
        assert_eq!(
            s.handle_tab(KeyMods::default(), FocusTarget::LastBarButton),
            Some(BarCommand::Next {
                action: "practice".to_owned(),
                update_request: None,
            })
        );
        assert_eq!(
            s.handle_tab(
                KeyMods {
                    shift: true,
                    ..Default::default()
                },
                FocusTarget::Input
            ),
            Some(BarCommand::Next {
                action: "practice:last".to_owned(),
                update_request: None,
            })
        );
        assert!(
            s.handle_tab(KeyMods::default(), FocusTarget::Input)
                .is_none()
        );
        assert!(BarState::should_ignore_enter_repeat(true, true));
        assert!(!BarState::should_ignore_enter_repeat(false, true));
    }

    #[test]
    fn voice_versioning_timers_and_watchdog_work() {
        let mut s = BarState::new();
        let mut out = Vec::new();
        s.set_clock_ms(1000.0);
        s.begin_voice(false, None, &mut out);
        assert_eq!(s.starting_version, Some(0));

        // Reset bumps version so stale ready & error callbacks are ignored.
        s.reset(&mut out);
        assert_eq!(s.version, 1);
        assert!(
            s.on_voice_session_ready(0, Some(VoiceSession::default()))
                .is_empty()
        );
        assert!(s.on_voice_start_error(0, "late boom").is_empty());

        // Start a valid session on version 1.
        s.begin_voice(false, None, &mut out);
        let ready = s.on_voice_session_ready(
            1,
            Some(VoiceSession {
                rate: 24_000,
                capture: true,
            }),
        );
        assert!(s.voice);
        assert_eq!(s.mode, BarMode::Listening);
        assert!(ready.contains(&BarCommand::RequestCapture));

        // Wrong PCM16 block length fails audio stream.
        let bad = s.on_audio_block(1, &[0_u8; 100]);
        assert!(!s.voice);
        assert!(bad.contains(&BarCommand::Stop {
            reason: Some("microphone".to_owned()),
        }));

        // Done timer (2000ms) and hint timer (5000ms).
        s.set_clock_ms(2000.0);
        s.finish(
            EndPayload {
                kind: EndKind::Done,
                text: "Saved".to_owned(),
                notice: None,
            },
            &mut out,
        );
        assert_eq!(s.mode, BarMode::Done);
        s.tick(3999.0);
        assert_eq!(s.mode, BarMode::Done);
        s.tick(4000.0);
        assert_eq!(s.mode, BarMode::Idle);

        s.finish(
            EndPayload {
                kind: EndKind::Note,
                text: "Check mic".to_owned(),
                notice: None,
            },
            &mut out,
        );
        assert_eq!(s.hint, "Check mic");
        s.tick(8999.0);
        assert_eq!(s.hint, "Check mic");
        s.tick(9000.0);
        assert!(s.hint.is_empty());

        // Recording clock formats properly across 500 ms ticks.
        s.set_clock_ms(10_000.0);
        s.apply_event(MainEvent::Record(75));
        assert_eq!(s.said, "Recording, 0:00 of 1:15");
        s.tick(12_000.0);
        assert_eq!(s.said, "Recording, 0:02 of 1:15");

        // Audio watchdog triggers after 5000 ms of silence.
        s.set_clock_ms(20_000.0);
        s.voice = true;
        s.audio_last_block_ms = Some(20_000.0);
        let wd = s.tick(25_000.0);
        assert!(!s.voice);
        assert!(wd.contains(&BarCommand::Stop {
            reason: Some("microphone".to_owned()),
        }));
    }

    #[test]
    fn wave_loudness_monitor_sampling_and_crop_helpers() {
        let silent = [0_u8; 960];
        assert!(loudness_pcm16(&silent) < 0.01);
        let mut loud = Vec::with_capacity(960);
        for _ in 0..480 {
            loud.extend_from_slice(&12_000_i16.to_le_bytes());
        }
        assert!(loudness_pcm16(&loud) > 0.7);
        assert!(check_audio_block_size(960, 24_000));
        assert!(!check_audio_block_size(961, 24_000));

        let mut w = WaveState::new();
        w.start();
        w.set_target(1.0);
        let first = w.step();
        assert!((first - 0.22).abs() < 1e-5);
        w.stop();
        assert_eq!(w.level, 0.0);

        let p0 = note_monitor_sample("monitor", true, false, 7, 10, 1000.0, None).expect("s0");
        assert!(!p0.moving);
        let p1 = note_monitor_sample("monitor", true, false, 7, 20, 2000.0, Some(p0)).expect("s1");
        assert!(p1.moving);
        assert!(note_monitor_sample("window", true, false, 7, 30, 3000.0, Some(p1)).is_none());

        assert!(validate_window_only(Some("window")).is_ok());
        assert_eq!(validate_window_only(Some("monitor")), Err(WINDOW_ONLY_MSG));

        let (sx, sy, sw, sh, dw, dh) = compute_crop_pixels(
            1920,
            1080,
            CropRect {
                x: 250.0,
                y: 500.0,
                w: 500.0,
                h: 250.0,
            },
        );
        assert_eq!(
            (sx, sy, sw, sh, dw, dh),
            (480.0, 540.0, 960.0, 270.0, 960, 270)
        );
    }

    #[test]
    fn headless_egui_renders_modes_and_sheets() {
        let ctx = egui::Context::default();
        crate::theme::apply_studio_visuals(&ctx);
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0))),
            ..Default::default()
        };

        let mut s = BarState::new();
        s.prefs = test_prefs();

        // Compact idle
        let mut out = ctx.run_ui(raw.clone(), |ui| {
            let r = show_floating_bar(ui.ctx(), &mut s, Pos2::new(200.0, 12.0), 1.0);
            assert!(r.rect.width() >= COMPACT_BAR_WIDTH);
            assert!(r.rect.height() >= COMMAND_HEIGHT);
        });
        out.textures_delta.clear();

        // Listening with wave & heard text
        s.voice = true;
        s.mode = BarMode::Listening;
        s.wave.start();
        s.wave.set_target(0.65);
        s.said = "Scroll down".to_owned();
        let mut out = ctx.run_ui(raw.clone(), |ui| {
            let r = show_bar(ui, &mut s, 1.5);
            assert!(r.presentation.heard);
            assert!(r.rect.width() >= MIN_DYNAMIC_WIDTH);
        });
        out.textures_delta.clear();

        // Reply sheet with bold & https link
        s.voice = false;
        s.mode = BarMode::Idle;
        s.show_reply("See **docs** at https://example.com\n- Item one\n- Item two");
        let mut out = ctx.run_ui(raw.clone(), |ui| {
            let r = show_bar(ui, &mut s, 2.0);
            assert!(r.rect.width() >= SHEET_BAR_WIDTH);
            assert!(r.rect.height() > COMMAND_HEIGHT + 40.0);
        });
        out.textures_delta.clear();

        // Notice / update sheet with progress bar and buttons
        let mut cmds_tmp = Vec::new();
        s.show_notice(
            NoticeSpec {
                title: "Downloading".to_owned(),
                text: "Getting update".to_owned(),
                left: Some(NoticeButton::new("Later", "later")),
                right: Some(NoticeButton::new("Install", "install")),
                progress: Some(45.0),
                update_request: Some(9),
                close_action: None,
                seen_action: None,
            },
            SheetKind::Update,
            &mut cmds_tmp,
        );
        let mut out = ctx.run_ui(raw, |ui| {
            let r = show_bar(ui, &mut s, 2.5);
            assert!(r.rect.height() > COMMAND_HEIGHT + 80.0);
        });
        out.textures_delta.clear();

        // Escape dismisses notice sheet cleanly
        let esc_raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0))),
            events: vec![egui::Event::Key {
                key: Key::Escape,
                physical_key: Some(Key::Escape),
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        };
        let mut out = ctx.run_ui(esc_raw, |ui| {
            let _ = show_bar(ui, &mut s, 3.0);
        });
        out.textures_delta.clear();
        assert!(s.sheet.is_none());
    }
}
