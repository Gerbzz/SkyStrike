//! Freefall-inspired sleek floating dark-glass Command Pill & Popover UI (`egui` pure Rust).
//!
//! Clean-room port of Freefall's `CommandPanel.swift`, `PopoverView.swift`, `CommandBox.swift`,
//! `CommandBoxKeyboard.swift`, and `InjectedInput.swift`, styled in PWDS 2026 Dark-Studio tokens:
//! - Non-activating floating bar/panel semantics (`WS_EX_NOACTIVATE` + `egui::ViewportBuilder`)
//!   so typing or clicking SkyStrike never steals foreground activation from the target app.
//! - Multi-monitor screen-fit & top-edge clamping (`CommandPanelFit`) that keeps the Ask field
//!   reachable on shorter screens without fighting layout during drags.
//! - Self-injected event drop guard (`InjectedInputGuard`) and keyboard ownership flag
//!   (`CommandBoxKeyboard`) so Drive automation never clicks its own controls.
//! - Two cohesive layouts with 1-click toggle:
//!   - [`CommandPanelLayout::PillBar`]: sleek floating dark-glass command pill with glowing
//!     Drop/Mic trigger, `"Ask SkyStrike..."` input, quick `Guide`/`Drive` pill, live status strip,
//!     compact reply drawer, and `Esc Stop` pill.
//!   - [`CommandPanelLayout::Popover`]: full 360 px companion card with header, connection/model
//!     notices, glowing Mic + Ask field, talk shortcut hint, Live toggle, 4-segment mode pill,
//!     scrollable Answer / Now (step timeline) / Recent feed, and slim footer.

use std::sync::atomic::{AtomicBool, Ordering};

use std::sync::{Mutex, OnceLock};

use egui::{
    Align, Align2, Color32, CornerRadius, Id, Key, Layout, Margin, Order, Pos2, Rect, RichText,
    Sense, Shadow, Shape, Stroke, StrokeKind, Vec2, ViewportBuilder,
};
use serde::{Deserialize, Serialize};
use skystrike_core::AgentMode;

use crate::theme::Palette;
use crate::theme::{font_body, font_mono, font_semibold, palette};

/// Default width of the expanded Freefall-style companion popover card.
pub const COMMAND_PANEL_WIDTH: f32 = 360.0;

/// Default width of the sleek single-row floating dark-glass Command Pill bar.
pub const COMMAND_PILL_WIDTH: f32 = 492.0;

/// Vertical pixels reserved inside a screen's work area (shadow + top gap).
pub const COMMAND_PANEL_RESERVE: f32 = 48.0;

/// Default gap below the top edge of the visible screen work area.
pub const COMMAND_PANEL_TOP_GAP: f32 = 12.0;

/// Grace window (seconds) after executor input ends during which events still count as ours.
pub const INJECTED_INPUT_GRACE_SECS: f64 = 0.3;

/// Marker tag attached to synthetic events emitted by SkyStrike so our own panel drops them.
pub const SKYSTRIKE_EVENT_TAG: i64 = 0x534B_5953;

/// Instant commands that run locally with zero LLM latency.
pub const INSTANT_EXAMPLES: &[&str] = &[
    "scroll down",
    "scroll up",
    "go back",
    "pause",
    "mute",
    "snap left",
    "next tab",
    "close tab",
];

/// Obsidian translucent glass surface tokens tuned for PWDS 2026 Dark-Studio.
#[derive(Debug, Clone, Copy)]
struct GlassTokens {
    panel_bg: Color32,
    card_bg: Color32,
    sunken_bg: Color32,
    hairline: Color32,
    hairline_strong: Color32,
    shadow: Shadow,
    border_width: f32,
}

impl GlassTokens {
    fn resolve(dark: bool, p: &Palette, a11y: PanelAccessibility) -> Self {
        let solid = a11y.reduce_transparency || a11y.increase_contrast;
        let border_width = if a11y.increase_contrast { 1.25 } else { 0.85 };
        if dark {
            let panel_bg = if solid {
                Color32::from_rgb(0x0D, 0x10, 0x17)
            } else {
                Color32::from_rgba_unmultiplied(0x0D, 0x10, 0x17, 236)
            };
            let card_bg = if solid {
                Color32::from_rgb(0x13, 0x17, 0x22)
            } else {
                Color32::from_rgba_unmultiplied(0x13, 0x17, 0x22, 242)
            };
            let sunken_bg = if solid {
                Color32::from_rgb(0x09, 0x0C, 0x12)
            } else {
                Color32::from_rgba_unmultiplied(0x09, 0x0C, 0x12, 248)
            };
            let hairline = if a11y.increase_contrast {
                Color32::from_rgba_unmultiplied(0xF3, 0xF5, 0xF8, 92)
            } else {
                Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 24)
            };
            let hairline_strong = if a11y.increase_contrast {
                Color32::from_rgba_unmultiplied(0xF3, 0xF5, 0xF8, 128)
            } else {
                Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 44)
            };
            Self {
                panel_bg,
                card_bg,
                sunken_bg,
                hairline,
                hairline_strong,
                shadow: Shadow {
                    offset: [0, 8],
                    blur: 22,
                    spread: 1,
                    color: Color32::from_rgba_unmultiplied(0x00, 0x00, 0x00, 128),
                },
                border_width,
            }
        } else {
            let panel_bg = if solid {
                p.surface
            } else {
                Color32::from_rgba_unmultiplied(0xFA, 0xFB, 0xFD, 244)
            };
            let card_bg = if solid {
                p.panel
            } else {
                Color32::from_rgba_unmultiplied(0xF1, 0xF3, 0xF7, 246)
            };
            let sunken_bg = if solid {
                Color32::from_rgb(0xE9, 0xEC, 0xF2)
            } else {
                Color32::from_rgba_unmultiplied(0xEA, 0xED, 0xF3, 250)
            };
            let hairline = if a11y.increase_contrast {
                Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 96)
            } else {
                Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 28)
            };
            let hairline_strong = if a11y.increase_contrast {
                Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 136)
            } else {
                Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 52)
            };
            Self {
                panel_bg,
                card_bg,
                sunken_bg,
                hairline,
                hairline_strong,
                shadow: Shadow {
                    offset: [0, 6],
                    blur: 18,
                    spread: 0,
                    color: Color32::from_rgba_unmultiplied(0x0F, 0x17, 0x2A, 48),
                },
                border_width,
            }
        }
    }
}

/// Presentation style for the command panel: anchored popover vs standalone floating panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandBoxPresentation {
    Popover,
    Floating,
}

/// Visual density of the floating command panel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandPanelLayout {
    /// Sleek compact single-row dark-glass Command Pill bar with expandable drawer.
    #[default]
    PillBar,
    /// Full 360 px Freefall-style PopoverView card (header, ask, live, 4 modes, steps, recent).
    Popover,
}

/// Full display rectangle paired with its usable work area (excluding taskbar/dock/notches).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisplayBounds {
    pub frame: Rect,
    pub visible: Rect,
}

/// Chooses anchored popover presentation only when the tray/anchor button is drawn, visible,
/// inside its display frame, and unobstructed by a cutout/notch; otherwise uses a floating bar.
pub fn choose_presentation(
    anchor_button: Option<Rect>,
    visible: bool,
    screen: Option<Rect>,
    obstruction: Option<Rect>,
) -> CommandBoxPresentation {
    let (Some(button), Some(screen)) = (anchor_button, screen) else {
        return CommandBoxPresentation::Floating;
    };
    if !visible || button.width() <= 0.0 || button.height() <= 0.0 {
        return CommandBoxPresentation::Floating;
    }
    if !screen.contains(button.center()) {
        return CommandBoxPresentation::Floating;
    }
    if let Some(notch) = obstruction
        && notch.intersects(button)
    {
        return CommandBoxPresentation::Floating;
    }
    CommandBoxPresentation::Popover
}

/// Maximum vertical height the command box may occupy inside `visible_frame`.
///
/// Taller reply/activity sections scroll internally so the Ask input, mode strip, and Esc Stop
/// controls remain pinned inside the work area.
pub fn max_panel_height(visible_frame: Rect) -> f32 {
    (visible_frame.height() - COMMAND_PANEL_RESERVE)
        .floor()
        .max(0.0)
}

/// Returns `true` when `frame` lies completely inside `visible_frame` within `tolerance` px.
pub fn frame_fits_visible(frame: Rect, visible_frame: Rect, tolerance: f32) -> bool {
    visible_frame.expand(tolerance).contains_rect(frame)
}

/// Moves `frame` the minimum distance needed to stay inside `visible_frame`.
///
/// In top-down screen coordinates (`egui` / Windows), when `frame` is taller than `visible_frame`,
/// its top edge stays pinned to `visible_frame.min.y` so the Ask input remains reachable at the top.
pub fn clamp_frame_to_visible(frame: Rect, visible_frame: Rect) -> Rect {
    let w = frame.width().min(visible_frame.width()).max(0.0);
    let h = frame.height().min(visible_frame.height()).max(0.0);
    let max_x = (visible_frame.max.x - w).max(visible_frame.min.x);
    let max_y = (visible_frame.max.y - h).max(visible_frame.min.y);
    let x = frame.min.x.clamp(visible_frame.min.x, max_x);
    let y = if frame.height() > visible_frame.height() {
        visible_frame.min.y
    } else {
        frame.min.y.clamp(visible_frame.min.y, max_y)
    };
    Rect::from_min_size(Pos2::new(x, y), Vec2::new(w, h))
}

/// Computes the default top-left floating origin: horizontally centered, `gap` px below the top
/// edge of `visible_frame`, and clamped fully inside `visible_frame`.
pub fn floating_origin(size: Vec2, visible_frame: Rect, gap: f32) -> Pos2 {
    let want_x = (visible_frame.center().x - size.x * 0.5).round();
    let want_y = (visible_frame.min.y + gap).round();
    let want = Rect::from_min_size(Pos2::new(want_x, want_y), size);
    clamp_frame_to_visible(want, visible_frame).min
}

/// Finds the usable work area of the display containing `pointer` (inclusive of edges).
///
/// When two displays touch along a shared edge, the earlier display in `screens` wins; if
/// `pointer` lies outside every display, falls back to the primary (first) display.
pub fn visible_frame_at(pointer: Pos2, screens: &[DisplayBounds]) -> Option<Rect> {
    let matched = screens.iter().find(|s| {
        s.frame.min.x <= pointer.x
            && pointer.x <= s.frame.max.x
            && s.frame.min.y <= pointer.y
            && pointer.y <= s.frame.max.y
    });
    matched.or_else(|| screens.first()).map(|s| s.visible)
}

/// Builds a non-activating, borderless, translucent always-on-top `egui::ViewportBuilder`
/// suitable for hosting the floating Command Pill without stealing focus from foreground apps.
pub fn non_activating_viewport_builder(size: Vec2, origin: Option<Pos2>) -> ViewportBuilder {
    let mut builder = ViewportBuilder::default()
        .with_title("SkyStrike Command Pill")
        .with_decorations(false)
        .with_transparent(true)
        .with_always_on_top()
        .with_taskbar(false)
        .with_active(false)
        .with_resizable(false)
        .with_has_shadow(true)
        .with_inner_size(size);
    if let Some(pos) = origin {
        builder = builder.with_position(pos);
    }
    builder
}

/// Applies Win32 `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST` extended styles to an
/// existing native command-panel window handle so clicks do not deactivate the user's active app.
///
/// # Safety
/// `hwnd_raw` must be a valid Win32 `HWND` owned by the current process on the UI thread.
#[cfg(windows)]
pub unsafe fn apply_win32_non_activating_style(hwnd_raw: isize) -> bool {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging as wm;

    if hwnd_raw == 0 {
        return false;
    }
    let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
    let current = unsafe { wm::GetWindowLongPtrW(hwnd, wm::GWL_EXSTYLE) };
    let extra = (wm::WS_EX_NOACTIVATE.0 | wm::WS_EX_TOOLWINDOW.0 | wm::WS_EX_TOPMOST.0) as isize;
    let desired = current | extra;
    if desired != current {
        unsafe { wm::SetWindowLongPtrW(hwnd, wm::GWL_EXSTYLE, desired) };
    }
    true
}

/// Outcome of a single [`CommandPanelFit::fit`] pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommandPanelFitOutcome {
    /// Updated max-height limit if the display's usable work area changed.
    pub limit_changed: Option<f32>,
    /// New top-left origin to move the window to without resizing it against its content.
    pub moved_origin: Option<Pos2>,
    /// True when movement was deferred because the user is currently dragging the panel.
    pub deferred_for_drag: bool,
}

/// Keeps the floating command box inside the visible work area of the monitor it sits on.
///
/// Direct clean-room port of Freefall's `CommandPanelFit`:
/// - tracks the height limit of the panel's current screen so content shrinks internally;
/// - only moves the window, never resizes against content mid-layout;
/// - defers clamping while the primary mouse button is held so dragging across monitors never jumps.
#[derive(Debug, Clone)]
pub struct CommandPanelFit {
    limit: f32,
    pending: bool,
    passes: usize,
}

impl CommandPanelFit {
    pub fn new(initial_visible: Rect) -> Self {
        Self {
            limit: max_panel_height(initial_visible),
            pending: false,
            passes: 0,
        }
    }

    pub fn limit(&self) -> f32 {
        self.limit
    }

    pub fn is_pending(&self) -> bool {
        self.pending
    }

    pub fn passes(&self) -> usize {
        self.passes
    }

    /// Marks a fit pass as scheduled (coalesces multiple display/resize notifications in one turn).
    pub fn schedule_fit(&mut self) -> bool {
        if self.pending {
            return false;
        }
        self.pending = true;
        true
    }

    /// Runs one fit pass against `current_frame` and the current monitor's `visible_frame`.
    pub fn fit(
        &mut self,
        current_frame: Rect,
        visible_frame: Rect,
        dragging: bool,
    ) -> CommandPanelFitOutcome {
        self.pending = false;
        self.passes += 1;

        let want_limit = max_panel_height(visible_frame);
        let limit_changed = if (want_limit - self.limit).abs() > f32::EPSILON {
            self.limit = want_limit;
            Some(want_limit)
        } else {
            None
        };

        if dragging {
            self.pending = true;
            return CommandPanelFitOutcome {
                limit_changed,
                moved_origin: None,
                deferred_for_drag: true,
            };
        }

        let target_origin = Self::origin_for(current_frame, visible_frame);
        let moved_origin = if (target_origin.x - current_frame.min.x).abs() > 0.5
            || (target_origin.y - current_frame.min.y).abs() > 0.5
        {
            Some(target_origin)
        } else {
            None
        };

        CommandPanelFitOutcome {
            limit_changed,
            moved_origin,
            deferred_for_drag: false,
        }
    }

    /// Computes the target top-left origin inside `visible_frame` without shrinking the window.
    ///
    /// If the panel is still taller than `visible_frame` before content settles, its top edge
    /// (with the Ask field) stays pinned to `visible_frame.min.y`.
    pub fn origin_for(frame: Rect, visible_frame: Rect) -> Pos2 {
        let clamped = clamp_frame_to_visible(frame, visible_frame);
        if frame.height() <= visible_frame.height() {
            clamped.min
        } else {
            Pos2::new(clamped.min.x, visible_frame.min.y)
        }
    }
}

/// Thread-safe tracker recording whether the non-activating command box currently owns keyboard focus.
///
/// Mirrors `CommandBoxKeyboard.swift` so background Drive executors know not to inject keystrokes
/// while the user is typing into SkyStrike's own command pill.
#[derive(Debug, Default)]
pub struct CommandBoxKeyboard {
    held: AtomicBool,
}

impl CommandBoxKeyboard {
    pub const fn new() -> Self {
        Self {
            held: AtomicBool::new(false),
        }
    }

    pub fn is_held(&self) -> bool {
        self.held.load(Ordering::Acquire)
    }

    pub fn set_held(&self, held: bool) {
        self.held.store(held, Ordering::Release);
    }
}

#[derive(Debug)]
struct InjectedInputInner {
    active: usize,
    last_end_secs: f64,
}

/// Prevents synthetic events emitted by SkyStrike's executor from activating SkyStrike's own UI.
///
/// Mirrors `InjectedInput.swift`: tracks active injection depth plus a `0.3 s` post-injection
/// grace window, and drops tagged events destined for our own floating command panel.
#[derive(Debug)]
pub struct InjectedInputGuard {
    inner: Mutex<InjectedInputInner>,
    grace_secs: f64,
}

impl Default for InjectedInputGuard {
    fn default() -> Self {
        Self::new(INJECTED_INPUT_GRACE_SECS)
    }
}

impl InjectedInputGuard {
    pub fn new(grace_secs: f64) -> Self {
        Self {
            inner: Mutex::new(InjectedInputInner {
                active: 0,
                last_end_secs: f64::NEG_INFINITY,
            }),
            grace_secs,
        }
    }

    pub fn begin(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.active = guard.active.saturating_add(1);
        }
    }

    pub fn end(&self, now_secs: f64) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.active = guard.active.saturating_sub(1);
            guard.last_end_secs = now_secs;
        }
    }

    pub fn is_posting(&self, now_secs: f64) -> bool {
        match self.inner.lock() {
            Ok(guard) => guard.active > 0 || (now_secs - guard.last_end_secs) < self.grace_secs,
            Err(_) => false,
        }
    }

    /// Returns `true` when an input event carries SkyStrike's own injection tag and must be
    /// dropped before reaching any control inside the floating command panel.
    pub const fn drops_at_own_window(is_input_event: bool, event_tag: Option<i64>) -> bool {
        is_input_event && matches!(event_tag, Some(tag) if tag == SKYSTRIKE_EVENT_TAG)
    }
}

/// Connection health between the floating command panel and the SkyStrike agent engine.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrainConnectionStatus {
    #[default]
    Off,
    Connecting,
    Unreachable,
    Connected,
}

/// Live companion activity reflected in the glowing Drop mark and status strip.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompanionActivity {
    #[default]
    Idle,
    Listening,
    Thinking,
    Working,
    WaitingForUser,
    Paused,
    Error,
    Done,
}

impl CompanionActivity {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Ready",
            Self::Listening => "Listening",
            Self::Thinking => "Thinking",
            Self::Working => "Working",
            Self::WaitingForUser => "Waiting for you",
            Self::Paused => "Paused",
            Self::Error => "Error",
            Self::Done => "Done",
        }
    }

    pub const fn is_busy(self) -> bool {
        matches!(
            self,
            Self::Listening | Self::Thinking | Self::Working | Self::WaitingForUser
        )
    }

    pub fn dot_color(self, p: &Palette) -> Color32 {
        match self {
            Self::Idle | Self::Done => p.ok_dot,
            Self::WaitingForUser | Self::Paused => p.warn_text,
            Self::Error => p.error_text,
            Self::Listening | Self::Thinking | Self::Working => p.accent,
        }
    }
}

/// Lifecycle state of an individual step in the `Now` timeline or a `Recent` run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    #[default]
    Todo,
    Active,
    Waiting,
    Done,
    Failed,
}

/// One step inside the active task timeline (`PopoverView.stepRow`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskStep {
    pub id: String,
    pub text: String,
    pub status: StepStatus,
    pub total_ms: f64,
}

/// Currently executing task rendered inside the `Now` card.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveTaskView {
    pub id: String,
    pub title: String,
    pub duration_secs: f64,
    pub steps: Vec<TaskStep>,
    pub waiting_countdown_secs: Option<u32>,
}

/// Compact history row rendered in the `Recent` feed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecentTaskItem {
    pub id: String,
    pub title: String,
    pub status: StepStatus,
    pub duration_secs: f64,
    pub age_secs: f64,
}

/// Plain-English offer shown when the active model is scripted/unconfigured.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelOfferNotice {
    pub note: String,
    pub action_title: String,
    pub has_other_models: bool,
}

/// Latest companion reply or problem card (`PopoverView.answerCard`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnswerCardState {
    pub text: String,
    pub is_problem: bool,
    pub feedback_note: Option<String>,
}

/// Accessibility preferences honoring solid surfaces, higher border contrast, and reduced motion.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PanelAccessibility {
    pub reduce_transparency: bool,
    pub increase_contrast: bool,
    pub reduce_motion: bool,
}

/// Complete UI state for the floating dark-glass Command Pill & Popover panel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandPanelState {
    pub layout: CommandPanelLayout,
    pub connection: BrainConnectionStatus,
    pub activity: CompanionActivity,
    pub brain_note: Option<String>,
    pub sending_text: Option<String>,
    pub connected_remote_note: Option<String>,
    pub model_offer: Option<ModelOfferNotice>,
    pub draft: String,
    pub listening: bool,
    pub talk_shortcut_display: String,
    pub talk_moved_note: Option<String>,
    pub shortcut_note: Option<String>,
    pub update_note: Option<String>,
    pub live: bool,
    pub live_detail: Option<String>,
    pub live_error: Option<String>,
    pub mode: AgentMode,
    pub drive_allowed: bool,
    pub demo_model_active: bool,
    pub answer: Option<AnswerCardState>,
    pub current_task: Option<ActiveTaskView>,
    pub recent: Vec<RecentTaskItem>,
    pub maximum_height: Option<f32>,
    pub focus_ask_requested: bool,
    pub accessibility: PanelAccessibility,
}

impl Default for CommandPanelState {
    fn default() -> Self {
        Self {
            layout: CommandPanelLayout::PillBar,
            connection: BrainConnectionStatus::Connected,
            activity: CompanionActivity::Idle,
            brain_note: None,
            sending_text: None,
            connected_remote_note: None,
            model_offer: None,
            draft: String::new(),
            listening: false,
            talk_shortcut_display: "Right Alt".to_owned(),
            talk_moved_note: None,
            shortcut_note: None,
            update_note: None,
            live: false,
            live_detail: None,
            live_error: None,
            mode: AgentMode::Guide,
            drive_allowed: false,
            demo_model_active: false,
            answer: None,
            current_task: None,
            recent: Vec::new(),
            maximum_height: None,
            focus_ask_requested: true,
            accessibility: PanelAccessibility::default(),
        }
    }
}

impl CommandPanelState {
    /// Returns the status strip label and indicator color for the current connection & activity.
    pub fn status_badge(&self, p: &Palette) -> (&'static str, Color32) {
        match self.connection {
            BrainConnectionStatus::Off => ("Not connected", p.weak_text),
            BrainConnectionStatus::Connecting => ("Connecting", p.warn_text),
            BrainConnectionStatus::Unreachable => ("Not reachable", p.error_text),
            BrainConnectionStatus::Connected => {
                if self.listening {
                    ("Listening", p.accent)
                } else {
                    (self.activity.label(), self.activity.dot_color(p))
                }
            }
        }
    }

    /// Returns `true` whenever Esc / Stop should abort an active task or voice capture.
    pub fn can_stop(&self) -> bool {
        self.listening || self.current_task.is_some() || self.activity.is_busy()
    }

    /// Plain-English description of the active execution mode (accounting for demo/scripted models).
    pub fn mode_note(&self) -> &'static str {
        mode_note(self.mode, self.demo_model_active)
    }

    /// Attempts to switch to `mode`, enforcing Drive consent gating.
    pub fn try_set_mode(&mut self, mode: AgentMode) -> bool {
        if mode == AgentMode::Drive && !self.drive_allowed {
            return false;
        }
        self.mode = mode;
        true
    }

    /// Quick-toggles between `Guide` and `Drive` (if consented; otherwise stays on `Guide`).
    pub fn toggle_guide_drive(&mut self) -> AgentMode {
        let target = match self.mode {
            AgentMode::Drive => AgentMode::Guide,
            _ if self.drive_allowed => AgentMode::Drive,
            _ => AgentMode::Guide,
        };
        self.mode = target;
        target
    }

    /// Returns `true` when the compact PillBar should render its attached dark-glass drawer below.
    pub fn has_compact_drawer(&self) -> bool {
        self.answer.is_some()
            || self.current_task.is_some()
            || self.model_offer.is_some()
            || (self.brain_note.is_some() && self.connection != BrainConnectionStatus::Connected)
            || (!self.live && self.live_error.is_some())
    }
}

/// High-level user intents emitted by [`show_command_panel`] and [`show_floating_command_panel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CommandPanelAction {
    SubmitAsk(String),
    ToggleListening(bool),
    StopTask,
    SetMode(AgentMode),
    SetLive(bool),
    RetryConnect,
    AcceptModelOffer,
    OpenSettings,
    OpenHistory,
    CopyAnswer,
    InsertAnswer,
    CopyDiagnosticReport,
    DismissAnswer,
    DismissTalkMovedNotice,
    DownloadUpdate,
    DismissUpdateNotice,
    ToggleLayout(CommandPanelLayout),
    DismissPanel,
    QuitApp,
}

/// Frame output from rendering the floating command panel.
#[derive(Debug, Clone)]
pub struct CommandPanelOutput {
    pub actions: Vec<CommandPanelAction>,
    pub ask_has_focus: bool,
    pub panel_rect: Rect,
}

/// Short human label for each [`AgentMode`] segment.
pub const fn mode_title(mode: AgentMode) -> &'static str {
    match mode {
        AgentMode::DryRun => "Dry-run",
        AgentMode::Background => "Background",
        AgentMode::Drive => "Drive",
        AgentMode::Guide => "Guide",
    }
}

/// Concise plain-English explanation of what `mode` does right now.
pub const fn mode_note(mode: AgentMode, demo_model_active: bool) -> &'static str {
    if demo_model_active && !matches!(mode, AgentMode::Guide) {
        return "The Demo model always runs as a dry run (or Guide): it plans and clicks nothing.";
    }
    match mode {
        AgentMode::DryRun => "Shows what it would do. Nothing is clicked.",
        AgentMode::Background => {
            "Acts in your apps while you keep working. Your pointer stays put."
        }
        AgentMode::Drive => "Uses your real mouse and keyboard. Move to take over.",
        AgentMode::Guide => "Explains, points and draws. You do the clicking; it never acts.",
    }
}

/// Formats active task elapsed seconds as `m:ss` (matching `PopoverView.elapsed`).
pub fn format_elapsed_mmss(secs: f64) -> String {
    let total = secs.max(0.0).floor() as u64;
    format!("{}:{:02}", total / 60, total % 60)
}

/// Formats a task duration compactly (`0.8 s`, `14 s`, `3 min`, `2 h`).
pub fn format_duration_compact(secs: f64) -> String {
    let s = secs.max(0.0);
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

/// Formats relative elapsed age for the `Recent` feed (`1 m`, `4 h`, `2 d`).
pub fn format_age_compact(age_secs: f64) -> String {
    let s = age_secs.max(0.0);
    if s < 3600.0 {
        let mins = ((s / 60.0) as u64).max(1);
        format!("{mins} m")
    } else if s < 86_400.0 {
        format!("{} h", (s / 3600.0) as u64)
    } else {
        format!("{} d", (s / 86_400.0) as u64)
    }
}

/// Middle-truncates `text` to at most `max_chars` characters with an ellipsis (`…`).
pub fn truncate_middle(text: &str, max_chars: usize) -> String {
    if max_chars < 4 || text.len() <= max_chars {
        return text.to_owned();
    }
    let keep = max_chars - 1;
    let head_len = keep.div_ceil(2);
    let tail_len = keep / 2;
    let mut head_end = 0;
    let mut count = 0;
    for (idx, _) in text.char_indices() {
        if count == head_len {
            head_end = idx;
        }
        count += 1;
    }
    if count <= max_chars {
        return text.to_owned();
    }
    let tail_start = text
        .char_indices()
        .rev()
        .nth(tail_len - 1)
        .map_or(text.len(), |(idx, _)| idx);
    let mut out = String::with_capacity(head_end + '…'.len_utf8() + (text.len() - tail_start));
    out.push_str(&text[..head_end]);
    out.push('…');
    out.push_str(&text[tail_start..]);
    out
}

/// Renders the floating dark-glass command panel inside an `egui::Area` anchored at `origin`.
pub fn show_floating_command_panel(
    ctx: &egui::Context,
    state: &mut CommandPanelState,
    origin: Pos2,
) -> CommandPanelOutput {
    let mut output = CommandPanelOutput {
        actions: Vec::new(),
        ask_has_focus: false,
        panel_rect: Rect::from_min_size(origin, Vec2::ZERO),
    };
    egui::Area::new(Id::new("skystrike-ff-command-panel-area"))
        .order(Order::Foreground)
        .fixed_pos(origin)
        .movable(false)
        .show(ctx, |ui| {
            output = show_command_panel(ui, state);
        });
    output
}

/// Renders SkyStrike's Freefall-inspired dark-glass Command Pill or Popover inside `ui`.
pub fn show_command_panel(ui: &mut egui::Ui, state: &mut CommandPanelState) -> CommandPanelOutput {
    let dark = ui.visuals().dark_mode;
    let p = palette::for_dark(dark);
    let glass = GlassTokens::resolve(dark, p, state.accessibility);
    let now = ui.input(|i| i.time);
    let animate = !state.accessibility.reduce_motion
        && (state.listening
            || state.activity.is_busy()
            || state.current_task.is_some()
            || state.connection == BrainConnectionStatus::Connecting);
    if animate {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(60));
    }

    let mut actions = Vec::new();
    let mut ask_has_focus = false;

    // Global Escape shortcut inside the command panel: stops active work or dismisses when idle.
    let esc_pressed = ui.input(|i| i.key_pressed(Key::Escape));
    if esc_pressed {
        if state.can_stop() {
            state.listening = false;
            actions.push(CommandPanelAction::StopTask);
        } else {
            actions.push(CommandPanelAction::DismissPanel);
        }
    }

    let panel_width = match state.layout {
        CommandPanelLayout::PillBar => COMMAND_PILL_WIDTH,
        CommandPanelLayout::Popover => COMMAND_PANEL_WIDTH,
    };
    let corner_radius = match state.layout {
        CommandPanelLayout::PillBar => CornerRadius::same(18),
        CommandPanelLayout::Popover => CornerRadius::same(14),
    };

    let frame_resp = egui::Frame::new()
        .fill(glass.panel_bg)
        .stroke(Stroke::new(glass.border_width, glass.hairline))
        .corner_radius(corner_radius)
        .shadow(glass.shadow)
        .inner_margin(Margin::ZERO)
        .show(ui, |ui| {
            ui.set_width(panel_width);
            if let Some(max_h) = state.maximum_height {
                ui.set_max_height(max_h);
            }
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 0.0);

            match state.layout {
                CommandPanelLayout::PillBar => {
                    render_pill_bar_layout(
                        ui,
                        state,
                        p,
                        &glass,
                        now,
                        &mut actions,
                        &mut ask_has_focus,
                    );
                }
                CommandPanelLayout::Popover => {
                    render_popover_layout(
                        ui,
                        state,
                        p,
                        &glass,
                        now,
                        &mut actions,
                        &mut ask_has_focus,
                    );
                }
            }
        });

    CommandPanelOutput {
        actions,
        ask_has_focus,
        panel_rect: frame_resp.response.rect,
    }
}

/// Sleek floating dark-glass Command Pill bar:
/// glowing Drop/Mic trigger · `"Ask SkyStrike..."` input · Guide/Drive pill · Esc Stop ·
/// compact live status strip & attached reply/step drawer when active.
fn render_pill_bar_layout(
    ui: &mut egui::Ui,
    state: &mut CommandPanelState,
    p: &Palette,
    glass: &GlassTokens,
    now: f64,
    actions: &mut Vec<CommandPanelAction>,
    ask_has_focus: &mut bool,
) {
    // Primary single-row Command Pill bar.
    egui::Frame::new()
        .inner_margin(Margin::symmetric(10, 9))
        .show(ui, |ui| {
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;

                // Glowing Drop + Mic dual trigger.
                if render_glowing_mic_trigger(ui, state, p, now) {
                    state.listening = !state.listening;
                    actions.push(CommandPanelAction::ToggleListening(state.listening));
                }

                // "Ask SkyStrike..." sunken glass input capsule.
                let right_reserve = if state.can_stop() { 188.0 } else { 126.0 };
                let input_w = (ui.available_width() - right_reserve).max(120.0);
                render_ask_input_box(
                    ui,
                    state,
                    p,
                    glass,
                    input_w,
                    "Ask SkyStrike...",
                    actions,
                    ask_has_focus,
                );

                // Quick Guide / Drive pill toggle.
                render_guide_drive_pill(ui, state, p, glass, actions);

                // Esc Stop pill when active/listening.
                if state.can_stop() && render_esc_stop_pill(ui, p, glass) {
                    state.listening = false;
                    actions.push(CommandPanelAction::StopTask);
                }

                // Expand into full 360px Popover card.
                if render_expand_toggle_button(ui, p, glass, false)
                    .on_hover_text("Expand companion panel")
                    .clicked()
                {
                    state.layout = CommandPanelLayout::Popover;
                    actions.push(CommandPanelAction::ToggleLayout(
                        CommandPanelLayout::Popover,
                    ));
                }
            });
        });

    // Live status micro-strip (status dot, activity, talk shortcut, quick Live toggle, Settings).
    paint_hairline_divider(ui, glass.hairline);
    egui::Frame::new()
        .inner_margin(Margin::symmetric(12, 6))
        .show(ui, |ui| {
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let (word, dot) = state.status_badge(p);
                paint_status_dot(
                    ui,
                    dot,
                    state.activity.is_busy() || state.listening,
                    state.accessibility.reduce_motion,
                    now,
                );
                ui.label(
                    RichText::new(word)
                        .font(font_semibold(11.5))
                        .color(p.text_secondary),
                );
                if let Some(detail) = state
                    .sending_text
                    .as_deref()
                    .or(state.live_detail.as_deref())
                {
                    ui.label(RichText::new("·").font(font_body(11.0)).color(p.weak_text));
                    ui.add(
                        egui::Label::new(
                            RichText::new(truncate_middle(detail, 34))
                                .font(font_body(11.5))
                                .color(p.weak_text),
                        )
                        .truncate(),
                    );
                } else {
                    ui.label(RichText::new("·").font(font_body(11.0)).color(p.weak_text));
                    ui.label(
                        RichText::new("Hold")
                            .font(font_body(11.0))
                            .color(p.weak_text),
                    );
                    render_keycap(ui, &state.talk_shortcut_display, state.listening, p, glass);
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if render_gear_button(ui, p)
                        .on_hover_text("Settings")
                        .clicked()
                    {
                        actions.push(CommandPanelAction::OpenSettings);
                    }
                    if render_strike_switch(ui, state.live, p, glass)
                        .on_hover_text("Live voice + screen session")
                        .clicked()
                    {
                        state.live = !state.live;
                        actions.push(CommandPanelAction::SetLive(state.live));
                    }
                    ui.label(RichText::new("Live").font(font_semibold(11.0)).color(
                        if state.live {
                            p.accent_text
                        } else {
                            p.weak_text
                        },
                    ));
                });
            });
        });

    // Attached compact reply / active task / error drawer (only shown when relevant).
    if state.has_compact_drawer() {
        paint_hairline_divider(ui, glass.hairline);
        let max_scroll = state
            .maximum_height
            .map(|h| (h - 116.0).max(96.0))
            .unwrap_or(280.0);
        egui::ScrollArea::vertical()
            .id_salt("ff-pill-drawer-scroll")
            .max_height(max_scroll)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                egui::Frame::new()
                    .inner_margin(Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 8.0;
                        if state.connection != BrainConnectionStatus::Connected
                            && let Some(note) = state.brain_note.as_deref()
                        {
                            render_brain_problem(ui, state.connection, note, p, actions);
                        }
                        if !state.live
                            && let Some(err) = state.live_error.as_deref()
                        {
                            ui.label(RichText::new(err).font(font_body(11.5)).color(p.error_text));
                        }
                        if let Some(offer) = state.model_offer.as_ref() {
                            render_model_offer(ui, offer, p, glass, actions);
                        }
                        if let Some(answer) = state.answer.as_ref() {
                            render_answer_card(ui, answer, p, glass, actions);
                        }
                        if let Some(task) = state.current_task.as_ref() {
                            render_now_card(
                                ui,
                                task,
                                p,
                                glass,
                                state.accessibility.reduce_motion,
                                now,
                                actions,
                            );
                        }
                    });
            });
    }
}

/// Full 360 px Freefall PopoverView card ported into PWDS 2026 Dark-Studio `egui`.
fn render_popover_layout(
    ui: &mut egui::Ui,
    state: &mut CommandPanelState,
    p: &Palette,
    glass: &GlassTokens,
    now: f64,
    actions: &mut Vec<CommandPanelAction>,
    ask_has_focus: &mut bool,
) {
    // 1. Header: DropMark + SkyStrike + status badge + Collapse-to-Pill + Settings gear.
    egui::Frame::new()
        .inner_margin(Margin {
            left: 14,
            right: 14,
            top: 12,
            bottom: 10,
        })
        .show(ui, |ui| {
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                paint_drop_mark(
                    ui,
                    16.0,
                    state.activity,
                    state.listening,
                    state.accessibility.reduce_motion,
                    now,
                    p,
                );
                ui.label(
                    RichText::new("SkyStrike")
                        .font(font_semibold(13.5))
                        .color(p.text),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    if render_gear_button(ui, p)
                        .on_hover_text("Settings")
                        .clicked()
                    {
                        actions.push(CommandPanelAction::OpenSettings);
                    }
                    if render_expand_toggle_button(ui, p, glass, true)
                        .on_hover_text("Compact Command Pill")
                        .clicked()
                    {
                        state.layout = CommandPanelLayout::PillBar;
                        actions.push(CommandPanelAction::ToggleLayout(
                            CommandPanelLayout::PillBar,
                        ));
                    }
                    let (word, dot) = state.status_badge(p);
                    ui.label(
                        RichText::new(word)
                            .font(font_body(11.5))
                            .color(p.text_secondary),
                    );
                    paint_status_dot(
                        ui,
                        dot,
                        state.activity.is_busy() || state.listening,
                        state.accessibility.reduce_motion,
                        now,
                    );
                });
            });
        });

    // 2. Conditional banners: brainProblem, sending, modelOffer.
    if state.connection != BrainConnectionStatus::Connected
        && let Some(note) = state.brain_note.as_deref()
    {
        egui::Frame::new()
            .inner_margin(Margin {
                left: 14,
                right: 14,
                top: 0,
                bottom: 10,
            })
            .show(ui, |ui| {
                render_brain_problem(ui, state.connection, note, p, actions);
            });
    }

    if state.connection == BrainConnectionStatus::Connected
        && (state.sending_text.is_some() || state.connected_remote_note.is_some())
    {
        egui::Frame::new()
            .inner_margin(Margin {
                left: 14,
                right: 14,
                top: 0,
                bottom: 10,
            })
            .show(ui, |ui| {
                render_sending_strip(
                    ui,
                    state.sending_text.as_deref(),
                    state.connected_remote_note.as_deref(),
                    p,
                    state.accessibility.reduce_motion,
                    now,
                );
            });
    }

    if let Some(offer) = state.model_offer.as_ref() {
        egui::Frame::new()
            .inner_margin(Margin {
                left: 14,
                right: 14,
                top: 0,
                bottom: 10,
            })
            .show(ui, |ui| {
                render_model_offer(ui, offer, p, glass, actions);
            });
    }

    // 3. Ask Field with glowing Mic trigger + inline Esc Stop when active.
    egui::Frame::new()
        .inner_margin(Margin::symmetric(14, 0))
        .show(ui, |ui| {
            let ask_frame_bg = glass.sunken_bg;
            let focus_id = Id::new("skystrike-ff-ask-input");
            let currently_focused = ui.memory(|m| m.has_focus(focus_id));
            let stroke = if currently_focused {
                Stroke::new(1.5, p.accent.gamma_multiply(0.85))
            } else {
                Stroke::new(glass.border_width, glass.hairline_strong)
            };
            egui::Frame::new()
                .fill(ask_frame_bg)
                .stroke(stroke)
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin {
                    left: 6,
                    right: 8,
                    top: 5,
                    bottom: 5,
                })
                .show(ui, |ui| {
                    ui.horizontal_centered(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        if render_glowing_mic_trigger(ui, state, p, now) {
                            state.listening = !state.listening;
                            actions.push(CommandPanelAction::ToggleListening(state.listening));
                        }
                        let reserve = if state.can_stop() { 64.0 } else { 4.0 };
                        let edit_w = (ui.available_width() - reserve).max(120.0);
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut state.draft)
                                .id(focus_id)
                                .frame(egui::Frame::NONE)
                                .font(font_body(13.5))
                                .text_color(p.text)
                                .hint_text(
                                    RichText::new("Ask SkyStrike to do something")
                                        .font(font_body(13.0))
                                        .color(p.weak_text),
                                )
                                .desired_width(edit_w),
                        );
                        if std::mem::take(&mut state.focus_ask_requested) {
                            resp.request_focus();
                        }
                        *ask_has_focus = resp.has_focus();
                        let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                        if enter {
                            let trimmed = state.draft.trim().to_owned();
                            if !trimmed.is_empty() {
                                state.draft.clear();
                                actions.push(CommandPanelAction::SubmitAsk(trimmed));
                                resp.request_focus();
                            }
                        }
                        if state.can_stop() && render_esc_stop_pill(ui, p, glass) {
                            state.listening = false;
                            actions.push(CommandPanelAction::StopTask);
                        }
                    });
                });
        });

    // 4. Talk hint + optional shortcut / update notices.
    egui::Frame::new()
        .inner_margin(Margin {
            left: 14,
            right: 14,
            top: 6,
            bottom: 0,
        })
        .show(ui, |ui| {
            render_talk_hint(ui, state, p, glass);
            if let Some((note, dismissable)) = state
                .talk_moved_note
                .as_deref()
                .map(|n| (n, true))
                .or_else(|| state.shortcut_note.as_deref().map(|n| (n, false)))
            {
                ui.add_space(6.0);
                render_shortcut_notice(ui, note, dismissable, p, actions);
            }
            if let Some(update_note) = state.update_note.as_deref() {
                ui.add_space(6.0);
                render_update_notice(ui, update_note, p, actions);
            }
        });

    // 5. Live toggle + 4-segment Mode pill (`Dry-run | Background | Drive | Guide`).
    egui::Frame::new()
        .inner_margin(Margin {
            left: 14,
            right: 14,
            top: 10,
            bottom: 12,
        })
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 7.0;
            render_live_toggle_row(ui, state, p, glass, now, actions);
            render_mode_segments(ui, state, p, glass, actions);
            ui.label(
                RichText::new(state.mode_note())
                    .font(font_body(12.0))
                    .color(p.text_secondary),
            );
        });

    // 6. Scrollable activity feed (Answer card + Now step timeline + Recent list).
    let activity_max_height = state
        .maximum_height
        .map(|h| (h - 268.0).max(110.0))
        .unwrap_or(f32::INFINITY);

    if activity_max_height.is_finite() {
        egui::ScrollArea::vertical()
            .id_salt("ff-popover-activity-scroll")
            .max_height(activity_max_height)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                render_activity_sections(ui, state, p, glass, now, actions);
            });
    } else {
        render_activity_sections(ui, state, p, glass, now, actions);
    }

    // 7. Slim footer (`History` · `Settings` · `Quit`).
    paint_hairline_divider(ui, glass.hairline);
    egui::Frame::new()
        .inner_margin(Margin::symmetric(14, 9))
        .show(ui, |ui| {
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 14.0;
                if link_button(ui, "History", p.text_secondary).clicked() {
                    actions.push(CommandPanelAction::OpenHistory);
                }
                if link_button(ui, "Settings", p.text_secondary).clicked() {
                    actions.push(CommandPanelAction::OpenSettings);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if link_button(ui, "Quit", p.text_secondary).clicked() {
                        actions.push(CommandPanelAction::QuitApp);
                    }
                });
            });
        });
}

fn render_activity_sections(
    ui: &mut egui::Ui,
    state: &mut CommandPanelState,
    p: &Palette,
    glass: &GlassTokens,
    now: f64,
    actions: &mut Vec<CommandPanelAction>,
) {
    if let Some(answer) = state.answer.as_ref() {
        paint_hairline_divider(ui, glass.hairline);
        egui::Frame::new()
            .inner_margin(Margin::same(14))
            .show(ui, |ui| {
                render_answer_card(ui, answer, p, glass, actions);
            });
    }

    if let Some(task) = state.current_task.as_ref() {
        paint_hairline_divider(ui, glass.hairline);
        egui::Frame::new()
            .inner_margin(Margin::same(14))
            .show(ui, |ui| {
                render_now_card(
                    ui,
                    task,
                    p,
                    glass,
                    state.accessibility.reduce_motion,
                    now,
                    actions,
                );
            });
    }

    paint_hairline_divider(ui, glass.hairline);
    egui::Frame::new()
        .inner_margin(Margin::same(14))
        .show(ui, |ui| {
            render_recent_section(ui, &state.recent, p, actions);
        });
}

#[allow(clippy::too_many_arguments)]
fn render_ask_input_box(
    ui: &mut egui::Ui,
    state: &mut CommandPanelState,
    p: &Palette,
    glass: &GlassTokens,
    width: f32,
    placeholder: &str,
    actions: &mut Vec<CommandPanelAction>,
    ask_has_focus: &mut bool,
) {
    let focus_id = Id::new("skystrike-ff-pill-ask-input");
    let focused = ui.memory(|m| m.has_focus(focus_id));
    let stroke = if focused {
        Stroke::new(1.5, p.accent.gamma_multiply(0.9))
    } else {
        Stroke::new(glass.border_width, glass.hairline_strong)
    };
    egui::Frame::new()
        .fill(glass.sunken_bg)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            let resp = ui.add(
                egui::TextEdit::singleline(&mut state.draft)
                    .id(focus_id)
                    .frame(egui::Frame::NONE)
                    .font(font_body(13.5))
                    .text_color(p.text)
                    .hint_text(
                        RichText::new(placeholder)
                            .font(font_body(13.5))
                            .color(p.weak_text),
                    )
                    .desired_width((width - 20.0).max(80.0)),
            );
            if std::mem::take(&mut state.focus_ask_requested) {
                resp.request_focus();
            }
            *ask_has_focus = resp.has_focus();
            let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            if enter {
                let trimmed = state.draft.trim().to_owned();
                if !trimmed.is_empty() {
                    state.draft.clear();
                    actions.push(CommandPanelAction::SubmitAsk(trimmed));
                    resp.request_focus();
                }
            }
        });
}

fn render_guide_drive_pill(
    ui: &mut egui::Ui,
    state: &mut CommandPanelState,
    p: &Palette,
    glass: &GlassTokens,
    actions: &mut Vec<CommandPanelAction>,
) {
    egui::Frame::new()
        .fill(glass.sunken_bg)
        .stroke(Stroke::new(glass.border_width, glass.hairline_strong))
        .corner_radius(CornerRadius::same(11))
        .inner_margin(Margin::same(2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for target in [AgentMode::Guide, AgentMode::Drive] {
                    let selected = state.mode == target;
                    let disabled = target == AgentMode::Drive && !state.drive_allowed;
                    let fill = if selected {
                        if target == AgentMode::Drive {
                            p.accent
                        } else {
                            p.surface
                        }
                    } else {
                        Color32::TRANSPARENT
                    };
                    let text_color = if selected {
                        if target == AgentMode::Drive {
                            p.accent_ink
                        } else {
                            p.text
                        }
                    } else if disabled {
                        p.weak_text
                    } else {
                        p.text_secondary
                    };
                    let btn = egui::Button::new(
                        RichText::new(mode_title(target))
                            .font(if selected {
                                font_semibold(11.5)
                            } else {
                                font_body(11.5)
                            })
                            .color(text_color),
                    )
                    .fill(fill)
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(9))
                    .min_size(Vec2::new(42.0, 22.0));
                    let tip = if disabled {
                        "Turn on Allow Drive mode in Settings first"
                    } else {
                        mode_note(target, state.demo_model_active)
                    };
                    let resp = ui.add(btn).on_hover_text(tip);
                    if resp.clicked() && !disabled && state.mode != target {
                        state.mode = target;
                        actions.push(CommandPanelAction::SetMode(target));
                    }
                }
            });
        });
}

fn render_esc_stop_pill(ui: &mut egui::Ui, p: &Palette, glass: &GlassTokens) -> bool {
    let desired = Vec2::new(62.0, 24.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let bg = if resp.is_pointer_button_down_on() {
        p.danger_fill.gamma_multiply(0.32)
    } else if resp.hovered() {
        p.danger_fill.gamma_multiply(0.22)
    } else {
        glass.card_bg
    };
    let stroke_color = if resp.hovered() {
        p.error_text
    } else {
        glass.hairline_strong
    };
    let painter = ui.painter();
    painter.rect(
        rect,
        CornerRadius::same(12),
        bg,
        Stroke::new(1.0, stroke_color),
        StrokeKind::Inside,
    );
    // Crimson square stop glyph.
    let sq = Rect::from_center_size(
        Pos2::new(rect.min.x + 12.0, rect.center().y),
        Vec2::splat(7.0),
    );
    painter.rect_filled(sq, CornerRadius::same(2), p.error_text);
    painter.text(
        Pos2::new(rect.min.x + 21.0, rect.center().y),
        Align2::LEFT_CENTER,
        "Stop",
        font_semibold(11.5),
        p.text,
    );
    resp.on_hover_text("Stop now (Esc)").clicked()
}

fn render_brain_problem(
    ui: &mut egui::Ui,
    connection: BrainConnectionStatus,
    note: &str,
    p: &Palette,
    actions: &mut Vec<CommandPanelAction>,
) {
    let unreachable = connection == BrainConnectionStatus::Unreachable;
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        let (icon_rect, _) = ui.allocate_exact_size(Vec2::splat(14.0), Sense::hover());
        if unreachable {
            paint_warning_triangle(ui.painter(), icon_rect, p.error_text);
        } else {
            ui.painter()
                .circle_stroke(icon_rect.center(), 5.0, Stroke::new(1.5, p.warn_text));
        }
        ui.add(
            egui::Label::new(
                RichText::new(note)
                    .font(font_body(12.0))
                    .color(p.text_secondary),
            )
            .wrap(),
        );
        if unreachable {
            ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
                if link_button(ui, "Retry", p.accent_text).clicked() {
                    actions.push(CommandPanelAction::RetryConnect);
                }
            });
        }
    });
}

fn render_sending_strip(
    ui: &mut egui::Ui,
    sending_text: Option<&str>,
    remote_note: Option<&str>,
    p: &Palette,
    reduce_motion: bool,
    now: f64,
) {
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        paint_status_dot(ui, p.accent, true, reduce_motion, now);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            if let Some(s) = sending_text {
                ui.add(
                    egui::Label::new(
                        RichText::new(s)
                            .font(font_body(12.0))
                            .color(p.text_secondary),
                    )
                    .wrap(),
                );
            }
            if let Some(remote) = remote_note {
                ui.add(
                    egui::Label::new(RichText::new(remote).font(font_body(12.0)).color(p.text))
                        .wrap(),
                );
            }
        });
    });
}

fn render_model_offer(
    ui: &mut egui::Ui,
    offer: &ModelOfferNotice,
    p: &Palette,
    glass: &GlassTokens,
    actions: &mut Vec<CommandPanelAction>,
) {
    egui::Frame::new()
        .fill(glass.sunken_bg)
        .stroke(Stroke::new(1.0, p.warn_text.gamma_multiply(0.65)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 8.0;
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let (rect, _) = ui.allocate_exact_size(Vec2::splat(14.0), Sense::hover());
                    paint_warning_triangle(ui.painter(), rect, p.warn_text);
                    ui.add(
                        egui::Label::new(
                            RichText::new(&offer.note)
                                .font(font_body(12.0))
                                .color(p.text),
                        )
                        .wrap(),
                    );
                });
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    if primary_action_button(ui, &offer.action_title, p).clicked() {
                        actions.push(CommandPanelAction::AcceptModelOffer);
                    }
                    if offer.has_other_models
                        && link_button(ui, "Other models", p.text_secondary).clicked()
                    {
                        actions.push(CommandPanelAction::OpenSettings);
                    }
                });
            });
        });
}

fn render_talk_hint(
    ui: &mut egui::Ui,
    state: &CommandPanelState,
    p: &Palette,
    glass: &GlassTokens,
) {
    ui.horizontal_centered(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        ui.label(
            RichText::new("Hold")
                .font(font_body(11.0))
                .color(p.text_secondary),
        );
        render_keycap(ui, &state.talk_shortcut_display, state.listening, p, glass);
        ui.label(
            RichText::new("to talk from any app")
                .font(font_body(11.0))
                .color(p.text_secondary),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            static EXAMPLES_TIP: OnceLock<String> = OnceLock::new();
            let examples_tip = EXAMPLES_TIP.get_or_init(|| {
                format!(
                    "Instant commands need no model: {}",
                    INSTANT_EXAMPLES.join(", ")
                )
            });
            ui.label(
                RichText::new("Instant: “scroll down”")
                    .font(font_body(11.0))
                    .color(p.weak_text),
            )
            .on_hover_text(examples_tip.as_str());
        });
    });
}

fn render_shortcut_notice(
    ui: &mut egui::Ui,
    note: &str,
    dismissable: bool,
    p: &Palette,
    actions: &mut Vec<CommandPanelAction>,
) {
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.label(RichText::new("⌨").font(font_body(11.0)).color(p.warn_text));
        ui.add(
            egui::Label::new(
                RichText::new(note)
                    .font(font_body(11.0))
                    .color(p.text_secondary),
            )
            .wrap(),
        );
        ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
            if dismissable {
                if link_button(ui, "OK", p.accent_text).clicked() {
                    actions.push(CommandPanelAction::DismissTalkMovedNotice);
                }
            } else if link_button(ui, "Change", p.accent_text).clicked() {
                actions.push(CommandPanelAction::OpenSettings);
            }
        });
    });
}

fn render_update_notice(
    ui: &mut egui::Ui,
    note: &str,
    p: &Palette,
    actions: &mut Vec<CommandPanelAction>,
) {
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.label(
            RichText::new("↓")
                .font(font_semibold(11.5))
                .color(p.sky_accent),
        );
        ui.add(
            egui::Label::new(
                RichText::new(note)
                    .font(font_body(11.0))
                    .color(p.text_secondary),
            )
            .wrap(),
        );
        ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            if link_button(ui, "Later", p.weak_text).clicked() {
                actions.push(CommandPanelAction::DismissUpdateNotice);
            }
            if link_button(ui, "Download…", p.sky_accent).clicked() {
                actions.push(CommandPanelAction::DownloadUpdate);
            }
        });
    });
}

fn render_live_toggle_row(
    ui: &mut egui::Ui,
    state: &mut CommandPanelState,
    p: &Palette,
    glass: &GlassTokens,
    now: f64,
    actions: &mut Vec<CommandPanelAction>,
) {
    ui.horizontal_centered(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        let dot_color = if state.live { p.accent } else { p.weak_text };
        paint_status_dot(
            ui,
            dot_color,
            state.live,
            state.accessibility.reduce_motion,
            now,
        );
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            ui.label(
                RichText::new("Live")
                    .font(font_semibold(12.0))
                    .color(p.text),
            );
            let live_err = if state.live {
                None
            } else {
                state.live_error.as_deref()
            };
            if let Some(err) = live_err {
                ui.add(
                    egui::Label::new(RichText::new(err).font(font_body(11.0)).color(p.error_text))
                        .wrap(),
                );
            } else {
                let subtitle = if state.live {
                    state
                        .live_detail
                        .as_deref()
                        .unwrap_or("Listening and watching")
                } else {
                    "Talk while it watches and acts"
                };
                ui.add(
                    egui::Label::new(
                        RichText::new(subtitle)
                            .font(font_body(11.0))
                            .color(p.text_secondary),
                    )
                    .truncate(),
                );
            }
        });
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if render_strike_switch(ui, state.live, p, glass)
                .on_hover_text("Toggle Live voice + screen mode")
                .clicked()
            {
                state.live = !state.live;
                actions.push(CommandPanelAction::SetLive(state.live));
            }
        });
    });
}

fn render_mode_segments(
    ui: &mut egui::Ui,
    state: &mut CommandPanelState,
    p: &Palette,
    glass: &GlassTokens,
    actions: &mut Vec<CommandPanelAction>,
) {
    let modes = [
        AgentMode::DryRun,
        AgentMode::Background,
        AgentMode::Drive,
        AgentMode::Guide,
    ];
    egui::Frame::new()
        .fill(glass.sunken_bg)
        .stroke(Stroke::new(glass.border_width, glass.hairline))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::same(2))
        .show(ui, |ui| {
            let total_w = ui.available_width();
            let seg_w = ((total_w - 6.0) / 4.0).max(60.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for m in modes {
                    let selected = state.mode == m;
                    let disabled = m == AgentMode::Drive && !state.drive_allowed;
                    let fill = if selected {
                        if m == AgentMode::Drive {
                            p.accent
                        } else {
                            p.surface
                        }
                    } else {
                        Color32::TRANSPARENT
                    };
                    let fg = if selected {
                        if m == AgentMode::Drive {
                            p.accent_ink
                        } else {
                            p.text
                        }
                    } else if disabled {
                        p.weak_text
                    } else {
                        p.text_secondary
                    };
                    let btn = egui::Button::new(
                        RichText::new(mode_title(m))
                            .font(if selected {
                                font_semibold(12.0)
                            } else {
                                font_body(12.0)
                            })
                            .color(fg),
                    )
                    .fill(fill)
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(7))
                    .min_size(Vec2::new(seg_w, 24.0));
                    let tip = if disabled {
                        "Turn on Allow Drive mode in Settings first"
                    } else {
                        mode_note(m, state.demo_model_active)
                    };
                    let resp = ui.add(btn).on_hover_text(tip);
                    if resp.clicked() && !disabled && state.mode != m {
                        state.mode = m;
                        actions.push(CommandPanelAction::SetMode(m));
                    }
                }
            });
        });
}

fn render_answer_card(
    ui: &mut egui::Ui,
    answer: &AnswerCardState,
    p: &Palette,
    glass: &GlassTokens,
    actions: &mut Vec<CommandPanelAction>,
) {
    let border = if answer.is_problem {
        p.error_text.gamma_multiply(0.55)
    } else {
        glass.hairline
    };
    egui::Frame::new()
        .fill(glass.card_bg)
        .stroke(Stroke::new(glass.border_width, border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 8.0;
                ui.horizontal_centered(|ui| {
                    let heading = if answer.is_problem {
                        "What happened"
                    } else {
                        "Answer"
                    };
                    ui.label(
                        RichText::new(heading)
                            .font(font_semibold(11.0))
                            .color(if answer.is_problem {
                                p.error_text
                            } else {
                                p.weak_text
                            }),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if link_button(ui, "Dismiss", p.text_secondary).clicked() {
                            actions.push(CommandPanelAction::DismissAnswer);
                        }
                    });
                });

                ui.add(
                    egui::Label::new(
                        RichText::new(&answer.text)
                            .font(font_body(13.0))
                            .color(p.text),
                    )
                    .wrap()
                    .selectable(true),
                );

                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if secondary_action_button(ui, "Copy", p, glass).clicked() {
                        actions.push(CommandPanelAction::CopyAnswer);
                    }
                    if !answer.is_problem {
                        if secondary_action_button(ui, "Insert", p, glass)
                            .on_hover_text(
                                "Types the answer into the field you were in, through safety checks.",
                            )
                            .clicked()
                        {
                            actions.push(CommandPanelAction::InsertAnswer);
                        }
                    } else if secondary_action_button(ui, "Copy a report", p, glass).clicked() {
                        actions.push(CommandPanelAction::CopyDiagnosticReport);
                    }
                    if let Some(note) = answer.feedback_note.as_deref() {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(note)
                                    .font(font_body(11.0))
                                    .color(p.text_secondary),
                            );
                        });
                    }
                });
            });
        });
}

fn render_now_card(
    ui: &mut egui::Ui,
    task: &ActiveTaskView,
    p: &Palette,
    glass: &GlassTokens,
    reduce_motion: bool,
    now: f64,
    actions: &mut Vec<CommandPanelAction>,
) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 8.0;
        ui.label(
            RichText::new("Now")
                .font(font_semibold(11.0))
                .color(p.weak_text),
        );
        egui::Frame::new()
            .fill(glass.card_bg)
            .stroke(Stroke::new(glass.border_width, glass.hairline))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 6.0;
                    ui.horizontal_centered(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        ui.add(
                            egui::Label::new(
                                RichText::new(&task.title)
                                    .font(font_semibold(13.0))
                                    .color(p.text),
                            )
                            .truncate(),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            if render_esc_stop_pill(ui, p, glass) {
                                actions.push(CommandPanelAction::StopTask);
                            }
                            ui.label(
                                RichText::new(format_elapsed_mmss(task.duration_secs))
                                    .font(font_mono(11.0))
                                    .color(p.text_secondary),
                            );
                        });
                    });

                    // Vertical timeline rail + step rows.
                    let rail_start = ui.cursor().min;
                    let step_count = task.steps.len();
                    if step_count > 1 {
                        let rail_x = rail_start.x + 8.0;
                        let rail_top = rail_start.y + 12.0;
                        let rail_bottom = rail_top + ((step_count - 1) as f32 * 24.0);
                        ui.painter().line_segment(
                            [Pos2::new(rail_x, rail_top), Pos2::new(rail_x, rail_bottom)],
                            Stroke::new(1.0, glass.hairline_strong),
                        );
                    }

                    ui.spacing_mut().item_spacing.y = 0.0;
                    for step in &task.steps {
                        render_step_row(
                            ui,
                            step,
                            task.waiting_countdown_secs,
                            p,
                            glass.card_bg,
                            reduce_motion,
                            now,
                        );
                    }
                });
            });
    });
}

fn render_step_row(
    ui: &mut egui::Ui,
    step: &TaskStep,
    waiting_countdown_secs: Option<u32>,
    p: &Palette,
    card_bg: Color32,
    reduce_motion: bool,
    now: f64,
) {
    ui.allocate_ui_with_layout(
        Vec2::new(ui.available_width(), 24.0),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            paint_step_glyph(ui, step.status, p, card_bg, reduce_motion, now);
            let emphasized = matches!(step.status, StepStatus::Active | StepStatus::Waiting);
            let color = if step.status == StepStatus::Todo {
                p.weak_text
            } else {
                p.text
            };
            ui.add(
                egui::Label::new(
                    RichText::new(&step.text)
                        .font(if emphasized {
                            font_semibold(12.5)
                        } else {
                            font_body(12.5)
                        })
                        .color(color),
                )
                .truncate(),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if step.status == StepStatus::Waiting {
                    let secs = waiting_countdown_secs.unwrap_or(0);
                    ui.label(
                        RichText::new(format!("in {secs} s"))
                            .font(font_mono(11.0))
                            .color(p.warn_text),
                    );
                } else if step.total_ms > 0.0 {
                    ui.label(
                        RichText::new(format!("{:.1} s", step.total_ms / 1000.0))
                            .font(font_mono(11.0))
                            .color(p.weak_text),
                    );
                }
            });
        },
    );
}

fn render_recent_section(
    ui: &mut egui::Ui,
    recent: &[RecentTaskItem],
    p: &Palette,
    actions: &mut Vec<CommandPanelAction>,
) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 6.0;
        ui.horizontal_centered(|ui| {
            ui.label(
                RichText::new("Recent")
                    .font(font_semibold(11.0))
                    .color(p.weak_text),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if link_button(ui, "See all", p.text_secondary).clicked() {
                    actions.push(CommandPanelAction::OpenHistory);
                }
            });
        });

        if recent.is_empty() {
            ui.label(
                RichText::new("Nothing yet. Ask for something above.")
                    .font(font_body(12.0))
                    .color(p.text_secondary),
            );
            return;
        }

        for item in recent {
            ui.allocate_ui_with_layout(
                Vec2::new(ui.available_width(), 24.0),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    paint_step_glyph(ui, item.status, p, Color32::TRANSPARENT, true, 0.0);
                    ui.add(
                        egui::Label::new(
                            RichText::new(truncate_middle(&item.title, 34))
                                .font(font_body(12.5))
                                .color(p.text),
                        )
                        .truncate(),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.label(
                            RichText::new(format_age_compact(item.age_secs))
                                .font(font_body(11.0))
                                .color(p.weak_text),
                        );
                        ui.label(
                            RichText::new(format_duration_compact(item.duration_secs))
                                .font(font_mono(11.0))
                                .color(p.weak_text),
                        );
                    });
                },
            );
        }
    });
}

/// Custom-painted glowing Drop / Mic circular trigger button (`28x28` px).
fn render_glowing_mic_trigger(
    ui: &mut egui::Ui,
    state: &CommandPanelState,
    p: &Palette,
    now: f64,
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::click());
    let center = rect.center();
    let painter = ui.painter();

    let pulse = if state.accessibility.reduce_motion {
        1.0
    } else {
        0.55 + 0.45 * ((now * 4.2) as f32).sin()
    };

    // Ambient Strike Orange glow halo when listening, active, or hovered.
    if state.listening {
        painter.circle_filled(
            center,
            14.5 + pulse * 1.8,
            Color32::from_rgba_unmultiplied(p.accent.r(), p.accent.g(), p.accent.b(), 44),
        );
        painter.circle_filled(center, 13.5, p.accent);
    } else if state.activity.is_busy() {
        painter.circle_filled(
            center,
            14.0,
            Color32::from_rgba_unmultiplied(p.accent.r(), p.accent.g(), p.accent.b(), 34),
        );
        painter.circle_stroke(center, 13.0, Stroke::new(1.5, p.accent));
    } else {
        if resp.hovered() {
            painter.circle_filled(center, 13.5, p.accent_soft);
        }
        painter.circle_stroke(center, 13.0, Stroke::new(1.3, p.accent));
    }

    // Crisp vector microphone glyph (capsule + cradle arc + stem + base).
    let fg = if state.listening {
        p.accent_ink
    } else {
        p.accent
    };
    let capsule = Rect::from_center_size(Pos2::new(center.x, center.y - 2.2), Vec2::new(5.4, 8.6));
    painter.rect_filled(capsule, CornerRadius::same(3), fg);

    let mut arc_pts = Vec::with_capacity(9);
    let arc_center = Pos2::new(center.x, center.y - 1.2);
    let arc_r = 4.9_f32;
    for i in 0..=8 {
        let theta = std::f32::consts::PI * (i as f32 / 8.0);
        arc_pts.push(Pos2::new(
            arc_center.x + arc_r * theta.cos(),
            arc_center.y + arc_r * theta.sin(),
        ));
    }
    painter.add(Shape::line(arc_pts, Stroke::new(1.3, fg)));
    painter.line_segment(
        [
            Pos2::new(center.x, center.y + 3.8),
            Pos2::new(center.x, center.y + 6.4),
        ],
        Stroke::new(1.3, fg),
    );
    painter.line_segment(
        [
            Pos2::new(center.x - 2.6, center.y + 6.4),
            Pos2::new(center.x + 2.6, center.y + 6.4),
        ],
        Stroke::new(1.3, fg),
    );

    if state.listening {
        resp.on_hover_text("Stop listening (Esc)").clicked()
    } else {
        resp.on_hover_text(format!("Talk: hold {}", state.talk_shortcut_display))
            .clicked()
    }
}

/// Custom-painted glowing Strike Orange Drop brand mark (`DropMark` in `Components.swift`).
fn paint_drop_mark(
    ui: &mut egui::Ui,
    size: f32,
    activity: CompanionActivity,
    listening: bool,
    reduce_motion: bool,
    now: f64,
    p: &Palette,
) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    let painter = ui.painter();
    let center = rect.center();
    let fill = if listening {
        p.accent
    } else {
        match activity {
            CompanionActivity::WaitingForUser | CompanionActivity::Paused => p.warn_text,
            CompanionActivity::Error => p.error_text,
            _ => p.accent,
        }
    };

    if listening || activity.is_busy() {
        let pulse = if reduce_motion {
            1.0
        } else {
            0.5 + 0.5 * ((now * 3.8) as f32).cos()
        };
        painter.circle_filled(
            center,
            size * 0.54 + pulse * 1.4,
            Color32::from_rgba_unmultiplied(fill.r(), fill.g(), fill.b(), 52),
        );
    }

    // Teardrop polygon: crisp tip top-left (Freefall Drop orientation) curving into full body.
    let r = size * 0.44;
    let tip = Pos2::new(center.x - r * 0.85, center.y - r * 0.85);
    let mut pts = Vec::with_capacity(14);
    pts.push(tip);
    for i in 0..=12 {
        let angle = -0.35 + (i as f32 / 12.0) * (std::f32::consts::PI * 1.45);
        pts.push(Pos2::new(
            center.x + r * 0.85 * angle.cos(),
            center.y + r * 0.85 * angle.sin(),
        ));
    }
    painter.add(Shape::convex_polygon(
        pts,
        fill,
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 210)),
    ));
}

/// Custom-painted 16 px timeline step status glyph (`StepGlyph` in `Components.swift`).
fn paint_step_glyph(
    ui: &mut egui::Ui,
    status: StepStatus,
    p: &Palette,
    backdrop: Color32,
    reduce_motion: bool,
    now: f64,
) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
    let c = rect.center();
    let painter = ui.painter();
    if backdrop != Color32::TRANSPARENT {
        painter.circle_filled(c, 8.0, backdrop);
    }
    match status {
        StepStatus::Done => {
            painter.circle_filled(c, 7.5, p.accent_soft);
            painter.add(Shape::line(
                vec![
                    Pos2::new(c.x - 3.2, c.y + 0.2),
                    Pos2::new(c.x - 0.8, c.y + 2.6),
                    Pos2::new(c.x + 3.4, c.y - 2.4),
                ],
                Stroke::new(1.6, p.accent),
            ));
        }
        StepStatus::Active => {
            painter.circle_filled(c, 7.5, p.accent_soft);
            let alpha = if reduce_motion {
                255
            } else {
                let t = 0.5 + 0.5 * ((now * 4.0) as f32).cos();
                (120.0 + 135.0 * t) as u8
            };
            painter.circle_filled(
                c,
                3.2,
                Color32::from_rgba_unmultiplied(p.accent.r(), p.accent.g(), p.accent.b(), alpha),
            );
        }
        StepStatus::Waiting => {
            painter.circle_stroke(c, 5.5, Stroke::new(1.9, p.warn_text));
        }
        StepStatus::Todo => {
            painter.circle_stroke(c, 5.5, Stroke::new(1.1, p.weak_text));
        }
        StepStatus::Failed => {
            painter.circle_filled(
                c,
                7.5,
                Color32::from_rgba_unmultiplied(
                    p.error_text.r(),
                    p.error_text.g(),
                    p.error_text.b(),
                    38,
                ),
            );
            painter.line_segment(
                [
                    Pos2::new(c.x - 2.8, c.y - 2.8),
                    Pos2::new(c.x + 2.8, c.y + 2.8),
                ],
                Stroke::new(1.5, p.error_text),
            );
            painter.line_segment(
                [
                    Pos2::new(c.x + 2.8, c.y - 2.8),
                    Pos2::new(c.x - 2.8, c.y + 2.8),
                ],
                Stroke::new(1.5, p.error_text),
            );
        }
    }
}

fn paint_status_dot(
    ui: &mut egui::Ui,
    color: Color32,
    pulsing: bool,
    reduce_motion: bool,
    now: f64,
) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
    let c = rect.center();
    let painter = ui.painter();
    if pulsing && !reduce_motion {
        let t = 0.5 + 0.5 * ((now * 4.0) as f32).sin();
        painter.circle_filled(
            c,
            3.2 + t * 1.8,
            Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 64),
        );
    }
    painter.circle_filled(c, 3.0, color);
}

fn paint_warning_triangle(painter: &egui::Painter, rect: Rect, color: Color32) {
    let pts = vec![
        Pos2::new(rect.center().x, rect.min.y + 1.5),
        Pos2::new(rect.max.x - 1.0, rect.max.y - 1.5),
        Pos2::new(rect.min.x + 1.0, rect.max.y - 1.5),
    ];
    painter.add(Shape::convex_polygon(pts, color, Stroke::NONE));
    painter.line_segment(
        [
            Pos2::new(rect.center().x, rect.min.y + 5.2),
            Pos2::new(rect.center().x, rect.max.y - 5.2),
        ],
        Stroke::new(1.3, Color32::from_rgb(0x0B, 0x0D, 0x11)),
    );
    painter.circle_filled(
        Pos2::new(rect.center().x, rect.max.y - 3.2),
        0.9,
        Color32::from_rgb(0x0B, 0x0D, 0x11),
    );
}

fn paint_hairline_divider(ui: &mut egui::Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
    ui.painter().line_segment(
        [
            Pos2::new(rect.min.x, rect.center().y),
            Pos2::new(rect.max.x, rect.center().y),
        ],
        Stroke::new(1.0, color),
    );
}

fn render_keycap(ui: &mut egui::Ui, text: &str, lit: bool, p: &Palette, glass: &GlassTokens) {
    let stroke = if lit {
        Stroke::new(1.3, p.accent)
    } else {
        Stroke::new(0.8, glass.hairline_strong)
    };
    egui::Frame::new()
        .fill(glass.card_bg)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(5, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).font(font_mono(10.5)).color(if lit {
                p.accent_text
            } else {
                p.text_secondary
            }));
        });
}

/// Custom Strike Orange capsule switch (`CanopySwitch` in `Components.swift`).
///
/// Stays vividly tinted even when the floating command panel is non-activating.
fn render_strike_switch(
    ui: &mut egui::Ui,
    on: bool,
    p: &Palette,
    glass: &GlassTokens,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(30.0, 17.0), Sense::click());
    let painter = ui.painter();
    let track_fill = if on { p.accent } else { glass.sunken_bg };
    let track_stroke = if on {
        Stroke::NONE
    } else {
        Stroke::new(1.0, glass.hairline_strong)
    };
    painter.rect(
        rect,
        CornerRadius::same(9),
        track_fill,
        track_stroke,
        StrokeKind::Inside,
    );
    let knob_x = if on {
        rect.max.x - 8.5
    } else {
        rect.min.x + 8.5
    };
    painter.circle_filled(Pos2::new(knob_x, rect.center().y), 6.5, Color32::WHITE);
    resp
}

fn render_gear_button(ui: &mut egui::Ui, p: &Palette) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(22.0), Sense::click());
    let painter = ui.painter();
    if resp.hovered() {
        painter.rect_filled(rect, CornerRadius::same(6), p.control_hover);
    }
    let c = rect.center();
    let color = if resp.hovered() {
        p.text
    } else {
        p.text_secondary
    };
    painter.circle_stroke(c, 3.6, Stroke::new(1.3, color));
    for i in 0..8 {
        let a = (i as f32) * std::f32::consts::FRAC_PI_4;
        let inner = Pos2::new(c.x + 4.3 * a.cos(), c.y + 4.3 * a.sin());
        let outer = Pos2::new(c.x + 6.2 * a.cos(), c.y + 6.2 * a.sin());
        painter.line_segment([inner, outer], Stroke::new(1.4, color));
    }
    resp
}

fn render_expand_toggle_button(
    ui: &mut egui::Ui,
    p: &Palette,
    glass: &GlassTokens,
    expanded: bool,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(22.0), Sense::click());
    let painter = ui.painter();
    if resp.hovered() {
        painter.rect(
            rect,
            CornerRadius::same(6),
            p.control_hover,
            Stroke::new(0.8, glass.hairline_strong),
            StrokeKind::Inside,
        );
    }
    let c = rect.center();
    let color = if resp.hovered() {
        p.text
    } else {
        p.text_secondary
    };
    let dy = if expanded { -2.0 } else { 2.0 };
    painter.add(Shape::line(
        vec![
            Pos2::new(c.x - 4.0, c.y - dy),
            Pos2::new(c.x, c.y + dy),
            Pos2::new(c.x + 4.0, c.y - dy),
        ],
        Stroke::new(1.5, color),
    ));
    resp
}

fn primary_action_button(ui: &mut egui::Ui, label: &str, p: &Palette) -> egui::Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .font(font_semibold(12.0))
                .color(p.accent_ink),
        )
        .fill(p.accent)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(7))
        .min_size(Vec2::new(0.0, 26.0)),
    )
}

fn secondary_action_button(
    ui: &mut egui::Ui,
    label: &str,
    p: &Palette,
    glass: &GlassTokens,
) -> egui::Response {
    ui.add(
        egui::Button::new(RichText::new(label).font(font_body(12.0)).color(p.text))
            .fill(p.surface)
            .stroke(Stroke::new(0.8, glass.hairline_strong))
            .corner_radius(CornerRadius::same(7))
            .min_size(Vec2::new(0.0, 26.0)),
    )
}

fn link_button(ui: &mut egui::Ui, label: &str, color: Color32) -> egui::Response {
    ui.add(egui::Button::new(RichText::new(label).font(font_body(12.0)).color(color)).frame(false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::apply_studio_visuals;
    use crate::theme::{DARK, LIGHT};

    #[test]
    fn presentation_uses_popover_only_when_visible_unobstructed_and_on_screen() {
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1920.0, 1080.0));
        let ok_button = Rect::from_min_size(Pos2::new(1600.0, 0.0), Vec2::new(28.0, 24.0));
        assert_eq!(
            choose_presentation(Some(ok_button), true, Some(screen), None),
            CommandBoxPresentation::Popover
        );
        assert_eq!(
            choose_presentation(Some(ok_button), false, Some(screen), None),
            CommandBoxPresentation::Floating
        );
        let notch = Rect::from_min_size(Pos2::new(1590.0, 0.0), Vec2::new(60.0, 28.0));
        assert_eq!(
            choose_presentation(Some(ok_button), true, Some(screen), Some(notch)),
            CommandBoxPresentation::Floating
        );
        let offscreen = Rect::from_min_size(Pos2::new(2200.0, 0.0), Vec2::new(24.0, 24.0));
        assert_eq!(
            choose_presentation(Some(offscreen), true, Some(screen), None),
            CommandBoxPresentation::Floating
        );
    }

    #[test]
    fn clamped_frame_keeps_top_edge_with_ask_field_when_taller_than_screen() {
        let visible = Rect::from_min_size(Pos2::new(0.0, 40.0), Vec2::new(1440.0, 600.0));
        let tall = Rect::from_min_size(Pos2::new(1300.0, 120.0), Vec2::new(360.0, 780.0));
        let clamped = clamp_frame_to_visible(tall, visible);
        assert_eq!(clamped.min.x, 1440.0 - 360.0);
        assert_eq!(clamped.min.y, 40.0);
        assert_eq!(clamped.height(), 600.0);
        assert!(frame_fits_visible(clamped, visible, 1.0));
    }

    #[test]
    fn floating_origin_centers_horizontally_below_top_gap() {
        let visible = Rect::from_min_size(Pos2::new(100.0, 32.0), Vec2::new(1200.0, 800.0));
        let size = Vec2::new(COMMAND_PILL_WIDTH, 92.0);
        let origin = floating_origin(size, visible, COMMAND_PANEL_TOP_GAP);
        assert_eq!(origin.x, (100.0 + 600.0 - COMMAND_PILL_WIDTH * 0.5).round());
        assert_eq!(origin.y, 32.0 + COMMAND_PANEL_TOP_GAP);
    }

    #[test]
    fn visible_frame_at_handles_multi_monitor_edges_and_fallback() {
        let primary = DisplayBounds {
            frame: Rect::from_min_size(Pos2::ZERO, Vec2::new(1920.0, 1080.0)),
            visible: Rect::from_min_size(Pos2::ZERO, Vec2::new(1920.0, 1040.0)),
        };
        let right = DisplayBounds {
            frame: Rect::from_min_size(Pos2::new(1920.0, 0.0), Vec2::new(1440.0, 900.0)),
            visible: Rect::from_min_size(Pos2::new(1920.0, 0.0), Vec2::new(1440.0, 860.0)),
        };
        let screens = [primary, right];
        // Shared edge x=1920 goes to the first listed display.
        assert_eq!(
            visible_frame_at(Pos2::new(1920.0, 500.0), &screens),
            Some(primary.visible)
        );
        assert_eq!(
            visible_frame_at(Pos2::new(2400.0, 400.0), &screens),
            Some(right.visible)
        );
        // Out-of-bounds falls back to primary.
        assert_eq!(
            visible_frame_at(Pos2::new(-500.0, -500.0), &screens),
            Some(primary.visible)
        );
    }

    #[test]
    fn command_panel_fit_updates_limit_defers_while_dragging_and_settles() {
        let tall_screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1920.0, 1040.0));
        let short_screen = Rect::from_min_size(Pos2::new(1920.0, 0.0), Vec2::new(1280.0, 720.0));
        let mut fit = CommandPanelFit::new(tall_screen);
        assert_eq!(fit.limit(), 1040.0 - COMMAND_PANEL_RESERVE);
        assert!(fit.schedule_fit());
        assert!(!fit.schedule_fit(), "coalesces duplicate notifications");

        // Moving onto shorter display while dragging updates limit but defers window jump.
        let panel_rect = Rect::from_min_size(Pos2::new(3050.0, 200.0), Vec2::new(360.0, 820.0));
        let during_drag = fit.fit(panel_rect, short_screen, true);
        assert_eq!(
            during_drag.limit_changed,
            Some(720.0 - COMMAND_PANEL_RESERVE)
        );
        assert!(during_drag.deferred_for_drag);
        assert!(during_drag.moved_origin.is_none());
        assert!(fit.is_pending());

        // Releasing drag moves panel cleanly inside short_screen with top edge pinned.
        let after_drop = fit.fit(panel_rect, short_screen, false);
        assert!(after_drop.limit_changed.is_none());
        assert!(!after_drop.deferred_for_drag);
        assert_eq!(
            after_drop.moved_origin,
            Some(Pos2::new(1920.0 + 1280.0 - 360.0, 0.0))
        );
        assert_eq!(fit.passes(), 2);
    }

    #[test]
    fn injected_input_guard_drops_own_tagged_events_and_honors_grace_window() {
        let guard = InjectedInputGuard::default();
        assert!(!guard.is_posting(10.0));
        guard.begin();
        assert!(guard.is_posting(10.0));
        guard.end(10.0);
        assert!(guard.is_posting(10.15));
        assert!(!guard.is_posting(10.35));

        assert!(InjectedInputGuard::drops_at_own_window(
            true,
            Some(SKYSTRIKE_EVENT_TAG)
        ));
        assert!(!InjectedInputGuard::drops_at_own_window(true, Some(42)));
        assert!(!InjectedInputGuard::drops_at_own_window(
            false,
            Some(SKYSTRIKE_EVENT_TAG)
        ));
    }

    #[test]
    fn command_box_keyboard_and_mode_consent_rules_work() {
        let kb = CommandBoxKeyboard::new();
        assert!(!kb.is_held());
        kb.set_held(true);
        assert!(kb.is_held());

        let mut state = CommandPanelState::default();
        assert!(!state.try_set_mode(AgentMode::Drive));
        assert_eq!(state.toggle_guide_drive(), AgentMode::Guide);

        state.drive_allowed = true;
        assert!(state.try_set_mode(AgentMode::Drive));
        assert_eq!(state.mode, AgentMode::Drive);
        assert_eq!(state.toggle_guide_drive(), AgentMode::Guide);

        state.demo_model_active = true;
        state.mode = AgentMode::Drive;
        assert!(state.mode_note().contains("Demo model"));
        state.mode = AgentMode::Guide;
        assert!(state.mode_note().contains("Explains, points and draws"));
    }

    #[test]
    fn formatting_helpers_and_status_badges_match_freefall_conventions() {
        assert_eq!(format_elapsed_mmss(0.0), "0:00");
        assert_eq!(format_elapsed_mmss(75.9), "1:15");
        assert_eq!(format_duration_compact(2.34), "2.3 s");
        assert_eq!(format_duration_compact(42.0), "42 s");
        assert_eq!(format_duration_compact(180.0), "3 min");
        assert_eq!(format_duration_compact(7200.0), "2 h");
        assert_eq!(format_age_compact(12.0), "1 m");
        assert_eq!(format_age_compact(7200.0), "2 h");
        assert_eq!(format_age_compact(172_800.0), "2 d");
        assert_eq!(truncate_middle("short", 10), "short");
        assert_eq!(truncate_middle("abcdefghijklmnop", 9), "abcd…mnop");

        let mut state = CommandPanelState::default();
        assert_eq!(state.status_badge(&DARK).0, "Ready");
        state.listening = true;
        assert_eq!(state.status_badge(&DARK).0, "Listening");
        state.listening = false;
        state.activity = CompanionActivity::WaitingForUser;
        assert_eq!(state.status_badge(&DARK).0, "Waiting for you");
        state.connection = BrainConnectionStatus::Unreachable;
        assert_eq!(state.status_badge(&DARK).0, "Not reachable");
    }

    #[test]
    fn renders_sleek_pill_bar_and_popover_in_dark_and_light_without_panicking() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut state = CommandPanelState {
            sending_text: Some("Sending screen + mic to Gemini Live".into()),
            connected_remote_note: Some("Encrypted SkyProto lane · 14 ms".into()),
            model_offer: Some(ModelOfferNotice {
                note: "Using the Demo model. Pick a real provider to act on apps.".into(),
                action_title: "Switch to Gemini".into(),
                has_other_models: true,
            }),
            talk_moved_note: Some("Moved talk shortcut to Right Alt.".into()),
            update_note: Some("SkyStrike 0.4.1 is available.".into()),
            live: true,
            live_detail: Some("Listening and watching".into()),
            drive_allowed: true,
            answer: Some(AnswerCardState {
                text: "Opened Settings and verified Dark-Studio theme.".into(),
                is_problem: false,
                feedback_note: Some("Copied".into()),
            }),
            current_task: Some(ActiveTaskView {
                id: "t-1".into(),
                title: "Clean up desktop windows".into(),
                duration_secs: 18.4,
                waiting_countdown_secs: Some(3),
                steps: vec![
                    TaskStep {
                        id: "s-1".into(),
                        text: "Inspect visible windows".into(),
                        status: StepStatus::Done,
                        total_ms: 420.0,
                    },
                    TaskStep {
                        id: "s-2".into(),
                        text: "Snap VS Code to left half".into(),
                        status: StepStatus::Active,
                        total_ms: 0.0,
                    },
                    TaskStep {
                        id: "s-3".into(),
                        text: "Confirm closing scratch tab".into(),
                        status: StepStatus::Waiting,
                        total_ms: 0.0,
                    },
                    TaskStep {
                        id: "s-4".into(),
                        text: "Report summary".into(),
                        status: StepStatus::Todo,
                        total_ms: 0.0,
                    },
                ],
            }),
            recent: vec![
                RecentTaskItem {
                    id: "r-1".into(),
                    title: "Mute Spotify and focus terminal".into(),
                    status: StepStatus::Done,
                    duration_secs: 1.4,
                    age_secs: 180.0,
                },
                RecentTaskItem {
                    id: "r-2".into(),
                    title: "Upload report to staging bucket".into(),
                    status: StepStatus::Failed,
                    duration_secs: 14.0,
                    age_secs: 7200.0,
                },
            ],
            maximum_height: Some(640.0),
            ..Default::default()
        };

        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0))),
            ..Default::default()
        };

        for theme in [egui::ThemePreference::Dark, egui::ThemePreference::Light] {
            ctx.set_theme(theme);
            for layout in [CommandPanelLayout::PillBar, CommandPanelLayout::Popover] {
                state.layout = layout;
                let mut rendered_rect = Rect::NOTHING;
                let mut out = ctx.run_ui(raw.clone(), |ui| {
                    let panel_out =
                        show_floating_command_panel(ui.ctx(), &mut state, Pos2::new(40.0, 24.0));
                    rendered_rect = panel_out.panel_rect;
                });
                out.textures_delta.clear();
                assert!(rendered_rect.width() >= COMMAND_PANEL_WIDTH);
                assert!(rendered_rect.height() > 40.0);
            }
        }
    }

    #[test]
    fn pressing_escape_stops_active_task_or_dismisses_when_idle() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let esc_event = egui::Event::Key {
            key: Key::Escape,
            physical_key: Some(Key::Escape),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };

        // Busy state -> StopTask.
        let mut busy_state = CommandPanelState {
            listening: true,
            ..Default::default()
        };
        let mut busy_actions = Vec::new();
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(960.0, 640.0))),
                events: vec![esc_event.clone()],
                ..Default::default()
            },
            |ui| {
                busy_actions = show_command_panel(ui, &mut busy_state).actions;
            },
        );
        out.textures_delta.clear();
        assert_eq!(busy_actions, vec![CommandPanelAction::StopTask]);
        assert!(!busy_state.listening);

        // Idle state -> DismissPanel.
        let mut idle_state = CommandPanelState::default();
        let mut idle_actions = Vec::new();
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(960.0, 640.0))),
                events: vec![esc_event],
                ..Default::default()
            },
            |ui| {
                idle_actions = show_command_panel(ui, &mut idle_state).actions;
            },
        );
        out.textures_delta.clear();
        assert_eq!(idle_actions, vec![CommandPanelAction::DismissPanel]);
    }

    #[test]
    fn dark_and_light_glass_surfaces_preserve_high_contrast_text() {
        fn luminance(c: Color32) -> f64 {
            let lin = |v: u8| {
                let s = f64::from(v) / 255.0;
                if s <= 0.04045 {
                    s / 12.92
                } else {
                    ((s + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
        }
        fn contrast(a: Color32, b: Color32) -> f64 {
            let (x, y) = (luminance(a), luminance(b));
            (x.max(y) + 0.05) / (x.min(y) + 0.05)
        }

        let solid = PanelAccessibility {
            reduce_transparency: true,
            increase_contrast: true,
            reduce_motion: false,
        };
        let dark_glass = GlassTokens::resolve(true, &DARK, solid);
        assert!(contrast(DARK.text, dark_glass.panel_bg) >= 12.0);
        assert!(contrast(DARK.text_secondary, dark_glass.card_bg) >= 7.0);
        assert!(contrast(DARK.accent, dark_glass.panel_bg) >= 4.5);

        let light_glass = GlassTokens::resolve(false, &LIGHT, solid);
        assert!(contrast(LIGHT.text, light_glass.panel_bg) >= 12.0);
        assert!(contrast(LIGHT.text_secondary, light_glass.card_bg) >= 7.0);
    }
}
