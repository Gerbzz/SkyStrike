//! Interactive first-try example chips, floating practice coach panel, and static
//! "Things you can say" vector illustrations in pure Rust `egui`.
//!
//! Ported from Opensky's `app/coach.js`, `app/coach.html`, `app/examples.js`, and the
//! practice guide state machine in `app/setup.js` / `app/setup-window.js`, extended with
//! clickable first-try example chips (`"Do you see the plus button?"`, `"Scroll down"`,
//! `"Open Calculator"`) styled for the PWDS 2026 Dark-Studio and Light palettes.

use egui::{
    Align, Color32, CornerRadius, Key, Layout, Margin, Pos2, Rect, RichText, Sense, Shape, Stroke,
    StrokeKind, Ui, Vec2,
};
use serde::{Deserialize, Serialize};

use crate::theme::Palette;
use crate::theme::{active_fonts_ready, font_body, font_semibold};

fn ui_semibold(ui: &Ui, size: f32) -> egui::FontId {
    if active_fonts_ready(ui) {
        font_semibold(size)
    } else {
        font_body(size)
    }
}

/// Original `examples.js` SVG viewBox width in logical points.
pub const EXAMPLE_VIEWBOX_WIDTH: f32 = 118.0;
/// Original `examples.js` SVG viewBox height in logical points.
pub const EXAMPLE_VIEWBOX_HEIGHT: f32 = 72.0;

/// Minimum fitted height for the floating practice coach panel (`setup-window.js`).
pub const COACH_MIN_HEIGHT: f32 = 120.0;
/// Maximum fitted height for the floating practice coach panel (`setup-window.js`).
pub const COACH_MAX_HEIGHT: f32 = 320.0;
/// Default initial height for the floating practice coach panel (`setup-window.js`).
pub const COACH_DEFAULT_HEIGHT: f32 = 158.0;
/// Maximum width for the floating practice coach panel (`setup-window.js`).
pub const COACH_MAX_WIDTH: f32 = 660.0;
/// Horizontal margin reserved around the coach panel on smaller displays (`setup-window.js`).
pub const COACH_HORIZONTAL_GUTTER: f32 = 140.0;
/// Bottom desktop margin for the floating practice coach panel (`setup-window.js`).
pub const COACH_BOTTOM_MARGIN: f32 = 22.0;
/// Maximum scroll distance when rolling the "Things you can say" preview (`setup.js`).
pub const EXAMPLE_ROLL_STEP_PX: f32 = 294.0;

/// Clamps a measured coach panel height to `[COACH_MIN_HEIGHT, COACH_MAX_HEIGHT]`,
/// mirroring `setup-window.js`'s `fitCoach(height)`.
pub fn fit_coach_height(measured_height: f32) -> f32 {
    if !measured_height.is_finite() {
        return COACH_DEFAULT_HEIGHT;
    }
    measured_height
        .ceil()
        .clamp(COACH_MIN_HEIGHT, COACH_MAX_HEIGHT)
}

/// Computes the floating coach panel width for a given desktop work-area width,
/// mirroring `Math.min(660, workArea.width - 140)` with a safe compact minimum.
pub fn coach_panel_width(work_area_width: f32) -> f32 {
    if !work_area_width.is_finite() || work_area_width <= 0.0 {
        return COACH_MAX_WIDTH;
    }
    (work_area_width - COACH_HORIZONTAL_GUTTER)
        .clamp(280.0, COACH_MAX_WIDTH)
        .min(work_area_width)
}

/// Category of an interactive first-try example chip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FirstTryChipKind {
    /// Uses vision/pointing to locate a control on screen without clicking destructively.
    VisionPoint,
    /// Instant local scroll command that runs without an AI round-trip.
    InstantScroll,
    /// Instant local app-launch command that runs without an AI round-trip.
    InstantLaunch,
    /// Guided desktop practice prompt from the coach card.
    PracticeTask,
}

impl FirstTryChipKind {
    /// Short badge text describing how the chip executes.
    pub const fn badge_label(self) -> &'static str {
        match self {
            Self::VisionPoint => "Vision",
            Self::InstantScroll | Self::InstantLaunch => "Instant",
            Self::PracticeTask => "Practice",
        }
    }
}

/// Static procedural artwork identifier matching the 6 entries in `examples.js`.
///
/// All artwork is rendered purely from geometric primitives; no screen captures or
/// AI-generated imagery are ever placed here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExampleIllustration {
    TurnOnDarkMode,
    TurnOnCaptions,
    OverBudget,
    ScreenshotsFolder,
    FillFormFromPdf,
    ExplainError,
}

/// An interactive first-try example chip shown in onboarding or the coach surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FirstTryChip {
    pub id: &'static str,
    pub prompt: &'static str,
    pub caption: &'static str,
    pub kind: FirstTryChipKind,
    pub requires_ai: bool,
    pub illustration: Option<ExampleIllustration>,
}

/// The three signature first-try example chips users can click immediately to experience
/// visual screen understanding and instant local commands.
pub const FIRST_TRY_CHIPS: &[FirstTryChip] = &[
    FirstTryChip {
        id: "plus-button",
        prompt: "Do you see the plus button?",
        caption: "Checks your screen and points to the control.",
        kind: FirstTryChipKind::VisionPoint,
        requires_ai: true,
        illustration: Some(ExampleIllustration::TurnOnCaptions),
    },
    FirstTryChip {
        id: "scroll-down",
        prompt: "Scroll down",
        caption: "Instant command on any page — no AI needed.",
        kind: FirstTryChipKind::InstantScroll,
        requires_ai: false,
        illustration: None,
    },
    FirstTryChip {
        id: "open-calculator",
        prompt: "Open Calculator",
        caption: "Instant command to launch an app right away.",
        kind: FirstTryChipKind::InstantLaunch,
        requires_ai: false,
        illustration: None,
    },
];

/// Returns the built-in first-try example chips.
pub const fn first_try_chips() -> &'static [FirstTryChip] {
    FIRST_TRY_CHIPS
}

/// Tracks which first-try example chips have been clicked or completed.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirstTryChipState {
    tried_ids: Vec<String>,
    last_selected: Option<String>,
}

impl FirstTryChipState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records that a chip was triggered by the user.
    pub fn mark_tried(&mut self, chip_id: impl Into<String>) {
        let id = chip_id.into();
        if !self.tried_ids.iter().any(|existing| existing == &id) {
            self.tried_ids.push(id.clone());
        }
        self.last_selected = Some(id);
    }

    /// Returns `true` if `chip_id` has already been tried.
    pub fn is_tried(&self, chip_id: &str) -> bool {
        self.tried_ids.iter().any(|existing| existing == chip_id)
    }

    /// Number of unique chips tried so far.
    pub fn tried_count(&self) -> usize {
        self.tried_ids.len()
    }

    /// Most recently triggered chip ID, if any.
    pub fn last_selected(&self) -> Option<&str> {
        self.last_selected.as_deref()
    }

    /// Returns `true` when every chip in `chips` has been tried at least once.
    pub fn all_tried(&self, chips: &[FirstTryChip]) -> bool {
        chips.iter().all(|chip| self.is_tried(chip.id))
    }

    /// Clears all tried chip history.
    pub fn reset(&mut self) {
        self.tried_ids.clear();
        self.last_selected = None;
    }
}

/// One static "Things you can say" card ported from `examples.js`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExampleCard {
    pub id: &'static str,
    pub phrase: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub illustration: ExampleIllustration,
}

/// Fixed "Things you can say" gallery cards matching `examples.js` in exact order.
pub const EXAMPLES: &[ExampleCard] = &[
    ExampleCard {
        id: "dark-mode",
        phrase: "Turn on dark mode",
        title: "“Turn on dark mode”",
        description: "Changes a setting without the hunt.",
        illustration: ExampleIllustration::TurnOnDarkMode,
    },
    ExampleCard {
        id: "captions",
        phrase: "Where do I turn on captions?",
        title: "“Where do I turn on captions?”",
        description: "Points to it on your screen.",
        illustration: ExampleIllustration::TurnOnCaptions,
    },
    ExampleCard {
        id: "over-budget",
        phrase: "Where did I go over budget?",
        title: "“Where did I go over budget?”",
        description: "Reads the sheet in front of you and explains it.",
        illustration: ExampleIllustration::OverBudget,
    },
    ExampleCard {
        id: "screenshots-folder",
        phrase: "Put my screenshots in a folder",
        title: "“Put my screenshots in a folder”",
        description: "Tidies up, and checks before it moves anything.",
        illustration: ExampleIllustration::ScreenshotsFolder,
    },
    ExampleCard {
        id: "fill-form-pdf",
        phrase: "Fill in this form from the PDF",
        title: "“Fill in this form from the PDF”",
        description: "Copies details from one window to another.",
        illustration: ExampleIllustration::FillFormFromPdf,
    },
    ExampleCard {
        id: "explain-error",
        phrase: "What does this error mean?",
        title: "“What does this error mean?”",
        description: "Tells you in plain words, and what to do next.",
        illustration: ExampleIllustration::ExplainError,
    },
];

/// Returns all 6 static "Things you can say" cards from `examples.js`.
pub const fn examples() -> &'static [ExampleCard] {
    EXAMPLES
}

/// Guided practice task definition ported from `setup.js`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PracticeTask {
    pub id: String,
    pub ask: String,
    pub text: String,
    pub done_title: String,
    pub done_text: String,
}

impl PracticeTask {
    pub fn new(
        id: impl Into<String>,
        ask: impl Into<String>,
        text: impl Into<String>,
        done_title: impl Into<String>,
        done_text: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            ask: ask.into(),
            text: text.into(),
            done_title: done_title.into(),
            done_text: done_text.into(),
        }
    }
}

/// Builds the 3 default desktop practice tasks from `setup.js`.
pub fn default_practice_tasks() -> Vec<PracticeTask> {
    vec![
        PracticeTask::new(
            "practice-dark-mode",
            "Turn on dark mode",
            "This one happens on your real computer, and it’s easy to undo.",
            "Done",
            "Ask to switch it back whenever you like.",
        ),
        PracticeTask::new(
            "practice-bigger-text",
            "How do I make text bigger?",
            "Ask how, and it shows you where to click.",
            "There it is",
            "Click it yourself, or ask SkyStrike to do it.",
        ),
        PracticeTask::new(
            "practice-screenshots",
            "Put my screenshots in a folder",
            "Before it moves, sends or buys anything, it checks with you.",
            "That’s all it takes",
            "SkyStrike always asks before a step like that.",
        ),
    ]
}

/// Payload displayed by the floating coach panel (`coach.js`'s `guide(card)`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoachCard {
    pub title: String,
    pub text: String,
    pub at: usize,
    pub total: usize,
    pub done: bool,
    pub next_label: String,
    pub skip_label: String,
    pub back_label: String,
    /// Optional clickable prompt chip mirroring the current practice task phrase.
    pub prompt_chip: Option<String>,
}

impl CoachCard {
    /// Creates a coach card with standard `"Continue"`, `"Skip"`, and `"Back"` labels.
    pub fn new(
        title: impl Into<String>,
        text: impl Into<String>,
        at: usize,
        total: usize,
        done: bool,
    ) -> Self {
        Self {
            title: title.into(),
            text: text.into(),
            at,
            total: total.max(1),
            done,
            next_label: "Continue".into(),
            skip_label: "Skip".into(),
            back_label: "Back".into(),
            prompt_chip: None,
        }
    }

    /// Attaches a clickable prompt phrase chip to this coach card.
    pub fn with_prompt_chip(mut self, phrase: impl Into<String>) -> Self {
        self.prompt_chip = Some(phrase.into());
        self
    }

    /// Returns the label currently shown on the right-hand primary/skip control.
    pub fn trailing_action_label(&self) -> &str {
        if self.done {
            &self.next_label
        } else {
            &self.skip_label
        }
    }
}

/// Focus directive sent from the host/bar into the coach panel (`coach.js` `focus` message).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoachFocusTarget {
    /// Focus the heading (`data == false` in `coach.js`).
    Title,
    /// Focus the trailing control (`Continue` or `Skip`; `data == true` in `coach.js`).
    LastControl,
}

/// User actions emitted by the coach panel, first-try chips, or example gallery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoachAction {
    /// User pressed the round Back button (`sky.send("coach", "back")`).
    Back,
    /// User pressed `Continue` (when done) or `Skip` (when undone) (`sky.send("coach", "next")`).
    Next,
    /// Keyboard Tab exited the coach panel and should focus the command bar (`"bar"` / `"bar:last"`).
    FocusBar { last: bool },
    /// User activated an interactive first-try example chip or example gallery card.
    TryPrompt { chip_id: String, prompt: String },
}

/// Result of a command run observed during guided practice (`setup.js` `ended` message).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoachRunOutcome {
    Done,
    Reply,
    Cancelled,
    Error,
}

/// High-level navigation transition produced by `CoachController::apply_action`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoachTransition {
    /// Stay on the practice screen.
    Stay,
    /// Back pressed on the first undone task (`go("shortcut")` in `setup.js`).
    ExitToShortcut,
    /// Next/Skip pressed on the final task (`go("ready")` in `setup.js`).
    FinishToReady,
}

/// Pure-Rust controller combining `setup.js`'s practice coach state machine, first-try chip
/// completion tracking, and smooth roll animation for the "Things you can say" list.
#[derive(Debug, Clone)]
pub struct CoachController {
    tasks: Vec<PracticeTask>,
    at: usize,
    done: bool,
    voice_enabled: bool,
    pending_focus: Option<CoachFocusTarget>,
    chip_state: FirstTryChipState,
    roll_offset_px: f32,
    target_roll_offset_px: f32,
}

impl Default for CoachController {
    fn default() -> Self {
        Self::new(true)
    }
}

impl CoachController {
    /// Creates a new controller preloaded with the 3 default practice tasks.
    pub fn new(voice_enabled: bool) -> Self {
        Self::with_tasks(default_practice_tasks(), voice_enabled)
    }

    /// Creates a controller with custom practice tasks. Falls back to the default tasks if empty.
    pub fn with_tasks(tasks: Vec<PracticeTask>, voice_enabled: bool) -> Self {
        let tasks = if tasks.is_empty() {
            default_practice_tasks()
        } else {
            tasks
        };
        Self {
            tasks,
            at: 0,
            done: false,
            voice_enabled,
            pending_focus: Some(CoachFocusTarget::Title),
            chip_state: FirstTryChipState::new(),
            roll_offset_px: 0.0,
            target_roll_offset_px: 0.0,
        }
    }

    pub fn tasks(&self) -> &[PracticeTask] {
        &self.tasks
    }

    pub fn current_index(&self) -> usize {
        self.at
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn voice_enabled(&self) -> bool {
        self.voice_enabled
    }

    pub fn set_voice_enabled(&mut self, voice_enabled: bool) {
        self.voice_enabled = voice_enabled;
    }

    pub fn chip_state(&self) -> &FirstTryChipState {
        &self.chip_state
    }

    pub fn chip_state_mut(&mut self) -> &mut FirstTryChipState {
        &mut self.chip_state
    }

    pub fn roll_offset_px(&self) -> f32 {
        self.roll_offset_px
    }

    pub fn target_roll_offset_px(&self) -> f32 {
        self.target_roll_offset_px
    }

    /// Queues a focus target to be applied on the next `render_coach_panel` pass.
    pub fn request_focus(&mut self, target: CoachFocusTarget) {
        self.pending_focus = Some(target);
    }

    /// Consumes and returns any queued focus target.
    pub fn take_pending_focus(&mut self) -> Option<CoachFocusTarget> {
        self.pending_focus.take()
    }

    /// Builds the current `CoachCard` matching `setup.js`'s `coach(done)` payload.
    pub fn current_card(&self) -> CoachCard {
        let idx = self.at.min(self.tasks.len().saturating_sub(1));
        let task = &self.tasks[idx];
        let (title, text) = if self.done {
            (task.done_title.clone(), task.done_text.clone())
        } else {
            let verb = if self.voice_enabled { "Say" } else { "Type" };
            (format!("{verb} “{}”", task.ask), task.text.clone())
        };
        let mut card = CoachCard::new(title, text, idx, self.tasks.len(), self.done);
        if !self.done {
            card.prompt_chip = Some(task.ask.clone());
        }
        card
    }

    /// Handles a completed desktop command during practice (`setup.js` `ended` handler).
    /// Returns `true` if the current task transitioned from undone to done.
    pub fn on_run_ended(&mut self, outcome: CoachRunOutcome) -> bool {
        if !self.done && matches!(outcome, CoachRunOutcome::Done | CoachRunOutcome::Reply) {
            self.done = true;
            self.pending_focus = Some(CoachFocusTarget::Title);
            return true;
        }
        false
    }

    /// Applies an emitted `CoachAction` to the controller state, mirroring `coachButton(action)`.
    pub fn apply_action(&mut self, action: &CoachAction) -> CoachTransition {
        match action {
            CoachAction::Back => {
                if self.done {
                    self.done = false;
                    self.pending_focus = Some(CoachFocusTarget::Title);
                    return CoachTransition::Stay;
                }
                if self.at == 0 {
                    return CoachTransition::ExitToShortcut;
                }
                self.at -= 1;
                self.done = false;
                self.pending_focus = Some(CoachFocusTarget::Title);
                CoachTransition::Stay
            }
            CoachAction::Next => {
                let next_idx = self.at + 1;
                if next_idx >= self.tasks.len() {
                    return CoachTransition::FinishToReady;
                }
                self.at = next_idx;
                self.done = false;
                self.pending_focus = Some(CoachFocusTarget::Title);
                CoachTransition::Stay
            }
            CoachAction::FocusBar { .. } => CoachTransition::Stay,
            CoachAction::TryPrompt { chip_id, .. } => {
                self.chip_state.mark_tried(chip_id.clone());
                CoachTransition::Stay
            }
        }
    }

    /// Triggers the smooth scroll roll on the "Things you can say" gallery (e.g., after the user
    /// says or clicks `"Scroll down"`), mirroring `Math.min(Math.max(0, scrollHeight - room), 294)`.
    pub fn trigger_example_roll(&mut self, content_height: f32, viewport_height: f32) {
        let max_scroll = (content_height - viewport_height).max(0.0);
        self.target_roll_offset_px = max_scroll.min(EXAMPLE_ROLL_STEP_PX);
    }

    /// Advances the smooth exponential roll offset toward `target_roll_offset_px`.
    /// Returns `true` if the animation is still moving and requests another frame.
    pub fn step_roll_animation(&mut self, dt_secs: f32) -> bool {
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return (self.target_roll_offset_px - self.roll_offset_px).abs() > 0.25;
        }
        let delta = self.target_roll_offset_px - self.roll_offset_px;
        if delta.abs() <= 0.25 {
            self.roll_offset_px = self.target_roll_offset_px;
            return false;
        }
        // Smooth ease-out approximating setup.css's 1s cubic-bezier(0.4, 0, 0.15, 1).
        let factor = 1.0 - (-dt_secs.clamp(0.0, 0.25) * 6.5).exp();
        self.roll_offset_px += delta * factor;
        if (self.target_roll_offset_px - self.roll_offset_px).abs() <= 0.25 {
            self.roll_offset_px = self.target_roll_offset_px;
            return false;
        }
        true
    }

    /// Resets practice progression, tried chips, and example scroll position.
    pub fn reset(&mut self) {
        self.at = 0;
        self.done = false;
        self.pending_focus = Some(CoachFocusTarget::Title);
        self.chip_state.reset();
        self.roll_offset_px = 0.0;
        self.target_roll_offset_px = 0.0;
    }
}

/// Output produced by [`render_coach_panel`] for a single `egui` frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CoachRenderOutput {
    /// All actions triggered during this frame (button clicks, chip clicks, Tab handoffs).
    pub actions: Vec<CoachAction>,
    /// Measured outer height of the rendered coach card in logical points.
    pub measured_height: f32,
    /// Height clamped via [`fit_coach_height`] for floating window resizing.
    pub fitted_height: f32,
}

/// Renders the interactive first-try example chips (`"Do you see the plus button?"`,
/// `"Scroll down"`, `"Open Calculator"`, etc.) in a responsive wrapped pill bar.
///
/// Returns `Some(CoachAction::TryPrompt { .. })` when the user clicks a chip or activates a
/// focused chip with `Enter`/`Space`.
pub fn render_first_try_chips(
    ui: &mut Ui,
    palette: &Palette,
    chips: &[FirstTryChip],
    state: &FirstTryChipState,
    ai_ready: bool,
) -> Option<CoachAction> {
    let mut triggered = None;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
        for chip in chips {
            let tried = state.is_tried(chip.id);
            let dimmed = chip.requires_ai && !ai_ready;
            let response = draw_example_chip(ui, palette, chip, tried, dimmed);
            let keyboard_activate = response.has_focus()
                && ui.input(|i| i.key_pressed(Key::Enter) || i.key_pressed(Key::Space));
            if response.clicked() || keyboard_activate {
                triggered = Some(CoachAction::TryPrompt {
                    chip_id: chip.id.to_owned(),
                    prompt: chip.prompt.to_owned(),
                });
            }
        }
    });
    triggered
}

fn draw_example_chip(
    ui: &mut Ui,
    p: &Palette,
    chip: &FirstTryChip,
    tried: bool,
    needs_ai_hint: bool,
) -> egui::Response {
    let label_text = format!("“{}”", chip.prompt);
    let badge_text = if tried {
        "Tried"
    } else if needs_ai_hint {
        "Needs AI"
    } else {
        chip.kind.badge_label()
    };

    let label_galley =
        ui.painter()
            .layout_no_wrap(label_text.clone(), ui_semibold(ui, 13.0), p.text);
    let badge_galley = ui.painter().layout_no_wrap(
        badge_text.to_owned(),
        font_body(11.0),
        if tried {
            p.ok_dot
        } else if needs_ai_hint {
            p.weak_text
        } else if chip.requires_ai {
            p.sky_accent
        } else {
            p.accent_text
        },
    );

    let dot_space = 14.0;
    let h_pad = 12.0;
    let gap = 8.0;
    let width =
        (h_pad + dot_space + label_galley.size().x + gap + badge_galley.size().x + h_pad).ceil();
    let height = 34.0;

    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
    let hovered = response.hovered();
    let focused = response.has_focus();
    let active = response.is_pointer_button_down_on();

    if ui.is_rect_visible(rect) {
        let fill = if active {
            p.control_active
        } else if hovered {
            p.control_hover
        } else if tried {
            p.surface
        } else {
            p.control
        };

        let border_color = if focused || hovered {
            p.accent
        } else if tried {
            p.ok_dot
        } else {
            p.border
        };
        let border_width = if focused || hovered { 1.4 } else { 1.0 };

        let painter = ui.painter();
        painter.rect(
            rect,
            CornerRadius::same(17),
            fill,
            Stroke::new(border_width, border_color),
            StrokeKind::Inside,
        );

        let dot_center = Pos2::new(rect.left() + h_pad + 3.5, rect.center().y);
        let dot_color = if tried {
            p.ok_dot
        } else if needs_ai_hint {
            p.weak_text
        } else if chip.requires_ai {
            p.sky_accent
        } else {
            p.accent
        };
        painter.circle_filled(dot_center, 3.5, dot_color);

        let text_x = rect.left() + h_pad + dot_space;
        let label_pos = Pos2::new(text_x, rect.center().y - label_galley.size().y * 0.5);
        painter.galley(label_pos, label_galley.clone(), p.text);

        let badge_pos = Pos2::new(
            text_x + label_galley.size().x + gap,
            rect.center().y - badge_galley.size().y * 0.5,
        );
        painter.galley(badge_pos, badge_galley, p.weak_text);
    }

    let hover_tip = if needs_ai_hint {
        format!("{} (Connect an AI provider to try this.)", chip.caption)
    } else {
        chip.caption.to_owned()
    };
    response.on_hover_text(hover_tip)
}

/// Renders the floating practice coach panel (`coach.js` + `coach.html`), including:
/// - Focusable title anchor and subtitle copy
/// - Optional interactive first-try example chips row
/// - Bottom action bar with round Back button, step indicator pips (`0..card.total`),
///   and primary `"Continue"` (when done) or link-style `"Skip"` (when undone) button
/// - Keyboard `Tab` / `Shift+Tab` boundary handoff to the command bar (`FocusBar`)
/// - Outer height measurement and clamped `fitted_height`
pub fn render_coach_panel(
    ui: &mut Ui,
    palette: &Palette,
    card: &CoachCard,
    pending_focus: Option<CoachFocusTarget>,
    chips: &[FirstTryChip],
    chip_state: &FirstTryChipState,
    ai_ready: bool,
) -> CoachRenderOutput {
    let mut actions = Vec::new();
    let focused_before = ui.ctx().memory(|m| m.focused());
    let mut title_focused = false;
    let mut back_focused = false;
    let mut trailing_focused = false;

    let frame_resp = egui::Frame::new()
        .fill(palette.surface)
        .stroke(Stroke::new(1.0, palette.border))
        .corner_radius(CornerRadius::same(16))
        .inner_margin(Margin {
            left: 24,
            right: 22,
            top: 18,
            bottom: 16,
        })
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width().clamp(220.0, COACH_MAX_WIDTH - 46.0));

            // Focusable heading anchor matching `<h1 id="title" tabindex="-1">`.
            let title_resp = ui.add(
                egui::Label::new(
                    RichText::new(&card.title)
                        .font(ui_semibold(ui, 20.0))
                        .color(palette.text),
                )
                .wrap()
                .sense(Sense::focusable_noninteractive()),
            );
            if pending_focus == Some(CoachFocusTarget::Title) {
                title_resp.request_focus();
            }
            title_focused = focused_before == Some(title_resp.id) || title_resp.has_focus();

            ui.add_space(4.0);
            ui.add(
                egui::Label::new(
                    RichText::new(&card.text)
                        .font(font_body(14.0))
                        .color(palette.text_secondary),
                )
                .wrap(),
            );

            if let Some(phrase) = &card.prompt_chip {
                ui.add_space(10.0);
                let try_btn = egui::Button::new(
                    RichText::new(format!("Try “{phrase}”"))
                        .font(ui_semibold(ui, 13.0))
                        .color(palette.sky_accent),
                )
                .fill(palette.sky_soft)
                .stroke(Stroke::new(1.0, palette.sky_accent))
                .corner_radius(CornerRadius::same(16))
                .min_size(Vec2::new(0.0, 30.0));
                if ui.add(try_btn).clicked() {
                    actions.push(CoachAction::TryPrompt {
                        chip_id: format!("coach-task-{}", card.at),
                        prompt: phrase.clone(),
                    });
                }
            }

            if !chips.is_empty() {
                ui.add_space(10.0);
                if let Some(action) =
                    render_first_try_chips(ui, palette, chips, chip_state, ai_ready)
                {
                    actions.push(action);
                }
            }

            ui.add_space(14.0);

            // Bottom control row matching `#row`: round Back button, step pips, Continue/Skip.
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(14.0, 0.0);

                let back_resp = draw_round_back_button(ui, palette, &card.back_label);
                back_focused = focused_before == Some(back_resp.id) || back_resp.has_focus();
                if back_resp.clicked() {
                    actions.push(CoachAction::Back);
                }

                draw_step_pips(ui, palette, card.at, card.total);

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let trailing_resp = if card.done {
                        let btn = egui::Button::new(
                            RichText::new(&card.next_label)
                                .font(ui_semibold(ui, 14.0))
                                .color(palette.accent_ink),
                        )
                        .fill(palette.accent)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(21))
                        .min_size(Vec2::new(104.0, 40.0));
                        ui.add(btn)
                    } else {
                        let btn = egui::Button::new(
                            RichText::new(&card.skip_label)
                                .font(ui_semibold(ui, 13.5))
                                .color(palette.text_secondary),
                        )
                        .frame(false)
                        .min_size(Vec2::new(56.0, 38.0));
                        ui.add(btn)
                    };

                    if pending_focus == Some(CoachFocusTarget::LastControl) {
                        trailing_resp.request_focus();
                    }
                    trailing_focused =
                        focused_before == Some(trailing_resp.id) || trailing_resp.has_focus();
                    if trailing_resp.clicked() {
                        actions.push(CoachAction::Next);
                    }
                });
            });
        });

    // Keyboard Tab boundary handoff matching `coach.js` lines 27-43.
    let tab_handoff = ui.input(|i| {
        let plain_tab = i.key_pressed(Key::Tab)
            && !i.modifiers.ctrl
            && !i.modifiers.alt
            && !i.modifiers.command;
        if !plain_tab {
            return None;
        }
        if i.modifiers.shift {
            (title_focused || back_focused).then_some(true)
        } else {
            trailing_focused.then_some(false)
        }
    });
    if let Some(last) = tab_handoff {
        actions.push(CoachAction::FocusBar { last });
    }

    let measured_height = frame_resp.response.rect.height();
    CoachRenderOutput {
        actions,
        measured_height,
        fitted_height: fit_coach_height(measured_height),
    }
}

/// Convenience helper that renders [`render_coach_panel`] driven by a [`CoachController`],
/// automatically applying emitted actions and returning the resulting [`CoachTransition`].
pub fn render_coach_with_controller(
    ui: &mut Ui,
    palette: &Palette,
    controller: &mut CoachController,
    chips: &[FirstTryChip],
    ai_ready: bool,
) -> (CoachRenderOutput, CoachTransition) {
    let card = controller.current_card();
    let pending_focus = controller.take_pending_focus();
    let output = render_coach_panel(
        ui,
        palette,
        &card,
        pending_focus,
        chips,
        controller.chip_state(),
        ai_ready,
    );
    let mut transition = CoachTransition::Stay;
    for action in &output.actions {
        let next = controller.apply_action(action);
        if next != CoachTransition::Stay {
            transition = next;
        }
    }
    (output, transition)
}

fn draw_round_back_button(ui: &mut Ui, p: &Palette, label: &str) -> egui::Response {
    let size = Vec2::splat(38.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    if ui.is_rect_visible(rect) {
        let fill = if response.is_pointer_button_down_on() {
            p.control_active
        } else if response.hovered() {
            p.control_hover
        } else {
            p.control
        };
        let stroke = if response.has_focus() || response.hovered() {
            Stroke::new(1.2, p.accent)
        } else {
            Stroke::new(1.0, p.border)
        };
        let painter = ui.painter();
        let center = rect.center();
        let radius = rect.width() * 0.5;
        painter.circle(center, radius, fill, stroke);

        // Crisp left chevron arrow icon.
        let arrow = Stroke::new(1.8, p.text);
        let tip = Pos2::new(center.x - 4.5, center.y);
        painter.line_segment([tip, Pos2::new(center.x + 1.5, center.y - 5.5)], arrow);
        painter.line_segment([tip, Pos2::new(center.x + 1.5, center.y + 5.5)], arrow);
        painter.line_segment([tip, Pos2::new(center.x + 5.0, center.y)], arrow);
    }
    response.on_hover_text(label)
}

fn draw_step_pips(ui: &mut Ui, p: &Palette, at: usize, total: usize) {
    let count = total.max(1);
    let dot_diameter = 7.0;
    let gap = 6.0;
    let width = count as f32 * dot_diameter + (count.saturating_sub(1) as f32) * gap;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 16.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let y = rect.center().y;
        let radius = dot_diameter * 0.5;
        for i in 0..count {
            let x = rect.left() + radius + i as f32 * (dot_diameter + gap);
            let color = if i == at {
                p.accent
            } else if i < at {
                p.ok_dot
            } else {
                p.control_hover
            };
            painter.circle_filled(Pos2::new(x, y), radius, color);
        }
    }
}

/// Renders the "Things you can say" illustrated gallery ported from `examples.js` and `setup.js`.
///
/// Each card draws its static `118×72` procedural vector illustration alongside the quoted phrase
/// and plain-language description. When `interactive` is `true`, clicking a card emits
/// `Some(CoachAction::TryPrompt { .. })`.
pub fn render_examples_gallery(
    ui: &mut Ui,
    palette: &Palette,
    cards: &[ExampleCard],
    roll_offset_px: f32,
    interactive: bool,
) -> Option<CoachAction> {
    let mut triggered = None;
    let clamped_roll = if roll_offset_px.is_finite() {
        roll_offset_px.max(0.0)
    } else {
        0.0
    };

    egui::Frame::new()
        .fill(palette.surface)
        .stroke(Stroke::new(1.0, palette.border))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::same(0))
        .show(ui, |ui| {
            // Header bar matching `.paper h2`.
            egui::Frame::new()
                .inner_margin(Margin::symmetric(20, 12))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("Things you can say")
                            .font(ui_semibold(ui, 15.0))
                            .color(palette.text),
                    );
                });

            let divider_rect = ui.available_rect_before_wrap();
            ui.painter().hline(
                divider_rect.x_range(),
                divider_rect.top(),
                Stroke::new(1.0, palette.border),
            );

            egui::ScrollArea::vertical()
                .id_salt("ff-coach-examples-roll")
                .max_height(282.0)
                .vertical_scroll_offset(clamped_roll)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(0.0, 4.0);
                    for card in cards {
                        if let Some(action) = draw_example_row(ui, palette, card, interactive) {
                            triggered = Some(action);
                        }
                    }
                });
        });

    triggered
}

fn draw_example_row(
    ui: &mut Ui,
    p: &Palette,
    card: &ExampleCard,
    interactive: bool,
) -> Option<CoachAction> {
    let row_width = ui.available_width().max(260.0);
    let row_height = 96.0;
    let sense = if interactive {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(Vec2::new(row_width, row_height), sense);

    if ui.is_rect_visible(rect) {
        let painter = ui.painter_at(rect);
        if interactive && (response.hovered() || response.has_focus()) {
            painter.rect_filled(rect, CornerRadius::same(8), p.control_hover);
        }

        let thumb_rect = Rect::from_min_size(
            Pos2::new(rect.left() + 20.0, rect.center().y - 36.0),
            Vec2::new(EXAMPLE_VIEWBOX_WIDTH, EXAMPLE_VIEWBOX_HEIGHT),
        );
        paint_example_illustration(&painter, thumb_rect, card.illustration);

        let text_left = thumb_rect.right() + 18.0;
        let text_width = (rect.right() - 20.0 - text_left).max(80.0);

        let title_galley = painter.layout(
            card.title.to_owned(),
            ui_semibold(ui, 14.5),
            p.text,
            text_width,
        );
        let desc_galley = painter.layout(
            card.description.to_owned(),
            font_body(12.5),
            p.text_secondary,
            text_width,
        );
        let total_text_h = title_galley.size().y + 3.0 + desc_galley.size().y;
        let top_y = rect.center().y - total_text_h * 0.5;
        painter.galley(Pos2::new(text_left, top_y), title_galley.clone(), p.text);
        painter.galley(
            Pos2::new(text_left, top_y + title_galley.size().y + 3.0),
            desc_galley,
            p.text_secondary,
        );
    }

    let activate = interactive
        && (response.clicked()
            || (response.has_focus()
                && ui.input(|i| i.key_pressed(Key::Enter) || i.key_pressed(Key::Space))));
    activate.then(|| CoachAction::TryPrompt {
        chip_id: card.id.to_owned(),
        prompt: card.phrase.to_owned(),
    })
}

/// Paints one of the 6 static `examples.js` vector drawings into `rect` using `egui::Painter`.
///
/// Coordinates are mapped cleanly from the original `118×72` viewBox so any thumbnail scale
/// preserves crisp alignment and proportions.
pub fn paint_example_illustration(painter: &egui::Painter, rect: Rect, kind: ExampleIllustration) {
    let sx = rect.width() / EXAMPLE_VIEWBOX_WIDTH;
    let sy = rect.height() / EXAMPLE_VIEWBOX_HEIGHT;
    let s = sx.min(sy);
    let clip = painter.with_clip_rect(rect);

    let r = |x: f32, y: f32, w: f32, h: f32| -> Rect {
        Rect::from_min_size(
            Pos2::new(rect.left() + x * sx, rect.top() + y * sy),
            Vec2::new(w * sx, h * sy),
        )
    };
    let pt = |x: f32, y: f32| -> Pos2 { Pos2::new(rect.left() + x * sx, rect.top() + y * sy) };
    let cr = |radius: f32| -> f32 { (radius * s).max(0.0) };
    let paper = |color: Color32| {
        clip.rect_filled(rect, cr(6.0), color);
    };
    let box_rect = |x: f32, y: f32, w: f32, h: f32, color: Color32| {
        clip.rect_filled(r(x, y, w, h), cr(4.0), color);
    };

    match kind {
        ExampleIllustration::TurnOnDarkMode => {
            paper(rgb(0x8C, 0xC8, 0xFA));
            clip.rect_filled(r(59.0, 0.0, 59.0, 72.0), 0.0, rgb(0x0B, 0x1C, 0x44));
            box_rect(22.0, 16.0, 37.0, 40.0, Color32::WHITE);
            // Right dark half of split window card: flat left edge, rounded right edge.
            let dark_card = rgb(0x25, 0x30, 0x4A);
            clip.rect_filled(r(59.0, 16.0, 37.0, 40.0), cr(4.0), dark_card);
            clip.rect_filled(r(59.0, 16.0, 8.0, 40.0), 0.0, dark_card);
            box_rect(30.0, 25.0, 22.0, 4.0, rgb(0xB9, 0xC9, 0xDE));
            box_rect(30.0, 34.0, 16.0, 4.0, rgb(0xD5, 0xDF, 0xEC));
            box_rect(66.0, 25.0, 22.0, 4.0, rgb(0x5D, 0x6D, 0x8E));
            box_rect(66.0, 34.0, 16.0, 4.0, rgb(0x46, 0x54, 0x6F));
        }
        ExampleIllustration::TurnOnCaptions => {
            paper(rgb(0xDC, 0xEB, 0xFB));
            box_rect(14.0, 12.0, 90.0, 48.0, Color32::WHITE);
            box_rect(22.0, 22.0, 40.0, 4.0, rgb(0xB9, 0xC9, 0xDE));
            box_rect(22.0, 33.0, 52.0, 4.0, rgb(0xD5, 0xDF, 0xEC));
            box_rect(22.0, 44.0, 34.0, 4.0, rgb(0xD5, 0xDF, 0xEC));
            clip.rect_filled(r(80.0, 28.0, 16.0, 10.0), cr(5.0), rgb(0x9F, 0xB2, 0xCD));
            clip.rect_stroke(
                r(74.0, 22.0, 28.0, 22.0),
                cr(9.0),
                Stroke::new((3.0 * s).max(1.0), rgb(0x26, 0x8B, 0xFF)),
                StrokeKind::Middle,
            );
        }
        ExampleIllustration::OverBudget => {
            paper(rgb(0xE8, 0xF1, 0xFB));
            let heights = [18.0, 20.0, 17.0, 22.0, 24.0, 46.0];
            for (i, h) in heights.into_iter().enumerate() {
                let fill = if i > 4 {
                    rgb(0x1F, 0x6F, 0xE5)
                } else {
                    rgb(0xA9, 0xC9, 0xEE)
                };
                clip.rect_filled(r(17.0 + i as f32 * 15.0, 60.0 - h, 10.0, h), cr(3.0), fill);
            }
        }
        ExampleIllustration::ScreenshotsFolder => {
            paper(rgb(0x2F, 0x7B, 0xD8));
            for (x, y) in [(16.0, 10.0), (24.0, 17.0), (32.0, 24.0)] {
                clip.rect(
                    r(x, y, 36.0, 26.0),
                    cr(3.0),
                    rgb(0x9F, 0xD2, 0xFB),
                    Stroke::new((2.0 * s).max(1.0), Color32::WHITE),
                    StrokeKind::Middle,
                );
            }
            // Folder silhouette (`M72 26 a4 4 0 0 1 4-4 h9 l4 5 h13 a4 4 0 0 1 4 4 v19 ...`)
            let folder_fill = rgb(0xBF, 0xE4, 0xFF);
            clip.rect_filled(r(72.0, 27.0, 34.0, 27.0), cr(4.0), folder_fill);
            let tab_poly = vec![
                pt(72.0, 29.0),
                pt(74.0, 22.0),
                pt(85.0, 22.0),
                pt(89.0, 29.0),
            ];
            clip.add(Shape::convex_polygon(tab_poly, folder_fill, Stroke::NONE));
        }
        ExampleIllustration::FillFormFromPdf => {
            paper(rgb(0xDC, 0xEB, 0xFB));
            box_rect(12.0, 12.0, 38.0, 48.0, Color32::WHITE);
            box_rect(18.0, 20.0, 20.0, 4.0, rgb(0x1F, 0x6F, 0xE5));
            box_rect(18.0, 30.0, 26.0, 4.0, rgb(0xC4, 0xD2, 0xE4));
            box_rect(18.0, 40.0, 18.0, 4.0, rgb(0xC4, 0xD2, 0xE4));
            box_rect(62.0, 12.0, 44.0, 48.0, Color32::WHITE);
            for (i, y) in [20.0, 33.0, 46.0].into_iter().enumerate() {
                let fill = if i < 2 {
                    rgb(0xCF, 0xE3, 0xFB)
                } else {
                    Color32::TRANSPARENT
                };
                clip.rect(
                    r(68.0, y, 32.0, 8.0),
                    cr(3.0),
                    fill,
                    Stroke::new((1.5 * s).max(1.0), rgb(0x7F, 0xB2, 0xEE)),
                    StrokeKind::Middle,
                );
            }
        }
        ExampleIllustration::ExplainError => {
            paper(rgb(0xC9, 0xD8, 0xEA));
            box_rect(24.0, 14.0, 70.0, 44.0, Color32::WHITE);
            clip.circle_filled(pt(38.0, 29.0), 6.0 * s, rgb(0xF0, 0x56, 0x4F));
            box_rect(50.0, 25.0, 34.0, 4.0, rgb(0x8F, 0xA3, 0xBF));
            box_rect(50.0, 34.0, 24.0, 4.0, rgb(0xC4, 0xD2, 0xE4));
            box_rect(64.0, 44.0, 22.0, 8.0, rgb(0x1F, 0x6F, 0xE5));
        }
    }
}

const fn rgb(r: u8, g: u8, b: u8) -> Color32 {
    Color32::from_rgb(r, g, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::palette;

    #[test]
    fn first_try_chips_include_all_three_signature_prompts() {
        let chips = first_try_chips();
        assert_eq!(chips.len(), 3);
        assert_eq!(chips[0].prompt, "Do you see the plus button?");
        assert_eq!(chips[0].kind, FirstTryChipKind::VisionPoint);
        assert!(chips[0].requires_ai);

        assert_eq!(chips[1].prompt, "Scroll down");
        assert_eq!(chips[1].kind, FirstTryChipKind::InstantScroll);
        assert!(!chips[1].requires_ai);

        assert_eq!(chips[2].prompt, "Open Calculator");
        assert_eq!(chips[2].kind, FirstTryChipKind::InstantLaunch);
        assert!(!chips[2].requires_ai);
    }

    #[test]
    fn chip_state_tracks_unique_tried_chips_and_resets() {
        let chips = first_try_chips();
        let mut state = FirstTryChipState::new();
        assert_eq!(state.tried_count(), 0);
        assert!(!state.all_tried(chips));

        state.mark_tried("scroll-down");
        state.mark_tried("scroll-down");
        assert_eq!(state.tried_count(), 1);
        assert!(state.is_tried("scroll-down"));
        assert_eq!(state.last_selected(), Some("scroll-down"));

        state.mark_tried("plus-button");
        state.mark_tried("open-calculator");
        assert_eq!(state.tried_count(), 3);
        assert!(state.all_tried(chips));
        assert_eq!(state.last_selected(), Some("open-calculator"));

        state.reset();
        assert_eq!(state.tried_count(), 0);
        assert!(state.last_selected().is_none());
        assert!(!state.all_tried(chips));
    }

    #[test]
    fn examples_catalog_matches_opensky_examples_js() {
        let list = examples();
        assert_eq!(list.len(), 6);
        assert_eq!(list[0].title, "“Turn on dark mode”");
        assert_eq!(list[0].description, "Changes a setting without the hunt.");
        assert_eq!(list[1].title, "“Where do I turn on captions?”");
        assert_eq!(list[2].title, "“Where did I go over budget?”");
        assert_eq!(list[3].title, "“Put my screenshots in a folder”");
        assert_eq!(list[4].title, "“Fill in this form from the PDF”");
        assert_eq!(list[5].title, "“What does this error mean?”");
        assert_eq!(
            list[5].description,
            "Tells you in plain words, and what to do next."
        );
    }

    #[test]
    fn height_and_width_fitting_match_setup_window_bounds() {
        assert_eq!(fit_coach_height(f32::NAN), COACH_DEFAULT_HEIGHT);
        assert_eq!(fit_coach_height(f32::INFINITY), COACH_DEFAULT_HEIGHT);
        assert_eq!(fit_coach_height(40.0), COACH_MIN_HEIGHT);
        assert_eq!(fit_coach_height(157.2), 158.0);
        assert_eq!(fit_coach_height(500.0), COACH_MAX_HEIGHT);

        assert_eq!(coach_panel_width(1920.0), COACH_MAX_WIDTH);
        assert_eq!(coach_panel_width(700.0), 560.0);
        assert_eq!(coach_panel_width(320.0), 280.0);
        assert_eq!(coach_panel_width(240.0), 240.0);
    }

    #[test]
    fn coach_controller_follows_setup_js_state_machine() {
        let mut ctrl = CoachController::new(true);
        let first = ctrl.current_card();
        assert_eq!(first.title, "Say “Turn on dark mode”");
        assert_eq!(first.at, 0);
        assert_eq!(first.total, 3);
        assert!(!first.done);
        assert_eq!(first.trailing_action_label(), "Skip");

        // Back at task 0 while undone exits back to shortcut step.
        assert_eq!(
            ctrl.apply_action(&CoachAction::Back),
            CoachTransition::ExitToShortcut
        );

        // Cancelled / Error runs do not complete the task.
        assert!(!ctrl.on_run_ended(CoachRunOutcome::Cancelled));
        assert!(!ctrl.on_run_ended(CoachRunOutcome::Error));
        assert!(!ctrl.is_done());

        // Done / Reply transitions the task to done.
        assert!(ctrl.on_run_ended(CoachRunOutcome::Done));
        assert!(!ctrl.on_run_ended(CoachRunOutcome::Reply));
        let done_card = ctrl.current_card();
        assert!(done_card.done);
        assert_eq!(done_card.title, "Done");
        assert_eq!(done_card.trailing_action_label(), "Continue");
        assert!(done_card.prompt_chip.is_none());

        // Back while done resets the current task without leaving practice.
        assert_eq!(ctrl.apply_action(&CoachAction::Back), CoachTransition::Stay);
        assert!(!ctrl.is_done());
        assert_eq!(ctrl.current_index(), 0);

        // Switching voice off changes prompt verb from Say to Type.
        ctrl.set_voice_enabled(false);
        assert_eq!(ctrl.current_card().title, "Type “Turn on dark mode”");

        // Next steps across tasks 0 -> 1 -> 2 -> FinishToReady.
        assert_eq!(ctrl.apply_action(&CoachAction::Next), CoachTransition::Stay);
        assert_eq!(ctrl.current_index(), 1);
        assert_eq!(ctrl.apply_action(&CoachAction::Back), CoachTransition::Stay);
        assert_eq!(ctrl.current_index(), 0);

        assert_eq!(ctrl.apply_action(&CoachAction::Next), CoachTransition::Stay);
        assert_eq!(ctrl.apply_action(&CoachAction::Next), CoachTransition::Stay);
        assert_eq!(ctrl.current_index(), 2);
        assert_eq!(
            ctrl.apply_action(&CoachAction::Next),
            CoachTransition::FinishToReady
        );
    }

    #[test]
    fn example_roll_animation_clamps_and_converges() {
        let mut ctrl = CoachController::new(true);
        ctrl.trigger_example_roll(700.0, 282.0);
        assert_eq!(ctrl.target_roll_offset_px(), EXAMPLE_ROLL_STEP_PX);

        for _ in 0..120 {
            if !ctrl.step_roll_animation(1.0 / 60.0) {
                break;
            }
        }
        assert!((ctrl.roll_offset_px() - EXAMPLE_ROLL_STEP_PX).abs() <= 0.25);

        ctrl.reset();
        ctrl.trigger_example_roll(350.0, 282.0);
        assert_eq!(ctrl.target_roll_offset_px(), 68.0);
    }

    #[test]
    fn headless_egui_renders_coach_chips_and_all_illustrations_in_dark_and_light() {
        let ctx = egui::Context::default();
        crate::theme::apply_studio_visuals(&ctx);
        let mut ctrl = CoachController::new(true);
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(720.0, 640.0))),
            ..Default::default()
        };

        for dark in [true, false] {
            let p = palette::for_dark(dark);
            let mut coach_out = CoachRenderOutput::default();
            let mut out = ctx.run_ui(input.clone(), |ui| {
                let (rendered, transition) =
                    render_coach_with_controller(ui, p, &mut ctrl, first_try_chips(), true);
                assert_eq!(transition, CoachTransition::Stay);
                coach_out = rendered;
                ui.add_space(12.0);
                let _ = render_examples_gallery(ui, p, examples(), ctrl.roll_offset_px(), true);
            });
            out.textures_delta.clear();
            assert!(coach_out.measured_height > 0.0);
            assert!(coach_out.fitted_height >= COACH_MIN_HEIGHT);
            assert!(coach_out.fitted_height <= COACH_MAX_HEIGHT);
        }
    }

    #[test]
    fn clicking_first_try_chip_emits_try_prompt_and_marks_tried() {
        let ctx = egui::Context::default();
        crate::theme::apply_studio_visuals(&ctx);
        let p = palette::for_dark(true);
        let mut chip_rect = Rect::NOTHING;

        // Pass 1: measure first chip ("Do you see the plus button?") position.
        let base_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(720.0, 240.0))),
            ..Default::default()
        };
        let mut out = ctx.run_ui(base_input.clone(), |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
                let resp = draw_example_chip(ui, p, &first_try_chips()[0], false, false);
                chip_rect = resp.rect;
            });
        });
        out.textures_delta.clear();
        assert!(chip_rect.width() > 40.0 && chip_rect.height() >= 34.0);

        // Pass 2 & 3: pointer press + release inside chip triggers TryPrompt.
        let mut state = FirstTryChipState::new();
        let center = chip_rect.center();
        let press = egui::RawInput {
            screen_rect: base_input.screen_rect,
            events: vec![
                egui::Event::PointerMoved(center),
                egui::Event::PointerButton {
                    pos: center,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let mut out = ctx.run_ui(press, |ui| {
            let _ = render_first_try_chips(ui, p, first_try_chips(), &state, true);
        });
        out.textures_delta.clear();

        let release = egui::RawInput {
            screen_rect: base_input.screen_rect,
            events: vec![
                egui::Event::PointerMoved(center),
                egui::Event::PointerButton {
                    pos: center,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let mut emitted = None;
        let mut out = ctx.run_ui(release, |ui| {
            emitted = render_first_try_chips(ui, p, first_try_chips(), &state, true);
        });
        out.textures_delta.clear();

        assert_eq!(
            emitted,
            Some(CoachAction::TryPrompt {
                chip_id: "plus-button".into(),
                prompt: "Do you see the plus button?".into(),
            })
        );
        if let Some(CoachAction::TryPrompt { chip_id, .. }) = emitted {
            state.mark_tried(chip_id);
        }
        assert!(state.is_tried("plus-button"));
    }

    #[test]
    fn tab_boundary_emits_focus_bar_actions() {
        let ctx = egui::Context::default();
        crate::theme::apply_studio_visuals(&ctx);
        let p = palette::for_dark(true);
        let card = CoachCard::new("Say “Turn on dark mode”", "Easy to undo.", 0, 3, false);
        let state = FirstTryChipState::new();
        let screen = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(660.0, 300.0)));

        // Focus title, then press Shift+Tab -> FocusBar { last: true }.
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: screen,
                ..Default::default()
            },
            |ui| {
                let _ = render_coach_panel(
                    ui,
                    p,
                    &card,
                    Some(CoachFocusTarget::Title),
                    &[],
                    &state,
                    true,
                );
            },
        );
        out.textures_delta.clear();

        let mut shift_tab_out = CoachRenderOutput::default();
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: screen,
                events: vec![
                    egui::Event::ModifiersChanged(egui::Modifiers::SHIFT),
                    egui::Event::Key {
                        key: Key::Tab,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: egui::Modifiers::SHIFT,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                shift_tab_out = render_coach_panel(ui, p, &card, None, &[], &state, true);
            },
        );
        out.textures_delta.clear();
        let shifted = shift_tab_out
            .actions
            .contains(&CoachAction::FocusBar { last: true });
        assert!(shifted);

        // Focus trailing control, then press Tab -> FocusBar { last: false }.
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: screen,
                ..Default::default()
            },
            |ui| {
                let _ = render_coach_panel(
                    ui,
                    p,
                    &card,
                    Some(CoachFocusTarget::LastControl),
                    &[],
                    &state,
                    true,
                );
            },
        );
        out.textures_delta.clear();

        let mut tab_out = CoachRenderOutput::default();
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: screen,
                events: vec![
                    egui::Event::ModifiersChanged(egui::Modifiers::NONE),
                    egui::Event::Key {
                        key: Key::Tab,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                tab_out = render_coach_panel(ui, p, &card, None, &[], &state, true);
            },
        );
        out.textures_delta.clear();
        let tabbed = tab_out
            .actions
            .contains(&CoachAction::FocusBar { last: false });
        assert!(tabbed);
    }
}
