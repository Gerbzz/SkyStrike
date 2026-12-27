//! Freefall client-core action plan builder, coordinate mapper, held-input tracker,
//! and step validator.
//!
//! Clean-room Rust port of `freefall/clients/core/src/plan.rs`: maps frame pixels
//! to global display points, translates parsed command lines into OS-neutral
//! [`PlannedEvent`] streams (used both for live backends and `observed.planned`
//! dry-run previews), tracks held keys and mouse buttons across steps, and validates
//! single-step and multi-step action plans prior to dispatch.

use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::types::MouseButton;

/// Screenshot pixels per scroll line: matches Freefall macOS `EventPlan.scrollPxPerLine`
/// and Python `SCROLL_PX_PER_LINE`.
pub const SCROLL_PX_PER_LINE: i64 = 40;

/// Lines per wheel notch (detent): `NOTCH_PX` of 120 px is three lines of 40 px,
/// matching Windows and X11 toolkits.
pub const LINES_PER_NOTCH: i64 = 3;

/// Maximum Unicode character length accepted for `type` / `type #N` commands.
pub const MAX_TYPE_CHARS: usize = 2_000;

/// Maximum wait duration in milliseconds accepted for `wait` commands.
pub const MAX_WAIT_MS: u64 = 10_000;

/// Maximum multi-click count accepted for `click` commands (`x1`..=`x3`).
pub const MAX_CLICK_COUNT: u32 = 3;

/// Maximum character length accepted for `open` targets.
pub const MAX_OPEN_CHARS: usize = 200;

/// Maximum 1-based accessibility element id (`#1`..=`#100000`).
pub const MAX_ELEMENT_ID: u32 = 100_000;

/// Mouse button targeted by click, hold, or release commands.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Button {
    #[default]
    Left,
    Right,
    Middle,
}

impl Button {
    /// Short lowercase button name (`"left"`, `"right"`, `"middle"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
            Self::Middle => "middle",
        }
    }

    /// Wire / held-state key name (`"mouse_left"`, `"mouse_right"`, `"mouse_middle"`).
    pub const fn held_name(self) -> &'static str {
        button_name(self)
    }
}

impl From<MouseButton> for Button {
    fn from(button: MouseButton) -> Self {
        match button {
            MouseButton::Left => Self::Left,
            MouseButton::Right => Self::Right,
            MouseButton::Middle => Self::Middle,
        }
    }
}

impl From<Button> for MouseButton {
    fn from(button: Button) -> Self {
        match button {
            Button::Left => Self::Left,
            Button::Right => Self::Right,
            Button::Middle => Self::Middle,
        }
    }
}

/// A parsed Freefall command line ready for validation and event planning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Line {
    Move {
        x: i64,
        y: i64,
    },
    Click {
        x: i64,
        y: i64,
        button: Button,
        count: u32,
    },
    Double {
        x: i64,
        y: i64,
    },
    Drag {
        x1: i64,
        y1: i64,
        x2: i64,
        y2: i64,
    },
    Scroll {
        x: i64,
        y: i64,
        dx: i64,
        dy: i64,
    },
    Type {
        text: String,
    },
    Press {
        keys: Vec<String>,
    },
    Hold {
        key: String,
    },
    Release {
        key: String,
    },
    Wait {
        ms: u64,
    },
    PressElement {
        n: u32,
    },
    TypeElement {
        n: u32,
        text: String,
    },
    FocusElement {
        n: u32,
    },
    /// Open or bring forward an app, or open a folder, by name. Posts no input
    /// events, but it acts.
    Open {
        target: String,
    },
    /// `say`, `done`, `note`, `task`, `inspect`, `point`: nothing is posted.
    NoInput {
        verb: String,
    },
}

impl Line {
    /// Returns `true` when this line targets an accessibility element (`#N`).
    pub fn is_element(&self) -> bool {
        matches!(
            self,
            Self::PressElement { .. } | Self::TypeElement { .. } | Self::FocusElement { .. }
        )
    }

    /// The primary frame-pixel point a pointer line acts on (start point for `Drag`).
    pub fn point(&self) -> Option<(i64, i64)> {
        match *self {
            Self::Move { x, y }
            | Self::Click { x, y, .. }
            | Self::Double { x, y }
            | Self::Scroll { x, y, .. } => Some((x, y)),
            Self::Drag { x1, y1, .. } => Some((x1, y1)),
            _ => None,
        }
    }

    /// The destination frame-pixel point for a `Drag` line.
    pub fn end_point(&self) -> Option<(i64, i64)> {
        match *self {
            Self::Drag { x2, y2, .. } => Some((x2, y2)),
            _ => None,
        }
    }

    /// Returns `true` when this line performs an external action (`NoInput` and `Wait` do not).
    pub fn posts_input(&self) -> bool {
        !matches!(self, Self::NoInput { .. } | Self::Wait { .. })
    }
}

/// How the pixels of one captured frame map to global display points.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Mapping {
    /// Area the frame shows, `[x, y, w, h]` in global points.
    pub region: [f64; 4],
    /// `[width, height]` of the frame in pixels.
    pub frame: [u32; 2],
}

impl Mapping {
    /// Creates a new [`Mapping`] from global region `[x, y, w, h]` and frame pixel dimensions.
    pub const fn new(region: [f64; 4], frame: [u32; 2]) -> Self {
        Self { region, frame }
    }

    /// Returns `true` when the frame has positive dimensions and the region has finite
    /// coordinates with positive width and height.
    pub fn is_valid(&self) -> bool {
        self.frame[0] > 0
            && self.frame[1] > 0
            && self.region.iter().all(|v| v.is_finite())
            && self.region[2] > 0.0
            && self.region[3] > 0.0
    }

    /// Returns `true` when `(px, py)` lies inside `[0, width) x [0, height)`.
    pub fn contains_pixel(&self, px: i64, py: i64) -> bool {
        let [w, h] = self.frame;
        px >= 0 && py >= 0 && px < i64::from(w) && py < i64::from(h)
    }

    /// Maps a frame pixel `(px, py)` to the center of that pixel in global points.
    ///
    /// Returns `"bad_command: point outside the frame"` when `(px, py)` is outside
    /// `[0, frame[0]) x [0, frame[1])`.
    pub fn to_global(&self, px: i64, py: i64) -> Result<(f64, f64), String> {
        let [w, h] = self.frame;
        if px < 0 || py < 0 || px >= i64::from(w) || py >= i64::from(h) {
            return Err("bad_command: point outside the frame".into());
        }
        let sx = self.region[2] / f64::from(w);
        let sy = self.region[3] / f64::from(h);
        Ok((
            self.region[0] + (px as f64 + 0.5) * sx,
            self.region[1] + (py as f64 + 0.5) * sy,
        ))
    }
}

/// An OS-neutral input event emitted by [`plan`] and [`plan_unmapped`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlannedEvent {
    MouseMove {
        x: f64,
        y: f64,
    },
    MouseDown {
        button: Button,
    },
    MouseUp {
        button: Button,
    },
    /// Wheel lines, positive up and left (`CGEvent` sign convention, matching the macOS
    /// client and Python planner): [`plan`] converts screenshot pixels (`dy > 0` down,
    /// `dx > 0` right) via [`scroll_lines`].
    Scroll {
        dx: i64,
        dy: i64,
    },
    KeyDown {
        key: String,
    },
    KeyUp {
        key: String,
    },
    /// Text typed as Unicode (no clipboard, no keyboard-layout dependence).
    Unicode {
        text: String,
    },
    Sleep {
        ms: u64,
    },
}

impl fmt::Display for PlannedEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlannedEvent::MouseMove { x, y } => write!(f, "mouse_move {x:.1} {y:.1}"),
            PlannedEvent::MouseDown { button } => write!(f, "mouse_down {}", button.as_str()),
            PlannedEvent::MouseUp { button } => write!(f, "mouse_up {}", button.as_str()),
            PlannedEvent::Scroll { dx, dy } => write!(f, "scroll {dx} {dy}"),
            PlannedEvent::KeyDown { key } => write!(f, "key_down {key}"),
            PlannedEvent::KeyUp { key } => write!(f, "key_up {key}"),
            PlannedEvent::Unicode { text } => {
                write!(f, "unicode {} chars", text.chars().count())
            }
            PlannedEvent::Sleep { ms } => write!(f, "sleep {ms}"),
        }
    }
}

/// What the agent holds down after the events it posted (drive mode): keys pressed
/// and not released (`hold control`), and mouse buttons. Input backends keep one,
/// exclude these from the "user holds a modifier" check, and release all of them on
/// Esc twice, takeover, a failed post, or exit.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Held {
    keys: Vec<String>,
    buttons: Vec<Button>,
    /// Where the last posted move went, and where the first held button went down
    /// (global points): a stop lets go there.
    pointer: Option<(f64, f64)>,
    pressed_at: Option<(f64, f64)>,
}

/// Maps `"mouse_left"`, `"mouse_right"`, `"mouse_middle"` (parsed from `hold mouse ...`)
/// to its [`Button`].
pub fn mouse_button(key: &str) -> Option<Button> {
    match key {
        "mouse_left" => Some(Button::Left),
        "mouse_right" => Some(Button::Right),
        "mouse_middle" => Some(Button::Middle),
        _ => None,
    }
}

/// Canonical held-state wire name for a [`Button`].
pub const fn button_name(b: Button) -> &'static str {
    match b {
        Button::Left => "mouse_left",
        Button::Right => "mouse_right",
        Button::Middle => "mouse_middle",
    }
}

impl Held {
    /// Updates held state for one event that went out (all of its OS records accepted).
    pub fn apply(&mut self, e: &PlannedEvent) {
        match e {
            PlannedEvent::KeyDown { key } if !self.keys.contains(key) => {
                self.keys.push(key.clone())
            }
            PlannedEvent::KeyUp { key } => self.keys.retain(|k| k != key),
            PlannedEvent::MouseMove { x, y } => self.pointer = Some((*x, *y)),
            PlannedEvent::MouseDown { button } if !self.buttons.contains(button) => {
                if self.buttons.is_empty() {
                    self.pressed_at = self.pointer;
                }
                self.buttons.push(*button);
            }
            PlannedEvent::MouseUp { button } => {
                self.buttons.retain(|b| b != button);
                if self.buttons.is_empty() {
                    self.pressed_at = None;
                }
            }
            _ => {}
        }
    }

    /// Returns `true` when neither keys nor mouse buttons are held.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty() && self.buttons.is_empty()
    }

    /// Currently held key names, in press order.
    pub fn keys(&self) -> &[String] {
        &self.keys
    }

    /// Currently held mouse buttons, in press order.
    pub fn buttons(&self) -> &[Button] {
        &self.buttons
    }

    /// Last pointer position recorded from a `MouseMove` event, if any.
    pub fn pointer(&self) -> Option<(f64, f64)> {
        self.pointer
    }

    /// Pointer position where the first currently held mouse button went down, if known.
    pub fn pressed_at(&self) -> Option<(f64, f64)> {
        self.pressed_at
    }

    /// Names for `computer.input.nack` `released` and `client.state` `held`
    /// (keys first, then `mouse_left` and friends).
    pub fn names(&self) -> Vec<String> {
        self.keys
            .iter()
            .cloned()
            .chain(self.buttons.iter().map(|b| button_name(*b).to_string()))
            .collect()
    }

    /// Events that let go of everything: buttons up first, then keys up in the
    /// reverse order they went down.
    pub fn release_events(&self) -> Vec<PlannedEvent> {
        self.buttons
            .iter()
            .map(|b| PlannedEvent::MouseUp { button: *b })
            .chain(
                self.keys
                    .iter()
                    .rev()
                    .map(|k| PlannedEvent::KeyUp { key: k.clone() }),
            )
            .collect()
    }

    /// What a stop (Esc twice, takeover, a failed post, exit) lets go with: a held
    /// button first moves back to where it went down, since a button fires where it
    /// is released, then everything goes up as in [`Held::release_events`]. A
    /// `release all` line uses [`Held::release_events`]: it ends a drag where the
    /// pointer is.
    pub fn let_go_events(&self) -> Vec<PlannedEvent> {
        let back = match self.pressed_at {
            Some((x, y)) if !self.buttons.is_empty() => Some(PlannedEvent::MouseMove { x, y }),
            _ => None,
        };
        back.into_iter().chain(self.release_events()).collect()
    }

    /// Clears all held keys, buttons, and press anchor (retaining last known pointer).
    pub fn clear(&mut self) {
        self.keys.clear();
        self.buttons.clear();
        self.pressed_at = None;
    }
}

/// Wheel lines for a scroll of `pixels` screenshot pixels, matching the Freefall
/// planners' rule: `-round(pixels / 40)` with half-to-even rounding, and one line
/// in the right direction for any small non-zero distance. Positive lines move up
/// or left.
pub fn scroll_lines(pixels: i64) -> i64 {
    let lines = (pixels as f64 / SCROLL_PX_PER_LINE as f64).round_ties_even() as i64;
    if lines == 0 {
        return -pixels.signum();
    }
    -lines
}

/// Returns `true` when `line` translates screenshot pixels through a frame [`Mapping`].
/// Keyboard-only, element, open, wait, and no-input lines never read frame coordinates.
pub fn needs_mapping(line: &Line) -> bool {
    matches!(
        line,
        Line::Move { .. }
            | Line::Click { .. }
            | Line::Double { .. }
            | Line::Drag { .. }
            | Line::Scroll { .. }
    )
}

/// Plans a coordinate-free line without requiring a retained screenshot frame.
pub fn plan_unmapped(line: &Line) -> Result<Vec<PlannedEvent>, String> {
    if needs_mapping(line) {
        return Err("no_frame_mapping".into());
    }
    const UNUSED: Mapping = Mapping {
        region: [0.0, 0.0, 1.0, 1.0],
        frame: [1, 1],
    };
    plan(line, &UNUSED)
}

/// Plans OS-neutral events for a command line. Element, open, and no-input lines
/// produce an empty event slice (element lines go through accessibility instead).
pub fn plan(line: &Line, map: &Mapping) -> Result<Vec<PlannedEvent>, String> {
    use PlannedEvent::*;

    let at = |x, y| map.to_global(x, y).map(|(x, y)| MouseMove { x, y });
    let click = |button: Button, n: u32| {
        (0..n).flat_map(move |_| [MouseDown { button }, MouseUp { button }])
    };

    Ok(match line {
        Line::Move { x, y } => vec![at(*x, *y)?],
        Line::Click {
            x,
            y,
            button,
            count,
        } => std::iter::once(at(*x, *y)?)
            .chain(click(*button, *count))
            .collect(),
        Line::Double { x, y } => std::iter::once(at(*x, *y)?)
            .chain(click(Button::Left, 2))
            .collect(),
        Line::Drag { x1, y1, x2, y2 } => vec![
            at(*x1, *y1)?,
            MouseDown {
                button: Button::Left,
            },
            at(*x2, *y2)?,
            MouseUp {
                button: Button::Left,
            },
        ],
        Line::Scroll { x, y, dx, dy } => vec![
            at(*x, *y)?,
            Scroll {
                dx: scroll_lines(*dx),
                dy: scroll_lines(*dy),
            },
        ],
        Line::Type { text } => vec![Unicode { text: text.clone() }],
        Line::Press { keys } => keys
            .iter()
            .map(|k| KeyDown { key: k.clone() })
            .chain(keys.iter().rev().map(|k| KeyUp { key: k.clone() }))
            .collect(),
        Line::Hold { key } => vec![match mouse_button(key) {
            Some(button) => MouseDown { button },
            None => KeyDown { key: key.clone() },
        }],
        // `release all` lets go of what the input backend holds (handled by session/builder).
        Line::Release { key } if key == "all" => vec![],
        Line::Release { key } => vec![match mouse_button(key) {
            Some(button) => MouseUp { button },
            None => KeyUp { key: key.clone() },
        }],
        Line::Wait { ms } => vec![Sleep { ms: *ms }],
        Line::PressElement { .. }
        | Line::TypeElement { .. }
        | Line::FocusElement { .. }
        | Line::Open { .. }
        | Line::NoInput { .. } => vec![],
    })
}

/// Structured errors returned by [`validate_step`], [`validate_step_at`], and [`PlanBuilder`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StepValidationError {
    #[error("step {step}: no_frame_mapping")]
    MissingFrameMapping { step: usize },
    #[error("step {step}: invalid frame mapping ({reason})")]
    InvalidMapping { step: usize, reason: String },
    #[error("step {step}: bad_command: point ({x}, {y}) outside frame {width}x{height}")]
    PointOutsideFrame {
        step: usize,
        x: i64,
        y: i64,
        width: u32,
        height: u32,
    },
    #[error("step {step}: click count {count} must be in 1..=3")]
    InvalidClickCount { step: usize, count: u32 },
    #[error("step {step}: type needs text")]
    EmptyTypeText { step: usize },
    #[error("step {step}: text too long ({len} chars > {max})")]
    TypeTextTooLong { step: usize, len: usize, max: usize },
    #[error("step {step}: press combo requires at least one key")]
    EmptyKeyCombo { step: usize },
    #[error("step {step}: key name must not be empty")]
    EmptyKeyName { step: usize },
    #[error("step {step}: wait {ms}ms out of range (max {max_ms}ms)")]
    WaitOutOfRange { step: usize, ms: u64, max_ms: u64 },
    #[error("step {step}: bad element id #{id} (must be in 1..=100000)")]
    InvalidElementId { step: usize, id: u32 },
    #[error("step {step}: open needs a valid app or folder name")]
    InvalidOpenTarget { step: usize },
    #[error("step {step}: planning failed: {message}")]
    PlanFailed { step: usize, message: String },
}

fn validate_typed_text(step: usize, text: &str) -> Result<(), StepValidationError> {
    let len = text.chars().count();
    if len == 0 {
        return Err(StepValidationError::EmptyTypeText { step });
    }
    if len > MAX_TYPE_CHARS {
        return Err(StepValidationError::TypeTextTooLong {
            step,
            len,
            max: MAX_TYPE_CHARS,
        });
    }
    Ok(())
}

fn validate_element_id(step: usize, id: u32) -> Result<(), StepValidationError> {
    if (1..=MAX_ELEMENT_ID).contains(&id) {
        Ok(())
    } else {
        Err(StepValidationError::InvalidElementId { step, id })
    }
}

/// Validates a single [`Line`] step at index `0` against an optional frame [`Mapping`].
pub fn validate_step(line: &Line, map: Option<&Mapping>) -> Result<(), StepValidationError> {
    validate_step_at(0, line, map)
}

/// Validates a [`Line`] step at `step` against an optional frame [`Mapping`].
pub fn validate_step_at(
    step: usize,
    line: &Line,
    map: Option<&Mapping>,
) -> Result<(), StepValidationError> {
    if needs_mapping(line) {
        let Some(m) = map else {
            return Err(StepValidationError::MissingFrameMapping { step });
        };
        if !m.is_valid() {
            return Err(StepValidationError::InvalidMapping {
                step,
                reason: format!("frame={}x{}, region={:?}", m.frame[0], m.frame[1], m.region),
            });
        }
        if let Some((x, y)) = line.point()
            && !m.contains_pixel(x, y)
        {
            return Err(StepValidationError::PointOutsideFrame {
                step,
                x,
                y,
                width: m.frame[0],
                height: m.frame[1],
            });
        }
        if let Some((x2, y2)) = line.end_point()
            && !m.contains_pixel(x2, y2)
        {
            return Err(StepValidationError::PointOutsideFrame {
                step,
                x: x2,
                y: y2,
                width: m.frame[0],
                height: m.frame[1],
            });
        }
    }

    match line {
        Line::Click { count, .. } => {
            if !(1..=MAX_CLICK_COUNT).contains(count) {
                return Err(StepValidationError::InvalidClickCount {
                    step,
                    count: *count,
                });
            }
        }
        Line::Type { text } => validate_typed_text(step, text)?,
        Line::Press { keys } => {
            if keys.is_empty() {
                return Err(StepValidationError::EmptyKeyCombo { step });
            }
            if keys.iter().any(|k| k.trim().is_empty()) {
                return Err(StepValidationError::EmptyKeyName { step });
            }
        }
        Line::Hold { key } | Line::Release { key } => {
            if key.trim().is_empty() {
                return Err(StepValidationError::EmptyKeyName { step });
            }
        }
        Line::Wait { ms } => {
            if *ms > MAX_WAIT_MS {
                return Err(StepValidationError::WaitOutOfRange {
                    step,
                    ms: *ms,
                    max_ms: MAX_WAIT_MS,
                });
            }
        }
        Line::PressElement { n } | Line::FocusElement { n } => validate_element_id(step, *n)?,
        Line::TypeElement { n, text } => {
            validate_element_id(step, *n)?;
            validate_typed_text(step, text)?;
        }
        Line::Open { target } => {
            if target.trim().is_empty()
                || target.chars().count() > MAX_OPEN_CHARS
                || target.chars().any(char::is_control)
            {
                return Err(StepValidationError::InvalidOpenTarget { step });
            }
        }
        Line::Move { .. }
        | Line::Double { .. }
        | Line::Drag { .. }
        | Line::Scroll { .. }
        | Line::NoInput { .. } => {}
    }

    Ok(())
}

/// One validated, planned step inside an [`ActionPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedStep {
    pub index: usize,
    pub line: Line,
    pub events: Vec<PlannedEvent>,
    pub held_after: Held,
}

/// A validated multi-step action plan produced by [`PlanBuilder`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionPlan {
    pub steps: Vec<PlannedStep>,
    pub final_held: Held,
}

impl ActionPlan {
    /// Returns references to all planned events across every step in execution order.
    pub fn all_events(&self) -> Vec<&PlannedEvent> {
        self.steps
            .iter()
            .flat_map(|step| step.events.iter())
            .collect()
    }

    /// Formats every planned event as a safe log string (redacting typed text).
    pub fn describe_events(&self) -> Vec<String> {
        self.all_events()
            .into_iter()
            .map(ToString::to_string)
            .collect()
    }

    /// Total number of low-level [`PlannedEvent`]s in this plan.
    pub fn total_events(&self) -> usize {
        self.steps.iter().map(|s| s.events.len()).sum()
    }

    /// Returns `true` when the plan contains no steps.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Returns `true` when any key or mouse button remains held at the end of the plan.
    pub fn has_held_inputs(&self) -> bool {
        !self.final_held.is_empty()
    }

    /// Returns the emergency stop events needed to unwind any held inputs after this plan.
    pub fn stop_events(&self) -> Vec<PlannedEvent> {
        self.final_held.let_go_events()
    }
}

/// Stateful builder that validates a sequence of [`Line`] steps, translates each into
/// [`PlannedEvent`]s, expands `release all` against tracked [`Held`] state, and emits
/// a deterministic [`ActionPlan`].
#[derive(Debug, Clone, Default)]
pub struct PlanBuilder {
    mapping: Option<Mapping>,
    initial_held: Held,
    lines: Vec<Line>,
}

impl PlanBuilder {
    /// Creates a new [`PlanBuilder`] with an optional frame [`Mapping`].
    pub fn new(mapping: Option<Mapping>) -> Self {
        Self {
            mapping,
            initial_held: Held::default(),
            lines: Vec::new(),
        }
    }

    /// Seeds the builder with keys/buttons already held before the first step.
    pub fn with_held(mut self, held: Held) -> Self {
        self.initial_held = held;
        self
    }

    /// Appends one command line to the plan.
    pub fn step(mut self, line: Line) -> Self {
        self.lines.push(line);
        self
    }

    /// Appends multiple command lines to the plan.
    pub fn steps<I>(mut self, lines: I) -> Self
    where
        I: IntoIterator<Item = Line>,
    {
        self.lines.extend(lines);
        self
    }

    /// Validates all queued steps without consuming the builder.
    pub fn validate(&self) -> Result<(), StepValidationError> {
        for (index, line) in self.lines.iter().enumerate() {
            validate_step_at(index, line, self.mapping.as_ref())?;
        }
        Ok(())
    }

    /// Validates and builds the complete [`ActionPlan`].
    pub fn build(self) -> Result<ActionPlan, StepValidationError> {
        let mut held = self.initial_held;
        let mut steps = Vec::with_capacity(self.lines.len());

        for (index, line) in self.lines.into_iter().enumerate() {
            validate_step_at(index, &line, self.mapping.as_ref())?;

            let events = if matches!(&line, Line::Release { key } if key == "all") {
                held.release_events()
            } else if needs_mapping(&line) {
                let m = self
                    .mapping
                    .as_ref()
                    .ok_or(StepValidationError::MissingFrameMapping { step: index })?;
                plan(&line, m).map_err(|message| StepValidationError::PlanFailed {
                    step: index,
                    message,
                })?
            } else {
                plan_unmapped(&line).map_err(|message| StepValidationError::PlanFailed {
                    step: index,
                    message,
                })?
            };

            for event in &events {
                held.apply(event);
            }

            steps.push(PlannedStep {
                index,
                line,
                events,
                held_after: held.clone(),
            });
        }

        Ok(ActionPlan {
            steps,
            final_held: held,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAP: Mapping = Mapping {
        region: [100.0, 50.0, 640.0, 400.0],
        frame: [1280, 800],
    };

    #[test]
    fn coordinate_free_lines_can_be_planned_without_a_frame() {
        let free_lines = [
            Line::Type {
                text: "hello".into(),
            },
            Line::Press {
                keys: vec!["cmd".into()],
            },
            Line::Hold {
                key: "control".into(),
            },
            Line::Release {
                key: "control".into(),
            },
            Line::Wait { ms: 10 },
            Line::PressElement { n: 3 },
            Line::TypeElement {
                n: 2,
                text: "abc".into(),
            },
            Line::FocusElement { n: 1 },
            Line::Open {
                target: "Notepad".into(),
            },
            Line::NoInput { verb: "say".into() },
        ];
        for line in &free_lines {
            assert!(!needs_mapping(line), "{line:?}");
            assert!(plan_unmapped(line).is_ok(), "{line:?}");
        }

        let mapped_lines = [
            Line::Move { x: 1, y: 2 },
            Line::Click {
                x: 1,
                y: 2,
                button: Button::Left,
                count: 1,
            },
            Line::Double { x: 1, y: 2 },
            Line::Drag {
                x1: 1,
                y1: 2,
                x2: 3,
                y2: 4,
            },
            Line::Scroll {
                x: 1,
                y: 2,
                dx: 0,
                dy: 10,
            },
        ];
        for line in &mapped_lines {
            assert!(needs_mapping(line), "{line:?}");
            assert_eq!(plan_unmapped(line).unwrap_err(), "no_frame_mapping");
        }
    }

    #[test]
    fn maps_frame_pixels_into_the_region() {
        assert_eq!(MAP.to_global(0, 0).unwrap(), (100.25, 50.25));
        assert_eq!(MAP.to_global(1279, 799).unwrap(), (739.75, 449.75));
        assert_eq!(
            MAP.to_global(1280, 0).unwrap_err(),
            "bad_command: point outside the frame"
        );
        assert_eq!(
            MAP.to_global(0, 800).unwrap_err(),
            "bad_command: point outside the frame"
        );
        assert!(MAP.to_global(-1, 0).is_err());
        assert!(MAP.to_global(0, -1).is_err());

        // Zero-sized frame never divides by zero.
        let empty = Mapping::new([0.0, 0.0, 100.0, 100.0], [0, 0]);
        assert!(!empty.is_valid());
        assert!(empty.to_global(0, 0).is_err());
    }

    #[test]
    fn a_stop_lets_go_where_the_button_went_down() {
        let mut h = Held::default();
        let script = [
            Line::Move { x: 10, y: 72 },
            Line::Hold {
                key: "mouse_left".into(),
            },
            Line::Move { x: 70, y: 74 },
        ];
        for line in &script {
            for e in plan(line, &MAP).unwrap() {
                h.apply(&e);
            }
        }
        let back = MAP.to_global(10, 72).unwrap();
        assert_eq!(h.pressed_at(), Some(back));
        assert_eq!(h.pointer(), Some(MAP.to_global(70, 74).unwrap()));
        assert_eq!(
            h.let_go_events(),
            [
                PlannedEvent::MouseMove {
                    x: back.0,
                    y: back.1
                },
                PlannedEvent::MouseUp {
                    button: Button::Left
                }
            ]
        );
        // A `release all` line ends the drag where the pointer is.
        assert_eq!(
            h.release_events(),
            [PlannedEvent::MouseUp {
                button: Button::Left
            }]
        );
        h.apply(&PlannedEvent::MouseUp {
            button: Button::Left,
        });
        assert!(h.let_go_events().is_empty());
        assert_eq!(h.pressed_at(), None);
    }

    #[test]
    fn scroll_pixels_become_signed_lines_like_the_other_planners() {
        for (dx, dy, lines_x, lines_y) in [
            (0, 360, 0, -9), // "scroll down": three notches of 120 px
            (120, -5, -3, 1),
            (-1, 0, 1, 0),
            (59, -60, -1, 2),
            (100, -100, -2, 2), // half lines round to even, as in the Python planner
        ] {
            let line = Line::Scroll { x: 0, y: 0, dx, dy };
            assert_eq!(
                plan(&line, &MAP).unwrap(),
                [
                    PlannedEvent::MouseMove {
                        x: 100.25,
                        y: 50.25
                    },
                    PlannedEvent::Scroll {
                        dx: lines_x,
                        dy: lines_y
                    },
                ]
            );
        }
        assert_eq!(scroll_lines(0), 0);
        assert_eq!(scroll_lines(1), -1);
        assert_eq!(scroll_lines(-1), 1);
        assert_eq!(LINES_PER_NOTCH * SCROLL_PX_PER_LINE, 120);
        assert!(scroll_lines(i64::MIN) > 0);
        assert!(scroll_lines(i64::MAX) < 0);
    }

    #[test]
    fn plans_clicks_double_drag_combos_and_text() {
        let click = plan(
            &Line::Click {
                x: 640,
                y: 360,
                button: Button::Left,
                count: 1,
            },
            &MAP,
        )
        .unwrap();
        assert_eq!(
            click.iter().map(ToString::to_string).collect::<Vec<_>>(),
            ["mouse_move 420.2 230.2", "mouse_down left", "mouse_up left"]
        );

        let dbl = plan(&Line::Double { x: 0, y: 0 }, &MAP).unwrap();
        assert_eq!(
            dbl.iter().map(ToString::to_string).collect::<Vec<_>>(),
            [
                "mouse_move 100.2 50.2",
                "mouse_down left",
                "mouse_up left",
                "mouse_down left",
                "mouse_up left",
            ]
        );

        let drag = plan(
            &Line::Drag {
                x1: 0,
                y1: 0,
                x2: 10,
                y2: 20,
            },
            &MAP,
        )
        .unwrap();
        assert_eq!(
            drag.iter().map(ToString::to_string).collect::<Vec<_>>(),
            [
                "mouse_move 100.2 50.2",
                "mouse_down left",
                "mouse_move 105.2 60.2",
                "mouse_up left",
            ]
        );

        let combo = plan(
            &Line::Press {
                keys: vec!["cmd".into(), "shift".into(), "t".into()],
            },
            &MAP,
        )
        .unwrap();
        assert_eq!(
            combo.iter().map(ToString::to_string).collect::<Vec<_>>(),
            [
                "key_down cmd",
                "key_down shift",
                "key_down t",
                "key_up t",
                "key_up shift",
                "key_up cmd",
            ]
        );

        // The plan never carries typed text into logs, only its character length.
        let typed = plan(
            &Line::Type {
                text: "secret words".into(),
            },
            &MAP,
        )
        .unwrap();
        assert_eq!(typed[0].to_string(), "unicode 12 chars");

        let unicode_emoji = plan(
            &Line::Type {
                text: "a🚀é".into(),
            },
            &MAP,
        )
        .unwrap();
        assert_eq!(unicode_emoji[0].to_string(), "unicode 3 chars");

        let out_of_bounds = Line::Click {
            x: 5000,
            y: 5,
            button: Button::Left,
            count: 1,
        };
        assert!(plan(&out_of_bounds, &MAP).is_err());
    }

    #[test]
    fn held_tracks_holds_and_releases_in_reverse() {
        let mut h = Held::default();
        let script = [
            Line::Hold {
                key: "control".into(),
            },
            Line::Hold {
                key: "shift".into(),
            },
            // Duplicate hold is ignored and preserves original order.
            Line::Hold {
                key: "control".into(),
            },
            Line::Press {
                keys: vec!["a".into()],
            },
            Line::Hold {
                key: "mouse_left".into(),
            },
            Line::Hold {
                key: "mouse_right".into(),
            },
            Line::Release {
                key: "mouse_right".into(),
            },
        ];
        for line in &script {
            for e in plan(line, &MAP).unwrap() {
                h.apply(&e);
            }
        }
        assert_eq!(h.names(), ["control", "shift", "mouse_left"]);
        assert_eq!(h.buttons(), [Button::Left]);
        assert!(
            plan(&Line::Release { key: "all".into() }, &MAP)
                .unwrap()
                .is_empty(),
            "the session releases all"
        );
        assert_eq!(
            h.release_events(),
            vec![
                PlannedEvent::MouseUp {
                    button: Button::Left
                },
                PlannedEvent::KeyUp {
                    key: "shift".into()
                },
                PlannedEvent::KeyUp {
                    key: "control".into()
                },
            ]
        );
        h.apply(&PlannedEvent::KeyUp {
            key: "control".into(),
        });
        assert_eq!(h.keys(), ["shift"]);
        h.clear();
        assert!(h.is_empty() && h.release_events().is_empty());
    }

    #[test]
    fn held_keys_carry_canonical_names_and_release_cleanly() {
        let mut h = Held::default();
        for key in ["control", "option", "cmd"] {
            for e in plan_unmapped(&Line::Hold { key: key.into() }).unwrap() {
                h.apply(&e);
            }
        }
        assert_eq!(h.names(), ["control", "option", "cmd"]);
        for key in ["control", "option", "cmd"] {
            for e in plan_unmapped(&Line::Release { key: key.into() }).unwrap() {
                h.apply(&e);
            }
        }
        assert!(h.is_empty(), "still held: {:?}", h.names());
    }

    #[test]
    fn button_and_mouse_button_conversions_round_trip() {
        for (b, mb, name, held_name) in [
            (Button::Left, MouseButton::Left, "left", "mouse_left"),
            (Button::Right, MouseButton::Right, "right", "mouse_right"),
            (
                Button::Middle,
                MouseButton::Middle,
                "middle",
                "mouse_middle",
            ),
        ] {
            assert_eq!(Button::from(mb), b);
            assert_eq!(MouseButton::from(b), mb);
            assert_eq!(b.as_str(), name);
            assert_eq!(b.held_name(), held_name);
            assert_eq!(mouse_button(held_name), Some(b));
        }
        assert_eq!(mouse_button("shift"), None);
    }

    #[test]
    fn line_helpers_classify_elements_points_and_input_posting() {
        assert!(Line::PressElement { n: 1 }.is_element());
        let type_el = Line::TypeElement {
            n: 2,
            text: "hi".into(),
        };
        assert!(type_el.is_element());
        assert!(Line::FocusElement { n: 3 }.is_element());
        assert!(!Line::Move { x: 1, y: 2 }.is_element());

        let drag = Line::Drag {
            x1: 1,
            y1: 2,
            x2: 3,
            y2: 4,
        };
        assert_eq!(drag.point(), Some((1, 2)));
        assert_eq!(drag.end_point(), Some((3, 4)));
        assert_eq!(Line::Wait { ms: 50 }.point(), None);
        assert!(!Line::Wait { ms: 50 }.posts_input());
        let done_line = Line::NoInput {
            verb: "done".into(),
        };
        assert!(!done_line.posts_input());
        let open_line = Line::Open {
            target: "Calculator".into(),
        };
        assert!(open_line.posts_input());
    }

    #[test]
    fn validate_step_catches_invalid_steps() {
        assert_eq!(
            validate_step(&Line::Move { x: 1, y: 2 }, None).unwrap_err(),
            StepValidationError::MissingFrameMapping { step: 0 }
        );

        let bad_map = Mapping::new([0.0, 0.0, f64::NAN, 100.0], [100, 100]);
        assert!(matches!(
            validate_step(&Line::Move { x: 1, y: 2 }, Some(&bad_map)),
            Err(StepValidationError::InvalidMapping { step: 0, .. })
        ));

        assert_eq!(
            validate_step(
                &Line::Drag {
                    x1: 10,
                    y1: 10,
                    x2: 2000,
                    y2: 10,
                },
                Some(&MAP),
            )
            .unwrap_err(),
            StepValidationError::PointOutsideFrame {
                step: 0,
                x: 2000,
                y: 10,
                width: MAP.frame[0],
                height: MAP.frame[1],
            }
        );

        assert_eq!(
            validate_step(
                &Line::Click {
                    x: 10,
                    y: 10,
                    button: Button::Left,
                    count: 0,
                },
                Some(&MAP),
            )
            .unwrap_err(),
            StepValidationError::InvalidClickCount { step: 0, count: 0 }
        );

        assert_eq!(
            validate_step(
                &Line::Click {
                    x: 10,
                    y: 10,
                    button: Button::Right,
                    count: 4,
                },
                Some(&MAP),
            )
            .unwrap_err(),
            StepValidationError::InvalidClickCount { step: 0, count: 4 }
        );

        assert_eq!(
            validate_step(
                &Line::Type {
                    text: String::new()
                },
                None
            )
            .unwrap_err(),
            StepValidationError::EmptyTypeText { step: 0 }
        );

        assert_eq!(
            validate_step(
                &Line::Type {
                    text: "a".repeat(MAX_TYPE_CHARS + 1),
                },
                None,
            )
            .unwrap_err(),
            StepValidationError::TypeTextTooLong {
                step: 0,
                len: MAX_TYPE_CHARS + 1,
                max: MAX_TYPE_CHARS,
            }
        );

        assert_eq!(
            validate_step(&Line::Press { keys: vec![] }, None).unwrap_err(),
            StepValidationError::EmptyKeyCombo { step: 0 }
        );

        assert_eq!(
            validate_step(
                &Line::Press {
                    keys: vec!["cmd".into(), " ".into()],
                },
                None,
            )
            .unwrap_err(),
            StepValidationError::EmptyKeyName { step: 0 }
        );

        assert_eq!(
            validate_step(&Line::Hold { key: String::new() }, None).unwrap_err(),
            StepValidationError::EmptyKeyName { step: 0 }
        );

        assert_eq!(
            validate_step(
                &Line::Wait {
                    ms: MAX_WAIT_MS + 1
                },
                None,
            )
            .unwrap_err(),
            StepValidationError::WaitOutOfRange {
                step: 0,
                ms: MAX_WAIT_MS + 1,
                max_ms: MAX_WAIT_MS,
            }
        );

        assert_eq!(
            validate_step(&Line::PressElement { n: 0 }, None).unwrap_err(),
            StepValidationError::InvalidElementId { step: 0, id: 0 }
        );

        assert_eq!(
            validate_step(
                &Line::FocusElement {
                    n: MAX_ELEMENT_ID + 1
                },
                None
            )
            .unwrap_err(),
            StepValidationError::InvalidElementId {
                step: 0,
                id: MAX_ELEMENT_ID + 1,
            }
        );

        assert_eq!(
            validate_step(
                &Line::Open {
                    target: "bad\ntarget".into(),
                },
                None,
            )
            .unwrap_err(),
            StepValidationError::InvalidOpenTarget { step: 0 }
        );
    }

    #[test]
    fn plan_builder_plans_multi_step_sequence_and_expands_release_all() {
        let plan_result = PlanBuilder::new(Some(MAP))
            .step(Line::Move { x: 10, y: 20 })
            .step(Line::Hold {
                key: "shift".into(),
            })
            .step(Line::Hold {
                key: "mouse_left".into(),
            })
            .step(Line::Move { x: 100, y: 200 })
            .step(Line::Release { key: "all".into() })
            .step(Line::Wait { ms: 250 })
            .build()
            .unwrap();

        assert!(!plan_result.is_empty());
        assert_eq!(plan_result.steps.len(), 6);
        assert!(!plan_result.has_held_inputs());
        assert!(plan_result.stop_events().is_empty());

        // Step 4 (`release all`) expands into mouse_up left, then key_up shift.
        assert_eq!(
            plan_result.steps[4].events,
            vec![
                PlannedEvent::MouseUp {
                    button: Button::Left
                },
                PlannedEvent::KeyUp {
                    key: "shift".into()
                },
            ]
        );
        assert_eq!(plan_result.total_events(), 7);
        assert_eq!(
            plan_result.describe_events(),
            vec![
                "mouse_move 105.2 60.2",
                "key_down shift",
                "mouse_down left",
                "mouse_move 150.2 150.2",
                "mouse_up left",
                "key_up shift",
                "sleep 250",
            ]
        );
    }

    #[test]
    fn plan_builder_reports_stop_events_when_inputs_remain_held() {
        let action_plan = PlanBuilder::new(Some(MAP))
            .steps([
                Line::Move { x: 20, y: 40 },
                Line::Hold {
                    key: "control".into(),
                },
                Line::Hold {
                    key: "mouse_left".into(),
                },
                Line::Move { x: 80, y: 120 },
            ])
            .build()
            .unwrap();

        assert!(action_plan.has_held_inputs());
        let origin = MAP.to_global(20, 40).unwrap();
        assert_eq!(
            action_plan.stop_events(),
            vec![
                PlannedEvent::MouseMove {
                    x: origin.0,
                    y: origin.1
                },
                PlannedEvent::MouseUp {
                    button: Button::Left
                },
                PlannedEvent::KeyUp {
                    key: "control".into()
                },
            ]
        );
    }

    #[test]
    fn plan_builder_validate_reports_exact_failing_step_index() {
        let builder = PlanBuilder::new(None)
            .step(Line::Wait { ms: 100 })
            .step(Line::Click {
                x: 5,
                y: 5,
                button: Button::Left,
                count: 1,
            });

        assert_eq!(
            builder.validate().unwrap_err(),
            StepValidationError::MissingFrameMapping { step: 1 }
        );
        assert_eq!(
            builder.build().unwrap_err(),
            StepValidationError::MissingFrameMapping { step: 1 }
        );
    }
}
