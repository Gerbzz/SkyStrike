//! Freefall OS input event planner, multi-step action batch planner, pre-commit
//! validation, and partial execution receipt.
//!
//! Pure value types and deterministic planning logic so dry-run previews, unit
//! tests, and live OS backends observe the exact same event stream.

use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::types::MouseButton;

/// Virtual key code (macOS ANSI layout) for a normalized Freefall key name.
pub fn key_code(name: &str) -> Option<u16> {
    let code = match name {
        // Letters
        "a" => 0,
        "s" => 1,
        "d" => 2,
        "f" => 3,
        "h" => 4,
        "g" => 5,
        "z" => 6,
        "x" => 7,
        "c" => 8,
        "v" => 9,
        "b" => 11,
        "q" => 12,
        "w" => 13,
        "e" => 14,
        "r" => 15,
        "y" => 16,
        "t" => 17,
        "o" => 31,
        "u" => 32,
        "i" => 34,
        "p" => 35,
        "l" => 37,
        "j" => 38,
        "k" => 40,
        "n" => 45,
        "m" => 46,
        // Digits
        "1" => 18,
        "2" => 19,
        "3" => 20,
        "4" => 21,
        "6" => 22,
        "5" => 23,
        "9" => 25,
        "7" => 26,
        "8" => 28,
        "0" => 29,
        // Punctuation
        "=" | "+" => 24,
        "-" => 27,
        "]" => 30,
        "[" => 33,
        "'" => 39,
        ";" => 41,
        "\\" => 42,
        "," => 43,
        "/" => 44,
        "." => 47,
        "`" => 50,
        // Named keys
        "return" => 36,
        "tab" => 48,
        "space" => 49,
        "delete" => 51,
        "escape" => 53,
        "forwarddelete" => 117,
        "home" => 115,
        "end" => 119,
        "pageup" => 116,
        "pagedown" => 121,
        "left" => 123,
        "right" => 124,
        "down" => 125,
        "up" => 126,
        "help" => 114,
        "capslock" => 57,
        "f1" => 122,
        "f2" => 120,
        "f3" => 99,
        "f4" => 118,
        "f5" => 96,
        "f6" => 97,
        "f7" => 98,
        "f8" => 100,
        "f9" => 101,
        "f10" => 109,
        "f11" => 103,
        "f12" => 111,
        "volumeup" => 72,
        "volumedown" => 73,
        "mute" => 74,
        // Modifiers
        "cmd" => 55,
        "shift" => 56,
        "option" => 58,
        "control" => 59,
        "fn" => 63,
        "rightcmd" => 54,
        "rightshift" => 60,
        "rightoption" => 61,
        "rightcontrol" => 62,
        _ => return None,
    };
    Some(code)
}

/// Raw modifier flag bitmask (`CGEventFlags` convention) for a normalized modifier key.
pub fn modifier_flag(name: &str) -> Option<u64> {
    let flag = match name {
        "shift" | "rightshift" => 0x0002_0000,
        "control" | "rightcontrol" => 0x0004_0000,
        "option" | "rightoption" => 0x0008_0000,
        "cmd" | "rightcmd" => 0x0010_0000,
        "fn" => 0x0080_0000,
        _ => return None,
    };
    Some(flag)
}

/// Returns `true` if `name` is a modifier key.
pub fn is_modifier(name: &str) -> bool {
    modifier_flag(name).is_some()
}

/// Combines modifier flag bits for an iterator of key names.
pub fn modifier_flags<'a, I>(keys: I) -> u64
where
    I: IntoIterator<Item = &'a str>,
{
    keys.into_iter()
        .fold(0u64, |acc, key| acc | modifier_flag(key).unwrap_or(0))
}

fn mouse_button_str(button: MouseButton) -> &'static str {
    match button {
        MouseButton::Left => "left",
        MouseButton::Right => "right",
        MouseButton::Middle => "middle",
    }
}

/// Maps screenshot pixel coordinates into global display point coordinates.
pub trait PointMapper {
    fn to_global(&self, x: f64, y: f64) -> (f64, f64);
}

/// Pure-math screenshot-to-display coordinate mapper.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScreenMapping {
    pub shot_w: i32,
    pub shot_h: i32,
    pub display_x: f64,
    pub display_y: f64,
    pub width_pt: f64,
    pub height_pt: f64,
}

impl ScreenMapping {
    pub fn new(
        shot_w: i32,
        shot_h: i32,
        display_x: f64,
        display_y: f64,
        width_pt: f64,
        height_pt: f64,
    ) -> Self {
        Self {
            shot_w: shot_w.max(1),
            shot_h: shot_h.max(1),
            display_x,
            display_y,
            width_pt,
            height_pt,
        }
    }
}

impl PointMapper for ScreenMapping {
    fn to_global(&self, x: f64, y: f64) -> (f64, f64) {
        let cx = x.clamp(0.0, (self.shot_w - 1) as f64);
        let cy = y.clamp(0.0, (self.shot_h - 1) as f64);
        let gx = self.display_x + (cx + 0.5) * self.width_pt / f64::from(self.shot_w);
        let gy = self.display_y + (cy + 0.5) * self.height_pt / f64::from(self.shot_h);
        ((gx * 10.0).round() / 10.0, (gy * 10.0).round() / 10.0)
    }
}

/// Kind of low-level OS input event emitted by [`EventPlanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OsEventKind {
    MouseMove,
    MouseDown,
    MouseUp,
    MouseDrag,
    KeyDown,
    KeyUp,
    Scroll,
    Unicode,
    Sleep,
}

impl OsEventKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MouseMove => "mouse_move",
            Self::MouseDown => "mouse_down",
            Self::MouseUp => "mouse_up",
            Self::MouseDrag => "mouse_drag",
            Self::KeyDown => "key_down",
            Self::KeyUp => "key_up",
            Self::Scroll => "scroll",
            Self::Unicode => "unicode",
            Self::Sleep => "sleep",
        }
    }
}

impl fmt::Display for OsEventKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One OS input event. Pure value so dry-run, tests, and live backends observe
/// the exact same plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OsEvent {
    pub kind: OsEventKind,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub button: MouseButton,
    pub click_state: u32,
    pub key_code: Option<u16>,
    pub key: Option<String>,
    pub flags: u64,
    pub text: Option<String>,
    pub dx: i32,
    pub dy: i32,
    pub ms: u32,
}

impl OsEvent {
    /// Creates a new event with default field values for `kind`.
    pub fn new(kind: OsEventKind) -> Self {
        Self {
            kind,
            x: None,
            y: None,
            button: MouseButton::Left,
            click_state: 1,
            key_code: None,
            key: None,
            flags: 0,
            text: None,
            dx: 0,
            dy: 0,
            ms: 0,
        }
    }

    pub fn mouse_move(x: f64, y: f64, flags: u64) -> Self {
        Self {
            x: Some(x),
            y: Some(y),
            flags,
            ..Self::new(OsEventKind::MouseMove)
        }
    }

    pub fn mouse_down(
        x: Option<f64>,
        y: Option<f64>,
        button: MouseButton,
        click_state: u32,
        flags: u64,
    ) -> Self {
        Self {
            x,
            y,
            button,
            click_state,
            flags,
            ..Self::new(OsEventKind::MouseDown)
        }
    }

    pub fn mouse_up(
        x: Option<f64>,
        y: Option<f64>,
        button: MouseButton,
        click_state: u32,
        flags: u64,
    ) -> Self {
        Self {
            x,
            y,
            button,
            click_state,
            flags,
            ..Self::new(OsEventKind::MouseUp)
        }
    }

    pub fn mouse_drag(x: f64, y: f64, button: MouseButton, flags: u64) -> Self {
        Self {
            x: Some(x),
            y: Some(y),
            button,
            flags,
            ..Self::new(OsEventKind::MouseDrag)
        }
    }

    pub fn key_down(key: impl Into<String>, flags: u64) -> Self {
        let key = key.into();
        let code = key_code(&key);
        Self {
            key_code: code,
            key: Some(key),
            flags,
            ..Self::new(OsEventKind::KeyDown)
        }
    }

    pub fn key_up(key: impl Into<String>, flags: u64) -> Self {
        let key = key.into();
        let code = key_code(&key);
        Self {
            key_code: code,
            key: Some(key),
            flags,
            ..Self::new(OsEventKind::KeyUp)
        }
    }

    pub fn scroll(x: f64, y: f64, dx: i32, dy: i32, flags: u64) -> Self {
        Self {
            x: Some(x),
            y: Some(y),
            dx,
            dy,
            flags,
            ..Self::new(OsEventKind::Scroll)
        }
    }

    pub fn unicode(text: impl Into<String>, flags: u64) -> Self {
        Self {
            text: Some(text.into()),
            flags,
            ..Self::new(OsEventKind::Unicode)
        }
    }

    pub fn sleep(ms: u32) -> Self {
        Self {
            ms,
            ..Self::new(OsEventKind::Sleep)
        }
    }

    /// Human-readable single-line description matching Freefall's `OSEvent.describe`.
    pub fn describe(&self) -> String {
        let fl = if self.flags != 0 {
            format!(" flags=0x{:x}", self.flags)
        } else {
            String::new()
        };
        match self.kind {
            OsEventKind::MouseMove
            | OsEventKind::MouseDown
            | OsEventKind::MouseUp
            | OsEventKind::MouseDrag => {
                let at = match (self.x, self.y) {
                    (Some(x), Some(y)) => format!("{x:.1},{y:.1}"),
                    _ => "cursor".to_owned(),
                };
                let btn = if self.kind == OsEventKind::MouseMove {
                    String::new()
                } else {
                    format!(" {}", mouse_button_str(self.button))
                };
                let n = if matches!(self.kind, OsEventKind::MouseDown | OsEventKind::MouseUp)
                    && self.click_state > 1
                {
                    format!(" n={}", self.click_state)
                } else {
                    String::new()
                };
                format!("{}({at}){btn}{n}{fl}", self.kind.as_str())
            }
            OsEventKind::KeyDown | OsEventKind::KeyUp => {
                let key = self.key.as_deref().unwrap_or("?");
                let code = self.key_code.unwrap_or(0);
                format!("{}({key}=0x{code:02x}){fl}", self.kind.as_str())
            }
            OsEventKind::Scroll => {
                format!(
                    "scroll({:.1},{:.1} dx={} dy={})",
                    self.x.unwrap_or(0.0),
                    self.y.unwrap_or(0.0),
                    self.dx,
                    self.dy
                )
            }
            OsEventKind::Unicode => {
                let t = self.text.as_deref().unwrap_or("");
                let prefix: String = t.chars().take(40).collect();
                let ellipsis = if t.chars().count() > 40 { "..." } else { "" };
                format!("unicode(\"{prefix}{ellipsis}\")")
            }
            OsEventKind::Sleep => format!("sleep({}ms)", self.ms),
        }
    }
}

/// Keys and mouse button currently held by the agent, in press order.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldState {
    pub keys: Vec<String>,
    pub button: Option<MouseButton>,
}

impl HeldState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Modifier keys currently held, in press order.
    pub fn modifiers(&self) -> Vec<&str> {
        self.keys
            .iter()
            .map(String::as_str)
            .filter(|k| is_modifier(k))
            .collect()
    }

    /// Combined modifier flag bitmask of all currently held modifier keys.
    pub fn flags(&self) -> u64 {
        modifier_flags(self.modifiers())
    }

    /// Returns `true` when no keys and no mouse button are held.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty() && self.button.is_none()
    }

    /// Names reported in `computer.input.nack.released`, e.g. `["shift", "mouse_left"]`.
    pub fn names(&self) -> Vec<String> {
        let mut out = self.keys.clone();
        if let Some(button) = self.button {
            out.push(format!("mouse_{}", mouse_button_str(button)));
        }
        out
    }
}

/// High-level Freefall command input to [`EventPlanner`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PlanCommand {
    Move {
        x: i32,
        y: i32,
    },
    Click {
        x: i32,
        y: i32,
        button: MouseButton,
        count: u32,
    },
    Double {
        x: i32,
        y: i32,
    },
    Drag {
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
    },
    Scroll {
        x: i32,
        y: i32,
        dx: i32,
        dy: i32,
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
    /// `"all"` releases every held mouse button and key.
    Release {
        key: String,
    },
    HoldMouse {
        button: MouseButton,
    },
    ReleaseMouse,
    Wait {
        ms: u32,
    },
    Inspect {
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    },
    Say {
        text: String,
    },
    Done {
        text: String,
    },
    Note {
        text: String,
    },
    TaskAdd {
        text: String,
    },
    TaskActivate {
        id: i32,
    },
    TaskDone {
        id: i32,
    },
    PressElement {
        n: i32,
    },
    TypeElement {
        n: i32,
        text: String,
    },
    FocusElement {
        n: i32,
    },
    Open {
        target: String,
    },
    CopyRegion {
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    },
    PointAt {
        x: i32,
        y: i32,
        label: String,
    },
    PointElement {
        n: i32,
        label: String,
    },
    Draw {
        shape: String,
    },
    ClearInk,
}

impl PlanCommand {
    /// Canonical verb name for logging and receipts.
    pub fn verb(&self) -> &'static str {
        match self {
            Self::Move { .. } => "move",
            Self::Click { .. } => "click",
            Self::Double { .. } => "double",
            Self::Drag { .. } => "drag",
            Self::Scroll { .. } => "scroll",
            Self::Type { .. } | Self::TypeElement { .. } => "type",
            Self::Press { .. } | Self::PressElement { .. } => "press",
            Self::Hold { .. } | Self::HoldMouse { .. } => "hold",
            Self::Release { .. } | Self::ReleaseMouse => "release",
            Self::Wait { .. } => "wait",
            Self::Inspect { .. } => "inspect",
            Self::Say { .. } => "say",
            Self::Done { .. } => "done",
            Self::Note { .. } => "note",
            Self::TaskAdd { .. } | Self::TaskActivate { .. } | Self::TaskDone { .. } => "task",
            Self::FocusElement { .. } => "focus",
            Self::Open { .. } => "open",
            Self::CopyRegion { .. } => "copy",
            Self::PointAt { .. } | Self::PointElement { .. } => "point",
            Self::Draw { .. } => "draw",
            Self::ClearInk => "clear",
        }
    }

    /// Returns `true` when planning this command requires a coordinate [`PointMapper`].
    pub fn requires_mapping(&self) -> bool {
        matches!(
            self,
            Self::Move { .. }
                | Self::Click { .. }
                | Self::Double { .. }
                | Self::Drag { .. }
                | Self::Scroll { .. }
        )
    }
}

/// Errors returned by single-step planning and multi-step pre-commit validation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PlanError {
    #[error("coordinate mapping is required to plan pointer commands")]
    NoMapping,
    #[error("action batch is empty")]
    EmptyBatch,
    #[error("step {step}: click count {count} must be in 1..=3")]
    InvalidClickCount { step: usize, count: u32 },
    #[error("step {step}: wait duration {ms}ms exceeds max {max_ms}ms")]
    InvalidWaitMs { step: usize, ms: u32, max_ms: u32 },
    #[error("step {step}: type text must not be empty")]
    EmptyTypeText { step: usize },
    #[error("step {step}: press combo must contain at least one key")]
    EmptyPressCombo { step: usize },
    #[error("step {step}: unknown key '{key}'")]
    UnknownKey { step: usize, key: String },
    #[error("step {step}: point ({x}, {y}) is outside screenshot bounds {width}x{height}")]
    CoordinateOutOfBounds {
        step: usize,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    },
    #[error("batch has {steps} steps, exceeding limit of {max_steps}")]
    StepLimitExceeded { steps: usize, max_steps: usize },
    #[error("batch expands to {events} OS events, exceeding limit of {max_events}")]
    EventLimitExceeded { events: usize, max_events: usize },
}

/// Limits enforced during pre-commit batch validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchLimits {
    pub max_steps: usize,
    pub max_events: usize,
    pub max_wait_ms: u32,
    /// Optional `(width, height)` screenshot bounds check (`0 <= x < width`, `0 <= y < height`).
    pub bounds: Option<(i32, i32)>,
}

impl Default for BatchLimits {
    fn default() -> Self {
        Self {
            max_steps: 64,
            max_events: 1024,
            max_wait_ms: EventPlanner::MAX_WAIT_MS,
            bounds: None,
        }
    }
}

/// One planned command inside an [`ActionBatchPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedStep {
    pub index: usize,
    pub command: PlanCommand,
    pub events: Vec<OsEvent>,
    pub held_after: HeldState,
}

/// Pre-validated, ready-to-dispatch multi-step OS event batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionBatchPlan {
    pub steps: Vec<PlannedStep>,
    pub total_events: usize,
    pub initial_held: HeldState,
    pub final_held: HeldState,
}

impl ActionBatchPlan {
    /// Returns a flat slice-ordered list of references to all OS events in the batch.
    pub fn all_events(&self) -> Vec<&OsEvent> {
        self.steps
            .iter()
            .flat_map(|step| step.events.iter())
            .collect()
    }

    /// Human-readable descriptions for every event in the batch.
    pub fn describe_lines(&self) -> Vec<String> {
        self.all_events()
            .into_iter()
            .map(OsEvent::describe)
            .collect()
    }
}

/// Outcome of a single step during batch execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum StepOutcome {
    Completed {
        events_dispatched: usize,
    },
    Failed {
        events_dispatched: usize,
        reason: String,
    },
    Skipped,
}

/// Per-step receipt entry inside a [`BatchExecutionReceipt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepReceipt {
    pub step_index: usize,
    pub verb: String,
    pub outcome: StepOutcome,
}

/// Partial or complete execution receipt produced by [`EventPlanner::execute_batch_with`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchExecutionReceipt {
    pub step_receipts: Vec<StepReceipt>,
    pub completed_steps: usize,
    pub total_steps: usize,
    pub events_dispatched: usize,
    pub total_events: usize,
    pub aborted_at_step: Option<usize>,
    pub abort_reason: Option<String>,
    /// Cleanup events generated (and dispatched best-effort) to release any held
    /// keys/buttons after an abort.
    pub cleanup_events: Vec<OsEvent>,
    /// Names of held inputs released on abort (matching `HeldState::names`).
    pub released_names: Vec<String>,
}

impl BatchExecutionReceipt {
    /// Returns `true` when every step in the batch completed without aborting.
    pub fn is_complete(&self) -> bool {
        self.aborted_at_step.is_none() && self.completed_steps == self.total_steps
    }

    /// Returns `true` when the batch aborted after completing at least one step or event.
    pub fn is_partial(&self) -> bool {
        self.aborted_at_step.is_some() && (self.completed_steps > 0 || self.events_dispatched > 0)
    }
}

/// Stateless planner translating Freefall commands into deterministic OS event streams.
pub struct EventPlanner;

impl EventPlanner {
    pub const SCROLL_PX_PER_LINE: i32 = 40;
    /// `CGEventKeyboardSetUnicodeString` accepts up to 20 UTF-16 code units per event.
    pub const TYPE_CHUNK_UTF16: usize = 20;
    pub const DRAG_STEPS: usize = 8;
    pub const DRAG_PRE_SLEEP_MS: u32 = 50;
    pub const DRAG_STEP_SLEEP_MS: u32 = 12;
    pub const MAX_WAIT_MS: u32 = 10_000;

    /// Translates one command into OS events. Mutates `held` for hold/release commands.
    pub fn plan(
        cmd: &PlanCommand,
        mapping: Option<&dyn PointMapper>,
        held: &mut HeldState,
    ) -> Result<Vec<OsEvent>, PlanError> {
        let f = held.flags();
        let to_global = |x: i32, y: i32| -> Result<(f64, f64), PlanError> {
            let m = mapping.ok_or(PlanError::NoMapping)?;
            Ok(m.to_global(f64::from(x), f64::from(y)))
        };

        match cmd {
            PlanCommand::Move { x, y } => {
                let (gx, gy) = to_global(*x, *y)?;
                if let Some(b) = held.button {
                    Ok(vec![OsEvent::mouse_drag(gx, gy, b, f)])
                } else {
                    Ok(vec![OsEvent::mouse_move(gx, gy, f)])
                }
            }
            PlanCommand::Click {
                x,
                y,
                button,
                count,
            } => {
                let (gx, gy) = to_global(*x, *y)?;
                let mut evs = Vec::with_capacity(1 + (*count as usize) * 2);
                evs.push(OsEvent::mouse_move(gx, gy, f));
                for n in 1..=*count {
                    evs.push(OsEvent::mouse_down(Some(gx), Some(gy), *button, n, f));
                    evs.push(OsEvent::mouse_up(Some(gx), Some(gy), *button, n, f));
                }
                Ok(evs)
            }
            PlanCommand::Double { x, y } => Self::plan(
                &PlanCommand::Click {
                    x: *x,
                    y: *y,
                    button: MouseButton::Left,
                    count: 2,
                },
                mapping,
                held,
            ),
            PlanCommand::Drag { x1, y1, x2, y2 } => {
                let (ax, ay) = to_global(*x1, *y1)?;
                let (bx, by) = to_global(*x2, *y2)?;
                let mut evs = Vec::with_capacity(4 + Self::DRAG_STEPS * 2);
                evs.push(OsEvent::mouse_move(ax, ay, f));
                evs.push(OsEvent::mouse_down(
                    Some(ax),
                    Some(ay),
                    MouseButton::Left,
                    1,
                    f,
                ));
                evs.push(OsEvent::sleep(Self::DRAG_PRE_SLEEP_MS));
                for i in 1..=Self::DRAG_STEPS {
                    let t = i as f64 / Self::DRAG_STEPS as f64;
                    evs.push(OsEvent::mouse_drag(
                        ax + (bx - ax) * t,
                        ay + (by - ay) * t,
                        MouseButton::Left,
                        f,
                    ));
                    evs.push(OsEvent::sleep(Self::DRAG_STEP_SLEEP_MS));
                }
                evs.push(OsEvent::mouse_up(
                    Some(bx),
                    Some(by),
                    MouseButton::Left,
                    1,
                    f,
                ));
                Ok(evs)
            }
            PlanCommand::Scroll { x, y, dx, dy } => {
                let (gx, gy) = to_global(*x, *y)?;
                let lines = |d: i32| -> i32 {
                    if d == 0 {
                        return 0;
                    }
                    let l = -((f64::from(d) / f64::from(Self::SCROLL_PX_PER_LINE)).round() as i32);
                    if l != 0 {
                        l
                    } else if d > 0 {
                        -1
                    } else {
                        1
                    }
                };
                Ok(vec![
                    OsEvent::mouse_move(gx, gy, f),
                    OsEvent::scroll(gx, gy, lines(*dx), lines(*dy), f),
                ])
            }
            PlanCommand::Type { text } => {
                let mut evs = Vec::new();
                let mut chunk = String::new();
                let mut units = 0usize;
                for ch in text.chars() {
                    let u = ch.len_utf16();
                    if units + u > Self::TYPE_CHUNK_UTF16 && !chunk.is_empty() {
                        evs.push(OsEvent::unicode(std::mem::take(&mut chunk), f));
                        units = 0;
                    }
                    chunk.push(ch);
                    units += u;
                }
                if !chunk.is_empty() {
                    evs.push(OsEvent::unicode(chunk, f));
                }
                Ok(evs)
            }
            PlanCommand::Press { keys } => {
                let mods: Vec<&str> = keys
                    .iter()
                    .map(String::as_str)
                    .filter(|k| is_modifier(k))
                    .collect();
                let mains: Vec<&str> = keys
                    .iter()
                    .map(String::as_str)
                    .filter(|k| !is_modifier(k))
                    .collect();
                let all = f | modifier_flags(mods.iter().copied());
                let mut evs = Vec::with_capacity(mods.len() * 2 + mains.len() * 2);
                let mut acc = f;
                for m in &mods {
                    acc |= modifier_flag(m).unwrap_or(0);
                    evs.push(OsEvent::key_down(*m, acc));
                }
                for k in &mains {
                    evs.push(OsEvent::key_down(*k, all));
                    evs.push(OsEvent::key_up(*k, all));
                }
                for m in mods.iter().rev() {
                    acc &= (!modifier_flag(m).unwrap_or(0)) | f;
                    evs.push(OsEvent::key_up(*m, acc));
                }
                Ok(evs)
            }
            PlanCommand::HoldMouse { button } => {
                if held.button.is_some() {
                    return Ok(Vec::new());
                }
                held.button = Some(*button);
                Ok(vec![OsEvent::mouse_down(None, None, *button, 1, f)])
            }
            PlanCommand::ReleaseMouse => {
                let Some(b) = held.button.take() else {
                    return Ok(Vec::new());
                };
                Ok(vec![OsEvent::mouse_up(None, None, b, 1, f)])
            }
            PlanCommand::Hold { key } => {
                if held.keys.iter().any(|k| k == key) {
                    return Ok(Vec::new());
                }
                held.keys.push(key.clone());
                Ok(vec![OsEvent::key_down(key.clone(), held.flags())])
            }
            PlanCommand::Release { key } => {
                if key == "all" {
                    return Ok(Self::release_all(held, None));
                }
                let Some(pos) = held.keys.iter().position(|k| k == key) else {
                    return Ok(Vec::new());
                };
                held.keys.remove(pos);
                Ok(vec![OsEvent::key_up(key.clone(), held.flags())])
            }
            PlanCommand::Wait { ms } => Ok(vec![OsEvent::sleep(*ms)]),
            // Non-OS-input commands (speech, notes, tasks, AX actions, workspace, clipboard, overlay).
            PlanCommand::Inspect { .. }
            | PlanCommand::Say { .. }
            | PlanCommand::Done { .. }
            | PlanCommand::Note { .. }
            | PlanCommand::TaskAdd { .. }
            | PlanCommand::TaskActivate { .. }
            | PlanCommand::TaskDone { .. }
            | PlanCommand::PressElement { .. }
            | PlanCommand::TypeElement { .. }
            | PlanCommand::FocusElement { .. }
            | PlanCommand::Open { .. }
            | PlanCommand::CopyRegion { .. }
            | PlanCommand::PointAt { .. }
            | PlanCommand::PointElement { .. }
            | PlanCommand::Draw { .. }
            | PlanCommand::ClearInk => Ok(Vec::new()),
        }
    }

    /// Releases everything currently held: mouse button first, then keys in
    /// reverse press order.
    ///
    /// When `at` is `Some((x, y))` (global points where the button went down),
    /// the pointer is dragged back to `at` before releasing, because a button
    /// activates where it is released. Without `at`, the button goes up at the
    /// current cursor position with zero flags.
    pub fn release_all(held: &mut HeldState, at: Option<(f64, f64)>) -> Vec<OsEvent> {
        let mut evs = Vec::new();
        if let Some(button) = held.button.take() {
            if let Some((x, y)) = at {
                let flags = held.flags();
                evs.push(OsEvent::mouse_drag(x, y, button, flags));
                evs.push(OsEvent::mouse_up(Some(x), Some(y), button, 1, flags));
            } else {
                evs.push(OsEvent::mouse_up(None, None, button, 1, 0));
            }
        }
        while let Some(key) = held.keys.pop() {
            evs.push(OsEvent::key_up(key, held.flags()));
        }
        evs
    }

    /// Pre-commit validation for a multi-step command batch.
    ///
    /// Collects all structural, key, bounds, and mapping errors without
    /// mutating any state.
    pub fn validate_batch(
        commands: &[PlanCommand],
        mapping: Option<&dyn PointMapper>,
        limits: &BatchLimits,
    ) -> Result<(), Vec<PlanError>> {
        let mut errors = Vec::new();
        if commands.is_empty() {
            errors.push(PlanError::EmptyBatch);
            return Err(errors);
        }
        if commands.len() > limits.max_steps {
            errors.push(PlanError::StepLimitExceeded {
                steps: commands.len(),
                max_steps: limits.max_steps,
            });
        }

        let check_bounds = |errors: &mut Vec<PlanError>, step: usize, x: i32, y: i32| {
            if let Some((w, h)) = limits.bounds
                && (x < 0 || x >= w || y < 0 || y >= h)
            {
                errors.push(PlanError::CoordinateOutOfBounds {
                    step,
                    x,
                    y,
                    width: w,
                    height: h,
                });
            }
        };

        let mut reported_no_mapping = false;
        for (step, cmd) in commands.iter().enumerate() {
            if cmd.requires_mapping() && mapping.is_none() && !reported_no_mapping {
                errors.push(PlanError::NoMapping);
                reported_no_mapping = true;
            }
            match cmd {
                PlanCommand::Move { x, y } | PlanCommand::Double { x, y } => {
                    check_bounds(&mut errors, step, *x, *y);
                }
                PlanCommand::Click { x, y, count, .. } => {
                    check_bounds(&mut errors, step, *x, *y);
                    if !(1..=3).contains(count) {
                        errors.push(PlanError::InvalidClickCount {
                            step,
                            count: *count,
                        });
                    }
                }
                PlanCommand::Drag { x1, y1, x2, y2 } => {
                    check_bounds(&mut errors, step, *x1, *y1);
                    check_bounds(&mut errors, step, *x2, *y2);
                }
                PlanCommand::Scroll { x, y, .. } => {
                    check_bounds(&mut errors, step, *x, *y);
                }
                PlanCommand::Type { text } => {
                    if text.is_empty() {
                        errors.push(PlanError::EmptyTypeText { step });
                    }
                }
                PlanCommand::Press { keys } => {
                    if keys.is_empty() {
                        errors.push(PlanError::EmptyPressCombo { step });
                    }
                    for k in keys {
                        if key_code(k).is_none() {
                            errors.push(PlanError::UnknownKey {
                                step,
                                key: k.clone(),
                            });
                        }
                    }
                }
                PlanCommand::Hold { key } => {
                    if key_code(key).is_none() {
                        errors.push(PlanError::UnknownKey {
                            step,
                            key: key.clone(),
                        });
                    }
                }
                PlanCommand::Release { key } => {
                    if key != "all" && key_code(key).is_none() {
                        errors.push(PlanError::UnknownKey {
                            step,
                            key: key.clone(),
                        });
                    }
                }
                PlanCommand::Wait { ms } if *ms > limits.max_wait_ms => {
                    errors.push(PlanError::InvalidWaitMs {
                        step,
                        ms: *ms,
                        max_ms: limits.max_wait_ms,
                    });
                }
                _ => {}
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Transactionally validates and plans a multi-step batch of commands.
    ///
    /// `held` is only mutated if pre-commit validation and all planning steps
    /// succeed within `limits`.
    pub fn plan_batch(
        commands: &[PlanCommand],
        mapping: Option<&dyn PointMapper>,
        held: &mut HeldState,
        limits: &BatchLimits,
    ) -> Result<ActionBatchPlan, Vec<PlanError>> {
        Self::validate_batch(commands, mapping, limits)?;

        let initial_held = held.clone();
        let mut working_held = held.clone();
        let mut steps = Vec::with_capacity(commands.len());
        let mut total_events = 0usize;

        for (index, cmd) in commands.iter().enumerate() {
            let events = Self::plan(cmd, mapping, &mut working_held).map_err(|err| vec![err])?;
            total_events += events.len();
            if total_events > limits.max_events {
                return Err(vec![PlanError::EventLimitExceeded {
                    events: total_events,
                    max_events: limits.max_events,
                }]);
            }
            steps.push(PlannedStep {
                index,
                command: cmd.clone(),
                events,
                held_after: working_held.clone(),
            });
        }

        // Commit held state only after the full batch succeeded.
        *held = working_held.clone();

        Ok(ActionBatchPlan {
            steps,
            total_events,
            initial_held,
            final_held: working_held,
        })
    }

    /// Executes a pre-validated [`ActionBatchPlan`] through `dispatch`,
    /// returning a [`BatchExecutionReceipt`].
    ///
    /// If `dispatch` returns `Err(reason)` on any event, execution halts
    /// immediately, all remaining steps are marked [`StepOutcome::Skipped`],
    /// and any inputs currently held at the failure point are released via
    /// [`EventPlanner::release_all`] (dispatched best-effort).
    pub fn execute_batch_with<F>(
        plan: &ActionBatchPlan,
        release_at: Option<(f64, f64)>,
        mut dispatch: F,
    ) -> BatchExecutionReceipt
    where
        F: FnMut(&OsEvent) -> Result<(), String>,
    {
        let mut step_receipts = Vec::with_capacity(plan.steps.len());
        let mut completed_steps = 0usize;
        let mut events_dispatched = 0usize;
        let mut aborted_at_step = None;
        let mut abort_reason = None;
        let mut live_held = plan.initial_held.clone();
        let mut cleanup_events = Vec::new();
        let mut released_names = Vec::new();

        for (idx, step) in plan.steps.iter().enumerate() {
            if aborted_at_step.is_some() {
                step_receipts.push(StepReceipt {
                    step_index: step.index,
                    verb: step.command.verb().to_owned(),
                    outcome: StepOutcome::Skipped,
                });
                continue;
            }

            let mut step_dispatched = 0usize;
            let mut failed_reason = None;
            for ev in &step.events {
                match dispatch(ev) {
                    Ok(()) => {
                        step_dispatched += 1;
                        events_dispatched += 1;
                    }
                    Err(reason) => {
                        failed_reason = Some(reason);
                        break;
                    }
                }
            }

            if let Some(reason) = failed_reason {
                aborted_at_step = Some(idx);
                abort_reason = Some(reason.clone());
                step_receipts.push(StepReceipt {
                    step_index: step.index,
                    verb: step.command.verb().to_owned(),
                    outcome: StepOutcome::Failed {
                        events_dispatched: step_dispatched,
                        reason,
                    },
                });
                if !live_held.is_empty() {
                    released_names = live_held.names();
                    cleanup_events = Self::release_all(&mut live_held, release_at);
                    for ev in &cleanup_events {
                        let _ = dispatch(ev);
                    }
                }
            } else {
                live_held = step.held_after.clone();
                completed_steps += 1;
                step_receipts.push(StepReceipt {
                    step_index: step.index,
                    verb: step.command.verb().to_owned(),
                    outcome: StepOutcome::Completed {
                        events_dispatched: step_dispatched,
                    },
                });
            }
        }

        BatchExecutionReceipt {
            step_receipts,
            completed_steps,
            total_steps: plan.steps.len(),
            events_dispatched,
            total_events: plan.total_events,
            aborted_at_step,
            abort_reason,
            cleanup_events,
            released_names,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_mapping(w: i32, h: i32) -> ScreenMapping {
        ScreenMapping::new(w, h, 0.0, 0.0, f64::from(w), f64::from(h))
    }

    #[test]
    fn plan_click_double_and_no_mapping() {
        let mut held = HeldState::new();
        let m = unit_mapping(1512, 982);

        let evs = EventPlanner::plan(
            &PlanCommand::Click {
                x: 10,
                y: 20,
                button: MouseButton::Left,
                count: 1,
            },
            Some(&m),
            &mut held,
        )
        .unwrap();
        let kinds: Vec<_> = evs.iter().map(|e| e.kind).collect();
        assert_eq!(
            kinds,
            vec![
                OsEventKind::MouseMove,
                OsEventKind::MouseDown,
                OsEventKind::MouseUp
            ]
        );
        assert_eq!(evs[1].x, Some(10.5));
        assert_eq!(evs[1].y, Some(20.5));

        let dbl =
            EventPlanner::plan(&PlanCommand::Double { x: 10, y: 20 }, Some(&m), &mut held).unwrap();
        let states: Vec<_> = dbl
            .iter()
            .filter(|e| e.kind == OsEventKind::MouseDown)
            .map(|e| e.click_state)
            .collect();
        assert_eq!(states, vec![1, 2]);
        assert_eq!(dbl[3].describe(), "mouse_down(10.5,20.5) left n=2");

        let err = EventPlanner::plan(&PlanCommand::Move { x: 1, y: 1 }, None, &mut held);
        assert_eq!(err, Err(PlanError::NoMapping));
    }

    #[test]
    fn plan_press_with_held_modifier() {
        let mut held = HeldState::new();
        EventPlanner::plan(
            &PlanCommand::Hold {
                key: "shift".into(),
            },
            None,
            &mut held,
        )
        .unwrap();
        assert_eq!(held.flags(), 0x0002_0000);

        let evs = EventPlanner::plan(
            &PlanCommand::Press {
                keys: vec!["cmd".into(), "t".into()],
            },
            None,
            &mut held,
        )
        .unwrap();
        let desc: Vec<_> = evs.iter().map(OsEvent::describe).collect();
        assert_eq!(
            desc,
            vec![
                "key_down(cmd=0x37) flags=0x120000",
                "key_down(t=0x11) flags=0x120000",
                "key_up(t=0x11) flags=0x120000",
                "key_up(cmd=0x37) flags=0x20000",
            ]
        );
    }

    #[test]
    fn hold_mouse_makes_move_a_drag_and_release_all_clears_state() {
        let mut held = HeldState::new();
        let m = unit_mapping(100, 100);

        let down = EventPlanner::plan(
            &PlanCommand::HoldMouse {
                button: MouseButton::Left,
            },
            Some(&m),
            &mut held,
        )
        .unwrap();
        assert_eq!(down.len(), 1);
        assert_eq!(down[0].describe(), "mouse_down(cursor) left");

        // Holding mouse again is a no-op.
        assert!(
            EventPlanner::plan(
                &PlanCommand::HoldMouse {
                    button: MouseButton::Right,
                },
                Some(&m),
                &mut held,
            )
            .unwrap()
            .is_empty()
        );

        let mv =
            EventPlanner::plan(&PlanCommand::Move { x: 50, y: 50 }, Some(&m), &mut held).unwrap();
        assert_eq!(mv[0].kind, OsEventKind::MouseDrag);

        EventPlanner::plan(&PlanCommand::Hold { key: "cmd".into() }, None, &mut held).unwrap();
        assert_eq!(held.names(), vec!["cmd", "mouse_left"]);

        let rel = EventPlanner::release_all(&mut held, None);
        let kinds: Vec<_> = rel.iter().map(|e| e.kind).collect();
        assert_eq!(kinds, vec![OsEventKind::MouseUp, OsEventKind::KeyUp]);
        assert!(held.is_empty());
    }

    #[test]
    fn release_all_at_press_point_drags_back_then_releases() {
        let mut held = HeldState {
            keys: vec!["shift".into()],
            button: Some(MouseButton::Left),
        };
        let rel = EventPlanner::release_all(&mut held, Some((10.0, 72.0)));
        let kinds: Vec<_> = rel.iter().map(|e| e.kind).collect();
        assert_eq!(
            kinds,
            vec![
                OsEventKind::MouseDrag,
                OsEventKind::MouseUp,
                OsEventKind::KeyUp
            ]
        );
        assert_eq!(rel[0].x, Some(10.0));
        assert_eq!(rel[0].y, Some(72.0));
        assert_eq!(rel[0].flags, 0x0002_0000);
        assert_eq!(rel[1].x, Some(10.0));
        assert_eq!(rel[1].y, Some(72.0));
        assert_eq!(rel[2].flags, 0);
        assert!(held.is_empty());
    }

    #[test]
    fn type_chunks_at_20_utf16_units_without_splitting_emoji() {
        let mut held = HeldState::new();
        let text = "a".repeat(45);
        let evs = EventPlanner::plan(&PlanCommand::Type { text }, None, &mut held).unwrap();
        let lens: Vec<_> = evs
            .iter()
            .map(|e| e.text.as_deref().unwrap().len())
            .collect();
        assert_eq!(lens, vec![20, 20, 5]);

        // Emoji are 2 UTF-16 code units each; 11 emoji = 22 units -> [20, 2].
        let emoji = "\u{1F600}".repeat(11);
        let evs = EventPlanner::plan(&PlanCommand::Type { text: emoji }, None, &mut held).unwrap();
        let utf16_lens: Vec<_> = evs
            .iter()
            .map(|e| e.text.as_deref().unwrap().encode_utf16().count())
            .collect();
        assert_eq!(utf16_lens, vec![20, 2]);
    }

    #[test]
    fn scroll_direction_and_minimum_step() {
        let mut held = HeldState::new();
        let m = unit_mapping(100, 100);

        let evs = EventPlanner::plan(
            &PlanCommand::Scroll {
                x: 5,
                y: 5,
                dx: 0,
                dy: 120,
            },
            Some(&m),
            &mut held,
        )
        .unwrap();
        assert_eq!(evs[1].dy, -3);
        assert_eq!(evs[1].describe(), "scroll(5.5,5.5 dx=0 dy=-3)");

        let small = EventPlanner::plan(
            &PlanCommand::Scroll {
                x: 5,
                y: 5,
                dx: 5,
                dy: -5,
            },
            Some(&m),
            &mut held,
        )
        .unwrap();
        assert_eq!(small[1].dx, -1);
        assert_eq!(small[1].dy, 1);
    }

    #[test]
    fn drag_interpolates_eight_steps_with_sleeps() {
        let mut held = HeldState::new();
        let m = unit_mapping(100, 100);
        let evs = EventPlanner::plan(
            &PlanCommand::Drag {
                x1: 0,
                y1: 0,
                x2: 80,
                y2: 40,
            },
            Some(&m),
            &mut held,
        )
        .unwrap();
        // move + down + sleep(50) + 8*(drag + sleep(12)) + up = 20 events
        assert_eq!(evs.len(), 20);
        assert_eq!(evs[0].kind, OsEventKind::MouseMove);
        assert_eq!(evs[1].kind, OsEventKind::MouseDown);
        assert_eq!(evs[2].ms, 50);
        assert_eq!(evs[19].kind, OsEventKind::MouseUp);
        assert_eq!(evs[19].x, Some(80.5));
        assert_eq!(evs[19].y, Some(40.5));
    }

    #[test]
    fn release_all_command_and_non_os_commands() {
        let mut held = HeldState {
            keys: vec!["shift".into(), "cmd".into()],
            button: Some(MouseButton::Right),
        };
        let evs = EventPlanner::plan(&PlanCommand::Release { key: "all".into() }, None, &mut held)
            .unwrap();
        assert_eq!(evs.len(), 3);
        assert!(held.is_empty());

        for cmd in [
            PlanCommand::Say { text: "hi".into() },
            PlanCommand::Done { text: "ok".into() },
            PlanCommand::PressElement { n: 3 },
            PlanCommand::Open {
                target: "Safari".into(),
            },
            PlanCommand::CopyRegion {
                x: 0,
                y: 0,
                w: 10,
                h: 10,
            },
            PlanCommand::PointAt {
                x: 1,
                y: 2,
                label: "here".into(),
            },
            PlanCommand::ClearInk,
        ] {
            assert!(
                EventPlanner::plan(&cmd, None, &mut held)
                    .unwrap()
                    .is_empty()
            );
        }
    }

    #[test]
    fn batch_pre_commit_validation_rejects_invalid_without_mutating_held() {
        let m = unit_mapping(100, 100);
        let mut held = HeldState::new();
        let limits = BatchLimits {
            bounds: Some((100, 100)),
            ..BatchLimits::default()
        };
        let batch = vec![
            PlanCommand::Hold {
                key: "shift".into(),
            },
            PlanCommand::Click {
                x: 150,
                y: 10,
                button: MouseButton::Left,
                count: 4,
            },
            PlanCommand::Press {
                keys: vec!["not_a_key".into()],
            },
            PlanCommand::Wait { ms: 20_000 },
        ];

        let errs = EventPlanner::plan_batch(&batch, Some(&m), &mut held, &limits).unwrap_err();
        assert!(held.is_empty(), "held state must remain untouched on error");
        assert!(errs.contains(&PlanError::CoordinateOutOfBounds {
            step: 1,
            x: 150,
            y: 10,
            width: 100,
            height: 100,
        }));
        assert!(errs.contains(&PlanError::InvalidClickCount { step: 1, count: 4 }));
        assert!(errs.contains(&PlanError::UnknownKey {
            step: 2,
            key: "not_a_key".into(),
        }));
        assert!(errs.contains(&PlanError::InvalidWaitMs {
            step: 3,
            ms: 20_000,
            max_ms: EventPlanner::MAX_WAIT_MS,
        }));
    }

    #[test]
    fn batch_execution_receipt_handles_partial_failure_and_cleanup() {
        let m = unit_mapping(200, 200);
        let mut held = HeldState::new();
        let batch = vec![
            PlanCommand::Hold {
                key: "shift".into(),
            },
            PlanCommand::Click {
                x: 10,
                y: 20,
                button: MouseButton::Left,
                count: 1,
            },
            PlanCommand::Wait { ms: 50 },
        ];
        let plan =
            EventPlanner::plan_batch(&batch, Some(&m), &mut held, &BatchLimits::default()).unwrap();
        assert_eq!(plan.steps.len(), 3);
        assert_eq!(plan.total_events, 5); // key_down + move + down + up + sleep

        // Fail on the 3rd dispatched event (MouseDown inside step 1).
        let mut seen = Vec::new();
        let mut call = 0usize;
        let receipt = EventPlanner::execute_batch_with(&plan, None, |ev| {
            call += 1;
            if call == 3 {
                return Err("synthetic inject failure".into());
            }
            seen.push(ev.clone());
            Ok(())
        });

        assert!(!receipt.is_complete());
        assert!(receipt.is_partial());
        assert_eq!(receipt.completed_steps, 1);
        assert_eq!(receipt.total_steps, 3);
        assert_eq!(receipt.events_dispatched, 2);
        assert_eq!(receipt.aborted_at_step, Some(1));
        assert_eq!(
            receipt.abort_reason.as_deref(),
            Some("synthetic inject failure")
        );
        assert_eq!(receipt.released_names, vec!["shift"]);
        assert_eq!(receipt.cleanup_events.len(), 1);
        assert_eq!(receipt.cleanup_events[0].kind, OsEventKind::KeyUp);
        assert_eq!(
            receipt.step_receipts[0].outcome,
            StepOutcome::Completed {
                events_dispatched: 1
            }
        );
        assert_eq!(
            receipt.step_receipts[1].outcome,
            StepOutcome::Failed {
                events_dispatched: 1,
                reason: "synthetic inject failure".into(),
            }
        );
        assert_eq!(receipt.step_receipts[2].outcome, StepOutcome::Skipped);
        // Cleanup key_up was also dispatched best-effort.
        assert_eq!(seen.last().unwrap().kind, OsEventKind::KeyUp);
    }

    #[test]
    fn batch_execution_receipt_complete_run() {
        let m = unit_mapping(200, 200);
        let mut held = HeldState::new();
        let batch = vec![
            PlanCommand::Move { x: 10, y: 10 },
            PlanCommand::Type {
                text: "hello".into(),
            },
        ];
        let plan =
            EventPlanner::plan_batch(&batch, Some(&m), &mut held, &BatchLimits::default()).unwrap();
        let receipt = EventPlanner::execute_batch_with(&plan, None, |_| Ok(()));
        assert!(receipt.is_complete());
        assert!(!receipt.is_partial());
        assert_eq!(receipt.completed_steps, 2);
        assert_eq!(receipt.events_dispatched, 2);
        assert!(receipt.cleanup_events.is_empty());
        assert!(receipt.released_names.is_empty());
    }
}
