//! Bounded `ActionBlock` (1–3 steps) and `workflow_v1` (1–12 steps with up to 3 checkpoints)
//! validation, window-continuity scoping, and deterministic execution state machine.
//!
//! Security & reliability invariants:
//! - Every elementary step is individually validated before admission (finite normalized
//!   coordinates `[0.0, 1.0]`, non-zero bounded scroll delta, bounded wait/text/chord budgets).
//! - `workflow_v1` requires at least one non-wait input step, strictly increasing 1-based
//!   checkpoint indices strictly before the final step (at most 3 checkpoints + 1 final image),
//!   and executes within a fixed 12-second wall-clock deadline pinned to one foreground window
//!   (plus same-PID popups owned by that window).
//! - Zero `unsafe`, zero external runtime crates beyond `serde`.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::authority::{StrikeError, SurfaceBindingRef};
use crate::region_guard::{PolicyWindow, ScreenRect, prohibited_identity_char};
use crate::types::MouseButton;

/// Maximum elementary steps in a legacy or timed [`ActionBlock`].
pub const ACTION_BLOCK_MAX_STEPS: usize = 3;
/// Maximum step expiry (ms) in a timed [`ActionBlock`].
pub const ACTION_BLOCK_MAX_EXPIRY_MS: u64 = 12_000;

/// Maximum elementary steps in a [`WorkflowV1`] batch.
pub const MAX_WORKFLOW_STEPS: usize = 12;
/// Maximum total JPEG images returned by one workflow (up to 3 checkpoints + 1 final image).
pub const MAX_WORKFLOW_IMAGES: usize = 4;
/// Maximum intermediate checkpoint screenshots per workflow.
pub const MAX_WORKFLOW_CHECKPOINTS: usize = MAX_WORKFLOW_IMAGES - 1;
/// Hard per-image JPEG byte ceiling (`768 KiB`) for workflow captures.
pub const MAX_WORKFLOW_JPEG_BYTES: usize = 786_432;
/// Hard per-step wait ceiling (`1_000 ms`).
pub const MAX_WORKFLOW_WAIT_MS: u64 = 1_000;
/// Hard cumulative wait ceiling across all workflow steps (`2_000 ms`).
pub const MAX_WORKFLOW_TOTAL_WAIT_MS: u64 = 2_000;
/// Hard cumulative Unicode scalar budget across all `type_text` steps in one workflow.
pub const MAX_WORKFLOW_TEXT_SCALARS: usize = 256;
/// Maximum simultaneous keys in one `press_key` chord.
pub const MAX_WORKFLOW_CHORD_KEYS: usize = 8;
/// Maximum click multiplicity for a workflow click step.
pub const MAX_WORKFLOW_CLICK_COUNT: u8 = 3;
/// Hard wall-clock deadline for one workflow batch (`12 s`).
pub const WORKFLOW_DEADLINE: Duration = Duration::from_secs(12);
/// Inclusive bounds for elementary scroll wheel deltas.
pub const MIN_SCROLL_DELTA: i32 = -20;
pub const MAX_SCROLL_DELTA: i32 = 20;

/// Normalized `[0.0, 1.0]` point inside the observed desktop or viewport coordinate space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NormPoint {
    pub x: f64,
    pub y: f64,
}

impl NormPoint {
    /// Validates that both axes are finite and within `[0.0, 1.0]`.
    pub fn validate(self, field: &str) -> Result<(), StrikeError> {
        if !self.x.is_finite()
            || !self.y.is_finite()
            || !(0.0..=1.0).contains(&self.x)
            || !(0.0..=1.0).contains(&self.y)
        {
            return Err(StrikeError::ValidationFailed {
                field: field.into(),
                reason: "normalized coordinates must be finite numbers within [0.0, 1.0]".into(),
            });
        }
        Ok(())
    }

    /// Resolves this normalized point into physical pixel coordinates inside `bounds`.
    pub fn to_pixels(self, bounds: ScreenRect) -> Result<(i32, i32), StrikeError> {
        self.validate("point")?;
        if !bounds.is_valid() {
            return Err(StrikeError::InvalidTarget {
                target_kind: "bounds".into(),
                reason: "observation bounds are invalid".into(),
            });
        }
        let max_x = f64::from(bounds.width.saturating_sub(1));
        let max_y = f64::from(bounds.height.saturating_sub(1));
        let px = bounds.x.saturating_add((self.x * max_x).round() as i32);
        let py = bounds.y.saturating_add((self.y * max_y).round() as i32);
        Ok((px, py))
    }
}

/// Target selector accepted by pointer steps in single actions, `ActionBlock`, and `workflow_v1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ActionTarget {
    /// Normalized desktop/view point (`[0.0, 1.0]`).
    Point(NormPoint),
    /// Semantic grounding query (resolved by UIA/OCR/VLM grounder).
    Query(String),
    /// Explicit UIA node ID from a correlated pixel-free `desktop_observe` read.
    Node(u64),
}

impl ActionTarget {
    /// Validates target invariants before admission.
    pub fn validate(&self, field: &str) -> Result<(), StrikeError> {
        match self {
            Self::Point(p) => p.validate(field),
            Self::Query(q) => {
                let trimmed = q.trim();
                if trimmed.is_empty()
                    || trimmed.chars().count() > 256
                    || q.chars().any(prohibited_identity_char)
                {
                    return Err(StrikeError::ValidationFailed {
                        field: field.into(),
                        reason: "query must be 1..=256 non-control characters".into(),
                    });
                }
                Ok(())
            }
            Self::Node(_) => Ok(()),
        }
    }

    /// Returns the referenced UIA node ID if this target is [`ActionTarget::Node`].
    pub const fn node_id(&self) -> Option<u64> {
        match self {
            Self::Node(id) => Some(*id),
            _ => None,
        }
    }

    /// Returns `true` when this target is an explicit normalized point.
    pub const fn is_point(&self) -> bool {
        matches!(self, Self::Point(_))
    }
}

/// Serde adapter for [`MouseButton`] accepting case-insensitive `"left"|"right"|"middle"`
/// and emitting canonical lowercase MCP strings.
pub mod serde_mouse_button {
    use super::MouseButton;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        button: &MouseButton,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let s = match button {
            MouseButton::Left => "left",
            MouseButton::Right => "right",
            MouseButton::Middle => "middle",
        };
        serializer.serialize_str(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<MouseButton, D::Error> {
        let raw = String::deserialize(deserializer)?;
        match raw.trim().to_ascii_lowercase().as_str() {
            "left" => Ok(MouseButton::Left),
            "right" => Ok(MouseButton::Right),
            "middle" => Ok(MouseButton::Middle),
            other => Err(serde::de::Error::custom(format!(
                "invalid mouse button '{other}'; expected left, right, or middle"
            ))),
        }
    }
}

fn default_mouse_button() -> MouseButton {
    MouseButton::Left
}

fn default_click_count() -> u8 {
    1
}

/// One elementary desktop actuation or pacing step inside [`ActionBlock`] or [`WorkflowV1`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ElementaryStep {
    Move {
        target: ActionTarget,
    },
    Click {
        target: ActionTarget,
        #[serde(default = "default_mouse_button", with = "serde_mouse_button")]
        button: MouseButton,
        #[serde(default = "default_click_count")]
        count: u8,
    },
    Scroll {
        target: ActionTarget,
        delta: i32,
    },
    TypeText {
        text: String,
    },
    PressKey {
        chord: Vec<String>,
    },
    Wait {
        ms: u64,
    },
}

impl ElementaryStep {
    /// Returns `true` if this step emits OS input (as opposed to pure pacing `Wait`).
    pub const fn is_actuating(&self) -> bool {
        !matches!(self, Self::Wait { .. })
    }

    /// Returns any UIA node ID referenced by this step.
    pub const fn node_id(&self) -> Option<u64> {
        match self {
            Self::Move { target } | Self::Click { target, .. } | Self::Scroll { target, .. } => {
                target.node_id()
            }
            Self::TypeText { .. } | Self::PressKey { .. } | Self::Wait { .. } => None,
        }
    }

    /// Validates per-step bounds for both `ActionBlock` and `workflow_v1`.
    pub fn validate(&self, step_idx: usize, workflow_strict: bool) -> Result<(), StrikeError> {
        let prefix = format!("steps[{step_idx}]");
        match self {
            Self::Move { target } => target.validate(&format!("{prefix}.move.target")),
            Self::Click { target, count, .. } => {
                target.validate(&format!("{prefix}.click.target"))?;
                let max_count = if workflow_strict {
                    MAX_WORKFLOW_CLICK_COUNT
                } else {
                    u8::MAX
                };
                if *count == 0 || *count > max_count {
                    return Err(StrikeError::ValidationFailed {
                        field: format!("{prefix}.click.count"),
                        reason: format!("click count must be in 1..={max_count}"),
                    });
                }
                Ok(())
            }
            Self::Scroll { target, delta } => {
                target.validate(&format!("{prefix}.scroll.target"))?;
                if *delta == 0 || !(MIN_SCROLL_DELTA..=MAX_SCROLL_DELTA).contains(delta) {
                    return Err(StrikeError::ValidationFailed {
                        field: format!("{prefix}.scroll.delta"),
                        reason: format!(
                            "scroll delta must be non-zero and in {MIN_SCROLL_DELTA}..={MAX_SCROLL_DELTA}"
                        ),
                    });
                }
                Ok(())
            }
            Self::TypeText { text } => {
                if text.is_empty() {
                    return Err(StrikeError::ValidationFailed {
                        field: format!("{prefix}.type_text.text"),
                        reason: "type_text must be non-empty".into(),
                    });
                }
                if text.contains('\0') {
                    return Err(StrikeError::ValidationFailed {
                        field: format!("{prefix}.type_text.text"),
                        reason: "type_text cannot contain NUL characters".into(),
                    });
                }
                if workflow_strict && text.chars().count() > MAX_WORKFLOW_TEXT_SCALARS {
                    return Err(StrikeError::ValidationFailed {
                        field: format!("{prefix}.type_text.text"),
                        reason: format!(
                            "type_text exceeds workflow limit of {MAX_WORKFLOW_TEXT_SCALARS} characters"
                        ),
                    });
                }
                Ok(())
            }
            Self::PressKey { chord } => {
                if chord.is_empty() {
                    return Err(StrikeError::ValidationFailed {
                        field: format!("{prefix}.press_key.chord"),
                        reason: "press_key chord requires at least one key".into(),
                    });
                }
                if workflow_strict && chord.len() > MAX_WORKFLOW_CHORD_KEYS {
                    return Err(StrikeError::ValidationFailed {
                        field: format!("{prefix}.press_key.chord"),
                        reason: format!(
                            "press_key chord exceeds workflow limit of {MAX_WORKFLOW_CHORD_KEYS} keys"
                        ),
                    });
                }
                for key in chord {
                    if key.trim().is_empty() || key.chars().any(prohibited_identity_char) {
                        return Err(StrikeError::ValidationFailed {
                            field: format!("{prefix}.press_key.chord"),
                            reason:
                                "press_key chord entries must be non-blank without control chars"
                                    .into(),
                        });
                    }
                }
                Ok(())
            }
            Self::Wait { ms } => {
                if workflow_strict && *ms > MAX_WORKFLOW_WAIT_MS {
                    return Err(StrikeError::ValidationFailed {
                        field: format!("{prefix}.wait.ms"),
                        reason: format!("workflow wait step must be <= {MAX_WORKFLOW_WAIT_MS} ms"),
                    });
                }
                if *ms > ACTION_BLOCK_MAX_EXPIRY_MS {
                    return Err(StrikeError::ValidationFailed {
                        field: format!("{prefix}.wait.ms"),
                        reason: format!("wait step must be <= {ACTION_BLOCK_MAX_EXPIRY_MS} ms"),
                    });
                }
                Ok(())
            }
        }
    }
}

/// Optional monotonic execution window `[offset_ms, expiry_ms)` relative to block start.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepTiming {
    #[serde(default)]
    pub offset_ms: u64,
    pub expiry_ms: u64,
}

/// Bounded 1–3 step desktop [`ActionBlock`] (immediate array or timed schedule).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum ActionBlock {
    Immediate(Vec<ElementaryStep>),
    Timed {
        steps: Vec<ElementaryStep>,
        timing: Vec<StepTiming>,
    },
}

impl ActionBlock {
    /// Returns the slice of elementary steps in this block.
    pub fn steps(&self) -> &[ElementaryStep] {
        match self {
            Self::Immediate(steps) | Self::Timed { steps, .. } => steps,
        }
    }

    /// Returns the optional timing schedule for timed blocks.
    pub fn timing(&self) -> Option<&[StepTiming]> {
        match self {
            Self::Immediate(_) => None,
            Self::Timed { timing, .. } => Some(timing),
        }
    }

    /// Returns `true` when at least one step emits OS input.
    pub fn is_actuating(&self) -> bool {
        self.steps().iter().any(ElementaryStep::is_actuating)
    }

    /// Validates step count (`1..=3`), per-step fields, and monotonic timing windows.
    pub fn validate(&self) -> Result<(), StrikeError> {
        let steps = self.steps();
        if steps.is_empty() || steps.len() > ACTION_BLOCK_MAX_STEPS {
            return Err(StrikeError::ValidationFailed {
                field: "block.steps".into(),
                reason: format!("action block requires 1..={ACTION_BLOCK_MAX_STEPS} steps"),
            });
        }
        for (idx, step) in steps.iter().enumerate() {
            step.validate(idx, false)?;
        }
        if let Some(timing) = self.timing() {
            if timing.len() != steps.len() {
                return Err(StrikeError::ValidationFailed {
                    field: "block.timing".into(),
                    reason: "timing array length must match steps length".into(),
                });
            }
            let mut prev_offset = 0u64;
            for (idx, window) in timing.iter().enumerate() {
                if idx > 0 && window.offset_ms < prev_offset {
                    return Err(StrikeError::ValidationFailed {
                        field: format!("block.timing[{idx}].offset_ms"),
                        reason: "timing offsets must be non-decreasing".into(),
                    });
                }
                if window.expiry_ms == 0
                    || window.expiry_ms > ACTION_BLOCK_MAX_EXPIRY_MS
                    || window.offset_ms >= window.expiry_ms
                {
                    return Err(StrikeError::ValidationFailed {
                        field: format!("block.timing[{idx}].expiry_ms"),
                        reason: format!(
                            "expiry_ms must satisfy offset_ms < expiry_ms <= {ACTION_BLOCK_MAX_EXPIRY_MS}"
                        ),
                    });
                }
                prev_offset = window.offset_ms;
            }
        }
        Ok(())
    }
}

/// Guarded 1–12 step desktop workflow with up to 3 intermediate checkpoint screenshots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowV1 {
    pub steps: Vec<ElementaryStep>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checkpoints: Vec<u8>,
}

impl WorkflowV1 {
    /// Validates every `workflow_v1` invariant:
    /// - `1..=12` steps with at least one actuating (non-`Wait`) step
    /// - Cumulative wait budget `<= 2_000 ms`, per-step wait `<= 1_000 ms`
    /// - Cumulative typed text scalars `<= 256`
    /// - Up to `3` strictly increasing 1-based checkpoint indices in `1..=(steps.len() - 1)`
    pub fn validate(&self) -> Result<(), StrikeError> {
        if self.steps.is_empty() || self.steps.len() > MAX_WORKFLOW_STEPS {
            return Err(StrikeError::ValidationFailed {
                field: "workflow.steps".into(),
                reason: format!("workflow_v1 requires 1..={MAX_WORKFLOW_STEPS} steps"),
            });
        }
        let mut has_input = false;
        let mut total_wait_ms = 0u64;
        let mut total_text_scalars = 0usize;
        for (idx, step) in self.steps.iter().enumerate() {
            step.validate(idx, true)?;
            if step.is_actuating() {
                has_input = true;
            }
            match step {
                ElementaryStep::Wait { ms } => {
                    total_wait_ms = total_wait_ms.saturating_add(*ms);
                    if total_wait_ms > MAX_WORKFLOW_TOTAL_WAIT_MS {
                        return Err(StrikeError::ValidationFailed {
                            field: "workflow.steps".into(),
                            reason: format!(
                                "workflow total wait exceeds {MAX_WORKFLOW_TOTAL_WAIT_MS} ms"
                            ),
                        });
                    }
                }
                ElementaryStep::TypeText { text } => {
                    total_text_scalars = total_text_scalars.saturating_add(text.chars().count());
                    if total_text_scalars > MAX_WORKFLOW_TEXT_SCALARS {
                        return Err(StrikeError::ValidationFailed {
                            field: "workflow.steps".into(),
                            reason: format!(
                                "workflow total typed text exceeds {MAX_WORKFLOW_TEXT_SCALARS} characters"
                            ),
                        });
                    }
                }
                _ => {}
            }
        }
        if !has_input {
            return Err(StrikeError::ValidationFailed {
                field: "workflow.steps".into(),
                reason: "workflow_v1 must include at least one non-wait input step".into(),
            });
        }
        if self.checkpoints.len() > MAX_WORKFLOW_CHECKPOINTS {
            return Err(StrikeError::ValidationFailed {
                field: "workflow.checkpoints".into(),
                reason: format!(
                    "workflow_v1 supports at most {MAX_WORKFLOW_CHECKPOINTS} checkpoints"
                ),
            });
        }
        let max_checkpoint = self.steps.len().saturating_sub(1);
        let mut prev = 0u8;
        for (idx, &cp) in self.checkpoints.iter().enumerate() {
            if cp == 0 || usize::from(cp) > max_checkpoint {
                return Err(StrikeError::ValidationFailed {
                    field: format!("workflow.checkpoints[{idx}]"),
                    reason: format!(
                        "checkpoint must be a 1-based step index strictly before final step (1..={max_checkpoint})"
                    ),
                });
            }
            if cp <= prev {
                return Err(StrikeError::ValidationFailed {
                    field: format!("workflow.checkpoints[{idx}]"),
                    reason: "checkpoints must be strictly increasing and unique".into(),
                });
            }
            prev = cp;
        }
        Ok(())
    }

    /// Returns `true` if 1-based step ordinal `ordinal` triggers a checkpoint capture.
    pub fn is_checkpoint(&self, ordinal_1based: u8) -> bool {
        self.checkpoints.contains(&ordinal_1based)
    }

    /// Iterates over every UIA node ID referenced in this workflow.
    pub fn node_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.steps.iter().filter_map(ElementaryStep::node_id)
    }
}

/// Foreground window and display continuity scope pinned across a [`WorkflowV1`] run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkflowScope {
    pub deadline: Instant,
    pub binding: SurfaceBindingRef,
    pub topology_revision: u64,
    pub layout_revision: u64,
    pub window: PolicyWindow,
    pub bounds: ScreenRect,
}

impl WorkflowScope {
    /// Creates a scope anchored at `now + WORKFLOW_DEADLINE`.
    pub fn new(
        now: Instant,
        binding: SurfaceBindingRef,
        topology_revision: u64,
        layout_revision: u64,
        window: PolicyWindow,
        bounds: ScreenRect,
    ) -> Self {
        Self {
            deadline: now + WORKFLOW_DEADLINE,
            binding,
            topology_revision,
            layout_revision,
            window,
            bounds,
        }
    }

    /// Returns `true` if `next` is a popup/dialog owned by the same process (or same app
    /// when PID is unavailable) as the pinned foreground window.
    pub fn owns_popup(&self, next: &PolicyWindow) -> bool {
        if next.id.trim().is_empty() || next.id == self.window.id {
            return false;
        }
        match (self.window.process_id, next.process_id) {
            (Some(owner_pid), Some(next_pid)) => owner_pid != 0 && owner_pid == next_pid,
            (None, None) => {
                self.window
                    .app
                    .as_deref()
                    .is_some_and(|a| !a.trim().is_empty())
                    && self.window.app == next.app
            }
            _ => false,
        }
    }

    /// Checks whether `current` stays within this workflow's pinned window or an owned popup.
    pub fn permits_window(&self, current: &PolicyWindow) -> bool {
        current == &self.window || self.owns_popup(current)
    }

    /// Returns `true` when the workflow deadline has elapsed at `now`.
    pub fn is_expired(&self, now: Instant) -> bool {
        now >= self.deadline
    }
}

/// Captured intermediate checkpoint JPEG emitted during a [`WorkflowV1`] run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointFrame {
    /// 1-based step ordinal at which this checkpoint was captured.
    pub step: u8,
    pub observation_id: u64,
    pub width: u32,
    pub height: u32,
    pub jpeg_bytes: Vec<u8>,
}

/// Structured outcome of executing an [`ActionBlock`] or [`WorkflowV1`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum BatchOutcome {
    Planned {
        planned_steps: usize,
    },
    Completed {
        completed_steps: usize,
        planned_steps: usize,
    },
    Aborted {
        completed_steps: usize,
        planned_steps: usize,
        reason: String,
    },
}

/// Full execution result produced by [`execute_workflow`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkflowExecutionResult {
    pub outcome: BatchOutcome,
    pub checkpoints: Vec<CheckpointFrame>,
}

/// Executes a validated [`WorkflowV1`] sequentially against `run_step` and `capture_checkpoint`,
/// enforcing the 12-second [`WorkflowScope`] deadline, `MAX_WORKFLOW_JPEG_BYTES` cap, and
/// immediate tail abort on any step failure.
pub fn execute_workflow<S, C>(
    workflow: &WorkflowV1,
    scope: &WorkflowScope,
    dry_run: bool,
    mut now_fn: impl FnMut() -> Instant,
    mut run_step: S,
    mut capture_checkpoint: C,
) -> Result<WorkflowExecutionResult, StrikeError>
where
    S: FnMut(u8, &ElementaryStep) -> Result<(), StrikeError>,
    C: FnMut(u8) -> Result<CheckpointFrame, StrikeError>,
{
    workflow.validate()?;
    let planned_steps = workflow.steps.len();
    if dry_run {
        return Ok(WorkflowExecutionResult {
            outcome: BatchOutcome::Planned { planned_steps },
            checkpoints: Vec::new(),
        });
    }

    let mut completed_steps = 0usize;
    let mut checkpoints = Vec::with_capacity(workflow.checkpoints.len());

    for (idx, step) in workflow.steps.iter().enumerate() {
        let ordinal = (idx + 1) as u8;
        if scope.is_expired(now_fn()) {
            return Ok(WorkflowExecutionResult {
                outcome: BatchOutcome::Aborted {
                    completed_steps,
                    planned_steps,
                    reason: "workflow_deadline_exceeded".into(),
                },
                checkpoints,
            });
        }
        if let Err(err) = run_step(ordinal, step) {
            return Ok(WorkflowExecutionResult {
                outcome: BatchOutcome::Aborted {
                    completed_steps,
                    planned_steps,
                    reason: err.to_string(),
                },
                checkpoints,
            });
        }
        completed_steps += 1;

        if workflow.is_checkpoint(ordinal) && !scope.is_expired(now_fn()) {
            match capture_checkpoint(ordinal) {
                Ok(frame) if frame.jpeg_bytes.len() <= MAX_WORKFLOW_JPEG_BYTES => {
                    checkpoints.push(CheckpointFrame {
                        step: ordinal,
                        ..frame
                    });
                }
                Ok(_) => {
                    // Oversize checkpoint JPEG is dropped cleanly rather than failing an already-landed step.
                }
                Err(_) => {
                    // Missing intermediate checkpoint never rewinds an executed step.
                }
            }
        }
    }

    Ok(WorkflowExecutionResult {
        outcome: BatchOutcome::Completed {
            completed_steps,
            planned_steps,
        },
        checkpoints,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pt(x: f64, y: f64) -> ActionTarget {
        ActionTarget::Point(NormPoint { x, y })
    }

    fn test_scope(now: Instant) -> WorkflowScope {
        WorkflowScope::new(
            now,
            SurfaceBindingRef {
                surface_id: 1,
                binding_generation: 1,
            },
            1,
            1,
            PolicyWindow {
                id: "0x100".into(),
                app: Some("notepad.exe".into()),
                process_id: Some(4242),
                creation_time_100ns: Some(12345),
            },
            ScreenRect {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            },
        )
    }

    #[test]
    fn workflow_v1_validates_12_steps_and_3_checkpoints() {
        let mut steps = Vec::new();
        for i in 0..12 {
            if i % 4 == 3 {
                steps.push(ElementaryStep::Wait { ms: 250 });
            } else {
                steps.push(ElementaryStep::Click {
                    target: pt(0.5, 0.5),
                    button: MouseButton::Left,
                    count: 1,
                });
            }
        }
        let wf = WorkflowV1 {
            steps,
            checkpoints: vec![3, 7, 11],
        };
        assert!(wf.validate().is_ok());

        // 13 steps rejected.
        let mut too_many = wf.clone();
        too_many.steps.push(ElementaryStep::Wait { ms: 10 });
        assert!(too_many.validate().is_err());

        // 4 checkpoints rejected.
        let mut too_many_cp = wf.clone();
        too_many_cp.checkpoints = vec![2, 4, 6, 8];
        assert!(too_many_cp.validate().is_err());

        // Checkpoint on last step (12) rejected.
        let mut final_cp = wf.clone();
        final_cp.checkpoints = vec![12];
        assert!(final_cp.validate().is_err());

        // Non-increasing checkpoints rejected.
        let mut unordered_cp = wf.clone();
        unordered_cp.checkpoints = vec![5, 5];
        assert!(unordered_cp.validate().is_err());

        // Wait-only workflow rejected.
        let wait_only = WorkflowV1 {
            steps: vec![ElementaryStep::Wait { ms: 100 }],
            checkpoints: vec![],
        };
        assert!(wait_only.validate().is_err());
    }

    #[test]
    fn workflow_v1_enforces_wait_text_chord_and_scroll_budgets() {
        // Total wait > 2000ms rejected.
        let wf_wait = WorkflowV1 {
            steps: vec![
                ElementaryStep::PressKey {
                    chord: vec!["Enter".into()],
                },
                ElementaryStep::Wait { ms: 1000 },
                ElementaryStep::Wait { ms: 1000 },
                ElementaryStep::Wait { ms: 1 },
            ],
            checkpoints: vec![],
        };
        assert!(wf_wait.validate().is_err());

        // Total typed scalars > 256 rejected.
        let wf_text = WorkflowV1 {
            steps: vec![
                ElementaryStep::TypeText {
                    text: "a".repeat(200),
                },
                ElementaryStep::TypeText {
                    text: "b".repeat(57),
                },
            ],
            checkpoints: vec![],
        };
        assert!(wf_text.validate().is_err());

        // Chord > 8 keys rejected.
        let wf_chord = WorkflowV1 {
            steps: vec![ElementaryStep::PressKey {
                chord: (0..9).map(|i| format!("F{i}")).collect(),
            }],
            checkpoints: vec![],
        };
        assert!(wf_chord.validate().is_err());

        // Scroll delta == 0 or out of -20..=20 rejected.
        let wf_scroll = WorkflowV1 {
            steps: vec![ElementaryStep::Scroll {
                target: pt(0.5, 0.5),
                delta: 0,
            }],
            checkpoints: vec![],
        };
        assert!(wf_scroll.validate().is_err());
    }

    #[test]
    fn action_block_validates_immediate_and_timed_windows() {
        let block = ActionBlock::Timed {
            steps: vec![
                ElementaryStep::Move {
                    target: pt(0.2, 0.2),
                },
                ElementaryStep::Click {
                    target: pt(0.2, 0.2),
                    button: MouseButton::Left,
                    count: 1,
                },
            ],
            timing: vec![
                StepTiming {
                    offset_ms: 0,
                    expiry_ms: 500,
                },
                StepTiming {
                    offset_ms: 100,
                    expiry_ms: 1000,
                },
            ],
        };
        assert!(block.validate().is_ok());
        assert!(block.is_actuating());

        // Decreasing offset rejected.
        let bad_order = ActionBlock::Timed {
            steps: block.steps().to_vec(),
            timing: vec![
                StepTiming {
                    offset_ms: 200,
                    expiry_ms: 500,
                },
                StepTiming {
                    offset_ms: 100,
                    expiry_ms: 1000,
                },
            ],
        };
        assert!(bad_order.validate().is_err());

        // > 3 steps rejected.
        let too_big = ActionBlock::Immediate(vec![ElementaryStep::Wait { ms: 10 }; 4]);
        assert!(too_big.validate().is_err());
    }

    #[test]
    fn workflow_executor_captures_3_checkpoints_and_handles_abort_and_deadline() {
        let t0 = Instant::now();
        let scope = test_scope(t0);

        let wf = WorkflowV1 {
            steps: (0..6)
                .map(|_| ElementaryStep::PressKey {
                    chord: vec!["Down".into()],
                })
                .collect(),
            checkpoints: vec![1, 3, 5],
        };

        let mut executed = Vec::new();
        let res = execute_workflow(
            &wf,
            &scope,
            false,
            || t0 + Duration::from_millis(50),
            |ord, _| {
                executed.push(ord);
                Ok(())
            },
            |ord| {
                Ok(CheckpointFrame {
                    step: ord,
                    observation_id: 100 + u64::from(ord),
                    width: 640,
                    height: 360,
                    jpeg_bytes: vec![0xFF, 0xD8, 0xFF, 0xD9],
                })
            },
        )
        .unwrap();

        assert_eq!(executed, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(
            res.outcome,
            BatchOutcome::Completed {
                completed_steps: 6,
                planned_steps: 6,
            }
        );
        assert_eq!(res.checkpoints.len(), 3);
        assert_eq!(
            res.checkpoints.iter().map(|c| c.step).collect::<Vec<_>>(),
            vec![1, 3, 5]
        );

        // Abort on step 4 preserves earlier checkpoints and does not run steps 5..6.
        let aborted = execute_workflow(
            &wf,
            &scope,
            false,
            || t0 + Duration::from_millis(10),
            |ord, _| {
                if ord == 4 {
                    Err(StrikeError::PolicyRefused {
                        category: "region".into(),
                        reason: "blocked region".into(),
                    })
                } else {
                    Ok(())
                }
            },
            |ord| {
                Ok(CheckpointFrame {
                    step: ord,
                    observation_id: u64::from(ord),
                    width: 320,
                    height: 180,
                    jpeg_bytes: vec![0xFF, 0xD8, 0xFF, 0xD9],
                })
            },
        )
        .unwrap();
        assert!(matches!(
            aborted.outcome,
            BatchOutcome::Aborted {
                completed_steps: 3,
                planned_steps: 6,
                ..
            }
        ));
        assert_eq!(aborted.checkpoints.len(), 2);

        // Same-PID popup ownership check.
        let popup = PolicyWindow {
            id: "0x200".into(),
            app: Some("notepad.exe".into()),
            process_id: Some(4242),
            creation_time_100ns: Some(12345),
        };
        let foreign = PolicyWindow {
            id: "0x300".into(),
            app: Some("other.exe".into()),
            process_id: Some(9999),
            creation_time_100ns: Some(12345),
        };
        assert!(scope.owns_popup(&popup));
        assert!(!scope.owns_popup(&foreign));
    }

    #[test]
    fn workflow_executor_stops_on_12s_deadline_and_dry_run_plans_only() {
        let t0 = Instant::now();
        let scope = test_scope(t0);
        let wf = WorkflowV1 {
            steps: vec![
                ElementaryStep::PressKey {
                    chord: vec!["Tab".into()],
                },
                ElementaryStep::PressKey {
                    chord: vec!["Enter".into()],
                },
            ],
            checkpoints: vec![1],
        };

        // Dry-run emits Planned with 0 executed steps.
        let mut ran = 0usize;
        let dry = execute_workflow(
            &wf,
            &scope,
            true,
            || t0,
            |_, _| {
                ran += 1;
                Ok(())
            },
            |_| unreachable!(),
        )
        .unwrap();
        assert_eq!(ran, 0);
        assert_eq!(dry.outcome, BatchOutcome::Planned { planned_steps: 2 });

        // Exceeding 12 s deadline before step 2 aborts cleanly after step 1.
        let mut ticks = 0u64;
        let expired = execute_workflow(
            &wf,
            &scope,
            false,
            || {
                ticks += 1;
                if ticks <= 2 {
                    t0 + Duration::from_secs(1)
                } else {
                    t0 + Duration::from_secs(13)
                }
            },
            |_, _| Ok(()),
            |ord| {
                Ok(CheckpointFrame {
                    step: ord,
                    observation_id: 50,
                    width: 640,
                    height: 360,
                    jpeg_bytes: vec![0xFF, 0xD8, 0xFF, 0xD9],
                })
            },
        )
        .unwrap();
        assert_eq!(
            expired.outcome,
            BatchOutcome::Aborted {
                completed_steps: 1,
                planned_steps: 2,
                reason: "workflow_deadline_exceeded".into(),
            }
        );
    }
}
