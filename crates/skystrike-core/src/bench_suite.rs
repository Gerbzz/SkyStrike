//! Deterministic grounding accuracy harness, non-destructive live GUI landing probe,
//! empty-delta-resistant stream liveness tracker, and zero-PII call/motion fluidity traces.
//!
//! Components:
//! - [`GroundingBench`]: Inscribed-circle grounding accuracy harness reporting per-case
//!   pixel errors, `p50`/`p95` latencies (client & server), zoom-pass counts, and strict
//!   vs prediction-only accuracy.
//! - [`LiveGui20Probe`]: Non-destructive 20-step probe across 5 screen quadrants
//!   (`inspect` -> `move` -> `circle` -> `clear`) asserting `<= 1.0 px` pointer landing
//!   and monotonic `scene_revision` with zero clicks, typing, or app launches.
//! - [`StreamLivenessProbe`]: Empty-delta-resistant time-to-first-token (`TTFT`) and
//!   model progress/stall/recovery probe.
//! - [`CallTrace`] & [`MotionTrace`]: Scoped, zero-PII fluidity telemetry recording
//!   only protocol structure, timings, drift peaks, and per-process hashed opaque IDs —
//!   never prompts, images, credentials, or raw model text.
//!
//! Pure Rust, zero `unsafe`, zero external runtime dependencies beyond `skystrike-core`.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{BuildHasher, RandomState};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::hold::{
    CleanupStatus, ControlTimelineEvent, HeldInputState, TAKEOVER_RELINQUISH_BUDGET,
};
use crate::ledger::json_codec::to_canonical_json_string;
use crate::mcp_server::workflow::NormPoint;
use crate::region_guard::ScreenRect;

/// Default maximum Euclidean pointer landing error (`1.0 px`) for [`LiveGui20Probe`].
pub const DEFAULT_MAX_LANDING_ERROR_PX: f64 = 1.0;
/// Default HUD highlight circle radius (`12.0 px`) for [`LiveGui20Probe`].
pub const DEFAULT_CIRCLE_RADIUS_PX: f64 = 12.0;

// ============================================================================
// Shared Errors, Statuses & Statistics
// ============================================================================

/// Errors produced by benchmark validation or report serialization.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BenchError {
    #[error("invalid benchmark configuration: {0}")]
    InvalidConfig(String),
    #[error("report serialization failed: {0}")]
    Serialization(String),
}

/// Outcome status of one benchmark sample or probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchStatus {
    Passed,
    Failed,
    Unavailable,
    Skipped,
}

/// Categorized failure cause for benchmark attempts without leaking provider text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchFailureCategory {
    Configuration,
    Transport,
    Protocol,
    NoProgress,
    Deadline,
    Cancelled,
}

/// Computes exact nearest-rank `(p50, p95)` over finite values.
///
/// Nearest-rank always returns an observed sample value without synthetic interpolation.
pub fn nearest_rank_percentiles(values: &[f64]) -> (Option<f64>, Option<f64>) {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return (None, None);
    }
    finite.sort_by(f64::total_cmp);
    let rank = |p: usize| {
        let idx = (finite.len() * p).div_ceil(100).saturating_sub(1);
        finite.get(idx).copied()
    };
    (rank(50), rank(95))
}

/// Computes Euclidean pixel distance between two normalized `[0.0, 1.0]` points inside `bounds`.
pub fn pixel_distance(bounds: ScreenRect, actual: NormPoint, expected: NormPoint) -> f64 {
    let dx = (actual.x - expected.x) * f64::from(bounds.width.saturating_sub(1));
    let dy = (actual.y - expected.y) * f64::from(bounds.height.saturating_sub(1));
    dx.hypot(dy)
}

#[inline]
fn duration_ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

// ============================================================================
// 1. GroundingBench (Inscribed-Circle Accuracy + p50/p95 Report)
// ============================================================================

/// Ground-truth visual grounding target scored by inscribed-circle tolerance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroundingCase {
    pub id: String,
    pub query: String,
    pub expected: NormPoint,
    pub tolerance_px: f64,
}

impl GroundingCase {
    /// Constructs a [`GroundingCase`] whose tolerance is the inscribed circle radius
    /// (`min(target.width, target.height) / 2.0`) centered on `target_rect` inside `frame_bounds`.
    ///
    /// Scoring the inscribed circle keeps accuracy strictly independent of any model's
    /// coordinate convention or aspect-ratio rounding.
    pub fn from_inscribed_rect(
        id: impl Into<String>,
        query: impl Into<String>,
        target_rect: ScreenRect,
        frame_bounds: ScreenRect,
    ) -> Result<Self, BenchError> {
        if !frame_bounds.is_valid()
            || frame_bounds.width < 2
            || frame_bounds.height < 2
            || !target_rect.is_valid()
        {
            return Err(BenchError::InvalidConfig(
                "frame_bounds (>= 2x2) and target_rect must be valid".into(),
            ));
        }
        let cx = f64::from(target_rect.x - frame_bounds.x) + f64::from(target_rect.width - 1) * 0.5;
        let cy =
            f64::from(target_rect.y - frame_bounds.y) + f64::from(target_rect.height - 1) * 0.5;
        let nx = cx / f64::from(frame_bounds.width - 1);
        let ny = cy / f64::from(frame_bounds.height - 1);
        let radius_px = f64::from(target_rect.width.min(target_rect.height)) * 0.5;
        let case = Self {
            id: id.into(),
            query: query.into(),
            expected: NormPoint { x: nx, y: ny },
            tolerance_px: radius_px,
        };
        case.validate()?;
        Ok(case)
    }

    /// Validates that `id`, `query`, `expected`, and `tolerance_px` are well-formed.
    pub fn validate(&self) -> Result<(), BenchError> {
        if self.id.trim().is_empty() || self.query.trim().is_empty() {
            return Err(BenchError::InvalidConfig(
                "grounding case id and query must be non-empty".into(),
            ));
        }
        if !self.expected.x.is_finite()
            || !self.expected.y.is_finite()
            || !(0.0..=1.0).contains(&self.expected.x)
            || !(0.0..=1.0).contains(&self.expected.y)
        {
            return Err(BenchError::InvalidConfig(format!(
                "grounding case '{}' has out-of-range expected point",
                self.id
            )));
        }
        if !self.tolerance_px.is_finite() || self.tolerance_px < 0.0 {
            return Err(BenchError::InvalidConfig(format!(
                "grounding case '{}' has invalid tolerance_px",
                self.id
            )));
        }
        Ok(())
    }
}

/// Raw result returned by a grounding model/pipeline under evaluation.
#[derive(Clone, Debug, PartialEq)]
pub enum GroundingPrediction {
    /// Model returned a candidate coordinate.
    Point {
        point: NormPoint,
        latency_ms: f64,
        server_latency_ms: Option<f64>,
        used_zoom_pass: bool,
    },
    /// Model explicitly reported `TargetNotFound` (counts as a scorable miss).
    Miss {
        latency_ms: f64,
        server_latency_ms: Option<f64>,
    },
    /// Transport, deadline, or protocol failure (counts as failed attempt, not a prediction).
    Error {
        category: BenchFailureCategory,
        attempt_ms: f64,
    },
    /// Grounder was skipped (e.g., direct motor without visual grounding).
    Skipped { reason: String },
}

/// Scored outcome of a single [`GroundingCase`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroundingCaseResult {
    pub case_id: String,
    pub query: String,
    pub profile: String,
    pub status: BenchStatus,
    pub expected: NormPoint,
    pub predicted: Option<NormPoint>,
    pub tolerance_px: f64,
    pub error_px: Option<f64>,
    pub latency_ms: Option<f64>,
    pub server_latency_ms: Option<f64>,
    pub used_zoom_pass: bool,
    pub reason: Option<String>,
}

/// Aggregated grounding benchmark report with inscribed-circle accuracy and `p50`/`p95` timings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroundingReport {
    pub suite: String,
    pub profile: String,
    pub width: u32,
    pub height: u32,
    pub attempts: usize,
    /// Number of scorable predictions (point hits/misses + explicit `TargetNotFound`).
    pub predictions: usize,
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
    pub zoom_passes: usize,
    /// `passed / predictions` (includes explicit misses, excludes transport errors).
    pub accuracy: Option<f64>,
    /// `passed / (attempts - skipped)` (counts transport/protocol errors as misses for model selection).
    pub strict_accuracy: Option<f64>,
    pub mean_error_px: Option<f64>,
    pub max_error_px: Option<f64>,
    pub p50_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub max_ms: Option<f64>,
    pub server_p50_ms: Option<f64>,
    pub server_p95_ms: Option<f64>,
    pub cases: Vec<GroundingCaseResult>,
}

impl GroundingReport {
    /// Encodes the full report into canonical JSON via `skystrike-core`'s zero-dep codec.
    pub fn to_json_string(&self) -> Result<String, BenchError> {
        to_canonical_json_string(self).map_err(|e| BenchError::Serialization(e.to_string()))
    }

    /// Encodes each scored case as one JSONL line for archival or diffing.
    pub fn to_jsonl_cases(&self) -> Result<String, BenchError> {
        let mut out = String::new();
        for case in &self.cases {
            let line = to_canonical_json_string(case)
                .map_err(|e| BenchError::Serialization(e.to_string()))?;
            out.push_str(&line);
            out.push('\n');
        }
        Ok(out)
    }
}

/// Deterministic inscribed-circle grounding benchmark runner.
#[derive(Clone, Debug)]
pub struct GroundingBench {
    suite: String,
    profile: String,
    bounds: ScreenRect,
}

impl GroundingBench {
    /// Creates a new [`GroundingBench`] bound to a specific capture viewport size.
    pub fn new(
        suite: impl Into<String>,
        profile: impl Into<String>,
        bounds: ScreenRect,
    ) -> Result<Self, BenchError> {
        let suite = suite.into();
        let profile = profile.into();
        if suite.trim().is_empty() || profile.trim().is_empty() {
            return Err(BenchError::InvalidConfig(
                "suite and profile labels must be non-empty".into(),
            ));
        }
        if !bounds.is_valid() || bounds.width < 2 || bounds.height < 2 {
            return Err(BenchError::InvalidConfig(
                "grounding viewport must be at least 2x2 pixels".into(),
            ));
        }
        Ok(Self {
            suite,
            profile,
            bounds,
        })
    }

    /// Generates 3 deterministic synthetic calibration markers across upper-left, center,
    /// and lower-right regions with an inscribed radius scaled to `bounds`.
    pub fn calibration_cases(bounds: ScreenRect) -> Result<Vec<GroundingCase>, BenchError> {
        if !bounds.is_valid() || bounds.width < 2 || bounds.height < 2 {
            return Err(BenchError::InvalidConfig(
                "calibration bounds must be at least 2x2 pixels".into(),
            ));
        }
        let radius = f64::from((bounds.width.min(bounds.height) / 24).clamp(1, 16));
        let coords = [
            ("cal-1", 0.25, 0.20),
            ("cal-2", 0.50, 0.50),
            ("cal-3", 0.75, 0.80),
        ];
        Ok(coords
            .into_iter()
            .map(|(id, x, y)| GroundingCase {
                id: id.into(),
                query: "Center of the bright magenta square with a black border".into(),
                expected: NormPoint { x, y },
                tolerance_px: radius,
            })
            .collect())
    }

    /// Evaluates `cases` through `solver`, scoring every valid prediction against its
    /// inscribed circle (`error_px <= tolerance_px`) and aggregating `p50`/`p95` latencies.
    pub fn evaluate<F>(
        &self,
        cases: &[GroundingCase],
        mut solver: F,
    ) -> Result<GroundingReport, BenchError>
    where
        F: FnMut(&GroundingCase) -> GroundingPrediction,
    {
        if cases.is_empty() {
            return Err(BenchError::InvalidConfig(
                "at least one grounding case is required".into(),
            ));
        }
        let mut seen_ids = BTreeSet::new();
        for case in cases {
            case.validate()?;
            if !seen_ids.insert(case.id.as_str()) {
                return Err(BenchError::InvalidConfig(format!(
                    "duplicate grounding case id '{}'",
                    case.id
                )));
            }
        }

        let mut results = Vec::with_capacity(cases.len());
        let mut passed_latencies = Vec::new();
        let mut server_latencies = Vec::new();
        let mut errors_px = Vec::new();
        let mut predictions = 0usize;
        let mut passed = 0usize;
        let mut failed = 0usize;
        let mut skipped = 0usize;
        let mut zoom_passes = 0usize;

        for case in cases {
            let outcome = solver(case);
            match outcome {
                GroundingPrediction::Point {
                    point,
                    latency_ms,
                    server_latency_ms,
                    used_zoom_pass,
                } => {
                    let valid_point = point.x.is_finite()
                        && point.y.is_finite()
                        && (0.0..=1.0).contains(&point.x)
                        && (0.0..=1.0).contains(&point.y);
                    let valid_latency = latency_ms.is_finite() && latency_ms >= 0.0;
                    if !valid_point || !valid_latency {
                        failed += 1;
                        results.push(GroundingCaseResult {
                            case_id: case.id.clone(),
                            query: case.query.clone(),
                            profile: self.profile.clone(),
                            status: BenchStatus::Failed,
                            expected: case.expected,
                            predicted: None,
                            tolerance_px: case.tolerance_px,
                            error_px: None,
                            latency_ms: None,
                            server_latency_ms: None,
                            used_zoom_pass,
                            reason: Some("protocol: out-of-range point or invalid latency".into()),
                        });
                        continue;
                    }
                    predictions += 1;
                    if used_zoom_pass {
                        zoom_passes += 1;
                    }
                    let err_px = pixel_distance(self.bounds, point, case.expected);
                    errors_px.push(err_px);
                    let hit = err_px <= case.tolerance_px;
                    let status = if hit {
                        passed += 1;
                        passed_latencies.push(latency_ms);
                        if let Some(srv) = server_latency_ms.filter(|v| v.is_finite() && *v >= 0.0)
                        {
                            server_latencies.push(srv);
                        }
                        BenchStatus::Passed
                    } else {
                        failed += 1;
                        BenchStatus::Failed
                    };
                    results.push(GroundingCaseResult {
                        case_id: case.id.clone(),
                        query: case.query.clone(),
                        profile: self.profile.clone(),
                        status,
                        expected: case.expected,
                        predicted: Some(point),
                        tolerance_px: case.tolerance_px,
                        error_px: Some(err_px),
                        latency_ms: Some(latency_ms),
                        server_latency_ms: server_latency_ms.filter(|v| v.is_finite() && *v >= 0.0),
                        used_zoom_pass,
                        reason: (!hit).then(|| {
                            format!(
                                "outside inscribed circle ({err_px:.2} px > {:.2} px)",
                                case.tolerance_px
                            )
                        }),
                    });
                }
                GroundingPrediction::Miss {
                    latency_ms,
                    server_latency_ms,
                } => {
                    predictions += 1;
                    failed += 1;
                    results.push(GroundingCaseResult {
                        case_id: case.id.clone(),
                        query: case.query.clone(),
                        profile: self.profile.clone(),
                        status: BenchStatus::Failed,
                        expected: case.expected,
                        predicted: None,
                        tolerance_px: case.tolerance_px,
                        error_px: None,
                        latency_ms: latency_ms.is_finite().then_some(latency_ms.max(0.0)),
                        server_latency_ms: server_latency_ms.filter(|v| v.is_finite() && *v >= 0.0),
                        used_zoom_pass: false,
                        reason: Some("target_not_found".into()),
                    });
                }
                GroundingPrediction::Error {
                    category,
                    attempt_ms,
                } => {
                    failed += 1;
                    results.push(GroundingCaseResult {
                        case_id: case.id.clone(),
                        query: case.query.clone(),
                        profile: self.profile.clone(),
                        status: BenchStatus::Failed,
                        expected: case.expected,
                        predicted: None,
                        tolerance_px: case.tolerance_px,
                        error_px: None,
                        latency_ms: None,
                        server_latency_ms: None,
                        used_zoom_pass: false,
                        reason: Some(format!(
                            "{category:?} ({:.2} ms)",
                            if attempt_ms.is_finite() {
                                attempt_ms.max(0.0)
                            } else {
                                0.0
                            }
                        )),
                    });
                }
                GroundingPrediction::Skipped { reason } => {
                    skipped += 1;
                    results.push(GroundingCaseResult {
                        case_id: case.id.clone(),
                        query: case.query.clone(),
                        profile: self.profile.clone(),
                        status: BenchStatus::Skipped,
                        expected: case.expected,
                        predicted: None,
                        tolerance_px: case.tolerance_px,
                        error_px: None,
                        latency_ms: None,
                        server_latency_ms: None,
                        used_zoom_pass: false,
                        reason: Some(reason),
                    });
                }
            }
        }

        let attempts = cases.len();
        let active_attempts = attempts.saturating_sub(skipped);
        let (p50_ms, p95_ms) = nearest_rank_percentiles(&passed_latencies);
        let max_ms = passed_latencies.iter().copied().reduce(f64::max);
        let (server_p50_ms, server_p95_ms) = nearest_rank_percentiles(&server_latencies);
        let mean_error_px =
            (!errors_px.is_empty()).then(|| errors_px.iter().sum::<f64>() / errors_px.len() as f64);
        let max_error_px = errors_px.iter().copied().reduce(f64::max);

        Ok(GroundingReport {
            suite: self.suite.clone(),
            profile: self.profile.clone(),
            width: self.bounds.width,
            height: self.bounds.height,
            attempts,
            predictions,
            passed,
            failed,
            skipped,
            zoom_passes,
            accuracy: (predictions > 0).then_some(passed as f64 / predictions as f64),
            strict_accuracy: (active_attempts > 0)
                .then_some(passed as f64 / active_attempts as f64),
            mean_error_px,
            max_error_px,
            p50_ms,
            p95_ms,
            max_ms,
            server_p50_ms,
            server_p95_ms,
            cases: results,
        })
    }
}

// ============================================================================
// 2. LiveGui20Probe (Non-Destructive 5-Quadrant <= 1.0 px Landing Check)
// ============================================================================

/// Non-destructive action exercised by [`LiveGui20Probe`].
///
/// Deliberately excludes clicks, key presses, typing, and process launches.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuiProbeAction {
    Inspect { target: NormPoint },
    Move { target: NormPoint },
    Circle { center: NormPoint, radius_px: f64 },
    Clear,
}

impl GuiProbeAction {
    /// Short stable task label emitted in reports.
    pub const fn task_name(self) -> &'static str {
        match self {
            Self::Inspect { .. } => "inspect",
            Self::Move { .. } => "move",
            Self::Circle { .. } => "circle",
            Self::Clear => "clear",
        }
    }
}

/// One step in the canonical 20-step non-destructive probe script.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GuiProbeTask {
    pub case_index: usize,
    pub quadrant_index: usize,
    pub task_name: &'static str,
    pub action: GuiProbeAction,
}

/// Minimal observation snapshot returned by a [`LiveGui20Driver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuiObservation {
    pub observation_id: u64,
    pub bounds: ScreenRect,
    pub pointer: Option<NormPoint>,
}

/// Session status snapshot returned by a [`LiveGui20Driver`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuiSessionStatus {
    pub session_id: String,
    pub generation_id: u64,
    pub scene_revision: u64,
    pub next_seq: u64,
    pub ready: bool,
}

/// Execution outcome of submitting one probe action to a [`LiveGui20Driver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuiSubmitOutcome {
    pub applied: bool,
    pub verified: bool,
    pub receipt_observation_id: Option<u64>,
}

/// Host abstraction driven by [`LiveGui20Probe`] (implemented by live desktop hosts or test doubles).
pub trait LiveGui20Driver {
    fn observe(&mut self) -> Result<GuiObservation, String>;
    fn status(&mut self) -> Result<GuiSessionStatus, String>;
    fn submit(
        &mut self,
        seq: u64,
        observation_id: u64,
        scene_revision: u64,
        action: GuiProbeAction,
    ) -> Result<GuiSubmitOutcome, String>;
}

/// Outcome of one step inside a [`LiveGui20Report`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiveGui20StepResult {
    pub case_index: usize,
    pub quadrant_index: usize,
    pub task: String,
    pub status: BenchStatus,
    pub observation_id: Option<u64>,
    pub scene_revision_before: Option<u64>,
    pub scene_revision_after: Option<u64>,
    pub landing_error_px: Option<f64>,
    pub total_elapsed_ms: Option<f64>,
    pub command_to_completion_ms: Option<f64>,
    pub reason: Option<String>,
}

/// Summary report emitted by [`LiveGui20Probe::run`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiveGui20Report {
    pub total_steps: usize,
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
    pub max_landing_error_px: Option<f64>,
    pub landing_threshold_px: f64,
    pub p50_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub steps: Vec<LiveGui20StepResult>,
}

impl LiveGui20Report {
    /// Returns `true` iff all 20 non-destructive steps passed cleanly.
    pub const fn all_passed(&self) -> bool {
        self.passed == self.total_steps && self.failed == 0 && self.skipped == 0
    }
}

/// Non-destructive 5-quadrant × 4-action (`20` steps total) live GUI verification probe.
///
/// Verifies:
/// 1. `inspect`: read-only observation receipt (`receipt_observation_id >= before.observation_id`).
/// 2. `move`: pointer lands within `<= max_landing_error_px` (default `1.0 px`) without bounds drift.
/// 3. `circle`: HUD overlay highlight advances `scene_revision` strictly monotonically.
/// 4. `clear`: HUD overlay clear advances `scene_revision` strictly monotonically.
#[derive(Clone, Copy, Debug)]
pub struct LiveGui20Probe {
    max_landing_error_px: f64,
    circle_radius_px: f64,
}

impl Default for LiveGui20Probe {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveGui20Probe {
    /// Creates a probe enforcing the standard `<= 1.0 px` landing threshold and `12 px` circle.
    pub const fn new() -> Self {
        Self {
            max_landing_error_px: DEFAULT_MAX_LANDING_ERROR_PX,
            circle_radius_px: DEFAULT_CIRCLE_RADIUS_PX,
        }
    }

    /// Creates a probe with an explicit landing tolerance (`px`) and HUD circle radius (`px`).
    pub fn with_thresholds(
        max_landing_error_px: f64,
        circle_radius_px: f64,
    ) -> Result<Self, BenchError> {
        if !max_landing_error_px.is_finite() || max_landing_error_px < 0.0 {
            return Err(BenchError::InvalidConfig(
                "max_landing_error_px must be finite and >= 0".into(),
            ));
        }
        if !circle_radius_px.is_finite() || circle_radius_px <= 0.0 {
            return Err(BenchError::InvalidConfig(
                "circle_radius_px must be finite and > 0".into(),
            ));
        }
        Ok(Self {
            max_landing_error_px,
            circle_radius_px,
        })
    }

    /// Returns the 5 canonical normalized screen probe anchor points.
    pub const fn quadrants() -> [NormPoint; 5] {
        [
            NormPoint { x: 0.25, y: 0.25 },
            NormPoint { x: 0.75, y: 0.25 },
            NormPoint { x: 0.75, y: 0.75 },
            NormPoint { x: 0.25, y: 0.75 },
            NormPoint { x: 0.50, y: 0.50 },
        ]
    }

    /// Expands the 5 quadrants into the canonical 20-step non-destructive script.
    pub fn script(&self) -> Vec<GuiProbeTask> {
        let mut tasks = Vec::with_capacity(20);
        let mut case_index = 1usize;
        for (quadrant_index, point) in Self::quadrants().into_iter().enumerate() {
            let actions = [
                GuiProbeAction::Inspect { target: point },
                GuiProbeAction::Move { target: point },
                GuiProbeAction::Circle {
                    center: point,
                    radius_px: self.circle_radius_px,
                },
                GuiProbeAction::Clear,
            ];
            for action in actions {
                tasks.push(GuiProbeTask {
                    case_index,
                    quadrant_index,
                    task_name: action.task_name(),
                    action,
                });
                case_index += 1;
            }
        }
        tasks
    }

    /// Executes the 20-step non-destructive probe against `driver`.
    pub fn run(&self, driver: &mut impl LiveGui20Driver) -> LiveGui20Report {
        let tasks = self.script();
        let mut active_generation = driver
            .status()
            .ok()
            .filter(|s| s.ready)
            .map(|s| s.generation_id);
        let mut steps = Vec::with_capacity(tasks.len());
        let mut passed = 0usize;
        let mut failed = 0usize;
        let mut skipped = 0usize;
        let mut passed_latencies = Vec::new();
        let mut max_landing_error: Option<f64> = None;

        for task in tasks {
            let Some(expected_gen) = active_generation else {
                skipped += 1;
                steps.push(LiveGui20StepResult {
                    case_index: task.case_index,
                    quadrant_index: task.quadrant_index,
                    task: task.task_name.to_owned(),
                    status: BenchStatus::Skipped,
                    observation_id: None,
                    scene_revision_before: None,
                    scene_revision_after: None,
                    landing_error_px: None,
                    total_elapsed_ms: None,
                    command_to_completion_ms: None,
                    reason: Some("control session unavailable".into()),
                });
                continue;
            };

            let step_start = Instant::now();
            match self.execute_step(driver, expected_gen, task.action) {
                Ok(detail) => {
                    let total_ms = duration_ms(step_start.elapsed());
                    if let Some(err) = detail.landing_error_px {
                        max_landing_error = Some(max_landing_error.map_or(err, |cur| cur.max(err)));
                    }
                    let status = if detail.passed {
                        passed += 1;
                        passed_latencies.push(total_ms);
                        BenchStatus::Passed
                    } else {
                        failed += 1;
                        BenchStatus::Failed
                    };
                    steps.push(LiveGui20StepResult {
                        case_index: task.case_index,
                        quadrant_index: task.quadrant_index,
                        task: task.task_name.to_owned(),
                        status,
                        observation_id: Some(detail.observation_id),
                        scene_revision_before: Some(detail.scene_revision_before),
                        scene_revision_after: detail.scene_revision_after,
                        landing_error_px: detail.landing_error_px,
                        total_elapsed_ms: Some(total_ms),
                        command_to_completion_ms: Some(detail.command_to_completion_ms),
                        reason: detail.reason,
                    });
                }
                Err(reason) => {
                    failed += 1;
                    active_generation = None;
                    steps.push(LiveGui20StepResult {
                        case_index: task.case_index,
                        quadrant_index: task.quadrant_index,
                        task: task.task_name.to_owned(),
                        status: BenchStatus::Failed,
                        observation_id: None,
                        scene_revision_before: None,
                        scene_revision_after: None,
                        landing_error_px: None,
                        total_elapsed_ms: Some(duration_ms(step_start.elapsed())),
                        command_to_completion_ms: None,
                        reason: Some(reason),
                    });
                }
            }
        }

        let (p50_ms, p95_ms) = nearest_rank_percentiles(&passed_latencies);
        LiveGui20Report {
            total_steps: steps.len(),
            passed,
            failed,
            skipped,
            max_landing_error_px: max_landing_error,
            landing_threshold_px: self.max_landing_error_px,
            p50_ms,
            p95_ms,
            steps,
        }
    }

    fn execute_step(
        &self,
        driver: &mut impl LiveGui20Driver,
        expected_gen: u64,
        action: GuiProbeAction,
    ) -> Result<StepOutcomeDetail, String> {
        let before = driver.observe()?;
        if !before.bounds.is_valid() || before.bounds.width < 2 || before.bounds.height < 2 {
            return Err("invalid capture bounds".into());
        }
        let status = driver.status()?;
        if !status.ready || status.generation_id != expected_gen {
            return Err("session generation changed or session not ready".into());
        }

        let cmd_start = Instant::now();
        let outcome = driver.submit(
            status.next_seq,
            before.observation_id,
            status.scene_revision,
            action,
        )?;
        let command_to_completion_ms = duration_ms(cmd_start.elapsed());

        if !outcome.applied || !outcome.verified {
            return Ok(StepOutcomeDetail {
                observation_id: before.observation_id,
                scene_revision_before: status.scene_revision,
                scene_revision_after: None,
                landing_error_px: None,
                command_to_completion_ms,
                passed: false,
                reason: Some("action not applied or verification failed".into()),
            });
        }

        match action {
            GuiProbeAction::Move { target } => {
                let after = driver.observe()?;
                if after.bounds != before.bounds {
                    return Ok(StepOutcomeDetail {
                        observation_id: before.observation_id,
                        scene_revision_before: status.scene_revision,
                        scene_revision_after: None,
                        landing_error_px: None,
                        command_to_completion_ms,
                        passed: false,
                        reason: Some("display bounds changed during pointer move".into()),
                    });
                }
                let Some(pointer) = after.pointer else {
                    return Ok(StepOutcomeDetail {
                        observation_id: before.observation_id,
                        scene_revision_before: status.scene_revision,
                        scene_revision_after: None,
                        landing_error_px: None,
                        command_to_completion_ms,
                        passed: false,
                        reason: Some("post-move observation missing pointer coordinate".into()),
                    });
                };
                if !pointer.x.is_finite() || !pointer.y.is_finite() {
                    return Ok(StepOutcomeDetail {
                        observation_id: before.observation_id,
                        scene_revision_before: status.scene_revision,
                        scene_revision_after: None,
                        landing_error_px: None,
                        command_to_completion_ms,
                        passed: false,
                        reason: Some("non-finite pointer coordinate".into()),
                    });
                }
                let error_px = pixel_distance(after.bounds, pointer, target);
                let ok = error_px <= self.max_landing_error_px;
                Ok(StepOutcomeDetail {
                    observation_id: before.observation_id,
                    scene_revision_before: status.scene_revision,
                    scene_revision_after: None,
                    landing_error_px: Some(error_px),
                    command_to_completion_ms,
                    passed: ok,
                    reason: (!ok).then(|| {
                        format!(
                            "pointer landed {error_px:.2} px away (limit {:.2} px)",
                            self.max_landing_error_px
                        )
                    }),
                })
            }
            GuiProbeAction::Inspect { .. } => {
                let after = driver.status()?;
                let ok = after.generation_id == expected_gen
                    && outcome
                        .receipt_observation_id
                        .is_some_and(|id| id >= before.observation_id);
                Ok(StepOutcomeDetail {
                    observation_id: before.observation_id,
                    scene_revision_before: status.scene_revision,
                    scene_revision_after: Some(after.scene_revision),
                    landing_error_px: None,
                    command_to_completion_ms,
                    passed: ok,
                    reason: (!ok).then(|| "stale inspect receipt or generation drift".into()),
                })
            }
            GuiProbeAction::Circle { .. } | GuiProbeAction::Clear => {
                let after = driver.status()?;
                let ok = after.generation_id == expected_gen
                    && after.scene_revision > status.scene_revision;
                Ok(StepOutcomeDetail {
                    observation_id: before.observation_id,
                    scene_revision_before: status.scene_revision,
                    scene_revision_after: Some(after.scene_revision),
                    landing_error_px: None,
                    command_to_completion_ms,
                    passed: ok,
                    reason: (!ok).then(|| "scene_revision did not advance monotonically".into()),
                })
            }
        }
    }
}

struct StepOutcomeDetail {
    observation_id: u64,
    scene_revision_before: u64,
    scene_revision_after: Option<u64>,
    landing_error_px: Option<f64>,
    command_to_completion_ms: f64,
    passed: bool,
    reason: Option<String>,
}

// ============================================================================
// 3. StreamLivenessProbe (Empty-Delta-Resistant TTFT & Stall Recovery)
// ============================================================================

/// Streaming model event consumed by [`StreamLivenessProbe`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamChunk {
    /// Text delta; empty strings (`""`) are ignored as non-progress.
    TextDelta(String),
    /// Output audio chunk length in bytes; zero-length buffers are ignored.
    AudioBytes(usize),
    /// Structured control or tool-call update (counts as progress, not text TTFT).
    ControlUpdate,
    /// Terminal task finish summary; satisfies TTFT only when non-whitespace.
    TaskFinishSummary(String),
    /// Model heartbeat/wait cue; extends `max_progress_gap_ms` without counting as progress.
    WaitingOnModel { reported_elapsed_ms: u64 },
    /// Normal stream completion without further tokens.
    UtteranceComplete,
    /// Stream interrupted or cancelled.
    Interrupted,
    /// Watchdog detected a hard no-progress stall.
    Stalled,
    /// Transport/HTTP error before or during stream delivery.
    TransportError,
}

/// Control directive returned by [`StreamLivenessProbe::observe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamProbeControl {
    Continue,
    Done,
}

/// Final TTFT and liveness report emitted by [`StreamLivenessProbe::finish`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamLivenessReport {
    pub ttft_status: BenchStatus,
    pub ttft_ms: Option<u64>,
    pub liveness_status: BenchStatus,
    pub max_progress_gap_ms: Option<u64>,
    pub stall_count: u64,
    pub recovery_ms: Option<u64>,
    pub empty_deltas_ignored: u64,
    pub failure_category: Option<BenchFailureCategory>,
}

/// Deterministic empty-delta-resistant TTFT and liveness state machine.
///
/// Key invariants:
/// - Empty `TextDelta("")` and zero-byte `AudioBytes(0)` NEVER satisfy TTFT and NEVER
///   reset `last_progress_ms` or clear an active `WaitingOnModel` recovery timer.
/// - Transport failures before any real progress yield `liveness_status = Unavailable`
///   rather than a misleading `0` stall pass.
#[derive(Clone, Debug)]
pub struct StreamLivenessProbe {
    started_at_ms: u64,
    last_progress_ms: u64,
    progressed: bool,
    ttft_ms: Option<u64>,
    max_progress_gap_ms: u64,
    waiting_since_ms: Option<u64>,
    recovery_ms: Option<u64>,
    stall_count: u64,
    empty_deltas_ignored: u64,
    failure_category: Option<BenchFailureCategory>,
    completed: bool,
}

impl StreamLivenessProbe {
    /// Starts a new probe anchored at monotonic timestamp `started_at_ms`.
    pub const fn new(started_at_ms: u64) -> Self {
        Self {
            started_at_ms,
            last_progress_ms: started_at_ms,
            progressed: false,
            ttft_ms: None,
            max_progress_gap_ms: 0,
            waiting_since_ms: None,
            recovery_ms: None,
            stall_count: 0,
            empty_deltas_ignored: 0,
            failure_category: None,
            completed: false,
        }
    }

    /// Feeds one [`StreamChunk`] observed at monotonic timestamp `at_ms`.
    pub fn observe(&mut self, at_ms: u64, chunk: &StreamChunk) -> StreamProbeControl {
        if self.completed {
            return StreamProbeControl::Done;
        }
        let now_ms = at_ms.max(self.started_at_ms);

        let is_text_token = match chunk {
            StreamChunk::TextDelta(text) => {
                if text.is_empty() {
                    self.empty_deltas_ignored = self.empty_deltas_ignored.saturating_add(1);
                    return StreamProbeControl::Continue;
                }
                true
            }
            StreamChunk::AudioBytes(len) => {
                if *len == 0 {
                    self.empty_deltas_ignored = self.empty_deltas_ignored.saturating_add(1);
                    return StreamProbeControl::Continue;
                }
                false
            }
            StreamChunk::ControlUpdate => false,
            StreamChunk::TaskFinishSummary(summary) => !summary.trim().is_empty(),
            StreamChunk::WaitingOnModel {
                reported_elapsed_ms,
            } => {
                self.waiting_since_ms.get_or_insert(now_ms);
                self.max_progress_gap_ms = self.max_progress_gap_ms.max(*reported_elapsed_ms);
                return StreamProbeControl::Continue;
            }
            StreamChunk::UtteranceComplete => {
                self.completed = true;
                return StreamProbeControl::Done;
            }
            StreamChunk::Interrupted => {
                self.failure_category = Some(BenchFailureCategory::Cancelled);
                self.completed = true;
                return StreamProbeControl::Done;
            }
            StreamChunk::Stalled => {
                self.stall_count = self.stall_count.saturating_add(1);
                self.failure_category = Some(BenchFailureCategory::NoProgress);
                self.completed = true;
                return StreamProbeControl::Done;
            }
            StreamChunk::TransportError => {
                self.failure_category = Some(BenchFailureCategory::Transport);
                self.completed = true;
                return StreamProbeControl::Done;
            }
        };

        let gap = now_ms.saturating_sub(self.last_progress_ms);
        self.progressed = true;
        self.max_progress_gap_ms = self.max_progress_gap_ms.max(gap);
        self.last_progress_ms = now_ms;
        if let Some(since) = self.waiting_since_ms.take() {
            self.recovery_ms = Some(now_ms.saturating_sub(since));
        }
        if is_text_token && self.ttft_ms.is_none() {
            self.ttft_ms = Some(now_ms.saturating_sub(self.started_at_ms));
            self.completed = true;
            return StreamProbeControl::Done;
        }
        StreamProbeControl::Continue
    }

    /// Finalizes the probe at monotonic timestamp `finished_at_ms`.
    pub fn finish(self, finished_at_ms: u64) -> StreamLivenessReport {
        let end_ms = finished_at_ms.max(self.last_progress_ms);
        let ttft_status = if self.failure_category.is_some() {
            BenchStatus::Failed
        } else if self.ttft_ms.is_some() {
            BenchStatus::Passed
        } else {
            BenchStatus::Skipped
        };

        let stalled = self.stall_count > 0;
        let (liveness_status, max_progress_gap_ms) =
            if !stalled && (!self.progressed || self.waiting_since_ms.is_some()) {
                (BenchStatus::Unavailable, None)
            } else {
                let tail_gap = end_ms.saturating_sub(self.last_progress_ms);
                let peak = self.max_progress_gap_ms.max(tail_gap);
                let status = if stalled {
                    BenchStatus::Failed
                } else {
                    BenchStatus::Passed
                };
                (status, Some(peak))
            };

        StreamLivenessReport {
            ttft_status,
            ttft_ms: self.ttft_ms,
            liveness_status,
            max_progress_gap_ms,
            stall_count: self.stall_count,
            recovery_ms: self.recovery_ms,
            empty_deltas_ignored: self.empty_deltas_ignored,
            failure_category: self.failure_category,
        }
    }
}

// ============================================================================
// 4. CallTrace & MotionTrace (Zero-PII Fluidity Telemetry)
// ============================================================================

static NEXT_TRACE_STREAM: AtomicU64 = AtomicU64::new(1);

/// Redacts opaque provider command IDs with a per-process keyed hash while keeping
/// predictable numbered labels (`cmd-12`, `call_4`) readable.
pub fn redact_command_id(id: &str) -> String {
    static KEY: LazyLock<RandomState> = LazyLock::new(RandomState::new);
    if let Some((prefix, number)) = id.split_once(['-', '_'])
        && matches!(prefix, "cmd" | "call")
        && (1..=10).contains(&number.len())
        && number.bytes().all(|b| b.is_ascii_digit())
    {
        return id.to_owned();
    }
    format!("#{:016x}", KEY.hash_one(id))
}

/// Embedding cache hit flags reported by continuous/VLA motor workers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VlaCacheHit {
    pub global_hit: bool,
    pub fovea_hit: bool,
    pub frame_hits: Option<u64>,
    pub frame_misses: Option<u64>,
}

impl VlaCacheHit {
    /// Classifies the ordered global/fovea cache outcome for benchmark grouping.
    pub const fn label(self) -> &'static str {
        match (self.global_hit, self.fovea_hit) {
            (false, false) => "cold",
            (true, true) => "exact",
            (true, false) => "global_only",
            (false, true) => "fovea_only",
        }
    }
}

/// One measured motor/VLA step inside [`CallTrace`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallTraceStep {
    pub observation_id: u64,
    pub old_frame_id: Option<u64>,
    pub frame_id: u64,
    pub first_frame_id: u64,
    pub elapsed_ms: f64,
    pub inference_ms: f64,
    pub cache: Option<VlaCacheHit>,
    pub status: String,
}

/// Zero-PII protocol boundary event recorded inside [`CallTrace`].
///
/// Never captures raw JSON text, prompt strings, argument values, or provider errors.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallTraceEvent {
    HttpRequest,
    HttpResponse {
        status: u16,
    },
    ToolBoundary {
        command_tag: String,
        declared_fields: Vec<String>,
        extra_field_count: usize,
    },
    JsonParseBoundary {
        field: String,
        bytes: usize,
        malformed_line: Option<usize>,
        malformed_column: Option<usize>,
    },
    TextDelta,
    UtteranceComplete,
    TaskFinish,
    Interrupted,
}

/// Scoped, zero-PII model/protocol telemetry trace.
///
/// Can be bound to a synchronous scope via [`CallTrace::scope`] or shared across
/// async/spawned tasks via [`CallTrace::shared_handle`] + [`CallTrace::scope_handle`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CallTrace {
    pub stream_id: u64,
    pub generation_id: u64,
    pub adapter: Option<String>,
    pub model: Option<String>,
    pub server_latency_ms: Option<f64>,
    pub handshake_ms: Option<f64>,
    pub delivered_frames: u64,
    pub steps: Vec<CallTraceStep>,
    pub vla_frame_age_ms: Vec<f64>,
    pub vla_first_row_ready_lag_ms: Vec<f64>,
    pub events: Vec<CallTraceEvent>,
}

thread_local! {
    static ACTIVE_CALL_TRACES: RefCell<Vec<Arc<Mutex<CallTrace>>>> = const { RefCell::new(Vec::new()) };
    static ACTIVE_MOTION_TRACES: RefCell<Vec<Arc<Mutex<MotionTraceInner>>>> = const { RefCell::new(Vec::new()) };
}

struct CallTraceScopeGuard;

impl Drop for CallTraceScopeGuard {
    fn drop(&mut self) {
        ACTIVE_CALL_TRACES.with(|stack| {
            let _ = stack.borrow_mut().pop();
        });
    }
}

impl CallTrace {
    /// Creates a fresh [`CallTrace`] with a unique monotonic `stream_id`.
    pub fn new(generation_id: u64) -> Self {
        Self {
            stream_id: NEXT_TRACE_STREAM.fetch_add(1, Ordering::Relaxed),
            generation_id,
            ..Self::default()
        }
    }

    /// Executes `work` with an active call-scoped [`CallTrace`] and returns `(result, trace)`.
    pub fn scope<T>(generation_id: u64, work: impl FnOnce() -> T) -> (T, Self) {
        let handle = Arc::new(Mutex::new(Self::new(generation_id)));
        let result = Self::scope_handle(Arc::clone(&handle), work);
        let trace = handle.lock().unwrap_or_else(|e| e.into_inner()).clone();
        (result, trace)
    }

    /// Executes `work` with an existing shared [`CallTrace`] handle bound on this thread.
    ///
    /// Restores the outer trace cleanly even if `work` unwinds.
    pub fn scope_handle<T>(handle: Arc<Mutex<Self>>, work: impl FnOnce() -> T) -> T {
        ACTIVE_CALL_TRACES.with(|stack| stack.borrow_mut().push(handle));
        let _guard = CallTraceScopeGuard;
        work()
    }

    /// Returns a cloned handle to the currently active thread-scoped [`CallTrace`],
    /// allowing callers to propagate tracing into spawned background tasks.
    pub fn shared_handle() -> Option<Arc<Mutex<Self>>> {
        ACTIVE_CALL_TRACES.with(|stack| stack.borrow().last().cloned())
    }

    /// Mutates the active [`CallTrace`], if a scope is active on this thread.
    pub fn record(update: impl FnOnce(&mut Self)) {
        if let Some(handle) = Self::shared_handle() {
            let mut guard = handle.lock().unwrap_or_else(|e| e.into_inner());
            update(&mut guard);
        }
    }

    /// Records an outbound HTTP request boundary event.
    pub fn record_http_request() {
        Self::record(|trace| trace.events.push(CallTraceEvent::HttpRequest));
    }

    /// Records an inbound HTTP response status code without body text.
    pub fn record_http_status(status: u16) {
        Self::record(|trace| trace.events.push(CallTraceEvent::HttpResponse { status }));
    }

    /// Records a declared-schema tool boundary using only declared field names and extra count.
    pub fn record_tool_boundary(
        command_id: &str,
        declared_fields: &[&str],
        present_total_fields: usize,
    ) {
        let tag = redact_command_id(command_id);
        let extra_field_count = present_total_fields.saturating_sub(declared_fields.len());
        let fields = declared_fields.iter().map(|s| (*s).to_owned()).collect();
        Self::record(|trace| {
            trace.events.push(CallTraceEvent::ToolBoundary {
                command_tag: tag,
                declared_fields: fields,
                extra_field_count,
            });
        });
    }

    /// Records a JSON parse boundary without logging raw input bytes or error text.
    pub fn record_json_parse_boundary(
        field: &str,
        bytes: usize,
        malformed_location: Option<(usize, usize)>,
    ) {
        let (malformed_line, malformed_column) = malformed_location
            .map(|(line, col)| (Some(line), Some(col)))
            .unwrap_or((None, None));
        let field = field.to_owned();
        Self::record(|trace| {
            trace.events.push(CallTraceEvent::JsonParseBoundary {
                field,
                bytes,
                malformed_line,
                malformed_column,
            });
        });
    }
}

#[derive(Debug)]
struct MotionTraceInner {
    started: Instant,
    first_motion: Option<Duration>,
    scheduled_rows: u64,
    max_schedule_drift: Duration,
    edge_rows: u64,
    max_edge_drift: Duration,
    coalesced_rows: u64,
    expired_edges: u64,
    release: Option<Duration>,
}

impl MotionTraceInner {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            first_motion: None,
            scheduled_rows: 0,
            max_schedule_drift: Duration::ZERO,
            edge_rows: 0,
            max_edge_drift: Duration::ZERO,
            coalesced_rows: 0,
            expired_edges: 0,
            release: None,
        }
    }

    fn snapshot(&self) -> MotionTraceSnapshot {
        MotionTraceSnapshot {
            first_motion_ms: self.first_motion.map(duration_ms),
            scheduled_rows: self.scheduled_rows,
            schedule_drift_ms: (self.scheduled_rows > 0)
                .then(|| duration_ms(self.max_schedule_drift)),
            edge_rows: self.edge_rows,
            edge_drift_ms: (self.edge_rows > 0).then(|| duration_ms(self.max_edge_drift)),
            coalesced_rows: self.coalesced_rows,
            expired_edges: self.expired_edges,
            release_ms: self.release.map(duration_ms),
        }
    }
}

/// Pure-numeric fluidity summary emitted by [`MotionTrace`] on scope exit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MotionTraceSnapshot {
    pub first_motion_ms: Option<f64>,
    pub scheduled_rows: u64,
    pub schedule_drift_ms: Option<f64>,
    pub edge_rows: u64,
    pub edge_drift_ms: Option<f64>,
    pub coalesced_rows: u64,
    pub expired_edges: u64,
    pub release_ms: Option<f64>,
}

struct MotionTraceScopeGuard {
    handle: Arc<Mutex<MotionTraceInner>>,
}

impl Drop for MotionTraceScopeGuard {
    fn drop(&mut self) {
        ACTIVE_MOTION_TRACES.with(|stack| {
            let _ = stack.borrow_mut().pop();
        });
        let snap = self
            .handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot();
        tracing::debug!(
            target: "skystrike::fluidity",
            first_motion_ms = ?snap.first_motion_ms,
            scheduled_rows = snap.scheduled_rows,
            schedule_drift_ms = ?snap.schedule_drift_ms,
            edge_rows = snap.edge_rows,
            edge_drift_ms = ?snap.edge_drift_ms,
            coalesced_rows = snap.coalesced_rows,
            expired_edges = snap.expired_edges,
            release_ms = ?snap.release_ms,
            "motion trace settled"
        );
    }
}

/// Actuator-scoped zero-PII fluidity telemetry keeping peak schedule/edge drift
/// so a single missed frame deadline remains visible across long trajectories.
pub struct MotionTrace;

impl MotionTrace {
    /// Executes `work` inside a scoped [`MotionTrace`] and returns `(result, snapshot)`.
    pub fn scope<T>(work: impl FnOnce() -> T) -> (T, MotionTraceSnapshot) {
        let handle = Arc::new(Mutex::new(MotionTraceInner::new()));
        ACTIVE_MOTION_TRACES.with(|stack| stack.borrow_mut().push(Arc::clone(&handle)));
        let _guard = MotionTraceScopeGuard {
            handle: Arc::clone(&handle),
        };
        let result = work();
        let snap = handle.lock().unwrap_or_else(|e| e.into_inner()).snapshot();
        (result, snap)
    }

    fn with_active(update: impl FnOnce(&mut MotionTraceInner)) {
        ACTIVE_MOTION_TRACES.with(|stack| {
            if let Some(handle) = stack.borrow().last() {
                let mut guard = handle.lock().unwrap_or_else(|e| e.into_inner());
                update(&mut guard);
            }
        });
    }

    /// Marks the timestamp of the first actuated motion sample in this scope.
    pub fn record_first_motion() {
        Self::with_active(|trace| {
            if trace.first_motion.is_none() {
                trace.first_motion = Some(trace.started.elapsed());
            }
        });
    }

    /// Records scheduling drift for a motion row, separately tracking peak button/key edge drift.
    pub fn record_schedule_drift(drift: Duration, is_edge: bool) {
        Self::with_active(|trace| {
            trace.scheduled_rows = trace.scheduled_rows.saturating_add(1);
            trace.max_schedule_drift = trace.max_schedule_drift.max(drift);
            if is_edge {
                trace.edge_rows = trace.edge_rows.saturating_add(1);
                trace.max_edge_drift = trace.max_edge_drift.max(drift);
            }
        });
    }

    /// Increments the count of coalesced intermediate motion rows.
    pub fn record_coalesced() {
        Self::with_active(|trace| {
            trace.coalesced_rows = trace.coalesced_rows.saturating_add(1);
        });
    }

    /// Increments the count of expired edge events dropped before actuation.
    pub fn record_expired_edge() {
        Self::with_active(|trace| {
            trace.expired_edges = trace.expired_edges.saturating_add(1);
        });
    }

    /// Records total elapsed input release latency for this actuation scope.
    pub fn record_release(elapsed: Duration) {
        Self::with_active(|trace| {
            trace.release = Some(elapsed);
        });
    }
}

// ============================================================================
// ControlTimeline SLA Evaluator Bridge
// ============================================================================

/// Evaluated benchmark metric extracted from Wave A [`ControlTimelineEvent`] sequences.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ControlTimelineMetric {
    pub metric: String,
    pub status: BenchStatus,
    pub latency_ms: Option<f64>,
    pub held_after: Option<usize>,
    pub held_state: Option<HeldInputState>,
    pub reason: Option<String>,
}

/// Evaluates Wave A [`ControlTimelineEvent`] records for `< 100 ms` takeover release SLA,
/// `frame_to_action` end-to-end latency, and zero-stale-effect `mid_action_redirection`.
pub fn evaluate_control_timeline(events: &[ControlTimelineEvent]) -> Vec<ControlTimelineMetric> {
    let mut out = Vec::new();
    let mut captures: BTreeMap<u64, Option<u64>> = BTreeMap::new();
    let mut actions: BTreeMap<u64, (u64, Option<u64>, Option<u64>, bool)> = BTreeMap::new();
    let budget_ns = TAKEOVER_RELINQUISH_BUDGET.as_nanos() as u64;

    for event in events {
        match *event {
            ControlTimelineEvent::ObservationCaptured {
                observation_id,
                started_ns,
            } => {
                captures
                    .entry(observation_id)
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(started_ns));
            }
            ControlTimelineEvent::ActionDispatched {
                step_id,
                observation_id,
                at_ns,
            } => {
                let entry = actions
                    .entry(step_id)
                    .or_insert((observation_id, None, None, false));
                if entry.0 != observation_id || entry.1.replace(at_ns).is_some() {
                    entry.3 = true;
                }
            }
            ControlTimelineEvent::FirstEffect {
                step_id,
                observation_id,
                at_ns,
            } => {
                let entry = actions
                    .entry(step_id)
                    .or_insert((observation_id, None, None, false));
                if entry.0 != observation_id || entry.2.replace(at_ns).is_some() {
                    entry.3 = true;
                }
            }
            ControlTimelineEvent::TakeoverReleased {
                input_at_ns,
                released_at_ns,
                held_after,
                cleanup,
            } => {
                let elapsed = released_at_ns.checked_sub(input_at_ns);
                let latency_ms = elapsed.map(|ns| duration_ms(Duration::from_nanos(ns)));
                let state = match (held_after, cleanup) {
                    (Some(_), CleanupStatus::NotNeeded | CleanupStatus::Completed) => {
                        HeldInputState::Known
                    }
                    (_, CleanupStatus::Partial) => HeldInputState::ReleasePending,
                    _ => HeldInputState::Unknown,
                };
                let (status, reason) = match elapsed {
                    None => (BenchStatus::Failed, Some("release precedes input".into())),
                    Some(ns) if ns > budget_ns => (
                        BenchStatus::Failed,
                        Some("takeover release exceeded 100 ms budget".into()),
                    ),
                    Some(_) if held_after != Some(0) || !cleanup.is_clean() => (
                        BenchStatus::Failed,
                        Some("held inputs not confirmed zero/clean".into()),
                    ),
                    Some(_) => (BenchStatus::Passed, None),
                };
                out.push(ControlTimelineMetric {
                    metric: "takeover_release".into(),
                    status,
                    latency_ms,
                    held_after,
                    held_state: Some(state),
                    reason,
                });
            }
            ControlTimelineEvent::RedirectionCommitted {
                at_ns,
                old_effect_ended_ns,
                replacement_effect_ns,
                stale_effects,
            } => {
                let (status, latency_ms, reason) = if stale_effects != 0 {
                    (
                        BenchStatus::Failed,
                        None,
                        Some("stale effect observed after redirection".into()),
                    )
                } else if let (Some(old), Some(new)) = (old_effect_ended_ns, replacement_effect_ns)
                {
                    if new < at_ns || !(at_ns..=new).contains(&old) {
                        (
                            BenchStatus::Failed,
                            None,
                            Some("inconsistent redirection timestamp ordering".into()),
                        )
                    } else {
                        (
                            BenchStatus::Passed,
                            Some(duration_ms(Duration::from_nanos(new - at_ns))),
                            None,
                        )
                    }
                } else {
                    (
                        BenchStatus::Unavailable,
                        None,
                        Some("missing old or replacement effect timestamp".into()),
                    )
                };
                out.push(ControlTimelineMetric {
                    metric: "mid_action_redirection".into(),
                    status,
                    latency_ms,
                    held_after: None,
                    held_state: None,
                    reason,
                });
            }
            ControlTimelineEvent::HoldLeaseRenewed { .. }
            | ControlTimelineEvent::HoldLeaseExpired { .. }
            | ControlTimelineEvent::TakeoverDetected { .. } => {}
        }
    }

    for (_step_id, (obs_id, dispatch, effect, conflict)) in actions {
        let capture = captures.get(&obs_id).copied().flatten();
        let (status, latency_ms, reason) = if conflict || captures.get(&obs_id) == Some(&None) {
            (
                BenchStatus::Failed,
                None,
                Some("conflicting observation or step evidence".into()),
            )
        } else if let (Some(start), Some(sent), Some(end)) = (capture, dispatch, effect) {
            if sent == end {
                (
                    BenchStatus::Unavailable,
                    None,
                    Some("no distinct effect observation".into()),
                )
            } else if end < start || !(start..=end).contains(&sent) {
                (
                    BenchStatus::Failed,
                    None,
                    Some("dispatch outside capture-to-effect interval".into()),
                )
            } else {
                (
                    BenchStatus::Passed,
                    Some(duration_ms(Duration::from_nanos(end - start))),
                    None,
                )
            }
        } else {
            (
                BenchStatus::Unavailable,
                None,
                Some("missing capture, dispatch, or first effect".into()),
            )
        };
        out.push(ControlTimelineMetric {
            metric: "frame_to_action".into(),
            status,
            latency_ms,
            held_after: None,
            held_state: None,
            reason,
        });
    }

    out
}

// ============================================================================
// Deterministic Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn hd_bounds() -> ScreenRect {
        ScreenRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        }
    }

    #[test]
    fn grounding_bench_scores_inscribed_circle_and_p50_p95_accurately() {
        let bounds = ScreenRect {
            x: 0,
            y: 0,
            width: 1280,
            height: 800,
        };
        let bench = GroundingBench::new("win11-ribbon", "two-pass-zoom", bounds).unwrap();
        let cases = vec![
            GroundingCase::from_inscribed_rect(
                "btn-save",
                "Save icon",
                ScreenRect {
                    x: 100,
                    y: 40,
                    width: 20,
                    height: 20,
                },
                bounds,
            )
            .unwrap(),
            GroundingCase::from_inscribed_rect(
                "btn-close",
                "Close button",
                ScreenRect {
                    x: 450,
                    y: 600,
                    width: 34,
                    height: 24,
                },
                bounds,
            )
            .unwrap(),
            GroundingCase::from_inscribed_rect(
                "input-find",
                "Find box",
                ScreenRect {
                    x: 600,
                    y: 300,
                    width: 120,
                    height: 24,
                },
                bounds,
            )
            .unwrap(),
            GroundingCase::from_inscribed_rect(
                "btn-replace",
                "Replace All",
                ScreenRect {
                    x: 560,
                    y: 600,
                    width: 80,
                    height: 24,
                },
                bounds,
            )
            .unwrap(),
        ];

        assert!((cases[0].tolerance_px - 10.0).abs() < 1e-9);
        assert!((cases[1].tolerance_px - 12.0).abs() < 1e-9);

        let report = bench
            .evaluate(&cases, |case| match case.id.as_str() {
                // Exact center hit with 2-pass zoom
                "btn-save" => GroundingPrediction::Point {
                    point: case.expected,
                    latency_ms: 42.0,
                    server_latency_ms: Some(30.0),
                    used_zoom_pass: true,
                },
                // 5 px offset inside 12 px inscribed circle
                "btn-close" => GroundingPrediction::Point {
                    point: NormPoint {
                        x: case.expected.x + 5.0 / 1279.0,
                        y: case.expected.y,
                    },
                    latency_ms: 68.0,
                    server_latency_ms: Some(50.0),
                    used_zoom_pass: false,
                },
                // Outside inscribed circle (30 px horizontal offset even though rect is 120 px wide!)
                "input-find" => GroundingPrediction::Point {
                    point: NormPoint {
                        x: case.expected.x + 30.0 / 1279.0,
                        y: case.expected.y,
                    },
                    latency_ms: 95.0,
                    server_latency_ms: Some(70.0),
                    used_zoom_pass: false,
                },
                // Explicit target not found (counts as scorable miss)
                _ => GroundingPrediction::Miss {
                    latency_ms: 110.0,
                    server_latency_ms: Some(85.0),
                },
            })
            .unwrap();

        assert_eq!(report.attempts, 4);
        assert_eq!(report.predictions, 4);
        assert_eq!(report.passed, 2);
        assert_eq!(report.failed, 2);
        assert_eq!(report.zoom_passes, 1);
        assert_eq!(report.accuracy, Some(0.5));
        assert_eq!(report.strict_accuracy, Some(0.5));
        assert_eq!(report.p50_ms, Some(42.0));
        assert_eq!(report.p95_ms, Some(68.0));
        assert_eq!(report.server_p50_ms, Some(30.0));
        assert_eq!(report.server_p95_ms, Some(50.0));
        assert!(report.to_json_string().unwrap().contains("win11-ribbon"));
        assert_eq!(report.to_jsonl_cases().unwrap().lines().count(), 4);
    }

    #[test]
    fn grounding_bench_separates_transport_errors_from_prediction_accuracy() {
        let bench = GroundingBench::new("cal", "vlm", hd_bounds()).unwrap();
        let cases = GroundingBench::calibration_cases(hd_bounds()).unwrap();
        assert_eq!(cases.len(), 3);

        let report = bench
            .evaluate(&cases, |case| {
                if case.id == "cal-3" {
                    GroundingPrediction::Error {
                        category: BenchFailureCategory::Transport,
                        attempt_ms: 250.0,
                    }
                } else {
                    GroundingPrediction::Point {
                        point: case.expected,
                        latency_ms: 25.0,
                        server_latency_ms: None,
                        used_zoom_pass: false,
                    }
                }
            })
            .unwrap();

        assert_eq!(report.predictions, 2);
        assert_eq!(report.passed, 2);
        assert_eq!(report.failed, 1);
        assert_eq!(report.accuracy, Some(1.0));
        assert!((report.strict_accuracy.unwrap() - (2.0 / 3.0)).abs() < 1e-9);
    }

    struct MockGuiDriver {
        bounds: ScreenRect,
        obs_id: u64,
        generation_id: u64,
        scene_revision: u64,
        next_seq: u64,
        pointer: Option<NormPoint>,
        move_jitter_px: f64,
        freeze_revision_on_clear: bool,
    }

    impl MockGuiDriver {
        fn new(move_jitter_px: f64) -> Self {
            Self {
                bounds: hd_bounds(),
                obs_id: 10,
                generation_id: 7,
                scene_revision: 1,
                next_seq: 1,
                pointer: Some(NormPoint { x: 0.0, y: 0.0 }),
                move_jitter_px,
                freeze_revision_on_clear: false,
            }
        }
    }

    impl LiveGui20Driver for MockGuiDriver {
        fn observe(&mut self) -> Result<GuiObservation, String> {
            self.obs_id += 1;
            Ok(GuiObservation {
                observation_id: self.obs_id,
                bounds: self.bounds,
                pointer: self.pointer,
            })
        }

        fn status(&mut self) -> Result<GuiSessionStatus, String> {
            Ok(GuiSessionStatus {
                session_id: "sess-1".into(),
                generation_id: self.generation_id,
                scene_revision: self.scene_revision,
                next_seq: self.next_seq,
                ready: true,
            })
        }

        fn submit(
            &mut self,
            _seq: u64,
            observation_id: u64,
            _scene_revision: u64,
            action: GuiProbeAction,
        ) -> Result<GuiSubmitOutcome, String> {
            self.next_seq += 1;
            match action {
                GuiProbeAction::Inspect { .. } => {}
                GuiProbeAction::Move { target } => {
                    let dx = self.move_jitter_px / f64::from(self.bounds.width - 1);
                    self.pointer = Some(NormPoint {
                        x: (target.x + dx).clamp(0.0, 1.0),
                        y: target.y,
                    });
                }
                GuiProbeAction::Circle { .. } => {
                    self.scene_revision += 1;
                }
                GuiProbeAction::Clear => {
                    if !self.freeze_revision_on_clear {
                        self.scene_revision += 1;
                    }
                }
            }
            Ok(GuiSubmitOutcome {
                applied: true,
                verified: true,
                receipt_observation_id: Some(observation_id),
            })
        }
    }

    #[test]
    fn live_gui_20_probe_passes_within_one_pixel_and_fails_on_drift_or_stale_revision() {
        let probe = LiveGui20Probe::new();
        assert_eq!(probe.script().len(), 20);

        let mut accurate = MockGuiDriver::new(0.4);
        let report = probe.run(&mut accurate);
        assert!(report.all_passed());
        assert_eq!(report.passed, 20);
        assert_eq!(report.failed, 0);
        assert!(report.max_landing_error_px.unwrap() <= 1.0);

        // Exceeding 1.0 px landing threshold fails all 5 Move steps.
        let mut drifted = MockGuiDriver::new(1.5);
        let bad_move = probe.run(&mut drifted);
        assert!(!bad_move.all_passed());
        assert_eq!(bad_move.failed, 5);
        assert_eq!(bad_move.passed, 15);
        assert!(bad_move.max_landing_error_px.unwrap() > 1.0);

        // Non-monotonic scene_revision on Clear fails all 5 Clear steps.
        let mut stale_rev = MockGuiDriver::new(0.0);
        stale_rev.freeze_revision_on_clear = true;
        let bad_rev = probe.run(&mut stale_rev);
        assert!(!bad_rev.all_passed());
        assert_eq!(bad_rev.failed, 5);
    }

    #[test]
    fn stream_liveness_probe_ignores_empty_deltas_and_measures_wait_recovery() {
        let mut probe = StreamLivenessProbe::new(1_000);
        assert_eq!(
            probe.observe(2_000, &StreamChunk::TextDelta(String::new())),
            StreamProbeControl::Continue
        );
        assert_eq!(
            probe.observe(
                3_000,
                &StreamChunk::WaitingOnModel {
                    reported_elapsed_ms: 2_000
                }
            ),
            StreamProbeControl::Continue
        );
        assert_eq!(
            probe.observe(4_000, &StreamChunk::AudioBytes(0)),
            StreamProbeControl::Continue
        );
        assert_eq!(
            probe.observe(5_000, &StreamChunk::TextDelta("ready".into())),
            StreamProbeControl::Done
        );

        let report = probe.finish(5_000);
        assert_eq!(report.ttft_status, BenchStatus::Passed);
        assert_eq!(report.ttft_ms, Some(4_000));
        assert_eq!(report.liveness_status, BenchStatus::Passed);
        assert_eq!(report.max_progress_gap_ms, Some(4_000));
        assert_eq!(report.stall_count, 0);
        assert_eq!(report.recovery_ms, Some(2_000));
        assert_eq!(report.empty_deltas_ignored, 2);
    }

    #[test]
    fn stream_liveness_probe_reports_unavailable_on_pre_progress_transport_error() {
        let mut probe = StreamLivenessProbe::new(0);
        assert_eq!(
            probe.observe(120, &StreamChunk::TransportError),
            StreamProbeControl::Done
        );
        let report = probe.finish(120);
        assert_eq!(report.ttft_status, BenchStatus::Failed);
        assert_eq!(report.liveness_status, BenchStatus::Unavailable);
        assert_eq!(report.max_progress_gap_ms, None);
        assert_eq!(
            report.failure_category,
            Some(BenchFailureCategory::Transport)
        );
    }

    #[test]
    fn call_trace_and_motion_trace_are_scoped_and_redact_opaque_ids() {
        assert_eq!(redact_command_id("cmd-42"), "cmd-42");
        assert_eq!(redact_command_id("call_7"), "call_7");
        let opaque = redact_command_id("toolu_01SecretProviderToken");
        assert!(opaque.starts_with('#'));
        assert_eq!(opaque.len(), 17);
        assert!(!opaque.contains("Secret"));

        let ((), trace) = CallTrace::scope(9, || {
            CallTrace::record(|t| {
                t.adapter = Some("openai-responses".into());
                t.model = Some("gpt-5.4".into());
                t.server_latency_ms = Some(18.5);
            });
            CallTrace::record_http_request();
            CallTrace::record_http_status(200);
            CallTrace::record_tool_boundary("toolu_opaque_999", &["x", "y"], 3);
            CallTrace::record_json_parse_boundary("arguments", 128, Some((1, 42)));
        });

        assert_eq!(trace.generation_id, 9);
        assert_eq!(trace.events.len(), 4);
        match &trace.events[2] {
            CallTraceEvent::ToolBoundary {
                command_tag,
                declared_fields,
                extra_field_count,
            } => {
                assert!(command_tag.starts_with('#'));
                assert_eq!(declared_fields, &vec!["x".to_owned(), "y".to_owned()]);
                assert_eq!(*extra_field_count, 1);
            }
            other => panic!("unexpected event: {other:?}"),
        }
        assert!(CallTrace::shared_handle().is_none());

        let ((), motion) = MotionTrace::scope(|| {
            MotionTrace::record_first_motion();
            MotionTrace::record_schedule_drift(Duration::from_millis(3), false);
            MotionTrace::record_schedule_drift(Duration::from_millis(9), true);
            MotionTrace::record_schedule_drift(Duration::from_millis(4), true);
            MotionTrace::record_coalesced();
            MotionTrace::record_expired_edge();
            MotionTrace::record_release(Duration::from_millis(6));
        });

        assert!(motion.first_motion_ms.is_some());
        assert_eq!(motion.scheduled_rows, 3);
        assert!((motion.schedule_drift_ms.unwrap() - 9.0).abs() < 1e-6);
        assert_eq!(motion.edge_rows, 2);
        assert!((motion.edge_drift_ms.unwrap() - 9.0).abs() < 1e-6);
        assert_eq!(motion.coalesced_rows, 1);
        assert_eq!(motion.expired_edges, 1);
        assert!((motion.release_ms.unwrap() - 6.0).abs() < 1e-6);
    }

    #[test]
    fn control_timeline_evaluator_checks_takeover_sla_and_frame_to_action() {
        let metrics = evaluate_control_timeline(&[
            ControlTimelineEvent::ObservationCaptured {
                observation_id: 1,
                started_ns: 1_000_000,
            },
            ControlTimelineEvent::ActionDispatched {
                step_id: 1,
                observation_id: 1,
                at_ns: 2_000_000,
            },
            ControlTimelineEvent::FirstEffect {
                step_id: 1,
                observation_id: 1,
                at_ns: 5_000_000,
            },
            ControlTimelineEvent::TakeoverReleased {
                input_at_ns: 10_000_000,
                released_at_ns: 12_500_000,
                held_after: Some(0),
                cleanup: CleanupStatus::Completed,
            },
            ControlTimelineEvent::TakeoverReleased {
                input_at_ns: 20_000_000,
                released_at_ns: 150_000_000,
                held_after: Some(0),
                cleanup: CleanupStatus::Completed,
            },
        ]);

        let passed_takeover = metrics
            .iter()
            .find(|m| m.metric == "takeover_release" && m.status == BenchStatus::Passed)
            .unwrap();
        assert!((passed_takeover.latency_ms.unwrap() - 2.5).abs() < 1e-6);

        let slow_takeover = metrics
            .iter()
            .find(|m| m.metric == "takeover_release" && m.status == BenchStatus::Failed)
            .unwrap();
        assert!((slow_takeover.latency_ms.unwrap() - 130.0).abs() < 1e-6);

        let f2a = metrics
            .iter()
            .find(|m| m.metric == "frame_to_action")
            .unwrap();
        assert_eq!(f2a.status, BenchStatus::Passed);
        assert!((f2a.latency_ms.unwrap() - 4.0).abs() < 1e-6);
    }

    #[test]
    fn call_trace_nested_scope_restores_cleanly_even_on_panic() {
        let ((), outer) = CallTrace::scope(1, || {
            CallTrace::record_http_request();
            let panicked = std::panic::catch_unwind(|| {
                let _ = CallTrace::scope(2, || {
                    CallTrace::record_http_status(503);
                    panic!("simulated panic inside nested scope");
                });
            });
            assert!(panicked.is_err());
            // Outer scope must still be active after inner panic unwinds.
            CallTrace::record_http_status(200);
        });
        assert_eq!(outer.generation_id, 1);
        assert_eq!(
            outer.events,
            vec![
                CallTraceEvent::HttpRequest,
                CallTraceEvent::HttpResponse { status: 200 }
            ]
        );
        assert!(CallTrace::shared_handle().is_none());
    }

    #[test]
    fn live_gui_20_probe_skips_remaining_steps_after_generation_change() {
        struct GenerationDriftDriver {
            calls: usize,
            inner: MockGuiDriver,
        }
        impl LiveGui20Driver for GenerationDriftDriver {
            fn observe(&mut self) -> Result<GuiObservation, String> {
                self.inner.observe()
            }
            fn status(&mut self) -> Result<GuiSessionStatus, String> {
                self.calls += 1;
                if self.calls >= 4 {
                    self.inner.generation_id = 99;
                }
                self.inner.status()
            }
            fn submit(
                &mut self,
                seq: u64,
                observation_id: u64,
                scene_revision: u64,
                action: GuiProbeAction,
            ) -> Result<GuiSubmitOutcome, String> {
                self.inner
                    .submit(seq, observation_id, scene_revision, action)
            }
        }
        let mut driver = GenerationDriftDriver {
            calls: 0,
            inner: MockGuiDriver::new(0.0),
        };
        let report = LiveGui20Probe::new().run(&mut driver);
        assert!(!report.all_passed());
        assert_eq!(report.passed, 1);
        assert_eq!(report.failed, 1);
        assert_eq!(report.skipped, 18);
    }
}
