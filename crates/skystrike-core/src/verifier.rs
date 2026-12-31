//! Multi-modal post-action verification state machine (`Expectation` + `VerifierJob`).
//!
//! Combines fast OS-level predicates (`OsPredicate`), UIA `SemanticDiff`, DXGI `VisualDiff`,
//! and CDP DOM assertions under `All` / `Any` combinators, with:
//! - `allow_preexisting` baseline gating so already-present state is never falsely attributed to
//!   a newly dispatched action unless explicitly allowed,
//! - [`DeferredCapture`] (`captured_at_ms >= completed_at_ms` and fresh `observation_id`)
//!   rejecting stale pre-action frames,
//! - Honest [`VerificationReceipt::AppliedUnverified`] receipts whenever only incidental/inferred
//!   evidence exists without a settling predicate.

use std::collections::{BTreeMap, BTreeSet};

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::types::{UiElement, WindowInfo};

/// Maximum conditions permitted inside a single [`Expectation`].
pub const MAX_EXPECTATION_CONDITIONS: usize = 20;

/// Maximum regex length permitted in text/URL/DOM verification patterns.
pub const MAX_REGEX_PATTERN_LEN: usize = 1024;

/// Maximum timeout allowed for a [`VerifierJob`] (2 minutes).
pub const MAX_VERIFIER_TIMEOUT_MS: u64 = 120_000;

/// Errors produced when validating expectations or advancing [`VerifierJob`] states.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum VerifierError {
    #[error("expectation must contain between 1 and {MAX_EXPECTATION_CONDITIONS} conditions")]
    InvalidConditionCount,
    #[error("invalid timeout_ms {0} (must be 100..={MAX_VERIFIER_TIMEOUT_MS})")]
    InvalidTimeout(u64),
    #[error("invalid regex pattern `{pattern}`: {reason}")]
    InvalidRegex { pattern: String, reason: String },
    #[error("invalid visual threshold {0} (must be finite in 0.0..=1.0)")]
    InvalidThreshold(String),
    #[error("invalid verifier job transition from {from:?} during `{action}`")]
    InvalidTransition {
        from: VerifierJobStatus,
        action: &'static str,
    },
    #[error("baseline must be recorded before observing post-action snapshots")]
    MissingBaseline,
}

/// Combinator controlling whether all or any conditions inside an [`Expectation`] must hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpectationMode {
    All,
    Any,
}

/// String matching mode shared by UIA text and CDP URL/DOM assertions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextMatchMode {
    Equals,
    #[default]
    Contains,
    Prefix,
    Suffix,
    Regex,
}

/// OS-first local predicates evaluated before any expensive visual/model checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "predicate", rename_all = "snake_case")]
pub enum OsPredicate {
    WindowTitleContains {
        needle: String,
        #[serde(default)]
        case_sensitive: bool,
    },
    FocusChanged,
    ClipboardDigestMatches {
        expected_digest: String,
    },
}

/// Semantic UIA node state attribute evaluated by [`SemanticAssertion::ElementStateEquals`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticStateField {
    Enabled,
    Selected,
    Checked,
    Expanded,
}

/// UIA semantic diff change classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticChangeKind {
    Added,
    Removed,
    Moved,
    StateChanged,
}

/// Individual UIA element change entry inside a [`SemanticDiff`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticNodeChange {
    pub runtime_id: Vec<i32>,
    pub name: String,
    pub control_type: String,
    pub change: SemanticChangeKind,
}

/// Reliability classification of a computed diff.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffStatus {
    #[default]
    NotRequested,
    Complete,
    Unreliable,
    Unavailable,
}

/// Structured UIA diff computed between pre-action and post-action [`UiElement`] trees.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticDiff {
    pub status: DiffStatus,
    pub changes: Vec<SemanticNodeChange>,
    pub focus_changed: bool,
}

impl SemanticDiff {
    /// Computes a deterministic [`SemanticDiff`] between two [`UiElement`] snapshots.
    pub fn between(
        before: &[UiElement],
        after: &[UiElement],
        before_window: Option<&WindowInfo>,
        after_window: Option<&WindowInfo>,
    ) -> Self {
        let mut before_by_key: BTreeMap<(String, String, Vec<i32>), &UiElement> = BTreeMap::new();
        for el in before {
            before_by_key.insert(
                (
                    el.control_type.clone(),
                    el.name.clone(),
                    el.runtime_id.clone(),
                ),
                el,
            );
        }

        let mut matched_before: BTreeSet<(String, String, Vec<i32>)> = BTreeSet::new();
        let mut changes = Vec::new();

        for el in after {
            let key = (
                el.control_type.clone(),
                el.name.clone(),
                el.runtime_id.clone(),
            );
            if let Some(prev) = before_by_key.get(&key) {
                matched_before.insert(key);
                if prev.is_enabled != el.is_enabled
                    || prev.is_selected != el.is_selected
                    || prev.is_checked != el.is_checked
                    || prev.is_expanded != el.is_expanded
                {
                    changes.push(SemanticNodeChange {
                        runtime_id: el.runtime_id.clone(),
                        name: el.name.clone(),
                        control_type: el.control_type.clone(),
                        change: SemanticChangeKind::StateChanged,
                    });
                } else if prev.bounds != el.bounds {
                    changes.push(SemanticNodeChange {
                        runtime_id: el.runtime_id.clone(),
                        name: el.name.clone(),
                        control_type: el.control_type.clone(),
                        change: SemanticChangeKind::Moved,
                    });
                }
            } else {
                changes.push(SemanticNodeChange {
                    runtime_id: el.runtime_id.clone(),
                    name: el.name.clone(),
                    control_type: el.control_type.clone(),
                    change: SemanticChangeKind::Added,
                });
            }
        }

        for (key, prev) in before_by_key {
            if !matched_before.contains(&key) {
                changes.push(SemanticNodeChange {
                    runtime_id: prev.runtime_id.clone(),
                    name: prev.name.clone(),
                    control_type: prev.control_type.clone(),
                    change: SemanticChangeKind::Removed,
                });
            }
        }

        let focus_changed = match (before_window, after_window) {
            (Some(b), Some(a)) => b.hwnd != a.hwnd || b.pid != a.pid,
            _ => false,
        };

        Self {
            status: DiffStatus::Complete,
            changes,
            focus_changed,
        }
    }
}

/// UIA semantic assertion evaluated against live elements and [`SemanticDiff`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "semantic", rename_all = "snake_case")]
pub enum SemanticAssertion {
    ElementPresent {
        query: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        control_type: Option<String>,
        expected_present: bool,
    },
    ElementStateEquals {
        query: String,
        field: SemanticStateField,
        expected: bool,
    },
    TextPresent {
        pattern: String,
        match_mode: TextMatchMode,
        expected_present: bool,
    },
    AnySemanticChange,
}

/// Desktop pixel rectangle used for DXGI visual diff assertions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisualRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl VisualRect {
    /// Returns `true` when `self` and `other` share non-empty pixel area.
    pub fn intersects(&self, other: &Self) -> bool {
        let a_r = i64::from(self.x) + i64::from(self.width);
        let a_b = i64::from(self.y) + i64::from(self.height);
        let b_r = i64::from(other.x) + i64::from(other.width);
        let b_b = i64::from(other.y) + i64::from(other.height);
        i64::from(self.x) < b_r
            && i64::from(other.x) < a_r
            && i64::from(self.y) < b_b
            && i64::from(other.y) < a_b
    }
}

/// Visual comparison metric computed from DXGI dirty/frame buffers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisualMetric {
    #[default]
    PixelRatio,
    MeanAbsoluteError,
    StructuralSimilarity,
}

/// DXGI frame comparison summary fed into [`VerifierJob`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VisualDiff {
    pub status: DiffStatus,
    pub geometry_changed: bool,
    pub changed_regions: Vec<VisualRect>,
    /// Fraction of changed pixels in `[0.0, 1.0]`.
    pub changed_pixel_ratio: f64,
    /// Optional normalized MAE in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_absolute_error: Option<f64>,
    /// Optional SSIM score in `[0.0, 1.0]` (`1.0` = identical).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssim: Option<f64>,
    /// `true` when topological ROI filtering classified the delta as blinking caret only.
    #[serde(default)]
    pub caret_only: bool,
    /// Optional matched template similarity scores keyed by template ID.
    #[serde(default)]
    pub template_scores: BTreeMap<String, f64>,
}

/// DXGI visual assertion evaluated against [`VisualDiff`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "visual", rename_all = "snake_case")]
pub enum VisualAssertion {
    RegionChanged {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        region: Option<VisualRect>,
        metric: VisualMetric,
        threshold: f64,
    },
    RegionStable {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        region: Option<VisualRect>,
        duration_ms: u64,
        metric: VisualMetric,
        threshold: f64,
    },
    TemplatePresent {
        template_id: String,
        min_similarity: f64,
        expected_present: bool,
    },
}

/// Browser page lifecycle milestone ordered from earliest to most settled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrowserLoadState {
    DomContentLoaded,
    Load,
    NetworkIdle,
}

/// Single DOM element state captured from CDP.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomElementSnapshot {
    pub text: String,
    pub attributes: BTreeMap<String, String>,
    pub visible: bool,
}

/// Browser DOM observation snapshot captured via CDP.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomSnapshot {
    pub url: String,
    pub title: String,
    pub load_state: Option<BrowserLoadState>,
    pub body_text: String,
    pub elements: BTreeMap<String, DomElementSnapshot>,
}

/// CDP DOM assertion evaluated against [`DomSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "browser", rename_all = "snake_case")]
pub enum BrowserDomAssertion {
    UrlMatches {
        pattern: String,
        match_mode: TextMatchMode,
    },
    DomExists {
        selector: String,
        expected_exists: bool,
    },
    DomTextMatches {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        selector: Option<String>,
        pattern: String,
        match_mode: TextMatchMode,
    },
    DomAttributeMatches {
        selector: String,
        attribute: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expected_value: Option<String>,
        expected_exists: bool,
    },
    PageLoadReached {
        required: BrowserLoadState,
    },
}

/// Unified verification condition across OS, UIA Semantic, DXGI Visual, and CDP DOM lanes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "lane", content = "condition", rename_all = "snake_case")]
pub enum VerificationCondition {
    Os(OsPredicate),
    Semantic(SemanticAssertion),
    Visual(VisualAssertion),
    Browser(BrowserDomAssertion),
}

/// Declarative post-action expectation combining 1..=20 conditions under `All` or `Any`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Expectation {
    pub mode: ExpectationMode,
    pub conditions: Vec<VerificationCondition>,
    pub timeout_ms: u64,
    pub poll_interval_ms: u64,
    pub allow_preexisting: bool,
}

impl Expectation {
    /// Constructs an `All` expectation with standard defaults (`timeout_ms = 10_000`,
    /// `poll_interval_ms = 250`, `allow_preexisting = false`).
    pub fn all(conditions: Vec<VerificationCondition>) -> Result<Self, VerifierError> {
        let exp = Self {
            mode: ExpectationMode::All,
            conditions,
            timeout_ms: 10_000,
            poll_interval_ms: 250,
            allow_preexisting: false,
        };
        exp.validate()?;
        Ok(exp)
    }

    /// Constructs an `Any` expectation with standard defaults.
    pub fn any(conditions: Vec<VerificationCondition>) -> Result<Self, VerifierError> {
        let exp = Self {
            mode: ExpectationMode::Any,
            conditions,
            timeout_ms: 10_000,
            poll_interval_ms: 250,
            allow_preexisting: false,
        };
        exp.validate()?;
        Ok(exp)
    }

    pub const fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    pub const fn with_allow_preexisting(mut self, allow: bool) -> Self {
        self.allow_preexisting = allow;
        self
    }

    /// Validates condition counts, timeout bounds, visual thresholds, and regex syntax.
    pub fn validate(&self) -> Result<(), VerifierError> {
        if self.conditions.is_empty() || self.conditions.len() > MAX_EXPECTATION_CONDITIONS {
            return Err(VerifierError::InvalidConditionCount);
        }
        if !(100..=MAX_VERIFIER_TIMEOUT_MS).contains(&self.timeout_ms) {
            return Err(VerifierError::InvalidTimeout(self.timeout_ms));
        }

        for cond in &self.conditions {
            match cond {
                VerificationCondition::Semantic(SemanticAssertion::TextPresent {
                    pattern,
                    match_mode: TextMatchMode::Regex,
                    ..
                })
                | VerificationCondition::Browser(
                    BrowserDomAssertion::UrlMatches {
                        pattern,
                        match_mode: TextMatchMode::Regex,
                    }
                    | BrowserDomAssertion::DomTextMatches {
                        pattern,
                        match_mode: TextMatchMode::Regex,
                        ..
                    },
                ) => validate_regex(pattern)?,
                VerificationCondition::Visual(
                    VisualAssertion::RegionChanged { threshold, .. }
                    | VisualAssertion::RegionStable { threshold, .. },
                ) => validate_unit_threshold(*threshold)?,
                VerificationCondition::Visual(VisualAssertion::TemplatePresent {
                    min_similarity,
                    ..
                }) => validate_unit_threshold(*min_similarity)?,
                _ => {}
            }
        }
        Ok(())
    }
}

fn validate_regex(pattern: &str) -> Result<(), VerifierError> {
    if pattern.len() > MAX_REGEX_PATTERN_LEN {
        return Err(VerifierError::InvalidRegex {
            pattern: pattern.chars().take(64).collect(),
            reason: format!("exceeds {MAX_REGEX_PATTERN_LEN} bytes"),
        });
    }
    Regex::new(pattern).map_err(|err| VerifierError::InvalidRegex {
        pattern: pattern.to_owned(),
        reason: err.to_string(),
    })?;
    Ok(())
}

fn validate_unit_threshold(threshold: f64) -> Result<(), VerifierError> {
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(VerifierError::InvalidThreshold(threshold.to_string()));
    }
    Ok(())
}

/// Freshness barrier guaranteeing that post-action verification only consumes captures taken
/// strictly *at or after* action completion (`captured_at_ms >= completed_at_ms`) with a new ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeferredCapture {
    pub before_observation_id: u64,
    pub completed_at_ms: u64,
}

impl DeferredCapture {
    pub const fn new(before_observation_id: u64, completed_at_ms: u64) -> Self {
        Self {
            before_observation_id,
            completed_at_ms,
        }
    }

    /// Returns `true` ONLY when `observation_id != before_observation_id` AND
    /// `captured_at_ms >= completed_at_ms`.
    pub const fn accepts(&self, observation_id: u64, captured_at_ms: u64) -> bool {
        observation_id != self.before_observation_id && captured_at_ms >= self.completed_at_ms
    }
}

/// Multi-modal observation snapshot evaluated at baseline or post-action polling ticks.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VerificationSnapshot {
    pub observation_id: u64,
    pub captured_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_window: Option<WindowInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clipboard_digest: Option<String>,
    #[serde(default)]
    pub uia_elements: Vec<UiElement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantic_diff: Option<SemanticDiff>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visual_diff: Option<VisualDiff>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dom: Option<DomSnapshot>,
}

/// Baseline evaluation captured before action dispatch to detect preexisting conditions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifierBaseline {
    pub job_id: String,
    pub baseline_observation_id: u64,
    pub captured_at_ms: u64,
    pub condition_preexisting: Vec<bool>,
}

/// Lifecycle phase of a [`VerifierJob`] state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifierJobStatus {
    Created,
    BaselineCaptured,
    Watching,
    Evaluating,
    Completed,
    Cancelled,
}

/// Final receipt emitted by a settled [`VerifierJob`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum VerificationReceipt {
    /// Explicit expectation satisfied according to its `All`/`Any` and `allow_preexisting` rules.
    VerifiedExpectation {
        job_id: String,
        observation_id: u64,
        preexisting: bool,
        matched_indices: Vec<usize>,
        summary: String,
    },
    /// Action ran, but no explicit settling predicate confirmed the requested semantic effect.
    /// Never masquerades as `VerifiedExpectation`.
    AppliedUnverified {
        job_id: String,
        observation_id: u64,
        progress_observed: bool,
        reason: String,
    },
    /// Condition(s) were already true at baseline and `allow_preexisting` is `false`.
    Preexisting {
        job_id: String,
        observation_id: u64,
        preexisting_indices: Vec<usize>,
        summary: String,
    },
    /// Explicit predicate evaluated false once settled or contradicted.
    Contradicted {
        job_id: String,
        observation_id: u64,
        failed_indices: Vec<usize>,
        summary: String,
    },
    /// Deadline elapsed before the expectation settled.
    TimedOut {
        job_id: String,
        last_observation_id: Option<u64>,
        elapsed_ms: u64,
        summary: String,
    },
    /// Job cancelled before completion (e.g. user takeover or stop lane).
    Cancelled { job_id: String, reason: String },
}

/// Step result returned by [`VerifierJob::observe`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObserveDecision {
    /// Frame rejected by [`DeferredCapture`] because it predates action completion or repeats baseline ID.
    RejectedStaleFrame {
        observation_id: u64,
        captured_at_ms: u64,
    },
    /// Still watching for condition satisfaction or stability duration.
    ContinueWatching,
    /// Job transitioned to [`VerifierJobStatus::Completed`] with a final [`VerificationReceipt`].
    Settled(VerificationReceipt),
}

/// Stateful verifier machine coordinating baseline capture, [`DeferredCapture`] gating,
/// multi-modal condition evaluation, stability timers, and honest receipts.
#[derive(Debug, Clone)]
pub struct VerifierJob {
    job_id: String,
    expectation: Option<Expectation>,
    status: VerifierJobStatus,
    baseline_snapshot: Option<VerificationSnapshot>,
    baseline: Option<VerifierBaseline>,
    deferred_capture: Option<DeferredCapture>,
    started_watching_ms: Option<u64>,
    deadline_ms: Option<u64>,
    /// Tracks first timestamp each `RegionStable` condition became continuously stable.
    stable_since_ms: BTreeMap<usize, u64>,
    last_observation_id: Option<u64>,
    receipt: Option<VerificationReceipt>,
}

impl VerifierJob {
    /// Compute changes only against this action's own baseline and after the
    /// acquisition gate has opened. Missing UIA data is not a removed tree.
    pub fn semantic_observation(&self, snapshot: &VerificationSnapshot) -> Option<SemanticDiff> {
        let before = self.baseline_snapshot.as_ref()?;
        if !self
            .deferred_capture?
            .accepts(snapshot.observation_id, snapshot.captured_at_ms)
            || before.uia_elements.is_empty()
            || snapshot.uia_elements.is_empty()
        {
            return None;
        }
        Some(SemanticDiff::between(
            &before.uia_elements,
            &snapshot.uia_elements,
            before.active_window.as_ref(),
            snapshot.active_window.as_ref(),
        ))
    }

    /// Creates a job with an explicit [`Expectation`].
    pub fn with_expectation(
        job_id: impl Into<String>,
        expectation: Expectation,
    ) -> Result<Self, VerifierError> {
        expectation.validate()?;
        Ok(Self {
            job_id: job_id.into(),
            expectation: Some(expectation),
            status: VerifierJobStatus::Created,
            baseline_snapshot: None,
            baseline: None,
            deferred_capture: None,
            started_watching_ms: None,
            deadline_ms: None,
            stable_since_ms: BTreeMap::new(),
            last_observation_id: None,
            receipt: None,
        })
    }

    /// Creates a job without an explicit expectation (emits honest [`VerificationReceipt::AppliedUnverified`]).
    pub fn inferred_action(job_id: impl Into<String>) -> Self {
        Self {
            job_id: job_id.into(),
            expectation: None,
            status: VerifierJobStatus::Created,
            baseline_snapshot: None,
            baseline: None,
            deferred_capture: None,
            started_watching_ms: None,
            deadline_ms: None,
            stable_since_ms: BTreeMap::new(),
            last_observation_id: None,
            receipt: None,
        }
    }

    pub fn job_id(&self) -> &str {
        &self.job_id
    }

    pub const fn status(&self) -> VerifierJobStatus {
        self.status
    }

    pub fn baseline(&self) -> Option<&VerifierBaseline> {
        self.baseline.as_ref()
    }

    pub const fn deferred_capture(&self) -> Option<DeferredCapture> {
        self.deferred_capture
    }

    pub fn receipt(&self) -> Option<&VerificationReceipt> {
        self.receipt.as_ref()
    }

    /// Phase 1: Records the pre-action baseline snapshot and evaluates preexisting flags.
    pub fn record_baseline(
        &mut self,
        snapshot: VerificationSnapshot,
    ) -> Result<&VerifierBaseline, VerifierError> {
        if self.status != VerifierJobStatus::Created {
            return Err(VerifierError::InvalidTransition {
                from: self.status,
                action: "record_baseline",
            });
        }
        let mut preexisting = Vec::new();
        if let Some(exp) = &self.expectation {
            for cond in &exp.conditions {
                // Diff/focus-change predicates cannot be preexisting prior to dispatch.
                let held = eval_condition(cond, None, &snapshot, None, false) == Some(true);
                preexisting.push(held);
            }
        }
        let baseline = VerifierBaseline {
            job_id: self.job_id.clone(),
            baseline_observation_id: snapshot.observation_id,
            captured_at_ms: snapshot.captured_at_ms,
            condition_preexisting: preexisting,
        };
        self.baseline_snapshot = Some(snapshot);
        self.baseline = Some(baseline);
        self.status = VerifierJobStatus::BaselineCaptured;
        Ok(self.baseline.as_ref().expect("baseline set"))
    }

    /// Phase 2: Marks the action completed at `completed_at_ms`, arming [`DeferredCapture`]
    /// so only observations with `captured_at_ms >= completed_at_ms` are accepted.
    pub fn begin_watching(
        &mut self,
        completed_at_ms: u64,
    ) -> Result<DeferredCapture, VerifierError> {
        if self.status != VerifierJobStatus::BaselineCaptured {
            return Err(VerifierError::InvalidTransition {
                from: self.status,
                action: "begin_watching",
            });
        }
        let Some(baseline) = &self.baseline else {
            return Err(VerifierError::MissingBaseline);
        };
        let gate = DeferredCapture::new(baseline.baseline_observation_id, completed_at_ms);
        let timeout_ms = self.expectation.as_ref().map_or(5_000, |e| e.timeout_ms);
        self.deferred_capture = Some(gate);
        self.started_watching_ms = Some(completed_at_ms);
        self.deadline_ms = Some(completed_at_ms.saturating_add(timeout_ms));
        self.status = VerifierJobStatus::Watching;
        Ok(gate)
    }

    /// Phase 3: Evaluates a candidate post-action snapshot against [`DeferredCapture`] and the
    /// configured [`Expectation`] (or produces [`VerificationReceipt::AppliedUnverified`] when inferred).
    pub fn observe(
        &mut self,
        snapshot: &VerificationSnapshot,
    ) -> Result<ObserveDecision, VerifierError> {
        if self.status != VerifierJobStatus::Watching {
            return Err(VerifierError::InvalidTransition {
                from: self.status,
                action: "observe",
            });
        }
        let gate = self
            .deferred_capture
            .ok_or(VerifierError::MissingBaseline)?;
        if !gate.accepts(snapshot.observation_id, snapshot.captured_at_ms) {
            return Ok(ObserveDecision::RejectedStaleFrame {
                observation_id: snapshot.observation_id,
                captured_at_ms: snapshot.captured_at_ms,
            });
        }

        self.status = VerifierJobStatus::Evaluating;
        self.last_observation_id = Some(snapshot.observation_id);

        // No explicit expectation -> honest AppliedUnverified receipt only.
        let Some(expectation) = self.expectation.clone() else {
            let progress_observed = self.inferred_progress_observed(snapshot);
            let reason = if progress_observed {
                "Target pixels or UI changed, but no explicit verification predicate confirmed the requested effect."
            } else {
                "No clear target change observed and no explicit verification predicate was supplied."
            };
            let receipt = VerificationReceipt::AppliedUnverified {
                job_id: self.job_id.clone(),
                observation_id: snapshot.observation_id,
                progress_observed,
                reason: reason.to_owned(),
            };
            self.receipt = Some(receipt.clone());
            self.status = VerifierJobStatus::Completed;
            return Ok(ObserveDecision::Settled(receipt));
        };

        let baseline_snap = self.baseline_snapshot.as_ref();
        let preexisting_flags = self
            .baseline
            .as_ref()
            .map(|b| b.condition_preexisting.as_slice())
            .unwrap_or(&[]);

        // Compute semantic diff lazily if caller supplied UIA snapshots without precomputing it.
        let computed_sem_diff = if snapshot.semantic_diff.is_none() {
            baseline_snap.map(|b| {
                SemanticDiff::between(
                    &b.uia_elements,
                    &snapshot.uia_elements,
                    b.active_window.as_ref(),
                    snapshot.active_window.as_ref(),
                )
            })
        } else {
            None
        };
        let sem_diff_ref = snapshot
            .semantic_diff
            .as_ref()
            .or(computed_sem_diff.as_ref());

        let mut results: Vec<Option<bool>> = Vec::with_capacity(expectation.conditions.len());
        for (idx, cond) in expectation.conditions.iter().enumerate() {
            let outcome = match cond {
                VerificationCondition::Visual(VisualAssertion::RegionStable {
                    region,
                    duration_ms,
                    metric,
                    threshold,
                }) => Self::eval_region_stable(
                    &mut self.stable_since_ms,
                    idx,
                    snapshot,
                    *region,
                    *duration_ms,
                    *metric,
                    *threshold,
                ),
                other => eval_condition(other, baseline_snap, snapshot, sem_diff_ref, true),
            };
            results.push(outcome);
        }

        let timed_out = self
            .deadline_ms
            .is_some_and(|dl| snapshot.captured_at_ms >= dl);

        let decision = match expectation.mode {
            ExpectationMode::All => self.evaluate_all_mode(
                &expectation,
                &results,
                preexisting_flags,
                snapshot,
                timed_out,
            ),
            ExpectationMode::Any => self.evaluate_any_mode(
                &expectation,
                &results,
                preexisting_flags,
                snapshot,
                timed_out,
            ),
        };

        match &decision {
            ObserveDecision::Settled(receipt) => {
                self.receipt = Some(receipt.clone());
                self.status = VerifierJobStatus::Completed;
            }
            ObserveDecision::ContinueWatching => {
                self.status = VerifierJobStatus::Watching;
            }
            ObserveDecision::RejectedStaleFrame { .. } => {
                self.status = VerifierJobStatus::Watching;
            }
        }
        Ok(decision)
    }

    /// Cancels an active verifier job cleanly (for example on user takeover or stop signal).
    pub fn cancel(&mut self, reason: impl Into<String>) -> VerificationReceipt {
        let receipt = VerificationReceipt::Cancelled {
            job_id: self.job_id.clone(),
            reason: reason.into(),
        };
        self.receipt = Some(receipt.clone());
        self.status = VerifierJobStatus::Cancelled;
        receipt
    }

    fn evaluate_all_mode(
        &self,
        expectation: &Expectation,
        results: &[Option<bool>],
        preexisting_flags: &[bool],
        snapshot: &VerificationSnapshot,
        timed_out: bool,
    ) -> ObserveDecision {
        let all_true = results.iter().all(|r| *r == Some(true));
        if all_true {
            let preexisting_indices: Vec<usize> = preexisting_flags
                .iter()
                .enumerate()
                .filter_map(|(i, &pre)| pre.then_some(i))
                .collect();
            let all_preexisting = !preexisting_indices.is_empty()
                && preexisting_indices.len() == expectation.conditions.len();
            if all_preexisting && !expectation.allow_preexisting {
                return ObserveDecision::Settled(VerificationReceipt::Preexisting {
                    job_id: self.job_id.clone(),
                    observation_id: snapshot.observation_id,
                    preexisting_indices,
                    summary: "All conditions were already satisfied at baseline and allow_preexisting=false."
                        .to_owned(),
                });
            }
            return ObserveDecision::Settled(VerificationReceipt::VerifiedExpectation {
                job_id: self.job_id.clone(),
                observation_id: snapshot.observation_id,
                preexisting: all_preexisting,
                matched_indices: (0..results.len()).collect(),
                summary: "All expectation conditions satisfied.".to_owned(),
            });
        }

        if timed_out {
            let failed_indices: Vec<usize> = results
                .iter()
                .enumerate()
                .filter_map(|(i, r)| (*r == Some(false)).then_some(i))
                .collect();
            if !failed_indices.is_empty() {
                return ObserveDecision::Settled(VerificationReceipt::Contradicted {
                    job_id: self.job_id.clone(),
                    observation_id: snapshot.observation_id,
                    failed_indices,
                    summary: "One or more required conditions evaluated false at deadline."
                        .to_owned(),
                });
            }
            let elapsed_ms = self
                .started_watching_ms
                .map_or(0, |s| snapshot.captured_at_ms.saturating_sub(s));
            return ObserveDecision::Settled(VerificationReceipt::TimedOut {
                job_id: self.job_id.clone(),
                last_observation_id: Some(snapshot.observation_id),
                elapsed_ms,
                summary: "Timed out waiting for expectation conditions.".to_owned(),
            });
        }

        ObserveDecision::ContinueWatching
    }

    fn evaluate_any_mode(
        &self,
        expectation: &Expectation,
        results: &[Option<bool>],
        preexisting_flags: &[bool],
        snapshot: &VerificationSnapshot,
        timed_out: bool,
    ) -> ObserveDecision {
        let mut newly_matched = Vec::new();
        let mut preexisting_matched = Vec::new();

        for (i, r) in results.iter().enumerate() {
            if *r == Some(true) {
                if preexisting_flags.get(i).copied().unwrap_or(false) {
                    preexisting_matched.push(i);
                } else {
                    newly_matched.push(i);
                }
            }
        }

        if !newly_matched.is_empty() {
            return ObserveDecision::Settled(VerificationReceipt::VerifiedExpectation {
                job_id: self.job_id.clone(),
                observation_id: snapshot.observation_id,
                preexisting: false,
                matched_indices: newly_matched,
                summary: "Expectation satisfied by newly met condition.".to_owned(),
            });
        }

        if !preexisting_matched.is_empty() && expectation.allow_preexisting {
            return ObserveDecision::Settled(VerificationReceipt::VerifiedExpectation {
                job_id: self.job_id.clone(),
                observation_id: snapshot.observation_id,
                preexisting: true,
                matched_indices: preexisting_matched,
                summary: "Expectation satisfied by preexisting baseline condition (allow_preexisting=true)."
                    .to_owned(),
            });
        }

        if timed_out {
            if !preexisting_matched.is_empty() {
                return ObserveDecision::Settled(VerificationReceipt::Preexisting {
                    job_id: self.job_id.clone(),
                    observation_id: snapshot.observation_id,
                    preexisting_indices: preexisting_matched,
                    summary: "Only preexisting baseline conditions held through deadline and allow_preexisting=false."
                        .to_owned(),
                });
            }
            let elapsed_ms = self
                .started_watching_ms
                .map_or(0, |s| snapshot.captured_at_ms.saturating_sub(s));
            return ObserveDecision::Settled(VerificationReceipt::TimedOut {
                job_id: self.job_id.clone(),
                last_observation_id: Some(snapshot.observation_id),
                elapsed_ms,
                summary: "Timed out waiting for any expectation condition.".to_owned(),
            });
        }

        ObserveDecision::ContinueWatching
    }

    fn eval_region_stable(
        stable_since_ms: &mut BTreeMap<usize, u64>,
        idx: usize,
        snapshot: &VerificationSnapshot,
        region: Option<VisualRect>,
        duration_ms: u64,
        metric: VisualMetric,
        threshold: f64,
    ) -> Option<bool> {
        let diff = snapshot.visual_diff.as_ref()?;
        if diff.status != DiffStatus::Complete {
            stable_since_ms.remove(&idx);
            return None;
        }
        let region_dirty = region.is_none_or(|roi| {
            diff.changed_regions.is_empty()
                || diff.changed_regions.iter().any(|r| r.intersects(&roi))
        });
        let delta_score = visual_delta_score(diff, metric)?;
        let is_stable_now = diff.caret_only || !region_dirty || delta_score <= threshold;

        if is_stable_now {
            let since = *stable_since_ms
                .entry(idx)
                .or_insert(snapshot.captured_at_ms);
            Some(snapshot.captured_at_ms.saturating_sub(since) >= duration_ms)
        } else {
            stable_since_ms.remove(&idx);
            Some(false)
        }
    }

    fn inferred_progress_observed(&self, snapshot: &VerificationSnapshot) -> bool {
        if let Some(vdiff) = &snapshot.visual_diff
            && vdiff.status == DiffStatus::Complete
            && !vdiff.caret_only
            && (vdiff.geometry_changed || vdiff.changed_pixel_ratio > 0.0)
        {
            return true;
        }
        if let Some(sdiff) = &snapshot.semantic_diff
            && sdiff.status == DiffStatus::Complete
            && (sdiff.focus_changed || !sdiff.changes.is_empty())
        {
            return true;
        }
        if let (Some(before), Some(after)) = (
            self.baseline_snapshot
                .as_ref()
                .and_then(|b| b.active_window.as_ref()),
            snapshot.active_window.as_ref(),
        ) && (before.hwnd != after.hwnd || before.title != after.title)
        {
            return true;
        }
        false
    }
}

fn eval_condition(
    cond: &VerificationCondition,
    before: Option<&VerificationSnapshot>,
    after: &VerificationSnapshot,
    sem_diff: Option<&SemanticDiff>,
    post_action: bool,
) -> Option<bool> {
    match cond {
        VerificationCondition::Os(pred) => eval_os_predicate(pred, before, after, post_action),
        VerificationCondition::Semantic(assert) => {
            eval_semantic_assertion(assert, after, sem_diff, post_action)
        }
        VerificationCondition::Visual(assert) => eval_visual_assertion(assert, after, post_action),
        VerificationCondition::Browser(assert) => eval_browser_assertion(assert, after),
    }
}

fn eval_os_predicate(
    pred: &OsPredicate,
    before: Option<&VerificationSnapshot>,
    after: &VerificationSnapshot,
    post_action: bool,
) -> Option<bool> {
    match pred {
        OsPredicate::WindowTitleContains {
            needle,
            case_sensitive,
        } => {
            let win = after.active_window.as_ref()?;
            if win.title.is_empty() || needle.trim().is_empty() {
                return None;
            }
            let matched = if *case_sensitive {
                win.title.contains(needle)
            } else {
                win.title
                    .to_ascii_lowercase()
                    .contains(&needle.to_ascii_lowercase())
            };
            Some(matched)
        }
        OsPredicate::FocusChanged => {
            if !post_action {
                return Some(false);
            }
            let prev = before?.active_window.as_ref()?;
            let curr = after.active_window.as_ref()?;
            Some(
                prev.hwnd != curr.hwnd
                    || prev.pid != curr.pid
                    || prev.start_time != curr.start_time,
            )
        }
        OsPredicate::ClipboardDigestMatches { expected_digest } => {
            let actual = after.clipboard_digest.as_deref()?;
            Some(actual == expected_digest)
        }
    }
}

fn eval_semantic_assertion(
    assertion: &SemanticAssertion,
    after: &VerificationSnapshot,
    sem_diff: Option<&SemanticDiff>,
    post_action: bool,
) -> Option<bool> {
    match assertion {
        SemanticAssertion::ElementPresent {
            query,
            control_type,
            expected_present,
        } => {
            let needle = query.to_ascii_lowercase();
            let found = after.uia_elements.iter().any(|el| {
                let name_hit = el.name.to_ascii_lowercase().contains(&needle);
                let type_hit = control_type
                    .as_deref()
                    .is_none_or(|ct| el.control_type.eq_ignore_ascii_case(ct));
                name_hit && type_hit
            });
            Some(found == *expected_present)
        }
        SemanticAssertion::ElementStateEquals {
            query,
            field,
            expected,
        } => {
            let needle = query.to_ascii_lowercase();
            let el = after
                .uia_elements
                .iter()
                .find(|el| el.name.to_ascii_lowercase().contains(&needle))?;
            let actual = match field {
                SemanticStateField::Enabled => Some(el.is_enabled),
                SemanticStateField::Selected => el.is_selected,
                SemanticStateField::Checked => el.is_checked,
                SemanticStateField::Expanded => el.is_expanded,
            }?;
            Some(actual == *expected)
        }
        SemanticAssertion::TextPresent {
            pattern,
            match_mode,
            expected_present,
        } => {
            let found = after
                .uia_elements
                .iter()
                .any(|el| !el.is_password && text_matches(&el.name, pattern, *match_mode));
            Some(found == *expected_present)
        }
        SemanticAssertion::AnySemanticChange => {
            if !post_action {
                return Some(false);
            }
            let diff = sem_diff?;
            if diff.status != DiffStatus::Complete {
                return None;
            }
            Some(diff.focus_changed || !diff.changes.is_empty())
        }
    }
}

fn visual_delta_score(diff: &VisualDiff, metric: VisualMetric) -> Option<f64> {
    match metric {
        VisualMetric::PixelRatio => Some(diff.changed_pixel_ratio),
        VisualMetric::MeanAbsoluteError => diff.mean_absolute_error,
        VisualMetric::StructuralSimilarity => diff.ssim.map(|s| (1.0 - s).clamp(0.0, 1.0)),
    }
}

fn eval_visual_assertion(
    assertion: &VisualAssertion,
    after: &VerificationSnapshot,
    post_action: bool,
) -> Option<bool> {
    let diff = after.visual_diff.as_ref()?;
    if diff.status != DiffStatus::Complete {
        return None;
    }
    match assertion {
        VisualAssertion::RegionChanged {
            region,
            metric,
            threshold,
        } => {
            if !post_action {
                return Some(false);
            }
            if diff.caret_only {
                return Some(false);
            }
            if let Some(roi) = region
                && !diff.changed_regions.iter().any(|r| r.intersects(roi))
            {
                return Some(false);
            }
            let score = visual_delta_score(diff, *metric)?;
            Some(score >= *threshold)
        }
        VisualAssertion::RegionStable { .. } => {
            // Handled statefully via `eval_region_stable`; never preexisting at baseline.
            Some(false)
        }
        VisualAssertion::TemplatePresent {
            template_id,
            min_similarity,
            expected_present,
        } => {
            let sim = *diff.template_scores.get(template_id)?;
            Some((sim >= *min_similarity) == *expected_present)
        }
    }
}

fn eval_browser_assertion(
    assertion: &BrowserDomAssertion,
    after: &VerificationSnapshot,
) -> Option<bool> {
    let dom = after.dom.as_ref()?;
    match assertion {
        BrowserDomAssertion::UrlMatches {
            pattern,
            match_mode,
        } => Some(text_matches(&dom.url, pattern, *match_mode)),
        BrowserDomAssertion::DomExists {
            selector,
            expected_exists,
        } => Some(dom.elements.contains_key(selector) == *expected_exists),
        BrowserDomAssertion::DomTextMatches {
            selector,
            pattern,
            match_mode,
        } => {
            let text = match selector {
                Some(sel) => dom.elements.get(sel).map(|e| e.text.as_str())?,
                None => dom.body_text.as_str(),
            };
            Some(text_matches(text, pattern, *match_mode))
        }
        BrowserDomAssertion::DomAttributeMatches {
            selector,
            attribute,
            expected_value,
            expected_exists,
        } => {
            let Some(el) = dom.elements.get(selector) else {
                return Some(!*expected_exists);
            };
            match el.attributes.get(attribute) {
                None => Some(!*expected_exists),
                Some(actual) => {
                    if !*expected_exists {
                        Some(false)
                    } else if let Some(expected) = expected_value {
                        Some(actual == expected)
                    } else {
                        Some(true)
                    }
                }
            }
        }
        BrowserDomAssertion::PageLoadReached { required } => {
            let current = dom.load_state?;
            Some(current >= *required)
        }
    }
}

fn text_matches(haystack: &str, needle: &str, mode: TextMatchMode) -> bool {
    match mode {
        TextMatchMode::Equals => haystack == needle,
        TextMatchMode::Contains => haystack.contains(needle),
        TextMatchMode::Prefix => haystack.starts_with(needle),
        TextMatchMode::Suffix => haystack.ends_with(needle),
        TextMatchMode::Regex => Regex::new(needle).is_ok_and(|re| re.is_match(haystack)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(hwnd: isize, pid: u32, title: &str) -> WindowInfo {
        WindowInfo {
            hwnd,
            pid,
            start_time: 1000,
            title: title.to_owned(),
            process_name: "app.exe".to_owned(),
            bounds: [0, 0, 1920, 1080],
            is_foreground: true,
        }
    }

    fn button(name: &str, checked: Option<bool>) -> UiElement {
        UiElement {
            runtime_id: vec![1, 2],
            name: name.to_owned(),
            control_type: "Button".to_owned(),
            bounds: [10, 10, 100, 40],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: checked,
            is_expanded: None,
        }
    }

    #[test]
    fn semantic_observation_requires_real_post_dispatch_acquisition() {
        let mut job = VerifierJob::inferred_action("test");
        let mut snap = VerificationSnapshot {
            observation_id: 10,
            captured_at_ms: 1000,
            uia_elements: vec![button("Fixture", Some(false))],
            ..Default::default()
        };
        job.record_baseline(snap.clone()).unwrap();
        job.begin_watching(1100).unwrap();
        snap.observation_id += 1;
        snap.uia_elements[0].is_checked = Some(true);
        assert!(job.semantic_observation(&snap).is_none());
        snap.captured_at_ms = 1101;
        assert_eq!(job.semantic_observation(&snap).unwrap().changes.len(), 1);
        snap.uia_elements.clear();
        assert!(job.semantic_observation(&snap).is_none());
    }

    #[test]
    fn deferred_capture_rejects_stale_and_baseline_frames() {
        let exp = Expectation::all(vec![VerificationCondition::Os(
            OsPredicate::WindowTitleContains {
                needle: "Settings".into(),
                case_sensitive: false,
            },
        )])
        .unwrap();

        let mut job = VerifierJob::with_expectation("job-1", exp).unwrap();
        let baseline = VerificationSnapshot {
            observation_id: 10,
            captured_at_ms: 1000,
            active_window: Some(window(1, 100, "Home")),
            ..Default::default()
        };
        job.record_baseline(baseline).unwrap();
        let gate = job.begin_watching(1500).unwrap();
        assert!(!gate.accepts(10, 1600)); // same baseline ID rejected
        assert!(!gate.accepts(11, 1499)); // predates completed_at rejected
        assert!(gate.accepts(11, 1500)); // captured_at >= completed_at accepted

        let stale = VerificationSnapshot {
            observation_id: 11,
            captured_at_ms: 1450,
            active_window: Some(window(2, 100, "Settings")),
            ..Default::default()
        };
        assert_eq!(
            job.observe(&stale).unwrap(),
            ObserveDecision::RejectedStaleFrame {
                observation_id: 11,
                captured_at_ms: 1450
            }
        );
        assert_eq!(job.status(), VerifierJobStatus::Watching);

        let fresh = VerificationSnapshot {
            observation_id: 12,
            captured_at_ms: 1550,
            active_window: Some(window(2, 100, "Settings")),
            ..Default::default()
        };
        let settled = job.observe(&fresh).unwrap();
        assert!(matches!(
            settled,
            ObserveDecision::Settled(VerificationReceipt::VerifiedExpectation {
                observation_id: 12,
                preexisting: false,
                ..
            })
        ));
    }

    #[test]
    fn allow_preexisting_gates_already_satisfied_baseline_conditions() {
        let cond = VerificationCondition::Os(OsPredicate::ClipboardDigestMatches {
            expected_digest: "sha256:abc".into(),
        });

        // allow_preexisting = false -> reports Preexisting, NOT VerifiedExpectation.
        let strict_exp = Expectation::all(vec![cond.clone()]).unwrap();
        let mut strict_job = VerifierJob::with_expectation("job-strict", strict_exp).unwrap();
        let base = VerificationSnapshot {
            observation_id: 1,
            captured_at_ms: 100,
            clipboard_digest: Some("sha256:abc".into()),
            ..Default::default()
        };
        strict_job.record_baseline(base).unwrap();
        strict_job.begin_watching(200).unwrap();
        let after = VerificationSnapshot {
            observation_id: 2,
            captured_at_ms: 250,
            clipboard_digest: Some("sha256:abc".into()),
            ..Default::default()
        };
        assert!(matches!(
            strict_job.observe(&after).unwrap(),
            ObserveDecision::Settled(VerificationReceipt::Preexisting { .. })
        ));

        // allow_preexisting = true -> confirms immediately with preexisting: true.
        let allow_exp = Expectation::all(vec![cond])
            .unwrap()
            .with_allow_preexisting(true);
        let mut allow_job = VerifierJob::with_expectation("job-allow", allow_exp).unwrap();
        allow_job
            .record_baseline(VerificationSnapshot {
                observation_id: 1,
                captured_at_ms: 100,
                clipboard_digest: Some("sha256:abc".into()),
                ..Default::default()
            })
            .unwrap();
        allow_job.begin_watching(200).unwrap();
        assert!(matches!(
            allow_job.observe(&after).unwrap(),
            ObserveDecision::Settled(VerificationReceipt::VerifiedExpectation {
                preexisting: true,
                ..
            })
        ));
    }

    #[test]
    fn combines_uia_semantic_dxgi_visual_and_cdp_dom_assertions_and_rejects_caret_only() {
        let roi = VisualRect {
            x: 100,
            y: 100,
            width: 200,
            height: 80,
        };
        let exp = Expectation::all(vec![
            VerificationCondition::Os(OsPredicate::FocusChanged),
            VerificationCondition::Semantic(SemanticAssertion::ElementStateEquals {
                query: "Save".into(),
                field: SemanticStateField::Checked,
                expected: true,
            }),
            VerificationCondition::Visual(VisualAssertion::RegionChanged {
                region: Some(roi),
                metric: VisualMetric::PixelRatio,
                threshold: 0.05,
            }),
            VerificationCondition::Browser(BrowserDomAssertion::DomTextMatches {
                selector: Some("#banner".into()),
                pattern: r"^Saved #\d+$".into(),
                match_mode: TextMatchMode::Regex,
            }),
        ])
        .unwrap();

        let mut job = VerifierJob::with_expectation("job-multi", exp).unwrap();
        job.record_baseline(VerificationSnapshot {
            observation_id: 1,
            captured_at_ms: 100,
            active_window: Some(window(1, 10, "Editor")),
            uia_elements: vec![button("Save", Some(false))],
            ..Default::default()
        })
        .unwrap();
        job.begin_watching(200).unwrap();

        let mut dom_elements = BTreeMap::new();
        dom_elements.insert(
            "#banner".into(),
            DomElementSnapshot {
                text: "Saved #42".into(),
                attributes: BTreeMap::new(),
                visible: true,
            },
        );
        let dom = DomSnapshot {
            url: "https://app.example/docs/42".into(),
            title: "Docs".into(),
            load_state: Some(BrowserLoadState::NetworkIdle),
            body_text: "Saved #42".into(),
            elements: dom_elements,
        };

        // Caret-only visual diff must NOT satisfy RegionChanged.
        let caret_snap = VerificationSnapshot {
            observation_id: 2,
            captured_at_ms: 300,
            active_window: Some(window(2, 10, "Saved")),
            uia_elements: vec![button("Save", Some(true))],
            visual_diff: Some(VisualDiff {
                status: DiffStatus::Complete,
                changed_regions: vec![roi],
                changed_pixel_ratio: 0.12,
                caret_only: true,
                ..Default::default()
            }),
            dom: Some(dom.clone()),
            ..Default::default()
        };
        assert_eq!(
            job.observe(&caret_snap).unwrap(),
            ObserveDecision::ContinueWatching
        );

        // Real glyph/content change satisfies all 4 lanes.
        let real_snap = VerificationSnapshot {
            observation_id: 3,
            captured_at_ms: 400,
            active_window: Some(window(2, 10, "Saved")),
            uia_elements: vec![button("Save", Some(true))],
            visual_diff: Some(VisualDiff {
                status: DiffStatus::Complete,
                changed_regions: vec![roi],
                changed_pixel_ratio: 0.12,
                caret_only: false,
                ..Default::default()
            }),
            dom: Some(dom),
            ..Default::default()
        };
        assert!(matches!(
            job.observe(&real_snap).unwrap(),
            ObserveDecision::Settled(VerificationReceipt::VerifiedExpectation {
                observation_id: 3,
                ..
            })
        ));
    }

    #[test]
    fn inferred_action_emits_honest_applied_unverified_receipt() {
        let mut job = VerifierJob::inferred_action("job-inferred");
        job.record_baseline(VerificationSnapshot {
            observation_id: 1,
            captured_at_ms: 100,
            ..Default::default()
        })
        .unwrap();
        job.begin_watching(150).unwrap();

        let post = VerificationSnapshot {
            observation_id: 2,
            captured_at_ms: 200,
            visual_diff: Some(VisualDiff {
                status: DiffStatus::Complete,
                changed_pixel_ratio: 0.08,
                caret_only: false,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(matches!(
            job.observe(&post).unwrap(),
            ObserveDecision::Settled(VerificationReceipt::AppliedUnverified {
                observation_id: 2,
                progress_observed: true,
                ..
            })
        ));
    }

    #[test]
    fn region_stable_tracks_continuous_window_and_any_mode_waits_past_preexisting() {
        let roi = VisualRect {
            x: 0,
            y: 0,
            width: 100,
            height: 100,
        };
        let exp = Expectation::any(vec![
            VerificationCondition::Os(OsPredicate::ClipboardDigestMatches {
                expected_digest: "preexisting-digest".into(),
            }),
            VerificationCondition::Visual(VisualAssertion::RegionStable {
                region: Some(roi),
                duration_ms: 200,
                metric: VisualMetric::PixelRatio,
                threshold: 0.01,
            }),
        ])
        .unwrap();

        let mut job = VerifierJob::with_expectation("job-stable", exp).unwrap();
        job.record_baseline(VerificationSnapshot {
            observation_id: 1,
            captured_at_ms: 100,
            clipboard_digest: Some("preexisting-digest".into()),
            ..Default::default()
        })
        .unwrap();
        job.begin_watching(200).unwrap();

        // At t=250, clipboard matches preexisting only, region still changing -> ContinueWatching.
        let moving = VerificationSnapshot {
            observation_id: 2,
            captured_at_ms: 250,
            clipboard_digest: Some("preexisting-digest".into()),
            visual_diff: Some(VisualDiff {
                status: DiffStatus::Complete,
                changed_regions: vec![roi],
                changed_pixel_ratio: 0.15,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(
            job.observe(&moving).unwrap(),
            ObserveDecision::ContinueWatching
        );

        // At t=300, region becomes stable (start of 200ms stability window).
        let stable_start = VerificationSnapshot {
            observation_id: 3,
            captured_at_ms: 300,
            clipboard_digest: Some("preexisting-digest".into()),
            visual_diff: Some(VisualDiff {
                status: DiffStatus::Complete,
                changed_regions: vec![roi],
                changed_pixel_ratio: 0.0,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(
            job.observe(&stable_start).unwrap(),
            ObserveDecision::ContinueWatching
        );

        // At t=500 (200ms continuously stable), RegionStable satisfies the Any expectation freshly!
        let stable_done = VerificationSnapshot {
            observation_id: 4,
            captured_at_ms: 500,
            clipboard_digest: Some("preexisting-digest".into()),
            visual_diff: Some(VisualDiff {
                status: DiffStatus::Complete,
                changed_regions: vec![roi],
                changed_pixel_ratio: 0.0,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(matches!(
            job.observe(&stable_done).unwrap(),
            ObserveDecision::Settled(VerificationReceipt::VerifiedExpectation {
                observation_id: 4,
                preexisting: false,
                ref matched_indices,
                ..
            }) if matched_indices == &[1]
        ));
    }
}
