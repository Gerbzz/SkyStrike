//! Audited input hold ledger, lease supervision, physical displacement deadband,
//! takeover timeline telemetry, and exact integer center-of-pixel coordinate mapping.
//!
//! Designed for fail-closed desktop safety:
//! - [`InputLedger`] tracks every synthetic key, modifier, and mouse button across
//!   four explicit phases (`Pressing`, `Held`, `CancelledDown`, `Releasing`) so a
//!   cancellation racing an in-flight native DOWN can never drop a stuck input.
//! - [`HoldLeaseSupervisor`] enforces a 25 ms renewal cadence, 60 ms liveness TTL,
//!   and 25 ms `ReleasePending` retry loop while never reviving an expired lease.
//! - [`CleanupLatch`] fails closed whenever cleanup ends `Partial`, `Failed`, or `Unknown`.
//! - [`MotionRing`] integrates signed physical pointer displacement across 25 × 10 ms
//!   bins (250 ms rolling window) to separate micro-jitter from intentional takeover.
//! - [`ControlTimelineEvent`] records monotonic timestamps for `<100 ms` takeover SLA audits.
//! - [`map_pixel_to_sendinput_axis`] targets exact pixel centers in Win32's 16-bit
//!   `MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK` coordinate space.

use std::collections::VecDeque;
use std::fmt;
use std::num::NonZeroU16;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::types::MouseButton;

/// Lease renewal cadence for sustained held keys or mouse buttons.
pub const HOLD_RENEW_INTERVAL: Duration = Duration::from_millis(25);
/// Maximum liveness TTL between successful hold lease renewals.
pub const HOLD_LEASE_TTL: Duration = Duration::from_millis(60);
/// Retry interval while held inputs remain in `ReleasePending`.
pub const RELEASE_RETRY_INTERVAL: Duration = Duration::from_millis(25);
/// Hard latency budget for physical user takeover to relinquish all held inputs.
pub const TAKEOVER_RELINQUISH_BUDGET: Duration = Duration::from_millis(100);
/// Hard upper bound (ms) for any single renewable hold specification.
pub const MAX_RENEWABLE_HOLD_MS: u16 = 10_000;
/// Number of 10 ms displacement bins retained in [`MotionRing`] (`25 × 10 ms = 250 ms`).
pub const MOTION_RING_BINS: usize = 25;
/// Width of each bin in [`MotionRing`].
pub const MOTION_RING_BIN_DURATION: Duration = Duration::from_millis(10);
/// Total rolling displacement window covered by [`MotionRing`].
pub const MOTION_RING_WINDOW: Duration = Duration::from_millis(250);
/// Maximum addressable virtual-desktop axis extent for 16-bit `SendInput` mapping.
pub const MAX_SENDINPUT_EXTENT: u32 = 65_536;

/// Modifier keys tracked for deterministic reverse-order unwinding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modifier {
    Shift,
    Control,
    Alt,
    Meta,
}

impl Modifier {
    /// Canonical lowercase name used in key chords and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Shift => "shift",
            Self::Control => "ctrl",
            Self::Alt => "alt",
            Self::Meta => "meta",
        }
    }
}

/// An individual synthetic input edge owned by [`InputLedger`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeldInput {
    Key(String),
    Button(MouseButton),
    Modifier(Modifier),
}

impl std::hash::Hash for HeldInput {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Key(k) => k.hash(state),
            Self::Button(b) => {
                let tag: u8 = match b {
                    MouseButton::Left => 0,
                    MouseButton::Right => 1,
                    MouseButton::Middle => 2,
                };
                tag.hash(state);
            }
            Self::Modifier(m) => m.hash(state),
        }
    }
}

impl fmt::Debug for HeldInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Key(_) => f.write_str("HeldInput::Key(<redacted>)"),
            Self::Button(b) => f.debug_tuple("HeldInput::Button").field(b).finish(),
            Self::Modifier(m) => f.debug_tuple("HeldInput::Modifier").field(m).finish(),
        }
    }
}

/// Four-phase lifecycle of an individual entry in [`InputLedger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputPhase {
    /// Native DOWN call has been admitted and is currently in flight.
    Pressing,
    /// Native DOWN call succeeded; the input is actively held on the OS.
    Held,
    /// Release or interrupt arrived while native DOWN was still in flight.
    /// An UP sent concurrently cannot settle this edge; the returning press owns compensation.
    CancelledDown,
    /// Native UP call is currently in flight for a previously `Held` input.
    Releasing,
}

/// Uncertainty-preserving summary of currently tracked synthetic inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeldInputState {
    /// Every tracked input has a known settled state.
    Known,
    /// At least one release or compensation is still pending settlement.
    ReleasePending,
    /// Native input state cannot be guaranteed (fail-closed).
    Unknown,
}

/// Structured receipt of held synthetic inputs. Unknown edges never collapse into zero.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeldInputs {
    pub state: HeldInputState,
    pub keys: Vec<String>,
    pub buttons: Vec<MouseButton>,
    pub modifiers: Vec<Modifier>,
    pub unresolved: Vec<HeldInput>,
}

impl Default for HeldInputs {
    fn default() -> Self {
        Self {
            state: HeldInputState::Known,
            keys: Vec::new(),
            buttons: Vec::new(),
            modifiers: Vec::new(),
            unresolved: Vec::new(),
        }
    }
}

impl fmt::Debug for HeldInputs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeldInputs")
            .field("state", &self.state)
            .field("keys_count", &self.keys.len())
            .field("buttons_count", &self.buttons.len())
            .field("modifiers_count", &self.modifiers.len())
            .field("unresolved_count", &self.unresolved.len())
            .finish()
    }
}

impl HeldInputs {
    /// Returns `Some(count)` only when every input edge is known and settled.
    /// Unknown or pending-release states return `None` so callers never mistake uncertainty for zero.
    pub fn known_count(&self) -> Option<usize> {
        (self.state == HeldInputState::Known && self.unresolved.is_empty())
            .then_some(self.keys.len() + self.buttons.len() + self.modifiers.len())
    }

    /// Returns `true` strictly when state is `Known` and zero held or unresolved inputs remain.
    pub fn is_clear(&self) -> bool {
        self.state == HeldInputState::Known
            && self.keys.is_empty()
            && self.buttons.is_empty()
            && self.modifiers.is_empty()
            && self.unresolved.is_empty()
    }
}

/// Outcome of a cleanup/release pass over held inputs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CleanupStatus {
    /// Nothing was held; no release I/O was required.
    #[default]
    NotNeeded,
    /// Every held input was released cleanly and verified settled.
    Completed,
    /// Some inputs released, but others remain held or pending compensation.
    Partial,
    /// Release I/O failed and inputs remain held.
    Failed,
    /// Cleanup disposition could not be determined (fail-closed).
    Unknown,
}

impl CleanupStatus {
    /// Returns `true` when this status proves no residual stuck inputs remain.
    pub const fn is_clean(self) -> bool {
        matches!(self, Self::NotNeeded | Self::Completed)
    }

    /// Returns `true` when this status must latch the input plane fail-closed.
    pub const fn requires_fail_closed_latch(self) -> bool {
        matches!(self, Self::Partial | Self::Failed | Self::Unknown)
    }
}

/// Receipt emitted after committing a release batch against [`InputLedger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanupReport {
    pub status: CleanupStatus,
    pub released: Vec<HeldInput>,
    pub remaining: usize,
    pub error: Option<String>,
}

/// Fail-closed latch preventing new synthetic dispatches after an incomplete or unknown cleanup.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CleanupLatch {
    status: CleanupStatus,
    reason: Option<String>,
    latched: bool,
}

impl CleanupLatch {
    /// Creates an open (clean) latch.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the result of a cleanup pass. Any `Partial`, `Failed`, or `Unknown`
    /// outcome latches fail-closed and blocks new presses until reconciled.
    pub fn record(&mut self, status: CleanupStatus, reason: Option<String>) {
        self.status = status;
        if status.requires_fail_closed_latch() {
            self.latched = true;
            self.reason = reason.or_else(|| Some(format!("cleanup ended with {status:?}")));
        } else if self.latched && status == CleanupStatus::Completed {
            // A subsequent fully verified release clears the latch.
            self.latched = false;
            self.reason = None;
        }
    }

    /// Explicitly marks the latch faulted with `CleanupStatus::Unknown`.
    pub fn latch_unknown(&mut self, reason: impl Into<String>) {
        self.record(CleanupStatus::Unknown, Some(reason.into()));
    }

    /// Operator-initiated reset after manual verification that no OS keys remain stuck.
    pub fn clear_after_verified_recovery(&mut self) {
        self.latched = false;
        self.status = CleanupStatus::Completed;
        self.reason = None;
    }

    /// Returns `true` when new synthetic input dispatches must be refused.
    pub const fn is_latched(&self) -> bool {
        self.latched
    }

    /// Most recent cleanup status observed by the latch.
    pub const fn status(&self) -> CleanupStatus {
        self.status
    }

    /// Optional human-readable reason for the active latch.
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }
}

/// Errors returned by [`InputLedger`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LedgerError {
    #[error("input plane is latched fail-closed ({status:?}): {reason}")]
    CleanupLatched {
        status: CleanupStatus,
        reason: String,
    },
    #[error("input ledger interrupted; release pending before new press")]
    Interrupted,
    #[error("unknown input generation {0}")]
    UnknownGeneration(u64),
    #[error(
        "invalid phase transition for generation {generation}: expected {expected}, found {actual:?}"
    )]
    InvalidPhase {
        generation: u64,
        expected: &'static str,
        actual: InputPhase,
    },
}

/// Native outcome reported when a `Pressing` DOWN call returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PressOutcome {
    /// Native DOWN succeeded.
    Succeeded,
    /// Native DOWN failed before any OS event was injected.
    FailedBeforeSend,
    /// Native DOWN failed after partial injection or with unknown OS state.
    FailedUncertain,
}

/// Settlement instruction returned by [`InputLedger::finish_press`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PressSettlement {
    /// The input is now actively held under `generation`.
    Held { generation: u64 },
    /// Press failed prior to OS injection and was cleanly discarded.
    Discarded,
    /// The press was cancelled while in flight (`CancelledDown`). The caller MUST
    /// execute a compensating native UP for `input` and commit `compensation_generation`.
    NeedsCompensation {
        compensation_generation: u64,
        input: HeldInput,
    },
}

/// Scope selector for [`InputLedger::begin_release`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReleaseScope<'a> {
    /// Release every tracked input in reverse order.
    All,
    /// Emergency interrupt: latch interrupt state and release every tracked input.
    Interrupt,
    /// Release matching keys in a chord.
    Chord(&'a [String]),
    /// Release a specific mouse button.
    Button(MouseButton),
    /// Release a single compensating generation.
    Compensate(u64),
}

impl ReleaseScope<'_> {
    fn matches(&self, record: &HeldRecord) -> bool {
        match self {
            Self::All | Self::Interrupt => true,
            Self::Chord(keys) => {
                matches!(&record.input, HeldInput::Key(k) if keys.iter().any(|x| x == k))
            }
            Self::Button(button) => record.input == HeldInput::Button(*button),
            Self::Compensate(generation) => record.generation == *generation,
        }
    }
}

/// Ordered release batch to dispatch outside the ledger lock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleasePlan {
    /// `(generation, input)` pairs ordered LIFO (reverse registration order for safe modifier unwind).
    pub entries: Vec<(u64, HeldInput)>,
}

impl ReleasePlan {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[derive(Debug, Clone)]
struct HeldRecord {
    generation: u64,
    input: HeldInput,
    phase: InputPhase,
}

/// 4-phase synthetic input ledger with fail-closed cleanup latching and LIFO modifier unwinding.
#[derive(Debug, Default)]
pub struct InputLedger {
    generation: u64,
    interrupted: bool,
    records: Vec<HeldRecord>,
    latch: CleanupLatch,
}

impl InputLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the fail-closed cleanup latch.
    pub fn cleanup_latch(&self) -> &CleanupLatch {
        &self.latch
    }

    /// Returns `true` when new presses are blocked by a fail-closed cleanup latch.
    pub fn is_fail_closed(&self) -> bool {
        self.latch.is_latched()
    }

    /// Returns `true` when an interrupt is active until cleared after full release.
    pub fn is_interrupted(&self) -> bool {
        self.interrupted
    }

    /// Clears the interrupt flag only when no tracked records remain and the cleanup latch is open.
    pub fn clear_interrupt_if_clean(&mut self) -> bool {
        if self.records.is_empty() && !self.latch.is_latched() {
            self.interrupted = false;
            true
        } else {
            false
        }
    }

    /// Clears the fail-closed latch after verified recovery when no tracked records remain.
    pub fn clear_latch_after_verified_recovery(&mut self) -> bool {
        if self.records.is_empty() {
            self.latch.clear_after_verified_recovery();
            self.interrupted = false;
            true
        } else {
            false
        }
    }

    /// Phase 1: Admits a new synthetic press in [`InputPhase::Pressing`] before native DOWN I/O.
    pub fn begin_press(&mut self, input: HeldInput) -> Result<u64, LedgerError> {
        if self.latch.is_latched() {
            return Err(LedgerError::CleanupLatched {
                status: self.latch.status(),
                reason: self
                    .latch
                    .reason()
                    .unwrap_or("prior cleanup incomplete")
                    .to_owned(),
            });
        }
        if self.interrupted {
            return Err(LedgerError::Interrupted);
        }
        self.generation = self.generation.saturating_add(1);
        let generation = self.generation;
        self.records.push(HeldRecord {
            generation,
            input,
            phase: InputPhase::Pressing,
        });
        Ok(generation)
    }

    /// Phase 2: Settles a returning native DOWN call.
    ///
    /// If a release or interrupt arrived while DOWN was in flight (`CancelledDown`),
    /// the returning press owns compensation under a fresh generation so a racing UP
    /// can never falsely clear a key that landed afterwards.
    pub fn finish_press(
        &mut self,
        generation: u64,
        outcome: PressOutcome,
    ) -> Result<PressSettlement, LedgerError> {
        let Some(idx) = self.records.iter().position(|r| r.generation == generation) else {
            return Err(LedgerError::UnknownGeneration(generation));
        };
        match self.records[idx].phase {
            InputPhase::Pressing => match outcome {
                PressOutcome::Succeeded => {
                    self.records[idx].phase = InputPhase::Held;
                    Ok(PressSettlement::Held { generation })
                }
                PressOutcome::FailedBeforeSend => {
                    self.records.remove(idx);
                    Ok(PressSettlement::Discarded)
                }
                PressOutcome::FailedUncertain => {
                    let input = self.records[idx].input.clone();
                    self.records[idx].phase = InputPhase::Held;
                    self.latch.record(
                        CleanupStatus::Unknown,
                        Some(
                            "press returned uncertain outcome; compensating release required"
                                .into(),
                        ),
                    );
                    Ok(PressSettlement::NeedsCompensation {
                        compensation_generation: generation,
                        input,
                    })
                }
            },
            InputPhase::CancelledDown => {
                let record = self.records.remove(idx);
                match outcome {
                    PressOutcome::FailedBeforeSend => Ok(PressSettlement::Discarded),
                    PressOutcome::Succeeded | PressOutcome::FailedUncertain => {
                        self.generation = self.generation.saturating_add(1);
                        let comp_gen = self.generation;
                        self.records.push(HeldRecord {
                            generation: comp_gen,
                            input: record.input.clone(),
                            phase: InputPhase::Held,
                        });
                        if outcome == PressOutcome::FailedUncertain {
                            self.latch.record(
                                CleanupStatus::Unknown,
                                Some("cancelled press returned uncertain outcome".into()),
                            );
                        }
                        Ok(PressSettlement::NeedsCompensation {
                            compensation_generation: comp_gen,
                            input: record.input,
                        })
                    }
                }
            }
            actual => Err(LedgerError::InvalidPhase {
                generation,
                expected: "Pressing or CancelledDown",
                actual,
            }),
        }
    }

    /// Phase 3: Transitions matching records into `CancelledDown` (if `Pressing`) or
    /// `Releasing` (if `Held`) and returns the LIFO batch to execute outside the lock.
    pub fn begin_release(&mut self, scope: ReleaseScope<'_>) -> ReleasePlan {
        if matches!(scope, ReleaseScope::Interrupt) {
            self.interrupted = true;
        }
        let mut entries = Vec::new();
        for record in self.records.iter_mut().rev() {
            if !scope.matches(record) {
                continue;
            }
            match record.phase {
                InputPhase::Pressing => {
                    record.phase = InputPhase::CancelledDown;
                    entries.push((record.generation, record.input.clone()));
                }
                InputPhase::Held => {
                    record.phase = InputPhase::Releasing;
                    entries.push((record.generation, record.input.clone()));
                }
                InputPhase::CancelledDown | InputPhase::Releasing => {}
            }
        }
        ReleasePlan { entries }
    }

    /// Phase 4: Commits native UP receipts back into the ledger and updates [`CleanupLatch`].
    ///
    /// Receipts for `CancelledDown` records are deliberately NOT removed here because
    /// the in-flight DOWN owns final compensation upon returning.
    pub fn commit_release(
        &mut self,
        plan: &ReleasePlan,
        receipts: &[(u64, Result<(), String>)],
    ) -> CleanupReport {
        if plan.entries.is_empty() && self.records.is_empty() {
            return CleanupReport {
                status: CleanupStatus::NotNeeded,
                released: Vec::new(),
                remaining: 0,
                error: None,
            };
        }

        let mut released = Vec::new();
        let mut had_failure = false;
        let mut had_missing_receipt = false;
        let mut had_cancelled_down = false;
        let mut last_error: Option<String> = None;

        for (generation, _) in &plan.entries {
            let receipt = receipts
                .iter()
                .find(|(g, _)| g == generation)
                .map(|(_, r)| r);
            let Some(idx) = self
                .records
                .iter()
                .position(|r| r.generation == *generation)
            else {
                continue;
            };
            if self.records[idx].phase == InputPhase::CancelledDown {
                had_cancelled_down = true;
                continue;
            }
            match receipt {
                Some(Ok(())) => {
                    let removed = self.records.remove(idx);
                    released.push(removed.input);
                }
                Some(Err(err)) => {
                    self.records[idx].phase = InputPhase::Held;
                    had_failure = true;
                    last_error = Some(err.clone());
                }
                None => {
                    self.records[idx].phase = InputPhase::Held;
                    had_missing_receipt = true;
                    last_error = Some(format!(
                        "missing release receipt for generation {generation}"
                    ));
                }
            }
        }

        let remaining = self.records.len();
        let status = if had_missing_receipt {
            CleanupStatus::Unknown
        } else if had_failure {
            if released.is_empty() {
                CleanupStatus::Failed
            } else {
                CleanupStatus::Partial
            }
        } else if had_cancelled_down {
            CleanupStatus::Partial
        } else if plan.entries.is_empty() {
            if remaining > 0 && self.latch.is_latched() {
                CleanupStatus::Partial
            } else {
                CleanupStatus::NotNeeded
            }
        } else {
            CleanupStatus::Completed
        };

        // Only clear an active fail-closed latch once every tracked record has settled cleanly.
        if status.requires_fail_closed_latch() {
            self.latch.record(status, last_error.clone());
        } else if self.latch.is_latched() {
            if status == CleanupStatus::Completed && remaining == 0 {
                self.latch.record(CleanupStatus::Completed, None);
            }
        } else {
            self.latch.record(status, None);
        }

        if status.is_clean() && remaining == 0 {
            self.interrupted = false;
        }

        CleanupReport {
            status,
            released,
            remaining,
            error: last_error,
        }
    }

    /// Returns the phase of a currently tracked generation, if present.
    pub fn phase_of(&self, generation: u64) -> Option<InputPhase> {
        self.records
            .iter()
            .find(|r| r.generation == generation)
            .map(|r| r.phase)
    }

    /// Returns a privacy- and uncertainty-preserving snapshot of tracked inputs.
    pub fn held_snapshot(&self) -> HeldInputs {
        let mut out = HeldInputs::default();
        let mut pending = false;
        for record in &self.records {
            match record.phase {
                InputPhase::Held => match &record.input {
                    HeldInput::Key(k) => out.keys.push(k.clone()),
                    HeldInput::Button(b) => out.buttons.push(*b),
                    HeldInput::Modifier(m) => out.modifiers.push(*m),
                },
                InputPhase::Pressing | InputPhase::CancelledDown | InputPhase::Releasing => {
                    pending = true;
                    out.unresolved.push(record.input.clone());
                }
            }
        }
        out.state = if self.latch.is_latched() && self.latch.status() == CleanupStatus::Unknown {
            HeldInputState::Unknown
        } else if pending || self.latch.is_latched() {
            HeldInputState::ReleasePending
        } else {
            HeldInputState::Known
        };
        out
    }

    /// Returns the reverse-order list of currently tracked inputs (for diagnostics/unwinding).
    pub fn reverse_unwind_order(&self) -> Vec<HeldInput> {
        self.records.iter().rev().map(|r| r.input.clone()).collect()
    }
}

/// RAII dispatch fence tracking active synthetic input depth without locking.
#[derive(Debug, Default)]
pub struct InputWindow {
    active_depth: AtomicUsize,
}

impl InputWindow {
    pub const fn new() -> Self {
        Self {
            active_depth: AtomicUsize::new(0),
        }
    }

    /// Enters a scoped native dispatch window; depth decrements automatically on drop.
    pub fn enter(&self) -> InputWindowGuard<'_> {
        self.active_depth.fetch_add(1, Ordering::AcqRel);
        InputWindowGuard { window: self }
    }

    /// Returns `true` while any synthetic dispatch is actively inside this fence.
    pub fn is_active(&self) -> bool {
        self.active_depth.load(Ordering::Acquire) > 0
    }

    /// Current nested dispatch depth.
    pub fn depth(&self) -> usize {
        self.active_depth.load(Ordering::Acquire)
    }
}

/// Guard returned by [`InputWindow::enter`].
pub struct InputWindowGuard<'a> {
    window: &'a InputWindow,
}

impl Drop for InputWindowGuard<'_> {
    fn drop(&mut self) {
        self.window.active_depth.fetch_sub(1, Ordering::AcqRel);
    }
}

/// RAII guard that runs a compensating cleanup closure on drop unless explicitly disarmed.
pub struct ArmedAction<F: FnOnce()> {
    cleanup: Option<F>,
}

impl<F: FnOnce()> ArmedAction<F> {
    /// Arms a cleanup callback that executes if the guard drops before [`Self::disarm`].
    pub fn arm(cleanup: F) -> Self {
        Self {
            cleanup: Some(cleanup),
        }
    }

    /// Disarms the guard after normal completion so the cleanup callback does not fire.
    pub fn disarm(mut self) {
        self.cleanup = None;
    }
}

impl<F: FnOnce()> Drop for ArmedAction<F> {
    fn drop(&mut self) {
        if let Some(cleanup) = self.cleanup.take() {
            cleanup();
        }
    }
}

/// Group of inputs held together under one renewable hold lease.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeldGroup {
    Keys {
        keys: Vec<String>,
        modifier: Option<Modifier>,
    },
    Button {
        button: MouseButton,
        anchor: (i32, i32),
    },
}

impl HeldGroup {
    /// Expands the group into ordered press edges (modifiers first, keys second).
    /// Releasing in reverse unwinds keys before modifiers.
    pub fn press_order_edges(&self) -> Vec<HeldInput> {
        match self {
            Self::Button { button, .. } => vec![HeldInput::Button(*button)],
            Self::Keys { keys, modifier } => modifier
                .iter()
                .copied()
                .map(HeldInput::Modifier)
                .chain(keys.iter().cloned().map(HeldInput::Key))
                .collect(),
        }
    }
}

/// Declarative specification for a bounded renewable hold.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HoldSpec {
    pub inputs: HeldGroup,
    pub duration_ms: NonZeroU16,
}

impl HoldSpec {
    /// Validates that the requested duration fits within both the adapter cap and hard cap.
    pub fn is_authorized(&self, adapter_limit_ms: u16) -> bool {
        let edges = self.inputs.press_order_edges();
        !edges.is_empty() && self.duration_ms.get() <= adapter_limit_ms.min(MAX_RENEWABLE_HOLD_MS)
    }

    /// Computes the immovable hard end deadline bounded by task, grant, and adapter limits.
    pub fn hard_deadline(
        &self,
        started_at: Instant,
        attempt_deadline: Instant,
        work_deadline: Instant,
        adapter_limit_ms: u16,
    ) -> Instant {
        let clamped_ms = self
            .duration_ms
            .get()
            .min(adapter_limit_ms)
            .min(MAX_RENEWABLE_HOLD_MS);
        attempt_deadline
            .min(work_deadline)
            .min(started_at + Duration::from_millis(u64::from(clamped_ms)))
    }
}

/// Lifecycle state managed by [`HoldLeaseSupervisor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HoldState {
    Free,
    Reserved,
    Pressing,
    Held,
    Releasing,
    Released,
    ReleasePending,
}

/// Reason a hold lease transitioned into release.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseCause {
    CompletedDuration,
    LeaseExpired,
    ContextInvalidated,
    ProtectedEntryDetected,
    UserTakeover,
    ExplicitStop,
}

/// Action directive emitted by [`HoldLeaseSupervisor::poll_directive`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupervisorDirective {
    /// Hold lease is healthy; wait until `next_wake` before polling again.
    HoldActive { next_wake: Instant },
    /// 25 ms renewal cadence reached; caller must validate live context and call [`HoldLeaseSupervisor::renew`].
    RenewDue,
    /// Lease expired, hard end reached, or cancellation requested; caller must release immediately.
    TriggerRelease(ReleaseCause),
    /// Previous release did not settle; 25 ms retry window has elapsed.
    RetryReleaseDue,
    /// Waiting for the next 25 ms retry slot in `ReleasePending`.
    AwaitRetry { next_retry_at: Instant },
    /// All inputs released cleanly.
    Settled,
    /// Retry budget exhausted or unknown state reached; input plane must remain fail-closed.
    FailClosed(CleanupStatus),
}

/// Errors returned by [`HoldLeaseSupervisor`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum HoldLeaseError {
    #[error("hold specification exceeds limit ({requested_ms} ms > {max_ms} ms) or has no edges")]
    UnauthorizedHold { requested_ms: u16, max_ms: u16 },
    #[error("hold lease already expired and cannot be revived")]
    LeaseExpired,
    #[error("hold lease in unexpected state {0:?}")]
    InvalidState(HoldState),
    #[error("hold lease invalidated by context check")]
    ContextInvalidated,
}

/// Deterministic supervisor enforcing 25 ms renewals, 60 ms TTL liveness, and 25 ms
/// `ReleasePending` retries with fail-closed latching.
#[derive(Debug, Clone)]
pub struct HoldLeaseSupervisor {
    lease_id: u64,
    spec: HoldSpec,
    state: HoldState,
    started_at: Instant,
    hard_deadline: Instant,
    lease_until: Instant,
    last_renewed_at: Instant,
    release_cause: Option<ReleaseCause>,
    next_retry_at: Option<Instant>,
    release_attempts: u32,
    max_release_retries: u32,
    final_cleanup: Option<CleanupStatus>,
}

impl HoldLeaseSupervisor {
    /// Default retry ceiling before escalating `ReleasePending` to fail-closed.
    pub const DEFAULT_MAX_RELEASE_RETRIES: u32 = 8;

    /// Reserves a bounded renewable hold lease starting at `started_at`.
    pub fn reserve(
        lease_id: u64,
        spec: HoldSpec,
        started_at: Instant,
        attempt_deadline: Instant,
        work_deadline: Instant,
        adapter_limit_ms: u16,
    ) -> Result<Self, HoldLeaseError> {
        let cap = adapter_limit_ms.min(MAX_RENEWABLE_HOLD_MS);
        if !spec.is_authorized(adapter_limit_ms) {
            return Err(HoldLeaseError::UnauthorizedHold {
                requested_ms: spec.duration_ms.get(),
                max_ms: cap,
            });
        }
        let hard_deadline = spec.hard_deadline(
            started_at,
            attempt_deadline,
            work_deadline,
            adapter_limit_ms,
        );
        if hard_deadline <= started_at {
            return Err(HoldLeaseError::LeaseExpired);
        }
        let lease_until = hard_deadline.min(started_at + HOLD_LEASE_TTL);
        Ok(Self {
            lease_id,
            spec,
            state: HoldState::Reserved,
            started_at,
            hard_deadline,
            lease_until,
            last_renewed_at: started_at,
            release_cause: None,
            next_retry_at: None,
            release_attempts: 0,
            max_release_retries: Self::DEFAULT_MAX_RELEASE_RETRIES,
            final_cleanup: None,
        })
    }

    pub fn with_max_release_retries(mut self, retries: u32) -> Self {
        self.max_release_retries = retries.max(1);
        self
    }

    pub const fn lease_id(&self) -> u64 {
        self.lease_id
    }

    pub fn spec(&self) -> &HoldSpec {
        &self.spec
    }

    pub const fn state(&self) -> HoldState {
        self.state
    }

    pub const fn started_at(&self) -> Instant {
        self.started_at
    }

    pub const fn hard_deadline(&self) -> Instant {
        self.hard_deadline
    }

    pub const fn lease_until(&self) -> Instant {
        self.lease_until
    }

    pub const fn release_attempts(&self) -> u32 {
        self.release_attempts
    }

    pub const fn release_cause(&self) -> Option<ReleaseCause> {
        self.release_cause
    }

    /// Consumes the reservation once and enters `Pressing`.
    pub fn begin_press(&mut self, now: Instant) -> Result<(), HoldLeaseError> {
        if self.state != HoldState::Reserved {
            return Err(HoldLeaseError::InvalidState(self.state));
        }
        if now >= self.lease_until || now >= self.hard_deadline {
            self.state = HoldState::Releasing;
            self.release_cause = Some(ReleaseCause::LeaseExpired);
            return Err(HoldLeaseError::LeaseExpired);
        }
        self.state = HoldState::Pressing;
        Ok(())
    }

    /// Marks the press completed and enters `Held`.
    pub fn mark_held(&mut self, now: Instant) -> Result<(), HoldLeaseError> {
        if self.state != HoldState::Pressing {
            return Err(HoldLeaseError::InvalidState(self.state));
        }
        if now >= self.lease_until || now >= self.hard_deadline {
            self.state = HoldState::Releasing;
            self.release_cause = Some(if now >= self.hard_deadline {
                ReleaseCause::CompletedDuration
            } else {
                ReleaseCause::LeaseExpired
            });
            return Err(HoldLeaseError::LeaseExpired);
        }
        self.state = HoldState::Held;
        Ok(())
    }

    /// Attempts to renew the 60 ms lease TTL at `now`.
    ///
    /// Never revives an expired lease after a slow probe or revoked context.
    pub fn renew(&mut self, now: Instant, context_valid: bool) -> Result<Instant, HoldLeaseError> {
        if !matches!(self.state, HoldState::Pressing | HoldState::Held) {
            return Err(HoldLeaseError::InvalidState(self.state));
        }
        if now >= self.hard_deadline {
            self.request_release(ReleaseCause::CompletedDuration);
            return Err(HoldLeaseError::LeaseExpired);
        }
        if now >= self.lease_until {
            self.request_release(ReleaseCause::LeaseExpired);
            return Err(HoldLeaseError::LeaseExpired);
        }
        if !context_valid {
            self.request_release(ReleaseCause::ContextInvalidated);
            return Err(HoldLeaseError::ContextInvalidated);
        }
        let next = self.hard_deadline.min(now + HOLD_LEASE_TTL);
        self.lease_until = next;
        self.last_renewed_at = now;
        Ok(next)
    }

    /// Requests immediate release due to takeover, stop, protected entry, or invalidation.
    pub fn request_release(&mut self, cause: ReleaseCause) {
        if matches!(self.state, HoldState::Released) {
            return;
        }
        self.release_cause.get_or_insert(cause);
        if !matches!(self.state, HoldState::ReleasePending) {
            self.state = HoldState::Releasing;
        }
    }

    /// Evaluates the next supervisor action at `now`.
    pub fn poll_directive(&mut self, now: Instant) -> SupervisorDirective {
        match self.state {
            HoldState::Free | HoldState::Reserved => SupervisorDirective::HoldActive {
                next_wake: self.lease_until.min(self.hard_deadline),
            },
            HoldState::Pressing | HoldState::Held => {
                if now >= self.hard_deadline {
                    self.request_release(ReleaseCause::CompletedDuration);
                    return SupervisorDirective::TriggerRelease(ReleaseCause::CompletedDuration);
                }
                if now >= self.lease_until {
                    self.request_release(ReleaseCause::LeaseExpired);
                    return SupervisorDirective::TriggerRelease(ReleaseCause::LeaseExpired);
                }
                let renew_at = self.last_renewed_at + HOLD_RENEW_INTERVAL;
                if now >= renew_at {
                    SupervisorDirective::RenewDue
                } else {
                    SupervisorDirective::HoldActive {
                        next_wake: renew_at.min(self.lease_until).min(self.hard_deadline),
                    }
                }
            }
            HoldState::Releasing => SupervisorDirective::TriggerRelease(
                self.release_cause.unwrap_or(ReleaseCause::ExplicitStop),
            ),
            HoldState::ReleasePending => {
                if let Some(status) = self.final_cleanup
                    && status == CleanupStatus::Unknown
                {
                    return SupervisorDirective::FailClosed(CleanupStatus::Unknown);
                }
                if self.release_attempts >= self.max_release_retries {
                    let fail_status = self.final_cleanup.unwrap_or(CleanupStatus::Failed);
                    return SupervisorDirective::FailClosed(fail_status);
                }
                match self.next_retry_at {
                    Some(retry_at) if now < retry_at => SupervisorDirective::AwaitRetry {
                        next_retry_at: retry_at,
                    },
                    _ => SupervisorDirective::RetryReleaseDue,
                }
            }
            HoldState::Released => SupervisorDirective::Settled,
        }
    }

    /// Records the outcome of a release or retry attempt.
    ///
    /// Incomplete attempts stay in `ReleasePending` and schedule a 25 ms retry;
    /// `CleanupStatus::Unknown` fails closed immediately.
    pub fn record_release_attempt(&mut self, now: Instant, status: CleanupStatus) -> CleanupStatus {
        self.release_attempts = self.release_attempts.saturating_add(1);
        match status {
            CleanupStatus::NotNeeded | CleanupStatus::Completed => {
                self.state = HoldState::Released;
                self.next_retry_at = None;
                self.final_cleanup = Some(status);
                status
            }
            CleanupStatus::Partial | CleanupStatus::Failed => {
                self.state = HoldState::ReleasePending;
                self.final_cleanup = Some(status);
                self.next_retry_at = Some(now + RELEASE_RETRY_INTERVAL);
                status
            }
            CleanupStatus::Unknown => {
                self.state = HoldState::ReleasePending;
                self.final_cleanup = Some(CleanupStatus::Unknown);
                self.next_retry_at = None;
                CleanupStatus::Unknown
            }
        }
    }
}

/// Origin classification for pointer displacement samples entering [`MotionRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionOrigin {
    Physical,
    ExternalInjected,
    Synthetic,
}

/// Single pointer displacement delta with monotonic timestamp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionSample {
    pub at: Instant,
    pub dx: f64,
    pub dy: f64,
    pub origin: MotionOrigin,
}

/// 10 ms-binned, 250 ms rolling physical displacement deadband detector.
///
/// Signed vector displacements are accumulated into 25 circular bins without requiring
/// background timers or per-sample queues, so high-polling-rate mice (1 kHz–8 kHz) incur
/// O(1) memory and bounded O(25) exact summation with zero floating-point drift.
#[derive(Debug, Clone)]
pub struct MotionRing {
    bins: [(f64, f64); MOTION_RING_BINS],
    slot: usize,
    last_at: Option<Instant>,
    remainder: Duration,
}

impl Default for MotionRing {
    fn default() -> Self {
        Self::new()
    }
}

impl MotionRing {
    pub const fn new() -> Self {
        Self {
            bins: [(0.0, 0.0); MOTION_RING_BINS],
            slot: 0,
            last_at: None,
            remainder: Duration::ZERO,
        }
    }

    /// Clears all accumulated displacement bins.
    pub fn reset(&mut self) {
        self.bins = [(0.0, 0.0); MOTION_RING_BINS];
        self.slot = 0;
        self.last_at = None;
        self.remainder = Duration::ZERO;
    }

    /// Returns the exact signed net displacement vector `(dx, dy)` over the active 250 ms window.
    pub fn net_displacement(&self) -> (f64, f64) {
        let mut sx = 0.0;
        let mut sy = 0.0;
        for &(bx, by) in &self.bins {
            sx += bx;
            sy += by;
        }
        (sx, sy)
    }

    /// Returns the Euclidean magnitude of the active 250 ms net displacement vector.
    pub fn net_distance_px(&self) -> f64 {
        let (sx, sy) = self.net_displacement();
        sx.hypot(sy)
    }

    /// Records a motion sample and returns `true` iff non-synthetic displacement exceeds
    /// `deadband_px` either on this single step or cumulatively over the active 250 ms window.
    pub fn record(&mut self, sample: MotionSample, deadband_px: f64) -> bool {
        if sample.origin == MotionOrigin::Synthetic {
            return false;
        }
        if !sample.dx.is_finite()
            || !sample.dy.is_finite()
            || !deadband_px.is_finite()
            || deadband_px < 0.0
        {
            return false;
        }

        if let Some(last) = self.last_at {
            if let Some(gap) = sample.at.checked_duration_since(last)
                && gap < MOTION_RING_WINDOW
            {
                self.remainder += gap;
                while self.remainder >= MOTION_RING_BIN_DURATION {
                    self.remainder -= MOTION_RING_BIN_DURATION;
                    self.slot = (self.slot + 1) % MOTION_RING_BINS;
                    self.bins[self.slot] = (0.0, 0.0);
                }
            } else {
                // Gap >= 250 ms (or non-monotonic clock jump): start a clean window.
                self.reset();
            }
        }

        self.last_at = Some(sample.at);
        self.bins[self.slot].0 += sample.dx;
        self.bins[self.slot].1 += sample.dy;

        let step_dist = sample.dx.hypot(sample.dy);
        let net_dist = self.net_distance_px();
        step_dist > deadband_px || net_dist > deadband_px
    }
}

/// Cause of physical or operator takeover recorded on the control timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TakeoverSource {
    PhysicalKeyboard,
    PhysicalPointerMotion,
    PhysicalPointerButton,
    DoubleEscKillswitch,
    ExplicitStop,
    ExternalInjected,
}

/// Monotonic control-loop timeline events tracking dispatch, lease lifecycle, and `<100 ms` takeover.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlTimelineEvent {
    ObservationCaptured {
        observation_id: u64,
        started_ns: u64,
    },
    ActionDispatched {
        step_id: u64,
        observation_id: u64,
        at_ns: u64,
    },
    FirstEffect {
        step_id: u64,
        observation_id: u64,
        at_ns: u64,
    },
    HoldLeaseRenewed {
        lease_id: u64,
        at_ns: u64,
        expires_at_ns: u64,
    },
    HoldLeaseExpired {
        lease_id: u64,
        at_ns: u64,
    },
    TakeoverDetected {
        input_at_ns: u64,
        source: TakeoverSource,
        held_before: Option<usize>,
    },
    TakeoverReleased {
        input_at_ns: u64,
        released_at_ns: u64,
        held_after: Option<usize>,
        cleanup: CleanupStatus,
    },
    RedirectionCommitted {
        at_ns: u64,
        old_effect_ended_ns: Option<u64>,
        replacement_effect_ns: Option<u64>,
        stale_effects: u64,
    },
}

impl ControlTimelineEvent {
    /// Returns the relinquishment latency in nanoseconds for [`Self::TakeoverReleased`].
    pub const fn takeover_latency_ns(&self) -> Option<u64> {
        match *self {
            Self::TakeoverReleased {
                input_at_ns,
                released_at_ns,
                ..
            } => Some(released_at_ns.saturating_sub(input_at_ns)),
            _ => None,
        }
    }

    /// Returns `Some(true)` iff a [`Self::TakeoverReleased`] event met all SLA requirements:
    /// latency strictly `< 100 ms`, `held_after == Some(0)`, and clean [`CleanupStatus`].
    pub const fn meets_takeover_sla(&self) -> Option<bool> {
        match *self {
            Self::TakeoverReleased {
                input_at_ns,
                released_at_ns,
                held_after,
                cleanup,
            } => {
                let budget_ns = TAKEOVER_RELINQUISH_BUDGET.as_nanos() as u64;
                let latency_ok =
                    released_at_ns >= input_at_ns && (released_at_ns - input_at_ns) < budget_ns;
                let zero_held = matches!(held_after, Some(0));
                Some(latency_ok && zero_held && cleanup.is_clean())
            }
            _ => None,
        }
    }
}

/// Bounded in-memory timeline recorder for auditing takeover latency and SLA compliance.
#[derive(Debug, Clone)]
pub struct ControlTimeline {
    capacity: usize,
    events: VecDeque<ControlTimelineEvent>,
}

impl ControlTimeline {
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            events: VecDeque::with_capacity(cap),
        }
    }

    pub fn push(&mut self, event: ControlTimelineEvent) {
        if self.events.len() == self.capacity {
            self.events.pop_front();
        }
        self.events.push_back(event);
    }

    pub fn events(&self) -> &VecDeque<ControlTimelineEvent> {
        &self.events
    }

    /// Summarizes all recorded takeover relinquishment events against the `<100 ms` budget.
    pub fn takeover_summary(&self) -> TakeoverAuditSummary {
        let mut total_takeovers = 0usize;
        let mut sla_violations = 0usize;
        let mut max_latency_ns = 0u64;
        for event in &self.events {
            if let (Some(lat), Some(ok)) = (event.takeover_latency_ns(), event.meets_takeover_sla())
            {
                total_takeovers += 1;
                max_latency_ns = max_latency_ns.max(lat);
                if !ok {
                    sla_violations += 1;
                }
            }
        }
        TakeoverAuditSummary {
            total_takeovers,
            sla_violations,
            max_latency_ns,
        }
    }
}

/// Aggregate audit metrics over recorded takeover relinquishments.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TakeoverAuditSummary {
    pub total_takeovers: usize,
    pub sla_violations: usize,
    pub max_latency_ns: u64,
}

impl TakeoverAuditSummary {
    pub const fn all_within_sla(&self) -> bool {
        self.sla_violations == 0
    }
}

/// Errors produced by [`map_pixel_to_sendinput_axis`] and [`map_point_to_sendinput`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CoordinateError {
    #[error("virtual desktop extent {extent} is out of valid range 1..={MAX_SENDINPUT_EXTENT}")]
    InvalidExtent { extent: u32 },
    #[error("pixel coordinate {pixel} lies outside [{origin}, {origin} + {extent})")]
    OutOfBounds {
        pixel: i32,
        origin: i32,
        extent: u32,
    },
    #[error("normalized SendInput axis value {axis} lies outside 0..=65535")]
    InvalidAxis { axis: i32 },
}

/// Maps a physical pixel coordinate to the exact center of that pixel in Win32's 16-bit
/// `SendInput` absolute virtual-desktop coordinate space (`0..=65535`).
///
/// Formula:
/// - `first = ceil((offset << 16) / extent)`
/// - `center = ((2 * offset + 1) << 15) / extent`
/// - `axis = center.max(first)`
///
/// Guaranteed for every `extent in 1..=65536` and `offset in 0..extent`:
/// `((axis as u64 * extent as u64) >> 16) == offset as u64` and `0 <= axis <= 65535`.
pub fn map_pixel_to_sendinput_axis(
    pixel: i32,
    origin: i32,
    extent: u32,
) -> Result<i32, CoordinateError> {
    if extent == 0 || extent > MAX_SENDINPUT_EXTENT {
        return Err(CoordinateError::InvalidExtent { extent });
    }
    let offset = i64::from(pixel) - i64::from(origin);
    if !(0..i64::from(extent)).contains(&offset) {
        return Err(CoordinateError::OutOfBounds {
            pixel,
            origin,
            extent,
        });
    }
    let offset = offset as u64;
    let extent = u64::from(extent);
    let first = (offset << 16).div_ceil(extent);
    let center = ((2 * offset + 1) << 15) / extent;
    Ok(center.max(first) as i32)
}

/// Maps a 2D physical virtual-desktop pixel `(x, y)` to Win32 `SendInput` absolute `(dx, dy)`.
pub fn map_point_to_sendinput(
    x: i32,
    y: i32,
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) -> Result<(i32, i32), CoordinateError> {
    Ok((
        map_pixel_to_sendinput_axis(x, origin_x, width)?,
        map_pixel_to_sendinput_axis(y, origin_y, height)?,
    ))
}

/// Inverse of [`map_pixel_to_sendinput_axis`] matching Windows' `(axis * extent) >> 16` truncation.
pub fn sendinput_axis_to_pixel(
    axis: i32,
    origin: i32,
    extent: u32,
) -> Result<i32, CoordinateError> {
    if extent == 0 || extent > MAX_SENDINPUT_EXTENT {
        return Err(CoordinateError::InvalidExtent { extent });
    }
    if !(0..=65_535).contains(&axis) {
        return Err(CoordinateError::InvalidAxis { axis });
    }
    let offset = ((axis as u64) * u64::from(extent)) >> 16;
    let pixel = i64::from(origin) + offset as i64;
    i32::try_from(pixel).map_err(|_| CoordinateError::OutOfBounds {
        pixel: origin,
        origin,
        extent,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_four_phase_happy_path_and_lifo_modifier_unwind() {
        let mut ledger = InputLedger::new();
        let g_ctrl = ledger
            .begin_press(HeldInput::Modifier(Modifier::Control))
            .unwrap();
        assert_eq!(ledger.phase_of(g_ctrl), Some(InputPhase::Pressing));
        assert_eq!(ledger.held_snapshot().known_count(), None);

        assert_eq!(
            ledger
                .finish_press(g_ctrl, PressOutcome::Succeeded)
                .unwrap(),
            PressSettlement::Held { generation: g_ctrl }
        );
        let g_shift = ledger
            .begin_press(HeldInput::Modifier(Modifier::Shift))
            .unwrap();
        ledger
            .finish_press(g_shift, PressOutcome::Succeeded)
            .unwrap();
        let g_key = ledger.begin_press(HeldInput::Key("s".into())).unwrap();
        ledger.finish_press(g_key, PressOutcome::Succeeded).unwrap();

        assert_eq!(ledger.held_snapshot().known_count(), Some(3));
        assert_eq!(
            ledger.reverse_unwind_order(),
            vec![
                HeldInput::Key("s".into()),
                HeldInput::Modifier(Modifier::Shift),
                HeldInput::Modifier(Modifier::Control),
            ]
        );

        let plan = ledger.begin_release(ReleaseScope::All);
        assert_eq!(plan.entries.len(), 3);
        assert_eq!(plan.entries[0].1, HeldInput::Key("s".into()));
        assert_eq!(plan.entries[1].1, HeldInput::Modifier(Modifier::Shift));
        assert_eq!(plan.entries[2].1, HeldInput::Modifier(Modifier::Control));
        assert_eq!(ledger.phase_of(g_key), Some(InputPhase::Releasing));
        assert_eq!(ledger.held_snapshot().known_count(), None);

        let receipts: Vec<_> = plan.entries.iter().map(|(g, _)| (*g, Ok(()))).collect();
        let report = ledger.commit_release(&plan, &receipts);
        assert_eq!(report.status, CleanupStatus::Completed);
        assert_eq!(report.remaining, 0);
        assert!(ledger.held_snapshot().is_clear());
        assert!(!ledger.is_fail_closed());
    }

    #[test]
    fn ledger_cancelled_down_forces_compensating_generation_on_return() {
        let mut ledger = InputLedger::new();
        let g1 = ledger
            .begin_press(HeldInput::Button(MouseButton::Left))
            .unwrap();
        assert_eq!(ledger.phase_of(g1), Some(InputPhase::Pressing));

        // Interrupt arrives while native DOWN is still in flight.
        let plan = ledger.begin_release(ReleaseScope::Interrupt);
        assert_eq!(ledger.phase_of(g1), Some(InputPhase::CancelledDown));
        assert_eq!(plan.entries.len(), 1);

        // Racing UP succeeds, but ledger MUST NOT clear CancelledDown until DOWN returns.
        let report = ledger.commit_release(&plan, &[(g1, Ok(()))]);
        assert_eq!(report.status, CleanupStatus::Partial);
        assert_eq!(report.remaining, 1);
        assert!(ledger.is_fail_closed());
        assert!(ledger.begin_press(HeldInput::Key("a".into())).is_err());

        // Native DOWN finally returns succeeded -> mints fresh compensating generation.
        let settlement = ledger.finish_press(g1, PressOutcome::Succeeded).unwrap();
        let comp_gen = match settlement {
            PressSettlement::NeedsCompensation {
                compensation_generation,
                input,
            } => {
                assert_ne!(compensation_generation, g1);
                assert_eq!(input, HeldInput::Button(MouseButton::Left));
                compensation_generation
            }
            other => panic!("expected NeedsCompensation, got {other:?}"),
        };

        // Compensating UP clears the latch cleanly.
        let comp_plan = ledger.begin_release(ReleaseScope::Compensate(comp_gen));
        let final_report = ledger.commit_release(&comp_plan, &[(comp_gen, Ok(()))]);
        assert_eq!(final_report.status, CleanupStatus::Completed);
        assert_eq!(final_report.remaining, 0);
        assert!(!ledger.is_fail_closed());
        assert!(!ledger.is_interrupted());
        assert!(ledger.held_snapshot().is_clear());
    }

    #[test]
    fn ledger_missing_receipt_latches_unknown_fail_closed() {
        let mut ledger = InputLedger::new();
        let g1 = ledger.begin_press(HeldInput::Key("a".into())).unwrap();
        ledger.finish_press(g1, PressOutcome::Succeeded).unwrap();
        let plan = ledger.begin_release(ReleaseScope::All);

        // Missing receipt must latch CleanupStatus::Unknown and keep record Held.
        let report = ledger.commit_release(&plan, &[]);
        assert_eq!(report.status, CleanupStatus::Unknown);
        assert_eq!(report.remaining, 1);
        assert!(ledger.is_fail_closed());
        assert_eq!(ledger.held_snapshot().state, HeldInputState::Unknown);
        assert_eq!(ledger.held_snapshot().known_count(), None);
        assert!(matches!(
            ledger.begin_press(HeldInput::Key("b".into())),
            Err(LedgerError::CleanupLatched {
                status: CleanupStatus::Unknown,
                ..
            })
        ));
    }

    #[test]
    fn hold_lease_supervisor_25ms_renew_60ms_ttl_and_release_pending_retry() {
        let t0 = Instant::now();
        let spec = HoldSpec {
            inputs: HeldGroup::Keys {
                keys: vec!["w".into()],
                modifier: Some(Modifier::Shift),
            },
            duration_ms: NonZeroU16::new(200).unwrap(),
        };
        let mut sup = HoldLeaseSupervisor::reserve(
            1,
            spec,
            t0,
            t0 + Duration::from_secs(1),
            t0 + Duration::from_secs(1),
            MAX_RENEWABLE_HOLD_MS,
        )
        .unwrap()
        .with_max_release_retries(3);

        sup.begin_press(t0).unwrap();
        sup.mark_held(t0 + Duration::from_millis(2)).unwrap();

        // At 10 ms: still active, next wake at 25 ms.
        assert_eq!(
            sup.poll_directive(t0 + Duration::from_millis(10)),
            SupervisorDirective::HoldActive {
                next_wake: t0 + Duration::from_millis(25),
            }
        );

        // At 25 ms: renewal due; renewing extends TTL to 25 + 60 = 85 ms.
        assert_eq!(
            sup.poll_directive(t0 + Duration::from_millis(25)),
            SupervisorDirective::RenewDue
        );
        let until = sup.renew(t0 + Duration::from_millis(25), true).unwrap();
        assert_eq!(until, t0 + Duration::from_millis(85));

        // If renewal stops and clock crosses 85 ms, lease expires and CANNOT be revived.
        assert_eq!(
            sup.poll_directive(t0 + Duration::from_millis(85)),
            SupervisorDirective::TriggerRelease(ReleaseCause::LeaseExpired)
        );
        assert_eq!(
            sup.renew(t0 + Duration::from_millis(86), true),
            Err(HoldLeaseError::InvalidState(HoldState::Releasing))
        );

        // Failed release enters ReleasePending with 25 ms retry cadence.
        let t_rel = t0 + Duration::from_millis(86);
        assert_eq!(
            sup.record_release_attempt(t_rel, CleanupStatus::Failed),
            CleanupStatus::Failed
        );
        assert_eq!(sup.state(), HoldState::ReleasePending);
        assert_eq!(
            sup.poll_directive(t_rel + Duration::from_millis(10)),
            SupervisorDirective::AwaitRetry {
                next_retry_at: t_rel + Duration::from_millis(25),
            }
        );
        assert_eq!(
            sup.poll_directive(t_rel + Duration::from_millis(25)),
            SupervisorDirective::RetryReleaseDue
        );

        // Retry 2 still partial, retry 3 completes cleanly.
        sup.record_release_attempt(t_rel + Duration::from_millis(25), CleanupStatus::Partial);
        sup.record_release_attempt(t_rel + Duration::from_millis(50), CleanupStatus::Completed);
        assert_eq!(sup.state(), HoldState::Released);
        assert_eq!(
            sup.poll_directive(t_rel + Duration::from_millis(51)),
            SupervisorDirective::Settled
        );
    }

    #[test]
    fn hold_lease_never_revives_after_expired_probe() {
        let t0 = Instant::now();
        let spec = HoldSpec {
            inputs: HeldGroup::Button {
                button: MouseButton::Left,
                anchor: (100, 100),
            },
            duration_ms: NonZeroU16::new(500).unwrap(),
        };
        let mut sup = HoldLeaseSupervisor::reserve(
            2,
            spec,
            t0,
            t0 + Duration::from_secs(2),
            t0 + Duration::from_secs(2),
            MAX_RENEWABLE_HOLD_MS,
        )
        .unwrap();
        sup.begin_press(t0).unwrap();
        sup.mark_held(t0).unwrap();
        // Slow probe finishes at 60 ms == TTL -> must refuse renewal and trigger release.
        assert_eq!(
            sup.renew(t0 + HOLD_LEASE_TTL, true),
            Err(HoldLeaseError::LeaseExpired)
        );
        assert_eq!(sup.state(), HoldState::Releasing);
        assert_eq!(sup.release_cause(), Some(ReleaseCause::LeaseExpired));
    }

    #[test]
    fn motion_ring_deadband_cancels_jitter_and_evicts_after_250ms() {
        let t0 = Instant::now();
        let mut ring = MotionRing::new();
        let deadband = 12.0;

        // Synthetic moves never count toward takeover.
        assert!(!ring.record(
            MotionSample {
                at: t0,
                dx: 500.0,
                dy: 0.0,
                origin: MotionOrigin::Synthetic,
            },
            deadband
        ));
        assert_eq!(ring.net_distance_px(), 0.0);

        // Oscillating physical micro-jitter cancels in signed sum.
        for i in 0..20u64 {
            let sign = if i % 2 == 0 { 4.0 } else { -4.0 };
            assert!(!ring.record(
                MotionSample {
                    at: t0 + Duration::from_millis(i * 10),
                    dx: sign,
                    dy: 0.0,
                    origin: MotionOrigin::Physical,
                },
                deadband
            ));
        }
        assert!(ring.net_distance_px() <= 4.0);

        // Small sub-threshold move ages out once 250 ms elapse.
        let t1 = t0 + Duration::from_secs(1);
        assert!(!ring.record(
            MotionSample {
                at: t1,
                dx: 8.0,
                dy: 0.0,
                origin: MotionOrigin::Physical,
            },
            deadband
        ));
        assert!(!ring.record(
            MotionSample {
                at: t1 + Duration::from_millis(250),
                dx: 8.0,
                dy: 0.0,
                origin: MotionOrigin::Physical,
            },
            deadband
        ));

        // Sustained movement within 250 ms crosses deadband cleanly.
        assert!(ring.record(
            MotionSample {
                at: t1 + Duration::from_millis(270),
                dx: 5.0,
                dy: 0.0,
                origin: MotionOrigin::Physical,
            },
            deadband
        ));
    }

    #[test]
    fn control_timeline_enforces_sub_100ms_takeover_sla() {
        let mut timeline = ControlTimeline::with_capacity(16);
        // 2.57 ms clean release passes SLA.
        let ok_event = ControlTimelineEvent::TakeoverReleased {
            input_at_ns: 1_000_000_000,
            released_at_ns: 1_002_570_000,
            held_after: Some(0),
            cleanup: CleanupStatus::Completed,
        };
        assert_eq!(ok_event.takeover_latency_ns(), Some(2_570_000));
        assert_eq!(ok_event.meets_takeover_sla(), Some(true));
        timeline.push(ok_event);
        assert!(timeline.takeover_summary().all_within_sla());

        // Exact 100 ms boundary fails (<100 ms required).
        let slow_event = ControlTimelineEvent::TakeoverReleased {
            input_at_ns: 2_000_000_000,
            released_at_ns: 2_100_000_000,
            held_after: Some(0),
            cleanup: CleanupStatus::Completed,
        };
        assert_eq!(slow_event.meets_takeover_sla(), Some(false));
        timeline.push(slow_event);

        // Fast release with unknown held_after fails SLA.
        let unknown_event = ControlTimelineEvent::TakeoverReleased {
            input_at_ns: 3_000_000_000,
            released_at_ns: 3_001_000_000,
            held_after: None,
            cleanup: CleanupStatus::Partial,
        };
        assert_eq!(unknown_event.meets_takeover_sla(), Some(false));
        timeline.push(unknown_event);

        let summary = timeline.takeover_summary();
        assert_eq!(summary.total_takeovers, 3);
        assert_eq!(summary.sla_violations, 2);
        assert_eq!(summary.max_latency_ns, 100_000_000);
    }

    #[test]
    fn armed_action_and_input_window_raii_guards() {
        let window = InputWindow::new();
        assert!(!window.is_active());
        {
            let _g1 = window.enter();
            assert_eq!(window.depth(), 1);
            let _g2 = window.enter();
            assert_eq!(window.depth(), 2);
        }
        assert!(!window.is_active());

        let mut fired = false;
        {
            let _armed = ArmedAction::arm(|| fired = true);
        }
        assert!(fired);

        let mut fired_disarmed = false;
        {
            let armed = ArmedAction::arm(|| fired_disarmed = true);
            armed.disarm();
        }
        assert!(!fired_disarmed);
    }

    #[test]
    fn property_sendinput_center_of_pixel_exact_across_all_65536_extents() {
        // Test EVERY single extent in 1..=65536 across critical offsets (endpoints, quartiles, neighbors).
        for extent in 1..=MAX_SENDINPUT_EXTENT {
            let candidates = [
                0,
                1.min(extent - 1),
                extent / 4,
                extent / 3,
                extent / 2,
                (extent * 2) / 3,
                extent.saturating_sub(2),
                extent - 1,
            ];
            let origin = -((extent / 2) as i32);
            for offset in candidates {
                let pixel = origin + offset as i32;
                let axis = map_pixel_to_sendinput_axis(pixel, origin, extent).unwrap();
                assert!(
                    (0..=65_535).contains(&axis),
                    "axis {axis} out of 16-bit range for extent={extent}, offset={offset}"
                );
                let decoded_offset = ((axis as u64) * u64::from(extent)) >> 16;
                assert_eq!(
                    decoded_offset,
                    u64::from(offset),
                    "round-trip mismatch for extent={extent}, offset={offset}, axis={axis}"
                );
                assert_eq!(
                    sendinput_axis_to_pixel(axis, origin, extent).unwrap(),
                    pixel
                );
            }
        }

        // Exhaustively verify EVERY offset on common and pathological resolutions.
        for extent in [
            1u32, 2, 3, 7, 127, 255, 1080, 1440, 1920, 2560, 3840, 4096, 65_535, 65_536,
        ] {
            for offset in 0..extent {
                let axis = map_pixel_to_sendinput_axis(offset as i32, 0, extent).unwrap();
                let decoded = ((axis as u64) * u64::from(extent)) >> 16;
                assert_eq!(decoded, u64::from(offset));
            }
        }

        // Out-of-bounds and invalid extents fail cleanly without panicking.
        assert_eq!(
            map_pixel_to_sendinput_axis(0, 0, 0),
            Err(CoordinateError::InvalidExtent { extent: 0 })
        );
        assert_eq!(
            map_pixel_to_sendinput_axis(0, 0, 65_537),
            Err(CoordinateError::InvalidExtent { extent: 65_537 })
        );
        assert!(matches!(
            map_pixel_to_sendinput_axis(-1, 0, 1920),
            Err(CoordinateError::OutOfBounds { .. })
        ));
        assert!(matches!(
            map_pixel_to_sendinput_axis(1920, 0, 1920),
            Err(CoordinateError::OutOfBounds { .. })
        ));
        // Negative multi-monitor origins (e.g., left monitor at -1920..0).
        let (dx, dy) = map_point_to_sendinput(-1920, -1080, -1920, -1080, 3840, 2160).unwrap();
        assert_eq!(sendinput_axis_to_pixel(dx, -1920, 3840).unwrap(), -1920);
        assert_eq!(sendinput_axis_to_pixel(dy, -1080, 2160).unwrap(), -1080);
    }

    #[test]
    fn fault_injection_48_cycles_never_leaves_stuck_inputs_and_latches_cleanup_failure() {
        #[derive(Clone, Copy)]
        enum FaultMode {
            BeforeDispatch,
            AfterNativeStart,
            AfterMultiEdgeHold,
            CancelMidPress,
            CleanupFailure,
            MissingReceiptUnknown,
        }

        let modes = [
            FaultMode::BeforeDispatch,
            FaultMode::AfterNativeStart,
            FaultMode::AfterMultiEdgeHold,
            FaultMode::CancelMidPress,
            FaultMode::CleanupFailure,
            FaultMode::MissingReceiptUnknown,
        ];

        let mut timeline = ControlTimeline::with_capacity(64);
        for cycle in 0..48usize {
            let mode = modes[cycle % modes.len()];
            let mut ledger = InputLedger::new();
            let t0_ns = (cycle as u64 + 1) * 10_000_000;

            match mode {
                FaultMode::BeforeDispatch => {
                    let g = ledger.begin_press(HeldInput::Key("x".into())).unwrap();
                    assert_eq!(
                        ledger
                            .finish_press(g, PressOutcome::FailedBeforeSend)
                            .unwrap(),
                        PressSettlement::Discarded
                    );
                    assert!(ledger.held_snapshot().is_clear());
                    assert!(!ledger.is_fail_closed());
                }
                FaultMode::AfterNativeStart => {
                    let g = ledger
                        .begin_press(HeldInput::Button(MouseButton::Left))
                        .unwrap();
                    let settlement = ledger
                        .finish_press(g, PressOutcome::FailedUncertain)
                        .unwrap();
                    assert!(ledger.is_fail_closed());
                    let comp_gen = match settlement {
                        PressSettlement::NeedsCompensation {
                            compensation_generation,
                            ..
                        } => compensation_generation,
                        other => panic!("unexpected {other:?}"),
                    };
                    let plan = ledger.begin_release(ReleaseScope::Compensate(comp_gen));
                    let rep = ledger.commit_release(&plan, &[(comp_gen, Ok(()))]);
                    assert_eq!(rep.status, CleanupStatus::Completed);
                    assert!(ledger.held_snapshot().is_clear());
                    assert!(!ledger.is_fail_closed());
                }
                FaultMode::AfterMultiEdgeHold => {
                    let g1 = ledger
                        .begin_press(HeldInput::Modifier(Modifier::Control))
                        .unwrap();
                    ledger.finish_press(g1, PressOutcome::Succeeded).unwrap();
                    let g2 = ledger.begin_press(HeldInput::Key("c".into())).unwrap();
                    ledger.finish_press(g2, PressOutcome::Succeeded).unwrap();
                    let plan = ledger.begin_release(ReleaseScope::Interrupt);
                    let receipts: Vec<_> = plan.entries.iter().map(|(g, _)| (*g, Ok(()))).collect();
                    let rep = ledger.commit_release(&plan, &receipts);
                    assert_eq!(rep.status, CleanupStatus::Completed);
                    assert!(ledger.held_snapshot().is_clear());
                    timeline.push(ControlTimelineEvent::TakeoverReleased {
                        input_at_ns: t0_ns,
                        released_at_ns: t0_ns + 2_500_000, // 2.5 ms < 100 ms
                        held_after: ledger.held_snapshot().known_count(),
                        cleanup: rep.status,
                    });
                }
                FaultMode::CancelMidPress => {
                    let g = ledger.begin_press(HeldInput::Key("w".into())).unwrap();
                    let plan = ledger.begin_release(ReleaseScope::Interrupt);
                    let partial = ledger.commit_release(&plan, &[(g, Ok(()))]);
                    assert_eq!(partial.status, CleanupStatus::Partial);
                    assert!(ledger.is_fail_closed());
                    let comp_gen = match ledger.finish_press(g, PressOutcome::Succeeded).unwrap() {
                        PressSettlement::NeedsCompensation {
                            compensation_generation,
                            ..
                        } => compensation_generation,
                        other => panic!("unexpected {other:?}"),
                    };
                    let comp_plan = ledger.begin_release(ReleaseScope::Compensate(comp_gen));
                    let rep = ledger.commit_release(&comp_plan, &[(comp_gen, Ok(()))]);
                    assert_eq!(rep.status, CleanupStatus::Completed);
                    assert!(ledger.held_snapshot().is_clear());
                    assert!(!ledger.is_fail_closed());
                }
                FaultMode::CleanupFailure => {
                    let g = ledger
                        .begin_press(HeldInput::Modifier(Modifier::Alt))
                        .unwrap();
                    ledger.finish_press(g, PressOutcome::Succeeded).unwrap();
                    let plan = ledger.begin_release(ReleaseScope::All);
                    let rep = ledger.commit_release(&plan, &[(g, Err("SendInput blocked".into()))]);
                    assert_eq!(rep.status, CleanupStatus::Failed);
                    assert!(ledger.is_fail_closed());
                    assert!(ledger.begin_press(HeldInput::Key("z".into())).is_err());
                    // Retry succeeds and clears latch.
                    let retry_plan = ledger.begin_release(ReleaseScope::All);
                    let rep2 = ledger.commit_release(&retry_plan, &[(g, Ok(()))]);
                    assert_eq!(rep2.status, CleanupStatus::Completed);
                    assert!(!ledger.is_fail_closed());
                }
                FaultMode::MissingReceiptUnknown => {
                    let g = ledger.begin_press(HeldInput::Key("space".into())).unwrap();
                    ledger.finish_press(g, PressOutcome::Succeeded).unwrap();
                    let plan = ledger.begin_release(ReleaseScope::All);
                    let rep = ledger.commit_release(&plan, &[]);
                    assert_eq!(rep.status, CleanupStatus::Unknown);
                    assert!(ledger.is_fail_closed());
                    assert_eq!(ledger.held_snapshot().known_count(), None);
                }
            }
        }
        assert!(timeline.takeover_summary().all_within_sla());
        assert_eq!(timeline.takeover_summary().total_takeovers, 8);
    }

    #[test]
    fn selective_release_does_not_falsely_latch_and_faulted_latch_requires_empty_ledger() {
        let mut ledger = InputLedger::new();
        let g_shift = ledger
            .begin_press(HeldInput::Modifier(Modifier::Shift))
            .unwrap();
        ledger
            .finish_press(g_shift, PressOutcome::Succeeded)
            .unwrap();
        let g_a = ledger.begin_press(HeldInput::Key("a".into())).unwrap();
        ledger.finish_press(g_a, PressOutcome::Succeeded).unwrap();

        // Releasing only "a" while Shift remains intentionally held succeeds without latching.
        let chord = vec!["a".to_owned()];
        let plan = ledger.begin_release(ReleaseScope::Chord(&chord));
        let rep = ledger.commit_release(&plan, &[(g_a, Ok(()))]);
        assert_eq!(rep.status, CleanupStatus::Completed);
        assert_eq!(rep.remaining, 1);
        assert!(!ledger.is_fail_closed());

        // Press "b", then fail releasing Shift while succeeding on "b" -> Partial latches fail-closed.
        let g_b = ledger.begin_press(HeldInput::Key("b".into())).unwrap();
        ledger.finish_press(g_b, PressOutcome::Succeeded).unwrap();
        let plan_all = ledger.begin_release(ReleaseScope::All);
        let rep_partial =
            ledger.commit_release(&plan_all, &[(g_b, Ok(())), (g_shift, Err("busy".into()))]);
        assert_eq!(rep_partial.status, CleanupStatus::Partial);
        assert!(ledger.is_fail_closed());

        // Retrying Shift now empties the ledger and opens the fail-closed latch.
        let retry = ledger.begin_release(ReleaseScope::All);
        let rep_clear = ledger.commit_release(&retry, &[(g_shift, Ok(()))]);
        assert_eq!(rep_clear.status, CleanupStatus::Completed);
        assert_eq!(rep_clear.remaining, 0);
        assert!(!ledger.is_fail_closed());
    }
}
