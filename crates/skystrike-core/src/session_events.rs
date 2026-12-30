//! Non-blocking bounded local session event stream (`MAX_RECORDS = 1024`,
//! `MAX_BYTES = 1 MiB`) with cursor-synthesized [`GapFact`], protected-input
//! side-channel suppression ([`SessionFact::permitted`]), and [`PauseBracket`]
//! post-resume observation correlation.
//!
//! Pure-Rust with zero `unsafe`, zero PII/raster/key-name leakage, and O(1)
//! `try_lock()` emission so a slow or stalled reader can never block the Owner.

use std::collections::VecDeque;
use std::fmt;
use std::mem::size_of;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::authority::{
    DispatchDisposition, EntryState, EvidenceRefs, ExecutionEpoch, InterventionKind,
    ObservationRef, PauseId, ProposalOrigin, StepRef, StrikeErrorCode, SurfaceBindingRef,
    VerificationDisposition, epoch_decimal, serde_decimal,
};

/// Wire schema version for [`SessionEvent`] records.
pub const SESSION_EVENT_SCHEMA: u8 = 1;
/// Hard cap on retained events in the in-memory ring buffer.
pub const MAX_RECORDS: usize = 1024;
/// Hard cap on retained bytes in the in-memory ring buffer (`1 MiB`).
pub const MAX_BYTES: usize = 1024 * 1024;

/// 128-bit runtime instance identifier formatted as lowercase hyphenated UUID in
/// human-readable encodings and raw 16 bytes in binary encodings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstanceId(pub [u8; 16]);

impl InstanceId {
    /// Nil all-zero instance identifier.
    pub const NIL: Self = Self([0; 16]);

    /// Parses a 36-char hyphenated hexadecimal UUID string into an [`InstanceId`].
    pub fn parse_str(s: &str) -> Option<Self> {
        let b = s.as_bytes();
        if b.len() != 36 || b[8] != b'-' || b[13] != b'-' || b[18] != b'-' || b[23] != b'-' {
            return None;
        }
        let hex_pairs = [0, 2, 4, 6, 9, 11, 14, 16, 19, 21, 24, 26, 28, 30, 32, 34];
        let mut out = [0u8; 16];
        for (idx, &offset) in hex_pairs.iter().enumerate() {
            let hi = from_hex(b[offset])?;
            let lo = from_hex(b[offset + 1])?;
            out[idx] = (hi << 4) | lo;
        }
        Some(Self(out))
    }
}

const fn from_hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

impl fmt::Display for InstanceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let b = &self.0;
        write!(
            f,
            "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            b[0],
            b[1],
            b[2],
            b[3],
            b[4],
            b[5],
            b[6],
            b[7],
            b[8],
            b[9],
            b[10],
            b[11],
            b[12],
            b[13],
            b[14],
            b[15]
        )
    }
}

impl Serialize for InstanceId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if serializer.is_human_readable() {
            serializer.collect_str(self)
        } else {
            self.0.serialize(serializer)
        }
    }
}

impl<'de> Deserialize<'de> for InstanceId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        if deserializer.is_human_readable() {
            let text = String::deserialize(deserializer)?;
            Self::parse_str(&text)
                .ok_or_else(|| D::Error::custom("invalid hyphenated UUID for InstanceId"))
        } else {
            <[u8; 16]>::deserialize(deserializer).map(Self)
        }
    }
}

/// Monotonic stamp attached to every emitted or synthesized [`SessionEvent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventStamp {
    pub schema: u8,
    pub instance_id: InstanceId,
    #[serde(with = "serde_decimal")]
    pub sequence: u64,
    #[serde(with = "serde_decimal")]
    pub mono_us: u64,
}

/// Envelope delivered to local read-only event subscribers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionEvent {
    pub stamp: EventStamp,
    pub session_id: String,
    pub fact: SessionFact,
}

/// Cursor-synthesized loss record covering an inclusive `[first_missing, last_missing]` range.
///
/// The enclosing [`EventStamp::sequence`] equals `last_missing`, so subscribers always
/// advance their cursor to the last returned event stamp (including gaps).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GapFact {
    #[serde(with = "serde_decimal")]
    pub first_missing: u64,
    #[serde(with = "serde_decimal")]
    pub last_missing: u64,
}

/// High-level state of synthetic held inputs (never exposes raw key identities).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeldInputState {
    #[default]
    Known,
    ReleasePending,
    Unresolved,
}

/// Privacy-preserving counts of currently held synthetic inputs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HeldInputCounts {
    pub state: HeldInputState,
    pub keys: u32,
    pub buttons: u32,
    pub modifiers: u32,
    pub unresolved: u32,
}

/// Closed policy denial reason suitable for structural session events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyDenyReason {
    ProtectedEntry,
    BlockedApp,
    BlockedRegion,
    BlockedAction,
    OutsideAllowlist,
    UnresolvedBoundary,
}

/// Structural policy boundary outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryDecision {
    Allow,
    Deny(PolicyDenyReason),
}

/// Outcome of an operator confirmation or safety review step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewDisposition {
    Accepted,
    Rejected,
    Unavailable,
}

/// Frame presentation class for delivered views.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameViewKind {
    Clean,
    Decorated,
}

/// Category of side-effect requested by a control step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionEffect {
    Observe,
    Annotate,
    DesktopInput,
    BackgroundUia,
    Terminal,
    Browser,
}

/// Final outcome of a closed turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnOutcomeKind {
    Completed,
    Incomplete,
    Blocked,
    Planned,
    AppliedUnverified,
    Cancelled,
    Failed,
    Stopped,
}

/// Privacy-bounded structural facts emitted by the session Owner.
///
/// Contains no pixel buffers, raw commands, key names, or free-form strings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionFact {
    TurnOpened {
        origin: ProposalOrigin,
        binding: SurfaceBindingRef,
    },
    ObservationPublished {
        observation: ObservationRef,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        after_resume_of: Option<PauseId>,
    },
    ViewDelivered {
        #[serde(with = "serde_decimal")]
        view_id: u64,
        source: ObservationRef,
        view: FrameViewKind,
    },
    ActionProposed {
        step: StepRef,
        effect: ActionEffect,
        evidence: EvidenceRefs,
    },
    PolicyEvaluated {
        step: StepRef,
        decision: BoundaryDecision,
        #[serde(with = "serde_decimal")]
        policy_revision: u64,
    },
    ReviewSettled {
        step: StepRef,
        #[serde(with = "serde_decimal")]
        review_id: u64,
        disposition: ReviewDisposition,
        evidence: EvidenceRefs,
    },
    ActuationSettled {
        step: StepRef,
        dispatch: DispatchDisposition,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        adapter_received: Option<bool>,
        held_inputs: HeldInputCounts,
        evidence: EvidenceRefs,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<StrikeErrorCode>,
    },
    VerificationSettled {
        step: StepRef,
        disposition: VerificationDisposition,
        evidence: EvidenceRefs,
    },
    InputStateChanged {
        step: StepRef,
        held_inputs: HeldInputCounts,
    },
    Intervention {
        kind: InterventionKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        interrupted_origin: Option<ProposalOrigin>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prior_observation: Option<ObservationRef>,
    },
    SessionResumed {
        pause_id: PauseId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_observation: Option<ObservationRef>,
    },
    AuthorityRevoked {
        #[serde(with = "epoch_decimal")]
        epoch: ExecutionEpoch,
    },
    TurnClosed {
        origin: ProposalOrigin,
        outcome: TurnOutcomeKind,
    },
    /// Cursor-synthesized only; direct emission is always rejected by [`Self::permitted`].
    Gap(GapFact),
}

impl SessionFact {
    /// Iterates over all [`ProposalOrigin`]s referenced by this fact.
    pub fn origins(&self) -> impl Iterator<Item = &ProposalOrigin> {
        let (first, second) = match self {
            Self::TurnOpened { origin, .. } | Self::TurnClosed { origin, .. } => {
                (Some(origin), None)
            }
            Self::ActionProposed { step, .. }
            | Self::PolicyEvaluated { step, .. }
            | Self::ReviewSettled { step, .. }
            | Self::ActuationSettled { step, .. }
            | Self::VerificationSettled { step, .. }
            | Self::InputStateChanged { step, .. } => (Some(&step.origin), None),
            Self::Intervention {
                kind,
                interrupted_origin,
                ..
            } => {
                let retired = match kind {
                    InterventionKind::Paused { .. } => None,
                    InterventionKind::Superseded { retired_origin, .. } => Some(retired_origin),
                };
                (interrupted_origin.as_ref(), retired)
            }
            Self::ObservationPublished { .. }
            | Self::ViewDelivered { .. }
            | Self::SessionResumed { .. }
            | Self::AuthorityRevoked { .. }
            | Self::Gap(_) => (None, None),
        };
        first.into_iter().chain(second)
    }

    /// Privacy & structural side-channel suppression gate.
    ///
    /// - Direct `Gap` emission is always refused (gaps are synthesized by cursors).
    /// - While `protected == true` (e.g., focused password field), only coarse session
    ///   lifecycle facts (`TurnOpened`, `TurnClosed`, `Intervention`, `SessionResumed`,
    ///   `AuthorityRevoked`) are permitted; all observation/action/input facts are suppressed.
    /// - Even when `protected == false`, any fact carrying protected-entry evidence,
    ///   `PolicyDenyReason::ProtectedEntry`, `StrikeErrorCode::ProtectedTarget`, or
    ///   decorated HUD overlay views is suppressed.
    pub fn permitted(&self, protected: bool) -> bool {
        match self {
            Self::TurnOpened { .. }
            | Self::TurnClosed { .. }
            | Self::Intervention { .. }
            | Self::SessionResumed { .. }
            | Self::AuthorityRevoked { .. } => true,
            Self::Gap(_) => false,
            _ if protected => false,
            Self::PolicyEvaluated {
                decision: BoundaryDecision::Deny(PolicyDenyReason::ProtectedEntry),
                ..
            }
            | Self::ActuationSettled {
                reason: Some(StrikeErrorCode::ProtectedTarget),
                ..
            } => false,
            Self::ActionProposed { evidence, .. }
            | Self::ReviewSettled { evidence, .. }
            | Self::ActuationSettled { evidence, .. }
            | Self::VerificationSettled { evidence, .. } => !evidence
                .entry
                .is_some_and(|e| e.state == EntryState::Protected),
            Self::ViewDelivered { view, .. } => *view != FrameViewKind::Decorated,
            Self::ObservationPublished { .. }
            | Self::PolicyEvaluated { .. }
            | Self::InputStateChanged { .. } => true,
        }
    }
}

/// Cursor-based read-only access to the local session event stream.
pub trait SessionEventStream {
    /// Returns all retained events (and synthesized [`GapFact`]s) strictly after `sequence`.
    fn read_after(&self, sequence: u64) -> Vec<SessionEvent>;
}

/// State machine correlating an operator/takeover pause with its explicit resume and the
/// first clean foreground observation captured strictly after the pre-pause baseline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PauseBracket {
    epoch: ExecutionEpoch,
    pause_id: PauseId,
    prior_observation: Option<ObservationRef>,
    resumed: bool,
    opened_seq: u64,
}

impl PauseBracket {
    /// Marks this pause bracket resumed iff `epoch` and `pause_id` match and it has not
    /// already been resumed. Prevents duplicate/unmatched `SessionResumed` facts from
    /// polluting or evicting the ring.
    pub fn resume(&mut self, epoch: ExecutionEpoch, pause_id: PauseId) -> bool {
        if self.epoch != epoch || self.pause_id != pause_id || self.resumed {
            return false;
        }
        self.resumed = true;
        true
    }

    /// Returns the pause ID tracked by this bracket.
    pub const fn pause_id(&self) -> PauseId {
        self.pause_id
    }

    /// Returns `true` after [`Self::resume`] has succeeded.
    pub const fn is_resumed(&self) -> bool {
        self.resumed
    }

    /// Projects `fact` through the active bracket state, tagging at most the single first
    /// eligible post-resume [`SessionFact::ObservationPublished`] and clearing brackets
    /// invalidated by epoch changes, supersession, or ring eviction.
    pub fn project(
        open: &mut Option<Self>,
        epoch: ExecutionEpoch,
        sequence: u64,
        evicted_seq: u64,
        fact: &mut SessionFact,
    ) {
        if open
            .as_ref()
            .is_some_and(|p| p.epoch != epoch || p.opened_seq <= evicted_seq)
        {
            *open = None;
        }
        match fact {
            SessionFact::Intervention {
                kind,
                prior_observation,
                ..
            } => {
                *open = match kind {
                    InterventionKind::Paused { pause_id, .. } => Some(Self {
                        epoch,
                        pause_id: *pause_id,
                        prior_observation: *prior_observation,
                        resumed: false,
                        opened_seq: sequence,
                    }),
                    InterventionKind::Superseded { .. } => None,
                };
            }
            SessionFact::ObservationPublished {
                observation,
                after_resume_of,
            } => {
                // Owner-controlled correlation only: never trust pre-populated tags.
                *after_resume_of = None;
                if let Some(bracket) = open
                    && bracket.resumed
                    && bracket.prior_observation.is_none_or(|prior| {
                        prior.surface_id == observation.surface_id
                            && observation.observation_id > prior.observation_id
                    })
                {
                    *after_resume_of = Some(bracket.pause_id);
                    *open = None;
                }
            }
            _ => {}
        }
    }
}

struct EventRing {
    records: VecDeque<SessionEvent>,
    bytes: usize,
    evicted_seq: u64,
}

impl EventRing {
    fn new() -> Self {
        let records = VecDeque::with_capacity(MAX_RECORDS);
        let base_bytes = records.capacity().saturating_mul(size_of::<SessionEvent>());
        Self {
            records,
            bytes: base_bytes,
            evicted_seq: 0,
        }
    }

    fn base_bytes(&self) -> usize {
        self.records
            .capacity()
            .saturating_mul(size_of::<SessionEvent>())
    }
}

impl SessionEvent {
    fn heap_bytes(&self) -> usize {
        self.session_id.capacity()
            + self
                .fact
                .origins()
                .map(|o| o.session_id.capacity())
                .sum::<usize>()
    }
}

struct SharedStream {
    instance_id: InstanceId,
    session_id: String,
    started: Instant,
    latest: AtomicU64,
    ring: Mutex<EventRing>,
}

impl SharedStream {
    fn stamp(&self, sequence: u64) -> EventStamp {
        EventStamp {
            schema: SESSION_EVENT_SCHEMA,
            instance_id: self.instance_id,
            sequence,
            mono_us: self.started.elapsed().as_micros() as u64,
        }
    }
}

/// Read-only, cloneable subscriber handle into [`LocalSessionEvents`].
#[derive(Clone, Default)]
pub struct SessionEventReader(Option<Arc<SharedStream>>);

impl SessionEventReader {
    /// Returns the latest emitted sequence number (`0` when disabled or empty).
    pub fn latest_sequence(&self) -> u64 {
        self.0
            .as_ref()
            .map_or(0, |s| s.latest.load(Ordering::Acquire))
    }

    /// Returns the current retained byte footprint of the ring (`0` when disabled).
    pub fn retained_bytes(&self) -> usize {
        self.0.as_ref().map_or(0, |s| {
            s.ring.lock().unwrap_or_else(|e| e.into_inner()).bytes
        })
    }
}

impl SessionEventStream for SessionEventReader {
    fn read_after(&self, mut cursor: u64) -> Vec<SessionEvent> {
        let Some(shared) = &self.0 else {
            return Vec::new();
        };
        let ring = shared.ring.lock().unwrap_or_else(|e| e.into_inner());
        let latest = shared.latest.load(Ordering::Acquire);
        let make_gap = |first_missing: u64, stamp: EventStamp| SessionEvent {
            stamp,
            session_id: shared.session_id.clone(),
            fact: SessionFact::Gap(GapFact {
                first_missing,
                last_missing: stamp.sequence,
            }),
        };

        let mut out = Vec::new();
        for record in &ring.records {
            let next = record.stamp.sequence;
            if next <= cursor {
                continue;
            }
            if next > cursor.saturating_add(1) {
                out.push(make_gap(
                    cursor.saturating_add(1),
                    EventStamp {
                        sequence: next - 1,
                        ..record.stamp
                    },
                ));
            }
            out.push(record.clone());
            cursor = next;
        }
        // Surface trailing loss (e.g. final try_lock drop or oversize discard) even if
        // no subsequent event is ever emitted.
        if cursor < latest {
            out.push(make_gap(cursor.saturating_add(1), shared.stamp(latest)));
        }
        out
    }
}

/// Non-blocking Owner-side event writer backed by a `MAX_RECORDS = 1024`,
/// `MAX_BYTES = 1 MiB` ring buffer.
///
/// Disabled by default (`LocalSessionEvents::default()`), incurring zero heap allocation.
#[derive(Default)]
pub struct LocalSessionEvents {
    reader: SessionEventReader,
    protected: bool,
    pause: Option<PauseBracket>,
}

impl LocalSessionEvents {
    /// Creates a new stream writer. When `enabled == false`, all emits are O(1) no-ops.
    pub fn new(enabled: bool, instance_id: InstanceId, session_id: impl Into<String>) -> Self {
        let shared = enabled.then(|| {
            Arc::new(SharedStream {
                instance_id,
                session_id: session_id.into(),
                started: Instant::now(),
                latest: AtomicU64::new(0),
                ring: Mutex::new(EventRing::new()),
            })
        });
        Self {
            reader: SessionEventReader(shared),
            protected: false,
            pause: None,
        }
    }

    /// Creates a disabled stream (zero allocation).
    pub fn disabled() -> Self {
        Self::default()
    }

    /// Hands out a read-only cursor handle for IPC or telemetry subscribers.
    pub fn reader(&self) -> SessionEventReader {
        self.reader.clone()
    }

    /// Toggles protected-input suppression (e.g. when focus enters a password field).
    pub fn set_protected_input(&mut self, protected: bool) {
        self.protected = protected;
    }

    /// Returns whether protected-input suppression is currently latched.
    pub const fn is_protected_input(&self) -> bool {
        self.protected
    }

    /// Returns the currently open [`PauseBracket`], if any.
    pub const fn active_pause(&self) -> Option<PauseBracket> {
        self.pause
    }

    /// Emits `fact` under `epoch` without ever blocking the Owner thread.
    ///
    /// Returns `true` if retained in the ring, or `false` if disabled, suppressed,
    /// mismatched, dropped on busy reader contention (`try_lock`), or oversized.
    pub fn emit(&mut self, epoch: ExecutionEpoch, fact: SessionFact) -> bool {
        let Some(shared) = &self.reader.0 else {
            return false;
        };
        if !fact.permitted(self.protected)
            || fact.origins().any(|o| o.session_id != shared.session_id)
        {
            return false;
        }
        // Unmatched or duplicate SessionResumed must not allocate a sequence or evict records.
        if let SessionFact::SessionResumed { pause_id, .. } = &fact
            && !self
                .pause
                .as_mut()
                .is_some_and(|p| p.resume(epoch, *pause_id))
        {
            return false;
        }
        let Some(sequence) = shared.latest.load(Ordering::Relaxed).checked_add(1) else {
            return false;
        };
        let Ok(mut ring) = shared.ring.try_lock() else {
            // Busy reader costs one sequence gap and never stalls the Owner.
            self.pause = None;
            shared.latest.store(sequence, Ordering::Release);
            return false;
        };
        let mut event = SessionEvent {
            stamp: shared.stamp(sequence),
            session_id: shared.session_id.clone(),
            fact,
        };
        let event_bytes = event.heap_bytes();
        let max_heap = MAX_BYTES.saturating_sub(ring.base_bytes());
        if event_bytes > max_heap {
            self.pause = None;
            shared.latest.store(sequence, Ordering::Release);
            return false;
        }
        while ring.records.len() == MAX_RECORDS
            || ring.bytes.saturating_add(event_bytes) > MAX_BYTES
        {
            let Some(old) = ring.records.pop_front() else {
                break;
            };
            ring.bytes = ring.bytes.saturating_sub(old.heap_bytes());
            ring.evicted_seq = old.stamp.sequence;
        }
        PauseBracket::project(
            &mut self.pause,
            epoch,
            sequence,
            ring.evicted_seq,
            &mut event.fact,
        );
        ring.records.push_back(event);
        ring.bytes = ring.bytes.saturating_add(event_bytes);
        shared.latest.store(sequence, Ordering::Release);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authority::{EntryEvidenceRef, EntrySource, InterventionOrigin, SupersessionReason};
    use crate::ledger::json_codec;

    const EPOCH: ExecutionEpoch = ExecutionEpoch(8);
    const PAUSE_ID: PauseId = PauseId(9);

    fn enabled() -> LocalSessionEvents {
        LocalSessionEvents::new(true, InstanceId::NIL, "sess-1")
    }

    fn origin() -> ProposalOrigin {
        ProposalOrigin {
            session_id: "sess-1".into(),
            epoch: EPOCH,
            generation_id: 2,
            turn_id: 1,
        }
    }

    fn obs(id: u64) -> ObservationRef {
        ObservationRef::new(1, id).unwrap()
    }

    fn pause_fact() -> SessionFact {
        SessionFact::Intervention {
            kind: InterventionKind::Paused {
                pause_id: PAUSE_ID,
                origin: InterventionOrigin::PhysicalTakeover,
            },
            interrupted_origin: Some(origin()),
            prior_observation: Some(obs(100)),
        }
    }

    #[test]
    fn disabled_by_default_and_count_eviction_synthesizes_exact_gap_cursor() {
        let mut off = LocalSessionEvents::default();
        assert!(!off.emit(EPOCH, SessionFact::AuthorityRevoked { epoch: EPOCH }));
        assert!(off.reader().read_after(0).is_empty());

        let mut events = enabled();
        for _ in 0..(MAX_RECORDS + 7) {
            assert!(events.emit(EPOCH, SessionFact::AuthorityRevoked { epoch: EPOCH }));
        }
        // Unmatched SessionResumed is ignored and does not evict anything.
        assert!(!events.emit(
            EPOCH,
            SessionFact::SessionResumed {
                pause_id: PAUSE_ID,
                resume_observation: None,
            }
        ));

        let reader = events.reader();
        let batch = reader.read_after(3);
        assert_eq!(batch.len(), MAX_RECORDS + 1);
        assert_eq!(
            batch[0].fact,
            SessionFact::Gap(GapFact {
                first_missing: 4,
                last_missing: 7,
            })
        );
        assert_eq!(batch[0].stamp.sequence, 7);
        assert_eq!(reader.read_after(7), batch[1..]);
        assert!(reader.read_after(u64::MAX).is_empty());
    }

    #[test]
    fn byte_limit_evicts_before_record_limit() {
        let mut events = LocalSessionEvents::new(true, InstanceId::NIL, "x".repeat(4096));
        for _ in 0..300 {
            assert!(events.emit(EPOCH, SessionFact::AuthorityRevoked { epoch: EPOCH }));
        }
        let reader = events.reader();
        let batch = reader.read_after(0);
        assert!(matches!(batch[0].fact, SessionFact::Gap(_)));
        assert_eq!(batch.last().unwrap().stamp.sequence, 300);
        assert!(reader.retained_bytes() <= MAX_BYTES);
    }

    #[test]
    fn busy_reader_never_blocks_owner_and_exposes_trailing_gap() {
        let mut events = enabled();
        let reader = events.reader();
        assert!(events.emit(EPOCH, pause_fact()));
        assert!(events.emit(
            EPOCH,
            SessionFact::SessionResumed {
                pause_id: PAUSE_ID,
                resume_observation: None,
            }
        ));

        // Simulate a slow reader holding the ring lock during two Owner emits.
        let held_lock = reader.0.as_ref().unwrap().ring.lock().unwrap();
        assert!(!events.emit(EPOCH, SessionFact::AuthorityRevoked { epoch: EPOCH }));
        assert!(!events.emit(EPOCH, SessionFact::AuthorityRevoked { epoch: EPOCH }));
        drop(held_lock);

        // Trailing loss is visible immediately without any further emit!
        let trailing = reader.read_after(2);
        assert_eq!(trailing.len(), 1);
        assert_eq!(
            trailing[0].fact,
            SessionFact::Gap(GapFact {
                first_missing: 3,
                last_missing: 4,
            })
        );
        assert_eq!(trailing[0].stamp.sequence, 4);

        // PauseBracket was cleared on loss so a later observation is NOT mis-tagged.
        assert!(events.emit(
            EPOCH,
            SessionFact::ObservationPublished {
                observation: obs(101),
                after_resume_of: Some(PAUSE_ID),
            }
        ));
        let next = reader.read_after(4);
        assert_eq!(
            next[0].fact,
            SessionFact::ObservationPublished {
                observation: obs(101),
                after_resume_of: None,
            }
        );
    }

    #[test]
    fn protected_input_and_sensitive_fact_suppression_invariants() {
        let mut events = enabled();
        let step = StepRef {
            origin: origin(),
            proposal_id: 1,
            step_index: 0,
        };

        // Direct Gap injection is always refused.
        assert!(
            !SessionFact::Gap(GapFact {
                first_missing: 1,
                last_missing: 1,
            })
            .permitted(false)
        );

        // Decorated overlay views are suppressed; clean views are permitted.
        assert!(
            !SessionFact::ViewDelivered {
                view_id: 1,
                source: obs(10),
                view: FrameViewKind::Decorated,
            }
            .permitted(false)
        );
        assert!(
            SessionFact::ViewDelivered {
                view_id: 1,
                source: obs(10),
                view: FrameViewKind::Clean,
            }
            .permitted(false)
        );

        // ProtectedEntry policy denial & ProtectedTarget actuation refusal are suppressed even when protected=false.
        assert!(
            !SessionFact::PolicyEvaluated {
                step: step.clone(),
                decision: BoundaryDecision::Deny(PolicyDenyReason::ProtectedEntry),
                policy_revision: 1,
            }
            .permitted(false)
        );
        assert!(
            !SessionFact::ActuationSettled {
                step: step.clone(),
                dispatch: DispatchDisposition::NotDispatched,
                adapter_received: None,
                held_inputs: HeldInputCounts::default(),
                evidence: EvidenceRefs::default(),
                reason: Some(StrikeErrorCode::ProtectedTarget),
            }
            .permitted(false)
        );

        // Evidence carrying EntryState::Protected is suppressed even when protected=false.
        let protected_ev = EvidenceRefs {
            entry: Some(EntryEvidenceRef {
                sampled_mono_us: 42,
                source: EntrySource::Uia,
                state: EntryState::Protected,
                reason: None,
            }),
            ..Default::default()
        };
        assert!(
            !SessionFact::ActionProposed {
                step: step.clone(),
                effect: ActionEffect::DesktopInput,
                evidence: protected_ev,
            }
            .permitted(false)
        );

        // While protected=true, observations/actions are suppressed, but lifecycle facts still emit.
        events.set_protected_input(true);
        assert!(!events.emit(
            EPOCH,
            SessionFact::ObservationPublished {
                observation: obs(101),
                after_resume_of: None,
            }
        ));
        assert!(events.emit(EPOCH, SessionFact::AuthorityRevoked { epoch: EPOCH }));
        assert_eq!(events.reader().read_after(0).len(), 1);
    }

    #[test]
    fn pause_bracket_tags_only_first_eligible_post_resume_capture_and_clears_on_supersede() {
        let mut events = enabled();
        assert!(events.emit(EPOCH, pause_fact()));
        assert!(events.emit(
            EPOCH,
            SessionFact::SessionResumed {
                pause_id: PAUSE_ID,
                resume_observation: None,
            }
        ));
        // Duplicate resume is rejected.
        assert!(!events.emit(
            EPOCH,
            SessionFact::SessionResumed {
                pause_id: PAUSE_ID,
                resume_observation: None,
            }
        ));

        // Observation <= prior (100) is NOT tagged.
        assert!(events.emit(
            EPOCH,
            SessionFact::ObservationPublished {
                observation: obs(100),
                after_resume_of: None,
            }
        ));
        // First observation > prior (101) IS tagged with PAUSE_ID.
        assert!(events.emit(
            EPOCH,
            SessionFact::ObservationPublished {
                observation: obs(101),
                after_resume_of: None,
            }
        ));
        // Subsequent observation (102) is NOT tagged.
        assert!(events.emit(
            EPOCH,
            SessionFact::ObservationPublished {
                observation: obs(102),
                after_resume_of: None,
            }
        ));

        let batch = events.reader().read_after(0);
        assert_eq!(
            batch[2].fact,
            SessionFact::ObservationPublished {
                observation: obs(100),
                after_resume_of: None,
            }
        );
        assert_eq!(
            batch[3].fact,
            SessionFact::ObservationPublished {
                observation: obs(101),
                after_resume_of: Some(PAUSE_ID),
            }
        );
        assert_eq!(
            batch[4].fact,
            SessionFact::ObservationPublished {
                observation: obs(102),
                after_resume_of: None,
            }
        );

        // Supersession or epoch change clears an open PauseBracket.
        assert!(events.emit(EPOCH, pause_fact()));
        assert!(events.emit(
            EPOCH,
            SessionFact::Intervention {
                kind: InterventionKind::Superseded {
                    reason: SupersessionReason::CommittedRedirect,
                    retired_origin: origin(),
                },
                interrupted_origin: None,
                prior_observation: None,
            }
        ));
        assert!(events.active_pause().is_none());
    }

    #[test]
    fn json_serialization_preserves_u64_max_as_decimal_strings() {
        let ev = SessionEvent {
            stamp: EventStamp {
                schema: SESSION_EVENT_SCHEMA,
                instance_id: InstanceId([
                    0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x10, 0x32, 0x54, 0x76, 0x98,
                    0xba, 0xdc, 0xfe,
                ]),
                sequence: u64::MAX,
                mono_us: 99,
            },
            session_id: "sess-1".into(),
            fact: SessionFact::ObservationPublished {
                observation: ObservationRef::new(3, u64::MAX).unwrap(),
                after_resume_of: Some(PauseId(13)),
            },
        };
        let encoded = json_codec::to_canonical_json_string(&ev).unwrap();
        assert!(encoded.contains("\"18446744073709551615\""));
        assert!(encoded.contains("\"01234567-89ab-cdef-1032-547698badcfe\""));
        let decoded: SessionEvent = json_codec::from_json_str(&encoded).unwrap();
        assert_eq!(decoded, ev);
    }

    #[test]
    fn foreign_session_origin_rejected_and_epoch_change_clears_pause_bracket() {
        let mut events = enabled();
        let foreign = ProposalOrigin {
            session_id: "other-session".into(),
            epoch: EPOCH,
            generation_id: 1,
            turn_id: 1,
        };
        assert!(!events.emit(
            EPOCH,
            SessionFact::TurnOpened {
                origin: foreign,
                binding: SurfaceBindingRef {
                    surface_id: 1,
                    binding_generation: 1,
                },
            }
        ));
        assert!(events.reader().read_after(0).is_empty());

        // Epoch change invalidates an open pause bracket so later resume is refused.
        assert!(events.emit(EPOCH, pause_fact()));
        assert!(events.active_pause().is_some());
        let next_epoch = EPOCH.next();
        assert!(!events.emit(
            next_epoch,
            SessionFact::SessionResumed {
                pause_id: PAUSE_ID,
                resume_observation: None,
            }
        ));
        assert!(events.emit(
            next_epoch,
            SessionFact::AuthorityRevoked { epoch: next_epoch }
        ));
        assert!(events.active_pause().is_none());
    }
}
