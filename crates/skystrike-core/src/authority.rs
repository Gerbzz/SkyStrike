//! Revocable execution authority epochs, foreground grant leases, typed step
//! provenance/evidence slots, dispatch dispositions, and algebraic `StrikeError`.
//!
//! Pure-Rust control-plane primitives with zero `unsafe` and zero external runtime
//! dependencies beyond `serde` and `thiserror`.

use std::fmt;
use std::num::NonZeroU64;
use std::str::FromStr;
use std::time::{Duration, Instant};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

/// Serializes 64-bit identifiers as exact decimal strings in human-readable formats
/// (JSON, YAML) to avoid IEEE-754 precision loss, and as native integers in binary
/// formats (`postcard`, MessagePack).
pub mod serde_decimal {
    use super::*;
    use serde::de::Error as _;

    pub fn serialize<T, S>(value: &T, serializer: S) -> Result<S::Ok, S::Error>
    where
        T: fmt::Display + Serialize,
        S: Serializer,
    {
        if serializer.is_human_readable() {
            serializer.collect_str(value)
        } else {
            value.serialize(serializer)
        }
    }

    pub fn deserialize<'de, T, D>(deserializer: D) -> Result<T, D::Error>
    where
        T: FromStr + Deserialize<'de>,
        T::Err: fmt::Display,
        D: Deserializer<'de>,
    {
        if deserializer.is_human_readable() {
            let text = String::deserialize(deserializer)?;
            text.parse::<T>().map_err(D::Error::custom)
        } else {
            T::deserialize(deserializer)
        }
    }

    /// Optional variant of [`serde_decimal`] for `Option<u64>`.
    pub mod optional {
        use super::*;

        pub fn serialize<S>(value: &Option<u64>, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: Serializer,
        {
            if serializer.is_human_readable() {
                match value {
                    Some(v) => serializer.serialize_some(&v.to_string()),
                    None => serializer.serialize_none(),
                }
            } else {
                value.serialize(serializer)
            }
        }

        pub fn deserialize<'de, D>(deserializer: D) -> Result<Option<u64>, D::Error>
        where
            D: Deserializer<'de>,
        {
            if deserializer.is_human_readable() {
                Option::<String>::deserialize(deserializer)?
                    .map(|text| text.parse::<u64>().map_err(D::Error::custom))
                    .transpose()
            } else {
                Option::<u64>::deserialize(deserializer)
            }
        }
    }
}

/// Decimal-string wire representation for [`ExecutionEpoch`] in human-readable formats.
pub mod epoch_decimal {
    use super::*;
    use serde::de::Error as _;

    pub fn serialize<S>(value: &ExecutionEpoch, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if serializer.is_human_readable() {
            serializer.collect_str(&value.0)
        } else {
            value.0.serialize(serializer)
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<ExecutionEpoch, D::Error>
    where
        D: Deserializer<'de>,
    {
        if deserializer.is_human_readable() {
            let text = String::deserialize(deserializer)?;
            text.parse::<u64>()
                .map(ExecutionEpoch)
                .map_err(D::Error::custom)
        } else {
            u64::deserialize(deserializer).map(ExecutionEpoch)
        }
    }
}

/// Monotonically increasing epoch governing revocable execution authority.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct ExecutionEpoch(pub u64);

impl ExecutionEpoch {
    /// Initial authority epoch assigned to a fresh [`Authority`] arbiter.
    pub const INITIAL: Self = Self(1);

    /// Returns the raw numeric epoch value.
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Returns the next monotonic epoch (saturating at `u64::MAX`).
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

impl fmt::Display for ExecutionEpoch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Exclusive foreground controller surface holding an execution grant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrantOwner {
    Voice,
    Cli,
    Tui,
    Mcp,
}

impl GrantOwner {
    /// Returns the canonical snake_case identifier for this owner.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Voice => "voice",
            Self::Cli => "cli",
            Self::Tui => "tui",
            Self::Mcp => "mcp",
        }
    }
}

impl fmt::Display for GrantOwner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Monotonic identifier of an individual foreground grant acquisition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GrantId(#[serde(with = "serde_decimal")] pub u64);

impl fmt::Display for GrantId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "grant-{}", self.0)
    }
}

/// Active lease handle returned by [`Authority::acquire`] and [`Authority::renew`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrantLease {
    pub id: GrantId,
    pub owner: GrantOwner,
    pub epoch: ExecutionEpoch,
    pub expires_at: Option<Instant>,
}

impl GrantLease {
    /// Returns `true` when this lease has an expiration instant at or before `now`.
    pub fn is_expired_at(&self, now: Instant) -> bool {
        self.expires_at.is_some_and(|exp| now >= exp)
    }
}

/// Identifies a bound surface and its monotonic binding generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SurfaceBindingRef {
    #[serde(with = "serde_decimal")]
    pub surface_id: u64,
    #[serde(with = "serde_decimal")]
    pub binding_generation: u64,
}

/// Provenance stamped onto asynchronously proposed control steps or reviews.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProposalOrigin {
    pub session_id: String,
    #[serde(with = "epoch_decimal")]
    pub epoch: ExecutionEpoch,
    #[serde(with = "serde_decimal")]
    pub generation_id: u64,
    #[serde(with = "serde_decimal")]
    pub turn_id: u64,
}

/// Single authoritative arbiter of [`ExecutionEpoch`] and exclusive foreground [`GrantLease`]s.
#[derive(Debug)]
pub struct Authority {
    epoch: ExecutionEpoch,
    active: bool,
    next_id: u64,
    grant: Option<GrantLease>,
    binding: Option<SurfaceBindingRef>,
    committed: Option<ProposalOrigin>,
}

impl Default for Authority {
    fn default() -> Self {
        Self::new()
    }
}

impl Authority {
    /// Creates an active authority starting at [`ExecutionEpoch::INITIAL`].
    pub fn new() -> Self {
        Self {
            epoch: ExecutionEpoch::INITIAL,
            active: true,
            next_id: 1,
            grant: None,
            binding: None,
            committed: None,
        }
    }

    /// Returns the current monotonic [`ExecutionEpoch`].
    pub const fn epoch(&self) -> ExecutionEpoch {
        self.epoch
    }

    /// Returns `true` when execution authority is active (not revoked).
    pub const fn is_active(&self) -> bool {
        self.active
    }

    fn sweep_expired_or_stale(&mut self, now: Instant) {
        if let Some(grant) = self.grant
            && (!self.active || grant.epoch != self.epoch || grant.is_expired_at(now))
        {
            self.grant = None;
        }
    }

    /// Returns the current active grant owner at `now`, purging any expired lease.
    pub fn owner(&mut self, now: Instant) -> Option<GrantOwner> {
        self.sweep_expired_or_stale(now);
        self.grant.map(|g| g.owner)
    }

    /// Non-mutating read of the currently active owner at `now`.
    pub fn current_owner(&self, now: Instant) -> Option<GrantOwner> {
        self.active_lease(now).map(|g| g.owner)
    }

    /// Non-mutating snapshot of the currently valid lease at `now`.
    pub fn active_lease(&self, now: Instant) -> Option<GrantLease> {
        self.grant
            .filter(|g| self.active && g.epoch == self.epoch && !g.is_expired_at(now))
    }

    /// Acquires the exclusive foreground execution grant if unheld or expired.
    pub fn acquire(
        &mut self,
        owner: GrantOwner,
        ttl: Option<Duration>,
        now: Instant,
    ) -> Result<GrantLease, StrikeError> {
        if !self.active {
            return Err(StrikeError::AuthorityRevoked {
                current_epoch: self.epoch,
            });
        }
        if let Some(dur) = ttl
            && dur.is_zero()
        {
            return Err(StrikeError::InvalidRequest {
                reason: "grant lease TTL must be non-zero".into(),
            });
        }
        if let Some(holder) = self.owner(now) {
            return Err(StrikeError::GrantBusy {
                holder,
                current_epoch: self.epoch,
            });
        }
        let id = GrantId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        let expires_at = ttl.map(|dur| {
            now.checked_add(dur)
                .unwrap_or_else(|| now + Duration::from_secs(u32::MAX as u64))
        });
        let lease = GrantLease {
            id,
            owner,
            epoch: self.epoch,
            expires_at,
        };
        self.grant = Some(lease);
        Ok(lease)
    }

    /// Renews an active grant held by `id` in the current epoch.
    pub fn renew(
        &mut self,
        id: GrantId,
        ttl: Option<Duration>,
        now: Instant,
    ) -> Result<GrantLease, StrikeError> {
        if !self.active {
            return Err(StrikeError::AuthorityRevoked {
                current_epoch: self.epoch,
            });
        }
        if let Some(dur) = ttl
            && dur.is_zero()
        {
            return Err(StrikeError::InvalidRequest {
                reason: "grant renewal TTL must be non-zero".into(),
            });
        }
        self.sweep_expired_or_stale(now);
        let Some(mut lease) = self.grant.filter(|g| g.id == id) else {
            return Err(StrikeError::GrantExpired {
                grant_id: id,
                epoch: self.epoch,
            });
        };
        lease.expires_at = ttl.map(|dur| {
            now.checked_add(dur)
                .unwrap_or_else(|| now + Duration::from_secs(u32::MAX as u64))
        });
        self.grant = Some(lease);
        Ok(lease)
    }

    /// Verifies that `lease` still represents the active, unexpired grant in the current epoch.
    pub fn verify_lease(&self, lease: &GrantLease, now: Instant) -> Result<(), StrikeError> {
        if !self.active || lease.epoch != self.epoch {
            return Err(StrikeError::AuthorityRevoked {
                current_epoch: self.epoch,
            });
        }
        match self.active_lease(now) {
            Some(current) if current.id == lease.id && current.owner == lease.owner => Ok(()),
            _ => Err(StrikeError::GrantExpired {
                grant_id: lease.id,
                epoch: self.epoch,
            }),
        }
    }

    /// Releases the currently held grant if its [`GrantId`] matches `id`.
    pub fn release(&mut self, id: GrantId) -> bool {
        if self.grant.is_some_and(|g| g.id == id) {
            self.grant = None;
            true
        } else {
            false
        }
    }

    /// Binds this authority to a surface reference, retiring any prior committed proposal.
    pub fn bind(&mut self, binding: SurfaceBindingRef) {
        self.binding = Some(binding);
        self.committed = None;
    }

    /// Returns `true` when this authority is bound to `binding`.
    pub fn bound_to(&self, binding: SurfaceBindingRef) -> bool {
        self.binding == Some(binding)
    }

    /// Commits a proposal origin for the current active epoch.
    pub fn commit(&mut self, origin: ProposalOrigin) -> Result<(), StrikeError> {
        if !self.active || origin.epoch != self.epoch {
            return Err(StrikeError::AuthorityRevoked {
                current_epoch: self.epoch,
            });
        }
        if origin.turn_id == 0 || origin.session_id.trim().is_empty() {
            return Err(StrikeError::InvalidRequest {
                reason: "proposal origin requires non-empty session_id and non-zero turn_id".into(),
            });
        }
        self.committed = Some(origin);
        Ok(())
    }

    /// Retires the currently committed proposal origin without bumping the epoch.
    pub fn retire(&mut self) {
        self.committed = None;
    }

    /// Checks whether an asynchronous proposal remains authorized under current authority.
    pub fn permits(&self, origin: &ProposalOrigin) -> bool {
        self.active
            && origin.epoch == self.epoch
            && origin.turn_id != 0
            && (self.binding.is_none() || self.committed.as_ref() == Some(origin))
    }

    /// Immediately revokes execution authority: bumps [`ExecutionEpoch`], clears active
    /// status, drops any held [`GrantLease`], and retires committed proposals.
    pub fn revoke(&mut self) -> ExecutionEpoch {
        self.epoch = self.epoch.next();
        self.active = false;
        self.grant = None;
        self.committed = None;
        self.epoch
    }

    /// Re-enables execution authority on explicit operator reactivation without restoring
    /// prior grants or previously retired proposals.
    pub fn reactivate(&mut self) -> ExecutionEpoch {
        self.active = true;
        self.epoch
    }
}

/// Identifies a captured frame published on a specific surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ObservationRef {
    #[serde(with = "serde_decimal")]
    pub surface_id: u64,
    #[serde(with = "serde_decimal")]
    pub observation_id: NonZeroU64,
}

impl ObservationRef {
    /// Constructs an [`ObservationRef`] when `observation_id` is non-zero.
    pub fn new(surface_id: u64, observation_id: u64) -> Option<Self> {
        NonZeroU64::new(observation_id).map(|id| Self {
            surface_id,
            observation_id: id,
        })
    }
}

/// Platform accessibility probe source used for sensitive text-entry classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntrySource {
    Uia,
    Ax,
    AtSpi,
    Heuristic,
}

/// Classification of whether the focused input control is a protected/password field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryState {
    Clear,
    Protected,
    UnknownFocus,
    Unavailable,
}

/// Reason explaining why an [`EntryState`] could not be conclusively verified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryReason {
    Unsupported,
    NoValue,
    AccessDenied,
    Timeout,
}

/// Timestamped sensitive-entry probe sample attached to [`EvidenceRefs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EntryEvidenceRef {
    #[serde(with = "serde_decimal")]
    pub sampled_mono_us: u64,
    pub source: EntrySource,
    pub state: EntryState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<EntryReason>,
}

/// Exact execution lineage for one proposed or executed control step.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StepRef {
    pub origin: ProposalOrigin,
    #[serde(with = "serde_decimal")]
    pub proposal_id: u64,
    pub step_index: u8,
}

/// Six-slot observation and entry-probe evidence chain across a step lifecycle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EvidenceRefs {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proposed_from: Option<ObservationRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reviewed: Option<ObservationRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rechecked: Option<ObservationRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispatched_against: Option<ObservationRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_after: Option<ObservationRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry: Option<EntryEvidenceRef>,
}

impl EvidenceRefs {
    /// Returns `true` when the entry probe slot marks a protected/password field.
    pub const fn is_protected(&self) -> bool {
        matches!(
            self.entry,
            Some(EntryEvidenceRef {
                state: EntryState::Protected,
                ..
            })
        )
    }

    /// Returns the most recent populated observation slot along the step lifecycle.
    pub const fn latest_observation(&self) -> Option<ObservationRef> {
        if self.observed_after.is_some() {
            self.observed_after
        } else if self.dispatched_against.is_some() {
            self.dispatched_against
        } else if self.rechecked.is_some() {
            self.rechecked
        } else if self.reviewed.is_some() {
            self.reviewed
        } else {
            self.proposed_from
        }
    }

    /// Counts how many of the 6 evidence slots are currently populated.
    pub const fn populated_slots(&self) -> usize {
        (self.proposed_from.is_some() as usize)
            + (self.reviewed.is_some() as usize)
            + (self.rechecked.is_some() as usize)
            + (self.dispatched_against.is_some() as usize)
            + (self.observed_after.is_some() as usize)
            + (self.entry.is_some() as usize)
    }
}

/// Truthful dispatch disposition separating non-execution from partial or uncertain actuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DispatchDisposition {
    /// Refused, cancelled, or aborted strictly before any native actuation began.
    NotDispatched,
    /// Precondition or idempotent check established the target state was already met.
    AlreadySatisfied,
    /// Native actuation sequence was handed off cleanly to the OS/controller.
    Dispatched,
    /// Actuation began and emitted a subset of events before aborting or failing.
    Partial,
    /// Actuation may or may not have reached the target (timeout, crash, or lost receipt).
    Uncertain,
}

impl DispatchDisposition {
    /// Returns `true` when external target state may have been mutated.
    pub const fn may_have_mutated(self) -> bool {
        matches!(self, Self::Dispatched | Self::Partial | Self::Uncertain)
    }

    /// Returns `true` when a fresh post-action observation is required before proceeding.
    pub const fn requires_reconciliation(self) -> bool {
        matches!(self, Self::Partial | Self::Uncertain)
    }
}

/// Outcome of independent post-action verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationDisposition {
    NotRequested,
    Confirmed,
    Contradicted,
    Uncertain,
    Unavailable,
}

/// Monotonic identifier of an operator or safety pause bracket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PauseId(#[serde(with = "serde_decimal")] pub u64);

/// Source that triggered a session pause or physical takeover intervention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterventionOrigin {
    PhysicalTakeover,
    ExternalInjected,
    Operator,
    Companion,
    MonitorLost,
    ExternalOperator {
        binding: SurfaceBindingRef,
        #[serde(with = "serde_decimal")]
        report_id: u64,
    },
}

/// Cause for retiring an in-flight proposal origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupersessionReason {
    CommittedRedirect,
    SceneInvalidated,
}

/// Structural intervention record emitted into session event streams.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterventionKind {
    Paused {
        pause_id: PauseId,
        origin: InterventionOrigin,
    },
    Superseded {
        reason: SupersessionReason,
        retired_origin: ProposalOrigin,
    },
}

/// Normative retry classification for algebraic control-plane errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Retryability {
    /// Deterministic failure; repeating the identical request will not succeed.
    NonRetryable,
    /// Transient capacity or availability condition; safe to retry with backoff.
    Retryable,
    /// Retry only after reconciling target state, checking side-effects, or refreshing revisions.
    Conditional,
}

impl Retryability {
    /// Returns `true` only when blind automated retry with backoff is safe.
    pub const fn is_safe_auto_retry(self) -> bool {
        matches!(self, Self::Retryable)
    }
}

/// Exhaustive closed machine-readable error code catalog for SkyStrike control-plane operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrikeErrorCode {
    InvalidRequest,
    InvalidTarget,
    ValidationFailed,
    UnsupportedCapability,
    AuthorityRevoked,
    GrantNotHeld,
    PolicyRefused,
    ProtectedTarget,
    NotFound,
    AlreadyExists,
    StateStale,
    RevisionConflict,
    IdempotencyConflict,
    OwnerLost,
    ResourceConflict,
    InvalidTransition,
    OutcomeUnknown,
    ResourceExpired,
    BudgetExceeded,
    QueueFull,
    RateLimited,
    ResourceBusy,
    ServiceUnavailable,
    Cancelled,
    DeadlineExceeded,
    StorageCorrupt,
    StorageIo,
    Internal,
}

impl StrikeErrorCode {
    /// Normative retryability contract for every error code.
    pub const fn retryability(&self) -> Retryability {
        match self {
            Self::QueueFull | Self::RateLimited | Self::ResourceBusy | Self::ServiceUnavailable => {
                Retryability::Retryable
            }

            Self::RevisionConflict
            | Self::OwnerLost
            | Self::ResourceConflict
            | Self::OutcomeUnknown
            | Self::Cancelled
            | Self::DeadlineExceeded
            | Self::StorageIo
            | Self::Internal => Retryability::Conditional,

            Self::InvalidRequest
            | Self::InvalidTarget
            | Self::ValidationFailed
            | Self::UnsupportedCapability
            | Self::AuthorityRevoked
            | Self::GrantNotHeld
            | Self::PolicyRefused
            | Self::ProtectedTarget
            | Self::NotFound
            | Self::AlreadyExists
            | Self::StateStale
            | Self::IdempotencyConflict
            | Self::InvalidTransition
            | Self::ResourceExpired
            | Self::BudgetExceeded
            | Self::StorageCorrupt => Retryability::NonRetryable,
        }
    }

    /// Maps this error code to its normative HTTP-equivalent status code.
    pub const fn http_status(&self) -> u16 {
        match self {
            Self::InvalidRequest | Self::InvalidTarget => 400,
            Self::GrantNotHeld | Self::PolicyRefused | Self::ProtectedTarget => 403,
            Self::NotFound => 404,
            Self::AuthorityRevoked
            | Self::AlreadyExists
            | Self::StateStale
            | Self::RevisionConflict
            | Self::IdempotencyConflict
            | Self::OwnerLost
            | Self::ResourceConflict
            | Self::InvalidTransition
            | Self::OutcomeUnknown => 409,
            Self::ResourceExpired => 410,
            Self::BudgetExceeded => 413,
            Self::ValidationFailed | Self::UnsupportedCapability => 422,
            Self::QueueFull | Self::RateLimited | Self::ResourceBusy => 429,
            Self::Cancelled => 499,
            Self::StorageCorrupt | Self::Internal => 500,
            Self::ServiceUnavailable | Self::StorageIo => 503,
            Self::DeadlineExceeded => 504,
        }
    }

    /// Returns the canonical snake_case wire label for this error code.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::InvalidRequest => "invalid_request",
            Self::InvalidTarget => "invalid_target",
            Self::ValidationFailed => "validation_failed",
            Self::UnsupportedCapability => "unsupported_capability",
            Self::AuthorityRevoked => "authority_revoked",
            Self::GrantNotHeld => "grant_not_held",
            Self::PolicyRefused => "policy_refused",
            Self::ProtectedTarget => "protected_target",
            Self::NotFound => "not_found",
            Self::AlreadyExists => "already_exists",
            Self::StateStale => "state_stale",
            Self::RevisionConflict => "revision_conflict",
            Self::IdempotencyConflict => "idempotency_conflict",
            Self::OwnerLost => "owner_lost",
            Self::ResourceConflict => "resource_conflict",
            Self::InvalidTransition => "invalid_transition",
            Self::OutcomeUnknown => "outcome_unknown",
            Self::ResourceExpired => "resource_expired",
            Self::BudgetExceeded => "budget_exceeded",
            Self::QueueFull => "queue_full",
            Self::RateLimited => "rate_limited",
            Self::ResourceBusy => "resource_busy",
            Self::ServiceUnavailable => "service_unavailable",
            Self::Cancelled => "cancelled",
            Self::DeadlineExceeded => "deadline_exceeded",
            Self::StorageCorrupt => "storage_corrupt",
            Self::StorageIo => "storage_io",
            Self::Internal => "internal",
        }
    }
}

impl fmt::Display for StrikeErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Algebraic, strongly typed control-plane error replacing ad-hoc error strings.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
#[serde(tag = "error", rename_all = "snake_case")]
pub enum StrikeError {
    #[error("invalid request: {reason}")]
    InvalidRequest { reason: String },

    #[error("invalid target ({target_kind}): {reason}")]
    InvalidTarget { target_kind: String, reason: String },

    #[error("validation failed on '{field}': {reason}")]
    ValidationFailed { field: String, reason: String },

    #[error("unsupported capability: {capability}")]
    UnsupportedCapability { capability: String },

    #[error("execution authority revoked at epoch {current_epoch}")]
    AuthorityRevoked {
        #[serde(with = "epoch_decimal")]
        current_epoch: ExecutionEpoch,
    },

    #[error("foreground grant busy (held by {holder} at epoch {current_epoch})")]
    GrantBusy {
        holder: GrantOwner,
        #[serde(with = "epoch_decimal")]
        current_epoch: ExecutionEpoch,
    },

    #[error("grant {grant_id} is no longer valid at epoch {epoch}")]
    GrantExpired {
        grant_id: GrantId,
        #[serde(with = "epoch_decimal")]
        epoch: ExecutionEpoch,
    },

    #[error("policy refused ({category}): {reason}")]
    PolicyRefused { category: String, reason: String },

    #[error("protected target blocked: {target_class}")]
    ProtectedTarget { target_class: String },

    #[error("{entity} '{id}' not found")]
    NotFound { entity: String, id: String },

    #[error("{entity} '{id}' already exists")]
    AlreadyExists { entity: String, id: String },

    #[error(
        "stale state on '{resource}': expected epoch {expected_epoch}, current {current_epoch}"
    )]
    StateStale {
        resource: String,
        #[serde(with = "serde_decimal")]
        expected_epoch: u64,
        #[serde(with = "serde_decimal")]
        current_epoch: u64,
    },

    #[error(
        "revision conflict on {entity} '{id}': expected {expected_revision}, actual {actual_revision}"
    )]
    RevisionConflict {
        entity: String,
        id: String,
        #[serde(with = "serde_decimal")]
        expected_revision: u64,
        #[serde(with = "serde_decimal")]
        actual_revision: u64,
    },

    #[error("idempotency conflict on '{key}': stored hash {stored_hash} != {provided_hash}")]
    IdempotencyConflict {
        key: String,
        stored_hash: String,
        provided_hash: String,
    },

    #[error("owner lost for idempotency key '{key}' (reservation '{reservation_id}')")]
    OwnerLost { key: String, reservation_id: String },

    #[error("resource conflict ({reason}) on {resources:?}")]
    ResourceConflict {
        resources: Vec<String>,
        reason: String,
    },

    #[error("invalid {entity} transition from '{from}' to '{to}'")]
    InvalidTransition {
        entity: String,
        from: String,
        to: String,
    },

    #[error("outcome unknown for '{id}': {reason}")]
    OutcomeUnknown { id: String, reason: String },

    #[error("resource '{id}' expired")]
    ResourceExpired { id: String },

    #[error("budget exceeded for {metric}: requested {requested}, limit {limit}")]
    BudgetExceeded {
        metric: String,
        #[serde(with = "serde_decimal")]
        requested: u64,
        #[serde(with = "serde_decimal")]
        limit: u64,
    },

    #[error("queue full for {scope} (limit {limit})")]
    QueueFull { scope: String, limit: usize },

    #[error("rate limited; retry after {retry_after_ms} ms")]
    RateLimited {
        #[serde(with = "serde_decimal")]
        retry_after_ms: u64,
    },

    #[error("resource '{resource}' is busy")]
    ResourceBusy {
        resource: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        holder: Option<String>,
    },

    #[error("service '{service}' unavailable: {reason}")]
    ServiceUnavailable { service: String, reason: String },

    #[error("operation '{id}' cancelled: {reason}")]
    Cancelled { id: String, reason: String },

    #[error("deadline exceeded ({elapsed_ms} ms >= {deadline_ms} ms)")]
    DeadlineExceeded {
        #[serde(with = "serde_decimal")]
        elapsed_ms: u64,
        #[serde(with = "serde_decimal")]
        deadline_ms: u64,
    },

    #[error("corrupt storage at '{path}': {detail}")]
    StorageCorrupt { path: String, detail: String },

    #[error("storage I/O failure during {operation}: {detail}")]
    StorageIo { operation: String, detail: String },

    #[error("internal control-plane error: {detail}")]
    Internal { detail: String },
}

impl StrikeError {
    /// Returns the closed machine-readable [`StrikeErrorCode`] for this error.
    pub const fn code(&self) -> StrikeErrorCode {
        match self {
            Self::InvalidRequest { .. } => StrikeErrorCode::InvalidRequest,
            Self::InvalidTarget { .. } => StrikeErrorCode::InvalidTarget,
            Self::ValidationFailed { .. } => StrikeErrorCode::ValidationFailed,
            Self::UnsupportedCapability { .. } => StrikeErrorCode::UnsupportedCapability,
            Self::AuthorityRevoked { .. } => StrikeErrorCode::AuthorityRevoked,
            Self::GrantBusy { .. } => StrikeErrorCode::ResourceBusy,
            Self::GrantExpired { .. } => StrikeErrorCode::GrantNotHeld,
            Self::PolicyRefused { .. } => StrikeErrorCode::PolicyRefused,
            Self::ProtectedTarget { .. } => StrikeErrorCode::ProtectedTarget,
            Self::NotFound { .. } => StrikeErrorCode::NotFound,
            Self::AlreadyExists { .. } => StrikeErrorCode::AlreadyExists,
            Self::StateStale { .. } => StrikeErrorCode::StateStale,
            Self::RevisionConflict { .. } => StrikeErrorCode::RevisionConflict,
            Self::IdempotencyConflict { .. } => StrikeErrorCode::IdempotencyConflict,
            Self::OwnerLost { .. } => StrikeErrorCode::OwnerLost,
            Self::ResourceConflict { .. } => StrikeErrorCode::ResourceConflict,
            Self::InvalidTransition { .. } => StrikeErrorCode::InvalidTransition,
            Self::OutcomeUnknown { .. } => StrikeErrorCode::OutcomeUnknown,
            Self::ResourceExpired { .. } => StrikeErrorCode::ResourceExpired,
            Self::BudgetExceeded { .. } => StrikeErrorCode::BudgetExceeded,
            Self::QueueFull { .. } => StrikeErrorCode::QueueFull,
            Self::RateLimited { .. } => StrikeErrorCode::RateLimited,
            Self::ResourceBusy { .. } => StrikeErrorCode::ResourceBusy,
            Self::ServiceUnavailable { .. } => StrikeErrorCode::ServiceUnavailable,
            Self::Cancelled { .. } => StrikeErrorCode::Cancelled,
            Self::DeadlineExceeded { .. } => StrikeErrorCode::DeadlineExceeded,
            Self::StorageCorrupt { .. } => StrikeErrorCode::StorageCorrupt,
            Self::StorageIo { .. } => StrikeErrorCode::StorageIo,
            Self::Internal { .. } => StrikeErrorCode::Internal,
        }
    }

    /// Compile-time evaluable retryability classification derived from [`Self::code`].
    pub const fn retryability(&self) -> Retryability {
        self.code().retryability()
    }

    /// HTTP-equivalent status code derived from [`Self::code`].
    pub const fn http_status(&self) -> u16 {
        self.code().http_status()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authority_grant_acquire_renew_expire_and_release() {
        let mut auth = Authority::new();
        assert_eq!(auth.epoch(), ExecutionEpoch(1));
        assert!(auth.is_active());

        let t0 = Instant::now();
        let lease = auth
            .acquire(GrantOwner::Voice, Some(Duration::from_secs(5)), t0)
            .expect("first acquire must succeed");
        assert_eq!(lease.owner, GrantOwner::Voice);
        assert_eq!(lease.epoch, ExecutionEpoch(1));
        assert_eq!(auth.current_owner(t0), Some(GrantOwner::Voice));
        assert!(auth.verify_lease(&lease, t0).is_ok());

        // Competing owner fails with retryable GrantBusy.
        let busy = auth
            .acquire(GrantOwner::Mcp, None, t0 + Duration::from_secs(1))
            .expect_err("second owner must be rejected while active");
        assert_eq!(busy.code(), StrikeErrorCode::ResourceBusy);
        assert_eq!(busy.retryability(), Retryability::Retryable);

        // Renew extends lease.
        let renewed = auth
            .renew(
                lease.id,
                Some(Duration::from_secs(10)),
                t0 + Duration::from_secs(4),
            )
            .expect("renewal before expiry succeeds");
        assert_eq!(renewed.id, lease.id);
        assert!(
            auth.verify_lease(&renewed, t0 + Duration::from_secs(13))
                .is_ok()
        );

        // After expiry, a new owner can acquire immediately.
        let t_expired = t0 + Duration::from_secs(15);
        assert!(auth.verify_lease(&renewed, t_expired).is_err());
        let mcp = auth
            .acquire(GrantOwner::Mcp, None, t_expired)
            .expect("expired grant can be taken over");
        assert_eq!(mcp.owner, GrantOwner::Mcp);
        assert_ne!(mcp.id, lease.id);

        // Wrong grant id cannot release active lease; matching id can.
        assert!(!auth.release(lease.id));
        assert!(auth.release(mcp.id));
        assert_eq!(auth.owner(t_expired), None);
    }

    #[test]
    fn authority_revoke_bumps_epoch_drops_grant_and_invalidates_proposals() {
        let mut auth = Authority::new();
        let t0 = Instant::now();
        let binding = SurfaceBindingRef {
            surface_id: 7,
            binding_generation: 2,
        };
        auth.bind(binding);
        assert!(auth.bound_to(binding));

        let lease = auth.acquire(GrantOwner::Cli, None, t0).unwrap();
        let origin = ProposalOrigin {
            session_id: "sess-1".into(),
            epoch: auth.epoch(),
            generation_id: 1,
            turn_id: 3,
        };
        auth.commit(origin.clone()).unwrap();
        assert!(auth.permits(&origin));

        // Uncommitted origin is refused when surface-bound.
        let other = ProposalOrigin {
            turn_id: 4,
            ..origin.clone()
        };
        assert!(!auth.permits(&other));

        // Revocation bumps epoch, drops grant, retires proposal, blocks new acquires.
        let new_epoch = auth.revoke();
        assert_eq!(new_epoch, ExecutionEpoch(2));
        assert!(!auth.is_active());
        assert_eq!(auth.owner(t0), None);
        assert!(!auth.permits(&origin));
        assert_eq!(
            auth.verify_lease(&lease, t0).unwrap_err().code(),
            StrikeErrorCode::AuthorityRevoked
        );
        assert_eq!(
            auth.acquire(GrantOwner::Tui, None, t0).unwrap_err().code(),
            StrikeErrorCode::AuthorityRevoked
        );

        // Reactivation restores active flag at new epoch without restoring old grant/proposal.
        assert_eq!(auth.reactivate(), ExecutionEpoch(2));
        assert!(auth.is_active());
        assert_eq!(auth.owner(t0), None);
        assert!(!auth.permits(&origin));
        let fresh = auth.acquire(GrantOwner::Tui, None, t0).unwrap();
        assert_eq!(fresh.epoch, ExecutionEpoch(2));
    }

    #[test]
    fn evidence_refs_six_slots_and_dispatch_disposition_invariants() {
        let obs1 = ObservationRef::new(1, 10).unwrap();
        let obs2 = ObservationRef::new(1, 11).unwrap();
        let obs3 = ObservationRef::new(1, 12).unwrap();
        assert!(ObservationRef::new(1, 0).is_none());

        let mut ev = EvidenceRefs {
            proposed_from: Some(obs1),
            reviewed: Some(obs1),
            rechecked: Some(obs2),
            dispatched_against: Some(obs2),
            observed_after: None,
            entry: Some(EntryEvidenceRef {
                sampled_mono_us: 9001,
                source: EntrySource::Uia,
                state: EntryState::Clear,
                reason: None,
            }),
        };
        assert_eq!(ev.populated_slots(), 5);
        assert_eq!(ev.latest_observation(), Some(obs2));
        assert!(!ev.is_protected());

        ev.observed_after = Some(obs3);
        ev.entry.as_mut().unwrap().state = EntryState::Protected;
        assert_eq!(ev.populated_slots(), 6);
        assert_eq!(ev.latest_observation(), Some(obs3));
        assert!(ev.is_protected());

        assert!(!DispatchDisposition::NotDispatched.may_have_mutated());
        assert!(!DispatchDisposition::AlreadySatisfied.may_have_mutated());
        assert!(DispatchDisposition::Dispatched.may_have_mutated());
        assert!(DispatchDisposition::Partial.may_have_mutated());
        assert!(DispatchDisposition::Uncertain.may_have_mutated());

        assert!(!DispatchDisposition::Dispatched.requires_reconciliation());
        assert!(DispatchDisposition::Partial.requires_reconciliation());
        assert!(DispatchDisposition::Uncertain.requires_reconciliation());
    }

    #[test]
    fn strike_error_const_retryability_and_codes() {
        const BUSY_RETRY: Retryability = StrikeErrorCode::ResourceBusy.retryability();
        const STALE_RETRY: Retryability = StrikeErrorCode::StateStale.retryability();
        const CAS_RETRY: Retryability = StrikeErrorCode::RevisionConflict.retryability();
        assert_eq!(BUSY_RETRY, Retryability::Retryable);
        assert!(BUSY_RETRY.is_safe_auto_retry());
        assert_eq!(STALE_RETRY, Retryability::NonRetryable);
        assert!(!STALE_RETRY.is_safe_auto_retry());
        assert_eq!(CAS_RETRY, Retryability::Conditional);
        assert!(!CAS_RETRY.is_safe_auto_retry());

        const ERR_STALE: StrikeError = StrikeError::AuthorityRevoked {
            current_epoch: ExecutionEpoch(9),
        };
        const ERR_RETRY: Retryability = ERR_STALE.retryability();
        assert_eq!(ERR_RETRY, Retryability::NonRetryable);
        assert_eq!(ERR_STALE.http_status(), 409);

        let err_busy = StrikeError::GrantBusy {
            holder: GrantOwner::Voice,
            current_epoch: ExecutionEpoch(1),
        };
        assert_eq!(err_busy.code(), StrikeErrorCode::ResourceBusy);
        assert_eq!(err_busy.retryability(), Retryability::Retryable);
        assert_eq!(err_busy.http_status(), 429);

        let err_deadline = StrikeError::DeadlineExceeded {
            elapsed_ms: 500,
            deadline_ms: 500,
        };
        assert_eq!(err_deadline.retryability(), Retryability::Conditional);
        assert_eq!(err_deadline.http_status(), 504);
    }

    #[test]
    fn zero_ttl_acquire_and_renew_rejected() {
        let mut auth = Authority::new();
        let t0 = Instant::now();
        let err = auth
            .acquire(GrantOwner::Voice, Some(Duration::ZERO), t0)
            .unwrap_err();
        assert_eq!(err.code(), StrikeErrorCode::InvalidRequest);

        let lease = auth.acquire(GrantOwner::Voice, None, t0).unwrap();
        let err = auth.renew(lease.id, Some(Duration::ZERO), t0).unwrap_err();
        assert_eq!(err.code(), StrikeErrorCode::InvalidRequest);
    }

    #[test]
    fn commit_validation_and_strike_error_json_roundtrip() {
        let mut auth = Authority::new();
        let bad_turn = ProposalOrigin {
            session_id: "s".into(),
            epoch: auth.epoch(),
            generation_id: 1,
            turn_id: 0,
        };
        assert_eq!(
            auth.commit(bad_turn).unwrap_err().code(),
            StrikeErrorCode::InvalidRequest
        );
        let stale_epoch = ProposalOrigin {
            session_id: "s".into(),
            epoch: ExecutionEpoch(99),
            generation_id: 1,
            turn_id: 1,
        };
        assert_eq!(
            auth.commit(stale_epoch).unwrap_err().code(),
            StrikeErrorCode::AuthorityRevoked
        );
        let good = ProposalOrigin {
            session_id: "s".into(),
            epoch: auth.epoch(),
            generation_id: u64::MAX,
            turn_id: u64::MAX,
        };
        auth.bind(SurfaceBindingRef {
            surface_id: 1,
            binding_generation: 1,
        });
        auth.commit(good.clone()).unwrap();
        assert!(auth.permits(&good));
        auth.retire();
        assert!(!auth.permits(&good));

        // Verify algebraic StrikeError and StepRef serialize cleanly with exact u64 decimal strings.
        let step = StepRef {
            origin: good,
            proposal_id: u64::MAX,
            step_index: 3,
        };
        let encoded = crate::ledger::json_codec::to_canonical_json_string(&step).unwrap();
        assert!(encoded.contains("\"18446744073709551615\""));
        let decoded: StepRef = crate::ledger::json_codec::from_json_str(&encoded).unwrap();
        assert_eq!(decoded, step);

        let err = StrikeError::RevisionConflict {
            entity: "task".into(),
            id: "t-1".into(),
            expected_revision: 4,
            actual_revision: 5,
        };
        let err_json = crate::ledger::json_codec::to_canonical_json_string(&err).unwrap();
        let err_back: StrikeError = crate::ledger::json_codec::from_json_str(&err_json).unwrap();
        assert_eq!(err_back, err);
    }
}
