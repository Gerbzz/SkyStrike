//! Bounded fair resource scheduler with canonical sorted multi-claim locking,
//! FIFO writer barriers, resource epoch policies, and idempotent epoch advancement.
//!
//! Pure-Rust synchronous locking built on `std::sync::{Mutex, Condvar}` with zero
//! `unsafe` and zero external async runtime requirements.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::authority::{StrikeError, serde_decimal};

/// Canonical resource domain key with a total deterministic ordering (`Ord`) used
/// for deadlock-free multi-claim lock acquisition.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub enum ResourceKey {
    Desktop(String),
    Display(String),
    Process(u32),
    Window(u64),
    Browser(String),
    Clipboard(String),
}

impl ResourceKey {
    /// Primary interactive desktop key.
    pub fn desktop_primary() -> Self {
        Self::Desktop("primary".into())
    }

    /// System clipboard key.
    pub fn clipboard_system() -> Self {
        Self::Clipboard("system".into())
    }

    /// Canonical resource class name.
    pub const fn class_name(&self) -> &'static str {
        match self {
            Self::Desktop(_) => "desktop",
            Self::Display(_) => "display",
            Self::Process(_) => "process",
            Self::Window(_) => "window",
            Self::Browser(_) => "browser",
            Self::Clipboard(_) => "clipboard",
        }
    }

    /// Human- and wire-readable canonical label (`"<class>:<id>"`).
    pub fn canonical_label(&self) -> String {
        match self {
            Self::Desktop(id) => format!("desktop:{id}"),
            Self::Display(id) => format!("display:{id}"),
            Self::Process(pid) => format!("process:{pid}"),
            Self::Window(hwnd) => format!("window:{hwnd}"),
            Self::Browser(id) => format!("browser:{id}"),
            Self::Clipboard(id) => format!("clipboard:{id}"),
        }
    }
}

impl fmt::Display for ResourceKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical_label())
    }
}

/// Epoch freshness constraint enforced atomically when granting a resource claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum EpochPolicy {
    /// Permitted only on non-mutating [`ResourceClaim::Read`] claims.
    IgnoreForRead,
    /// Requires the live resource epoch to exactly equal `expected_epoch`.
    Equal {
        #[serde(with = "serde_decimal")]
        expected_epoch: u64,
    },
    /// Permits the live epoch to lag/lead within `expected_epoch..=expected_epoch + max_gap`.
    AuthorizedBoundedGap {
        #[serde(with = "serde_decimal")]
        expected_epoch: u64,
        #[serde(with = "serde_decimal")]
        max_gap: u64,
    },
}

/// Shared read or exclusive write claim against a [`ResourceKey`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ResourceClaim {
    Read {
        key: ResourceKey,
        epoch_policy: EpochPolicy,
    },
    Write {
        key: ResourceKey,
        epoch_policy: EpochPolicy,
        /// `true` when the holder intends to mutate the resource and may advance its epoch.
        mutation: bool,
    },
}

impl ResourceClaim {
    /// Creates a non-mutating read claim ignoring resource epoch.
    pub fn read(key: ResourceKey) -> Self {
        Self::Read {
            key,
            epoch_policy: EpochPolicy::IgnoreForRead,
        }
    }

    /// Creates a read claim pinned to `expected_epoch`.
    pub fn read_at_epoch(key: ResourceKey, expected_epoch: u64) -> Self {
        Self::Read {
            key,
            epoch_policy: EpochPolicy::Equal { expected_epoch },
        }
    }

    /// Creates a mutating exclusive write claim pinned to `expected_epoch`.
    pub fn write(key: ResourceKey, expected_epoch: u64) -> Self {
        Self::Write {
            key,
            epoch_policy: EpochPolicy::Equal { expected_epoch },
            mutation: true,
        }
    }

    /// Creates an exclusive write claim with a custom [`EpochPolicy`] and mutation flag.
    pub fn write_with_policy(key: ResourceKey, epoch_policy: EpochPolicy, mutation: bool) -> Self {
        Self::Write {
            key,
            epoch_policy,
            mutation,
        }
    }

    /// Target resource key of this claim.
    pub fn key(&self) -> &ResourceKey {
        match self {
            Self::Read { key, .. } | Self::Write { key, .. } => key,
        }
    }

    /// Returns `true` when this is an exclusive write claim.
    pub const fn is_write(&self) -> bool {
        matches!(self, Self::Write { .. })
    }

    /// Returns `true` when this claim authorizes mutating the resource epoch.
    pub const fn is_mutation(&self) -> bool {
        matches!(self, Self::Write { mutation: true, .. })
    }

    /// Returns the claim's [`EpochPolicy`].
    pub const fn epoch_policy(&self) -> EpochPolicy {
        match self {
            Self::Read { epoch_policy, .. } | Self::Write { epoch_policy, .. } => *epoch_policy,
        }
    }
}

/// Dispatch phase recorded alongside an idempotent resource epoch transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpochDispatchState {
    Started,
    OutcomeUncertain,
}

/// Monotonic identifier of an active scheduler lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LeaseId(#[serde(with = "serde_decimal")] pub u64);

impl fmt::Display for LeaseId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "lease-{}", self.0)
    }
}

/// Resource epoch observed at lease grant time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseEpoch {
    pub key: ResourceKey,
    pub is_write: bool,
    #[serde(with = "serde_decimal")]
    pub epoch: u64,
}

/// Granted multi-claim lease returned by [`ResourceScheduler::acquire`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerLease {
    pub id: LeaseId,
    pub owner: String,
    pub epochs: Vec<LeaseEpoch>,
}

/// RAII guard that releases its [`SchedulerLease`] automatically on `Drop`
/// unless explicitly released earlier via [`Self::release`].
pub struct SchedulerLeaseGuard<'a> {
    scheduler: &'a ResourceScheduler,
    lease: Option<SchedulerLease>,
}

impl<'a> SchedulerLeaseGuard<'a> {
    /// Returns the active [`SchedulerLease`] metadata.
    pub fn lease(&self) -> &SchedulerLease {
        self.lease.as_ref().expect("lease still active")
    }

    /// Returns the [`LeaseId`].
    pub fn id(&self) -> LeaseId {
        self.lease().id
    }

    /// Explicitly releases the underlying lease, surfacing any release error.
    pub fn release(mut self) -> Result<(), StrikeError> {
        if let Some(lease) = self.lease.take() {
            self.scheduler.release(lease.id)
        } else {
            Ok(())
        }
    }
}

impl Drop for SchedulerLeaseGuard<'_> {
    fn drop(&mut self) {
        if let Some(lease) = self.lease.take() {
            let _ = self.scheduler.release(lease.id);
        }
    }
}

/// Recorded transition produced by [`ResourceScheduler::ensure_epoch_advance`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceEpochTransition {
    pub key: ResourceKey,
    pub action_index: u32,
    #[serde(with = "serde_decimal")]
    pub before: u64,
    #[serde(with = "serde_decimal")]
    pub after: u64,
    pub dispatch_state: EpochDispatchState,
}

/// Pure-Rust thread-safe cancellation token for blocked scheduler waiters.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// Bounds and policy settings for [`ResourceScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerConfig {
    pub max_pending_global: usize,
    pub max_pending_per_owner: usize,
    pub max_pending_per_resource: usize,
    pub allow_bounded_gap: bool,
    pub poll_interval: Duration,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_pending_global: 256,
            max_pending_per_owner: 32,
            max_pending_per_resource: 64,
            allow_bounded_gap: true,
            poll_interval: Duration::from_millis(10),
        }
    }
}

/// Point-in-time operational diagnostics for [`ResourceScheduler`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerSnapshot {
    pub active_leases: usize,
    pub pending_waiters: usize,
    pub tracked_resources: usize,
    pub closed: bool,
    pub epochs: Vec<(ResourceKey, u64)>,
}

#[derive(Debug, Default)]
struct ResourceState {
    epoch: u64,
    readers: BTreeSet<LeaseId>,
    writer: Option<LeaseId>,
}

#[derive(Debug)]
struct ActiveLease {
    id: LeaseId,
    owner: String,
    claims: Vec<ResourceClaim>,
    advances: HashMap<(ResourceKey, u32), ResourceEpochTransition>,
}

#[derive(Debug)]
struct WaiterState {
    seq: u64,
    owner: String,
    claims: Vec<ResourceClaim>,
    deadline: Instant,
    result: Option<Result<SchedulerLease, StrikeError>>,
}

#[derive(Debug)]
struct SchedulerInner {
    config: SchedulerConfig,
    resources: BTreeMap<ResourceKey, ResourceState>,
    leases: HashMap<LeaseId, ActiveLease>,
    pending: VecDeque<Arc<Mutex<WaiterState>>>,
    next_lease_id: u64,
    next_waiter_seq: u64,
    closed: bool,
}

/// Process-local fair multi-resource lock scheduler with canonical sorted multi-claim
/// locking, FIFO writer barriers, and idempotent epoch advancement.
#[derive(Debug, Clone)]
pub struct ResourceScheduler {
    inner: Arc<(Mutex<SchedulerInner>, Condvar)>,
}

impl Default for ResourceScheduler {
    fn default() -> Self {
        Self::new(SchedulerConfig::default())
    }
}

impl ResourceScheduler {
    /// Creates a new scheduler with the supplied [`SchedulerConfig`].
    pub fn new(config: SchedulerConfig) -> Self {
        let inner = SchedulerInner {
            config,
            resources: BTreeMap::new(),
            leases: HashMap::new(),
            pending: VecDeque::new(),
            next_lease_id: 1,
            next_waiter_seq: 1,
            closed: false,
        };
        Self {
            inner: Arc::new((Mutex::new(inner), Condvar::new())),
        }
    }

    /// Returns the current epoch of `key` (`0` if never advanced).
    pub fn current_epoch(&self, key: &ResourceKey) -> u64 {
        let (lock, _) = &*self.inner;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.resources.get(key).map_or(0, |state| state.epoch)
    }

    /// Returns the owner name currently holding `lease_id`, if active.
    pub fn lease_owner(&self, lease_id: LeaseId) -> Option<String> {
        let (lock, _) = &*self.inner;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.leases.get(&lease_id).map(|l| l.owner.clone())
    }

    /// Returns a consistent diagnostics snapshot.
    pub fn snapshot(&self) -> SchedulerSnapshot {
        let (lock, _) = &*self.inner;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        SchedulerSnapshot {
            active_leases: guard.leases.len(),
            pending_waiters: guard.pending.len(),
            tracked_resources: guard.resources.len(),
            closed: guard.closed,
            epochs: guard
                .resources
                .iter()
                .map(|(k, s)| (k.clone(), s.epoch))
                .collect(),
        }
    }

    /// Validates, deduplicates, and sorts claims into canonical ascending [`ResourceKey`] order.
    pub fn normalize_claims(
        config: &SchedulerConfig,
        claims: Vec<ResourceClaim>,
    ) -> Result<Vec<ResourceClaim>, StrikeError> {
        if claims.is_empty() {
            return Err(StrikeError::InvalidRequest {
                reason: "at least one resource claim is required".into(),
            });
        }
        let mut by_key: BTreeMap<ResourceKey, ResourceClaim> = BTreeMap::new();
        for claim in claims {
            validate_claim_shape(config, &claim)?;
            let key = claim.key().clone();
            if let Some(prev) = by_key.get(&key) {
                if prev != &claim {
                    return Err(StrikeError::InvalidRequest {
                        reason: format!(
                            "conflicting duplicate claims for resource '{}'",
                            key.canonical_label()
                        ),
                    });
                }
            } else {
                by_key.insert(key, claim);
            }
        }
        Ok(by_key.into_values().collect())
    }

    /// Non-blocking acquisition attempt. Returns `Ok(None)` when another lease or queued
    /// FIFO barrier currently blocks the claims.
    pub fn try_acquire(
        &self,
        owner: impl Into<String>,
        claims: Vec<ResourceClaim>,
    ) -> Result<Option<SchedulerLease>, StrikeError> {
        let owner = owner.into();
        if owner.trim().is_empty() {
            return Err(StrikeError::InvalidRequest {
                reason: "scheduler owner must be non-empty".into(),
            });
        }
        let (lock, cvar) = &*self.inner;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        if inner.closed {
            return Err(StrikeError::Cancelled {
                id: owner,
                reason: "scheduler is closed".into(),
            });
        }
        let claims = Self::normalize_claims(&inner.config, claims)?;
        inner.expire_deadlined_waiters(Instant::now());
        if !inner.can_grant_immediate(&owner, &claims, u64::MAX) {
            return Ok(None);
        }
        let lease = inner.grant_claims(owner, claims)?;
        cvar.notify_all();
        Ok(Some(lease))
    }

    /// Acquires all claims atomically in canonical sorted key order, obeying FIFO writer barriers.
    pub fn acquire(
        &self,
        owner: impl Into<String>,
        claims: Vec<ResourceClaim>,
        timeout: Duration,
    ) -> Result<SchedulerLease, StrikeError> {
        let token = CancellationToken::new();
        self.acquire_cancellable(owner, claims, timeout, &token)
    }

    /// Acquires a lease wrapped in an RAII [`SchedulerLeaseGuard`].
    pub fn acquire_guard(
        &self,
        owner: impl Into<String>,
        claims: Vec<ResourceClaim>,
        timeout: Duration,
    ) -> Result<SchedulerLeaseGuard<'_>, StrikeError> {
        let lease = self.acquire(owner, claims, timeout)?;
        Ok(SchedulerLeaseGuard {
            scheduler: self,
            lease: Some(lease),
        })
    }

    /// Acquires all claims atomically with cooperative cancellation support.
    pub fn acquire_cancellable(
        &self,
        owner: impl Into<String>,
        claims: Vec<ResourceClaim>,
        timeout: Duration,
        cancel: &CancellationToken,
    ) -> Result<SchedulerLease, StrikeError> {
        let owner = owner.into();
        if owner.trim().is_empty() {
            return Err(StrikeError::InvalidRequest {
                reason: "scheduler owner must be non-empty".into(),
            });
        }
        if cancel.is_cancelled() {
            return Err(StrikeError::Cancelled {
                id: owner,
                reason: "cancelled before enqueue".into(),
            });
        }
        let started = Instant::now();
        let deadline = started
            .checked_add(timeout)
            .unwrap_or_else(|| started + Duration::from_secs(u32::MAX as u64));

        let (lock, cvar) = &*self.inner;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        if inner.closed {
            return Err(StrikeError::Cancelled {
                id: owner,
                reason: "scheduler is closed".into(),
            });
        }
        let claims = Self::normalize_claims(&inner.config, claims)?;
        inner.expire_deadlined_waiters(started);

        // Fast path when immediately grantable with zero conflicting earlier waiters.
        if inner.can_grant_immediate(&owner, &claims, u64::MAX) {
            let lease = inner.grant_claims(owner, claims)?;
            cvar.notify_all();
            return Ok(lease);
        }

        if timeout.is_zero() {
            return Err(StrikeError::DeadlineExceeded {
                elapsed_ms: 0,
                deadline_ms: 0,
            });
        }

        inner.check_queue_capacity(&owner, &claims)?;

        let seq = inner.next_waiter_seq;
        inner.next_waiter_seq = inner.next_waiter_seq.saturating_add(1);
        let waiter = Arc::new(Mutex::new(WaiterState {
            seq,
            owner: owner.clone(),
            claims,
            deadline,
            result: None,
        }));
        inner.pending.push_back(Arc::clone(&waiter));
        inner.dispatch_ready(started);
        cvar.notify_all();

        loop {
            if let Some(res) = waiter
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .result
                .take()
            {
                return res;
            }
            if cancel.is_cancelled() {
                inner.remove_waiter(seq);
                inner.dispatch_ready(Instant::now());
                cvar.notify_all();
                return Err(StrikeError::Cancelled {
                    id: owner,
                    reason: "caller cancelled while waiting".into(),
                });
            }
            let now = Instant::now();
            if now >= deadline {
                inner.remove_waiter(seq);
                inner.dispatch_ready(now);
                cvar.notify_all();
                return Err(StrikeError::DeadlineExceeded {
                    elapsed_ms: now.saturating_duration_since(started).as_millis() as u64,
                    deadline_ms: timeout.as_millis() as u64,
                });
            }
            let remaining = deadline.saturating_duration_since(now);
            let wait_for = remaining.min(inner.config.poll_interval);
            let (guard, _) = cvar
                .wait_timeout(inner, wait_for)
                .unwrap_or_else(|e| e.into_inner());
            inner = guard;
            inner.dispatch_ready(Instant::now());
        }
    }

    /// Idempotently advances the resource epoch for `(lease_id, key, action_index)`.
    ///
    /// Repeating the exact same `(lease_id, key, action_index, dispatch_state)` returns the
    /// original [`ResourceEpochTransition`] without double-incrementing the epoch. Changing
    /// `dispatch_state` for an already-recorded marker fails closed.
    pub fn ensure_epoch_advance(
        &self,
        lease_id: LeaseId,
        key: &ResourceKey,
        action_index: u32,
        dispatch_state: EpochDispatchState,
    ) -> Result<ResourceEpochTransition, StrikeError> {
        let mut list = self.ensure_epoch_advance_many(
            lease_id,
            std::slice::from_ref(key),
            action_index,
            dispatch_state,
        )?;
        Ok(list.remove(0))
    }

    /// Atomically and idempotently advances epochs for multiple mutating write keys held
    /// under `lease_id` at `action_index`.
    pub fn ensure_epoch_advance_many(
        &self,
        lease_id: LeaseId,
        keys: &[ResourceKey],
        action_index: u32,
        dispatch_state: EpochDispatchState,
    ) -> Result<Vec<ResourceEpochTransition>, StrikeError> {
        if keys.is_empty() {
            return Err(StrikeError::InvalidRequest {
                reason: "epoch advance requires at least one resource key".into(),
            });
        }
        let mut seen = BTreeSet::new();
        for key in keys {
            if !seen.insert(key) {
                return Err(StrikeError::InvalidRequest {
                    reason: format!("duplicate epoch advance key '{}'", key.canonical_label()),
                });
            }
        }

        let (lock, _) = &*self.inner;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        let lease = inner
            .leases
            .get(&lease_id)
            .ok_or_else(|| StrikeError::NotFound {
                entity: "scheduler_lease".into(),
                id: lease_id.to_string(),
            })?;

        // Phase 1: validate every key before mutating any state.
        let mut planned: Vec<(ResourceKey, Option<ResourceEpochTransition>)> =
            Vec::with_capacity(keys.len());
        for key in keys {
            let owned_claim = lease.claims.iter().find(|c| c.key() == key);
            match owned_claim {
                Some(claim) if claim.is_mutation() => {}
                Some(_) => {
                    return Err(StrikeError::InvalidRequest {
                        reason: format!(
                            "epoch advance requires a mutating write claim on '{}'",
                            key.canonical_label()
                        ),
                    });
                }
                None => {
                    return Err(StrikeError::ResourceConflict {
                        resources: vec![key.canonical_label()],
                        reason: format!("lease {lease_id} does not hold resource"),
                    });
                }
            }
            if let Some(prev) = lease.advances.get(&(key.clone(), action_index)) {
                if prev.dispatch_state != dispatch_state {
                    return Err(StrikeError::ResourceConflict {
                        resources: vec![key.canonical_label()],
                        reason: "duplicate epoch advance attempted to change dispatch_state".into(),
                    });
                }
                planned.push((key.clone(), Some(prev.clone())));
            } else {
                planned.push((key.clone(), None));
            }
        }

        // Phase 2: commit transitions atomically.
        let mut results = Vec::with_capacity(planned.len());
        for (key, existing) in planned {
            if let Some(transition) = existing {
                results.push(transition);
                continue;
            }
            let state = inner.resources.entry(key.clone()).or_default();
            let before = state.epoch;
            let after = before.saturating_add(1);
            state.epoch = after;
            let transition = ResourceEpochTransition {
                key: key.clone(),
                action_index,
                before,
                after,
                dispatch_state,
            };
            if let Some(lease_mut) = inner.leases.get_mut(&lease_id) {
                lease_mut
                    .advances
                    .insert((key, action_index), transition.clone());
            }
            results.push(transition);
        }
        Ok(results)
    }

    /// Releases all locks held by `lease_id` and dispatches newly unblocked waiters.
    pub fn release(&self, lease_id: LeaseId) -> Result<(), StrikeError> {
        let (lock, cvar) = &*self.inner;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        let lease = inner
            .leases
            .remove(&lease_id)
            .ok_or_else(|| StrikeError::NotFound {
                entity: "scheduler_lease".into(),
                id: lease_id.to_string(),
            })?;
        for claim in &lease.claims {
            if let Some(state) = inner.resources.get_mut(claim.key()) {
                if claim.is_write() {
                    if state.writer == Some(lease.id) {
                        state.writer = None;
                    }
                } else {
                    state.readers.remove(&lease.id);
                }
            }
        }
        inner.dispatch_ready(Instant::now());
        cvar.notify_all();
        Ok(())
    }

    /// Closes the scheduler, rejecting new requests and waking all pending waiters with `Cancelled`.
    pub fn shutdown(&self) {
        let (lock, cvar) = &*self.inner;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        inner.closed = true;
        while let Some(waiter) = inner.pending.pop_front() {
            let mut w = waiter.lock().unwrap_or_else(|e| e.into_inner());
            if w.result.is_none() {
                w.result = Some(Err(StrikeError::Cancelled {
                    id: w.owner.clone(),
                    reason: "scheduler shut down".into(),
                }));
            }
        }
        cvar.notify_all();
    }
}

fn validate_claim_shape(
    config: &SchedulerConfig,
    claim: &ResourceClaim,
) -> Result<(), StrikeError> {
    match (claim.is_write(), claim.epoch_policy()) {
        (true, EpochPolicy::IgnoreForRead) => Err(StrikeError::InvalidRequest {
            reason: "write claims cannot use EpochPolicy::IgnoreForRead".into(),
        }),
        (_, EpochPolicy::AuthorizedBoundedGap { .. }) if !config.allow_bounded_gap => {
            Err(StrikeError::UnsupportedCapability {
                capability: "authorized_bounded_gap".into(),
            })
        }
        _ => Ok(()),
    }
}

impl SchedulerInner {
    fn check_queue_capacity(
        &self,
        owner: &str,
        claims: &[ResourceClaim],
    ) -> Result<(), StrikeError> {
        if self.pending.len() >= self.config.max_pending_global {
            return Err(StrikeError::QueueFull {
                scope: "global".into(),
                limit: self.config.max_pending_global,
            });
        }
        let mut owner_count = 0usize;
        let mut resource_counts: HashMap<ResourceKey, usize> = HashMap::new();
        for waiter in &self.pending {
            let w = waiter.lock().unwrap_or_else(|e| e.into_inner());
            if w.owner == owner {
                owner_count += 1;
            }
            for c in &w.claims {
                *resource_counts.entry(c.key().clone()).or_insert(0) += 1;
            }
        }
        if owner_count >= self.config.max_pending_per_owner {
            return Err(StrikeError::QueueFull {
                scope: format!("owner:{owner}"),
                limit: self.config.max_pending_per_owner,
            });
        }
        for c in claims {
            if resource_counts.get(c.key()).copied().unwrap_or(0)
                >= self.config.max_pending_per_resource
            {
                return Err(StrikeError::QueueFull {
                    scope: c.key().canonical_label(),
                    limit: self.config.max_pending_per_resource,
                });
            }
        }
        Ok(())
    }

    fn remove_waiter(&mut self, seq: u64) {
        self.pending.retain(|w| {
            let guard = w.lock().unwrap_or_else(|e| e.into_inner());
            guard.seq != seq
        });
    }

    fn expire_deadlined_waiters(&mut self, now: Instant) {
        let mut i = 0;
        while i < self.pending.len() {
            let expired = {
                let w = self.pending[i].lock().unwrap_or_else(|e| e.into_inner());
                now >= w.deadline
            };
            if expired {
                let waiter = self.pending.remove(i).unwrap();
                let mut w = waiter.lock().unwrap_or_else(|e| e.into_inner());
                if w.result.is_none() {
                    w.result = Some(Err(StrikeError::DeadlineExceeded {
                        elapsed_ms: 0,
                        deadline_ms: 0,
                    }));
                }
            } else {
                i += 1;
            }
        }
    }

    /// Evaluates immediate grantability honoring lock compatibility, per-owner FIFO,
    /// and strict FIFO writer barriers across all earlier pending waiters.
    fn can_grant_immediate(&self, owner: &str, claims: &[ResourceClaim], seq: u64) -> bool {
        // 1. Check active lock state for each claim in canonical order.
        for claim in claims {
            if let Some(state) = self.resources.get(claim.key()) {
                if claim.is_write() {
                    if state.writer.is_some() || !state.readers.is_empty() {
                        return false;
                    }
                } else if state.writer.is_some() {
                    return false;
                }
            }
        }

        // 2. Check FIFO writer barriers and per-owner FIFO ordering against earlier waiters.
        for earlier_arc in &self.pending {
            let earlier = earlier_arc.lock().unwrap_or_else(|e| e.into_inner());
            if earlier.seq >= seq {
                continue;
            }
            if earlier.owner == owner {
                return false;
            }
            for claim in claims {
                if let Some(prev_claim) = earlier.claims.iter().find(|c| c.key() == claim.key()) {
                    // FIFO writer barrier:
                    // - Any earlier Write blocks later Read and later Write on the same key.
                    // - Any earlier Read blocks later Write on the same key.
                    // - Earlier Read + later Read may share only if both are Reads.
                    if claim.is_write() || prev_claim.is_write() {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Atomically validates epoch policies and acquires all claims for `owner`.
    fn grant_claims(
        &mut self,
        owner: String,
        claims: Vec<ResourceClaim>,
    ) -> Result<SchedulerLease, StrikeError> {
        let mut epochs = Vec::with_capacity(claims.len());
        // Phase 1: check every claim's EpochPolicy before mutating any lock state.
        for claim in &claims {
            let current = self.resources.get(claim.key()).map_or(0, |s| s.epoch);
            match claim.epoch_policy() {
                EpochPolicy::IgnoreForRead => {}
                EpochPolicy::Equal { expected_epoch } => {
                    if current != expected_epoch {
                        return Err(StrikeError::StateStale {
                            resource: claim.key().canonical_label(),
                            expected_epoch,
                            current_epoch: current,
                        });
                    }
                }
                EpochPolicy::AuthorizedBoundedGap {
                    expected_epoch,
                    max_gap,
                } => {
                    let within_gap = current >= expected_epoch
                        && current.saturating_sub(expected_epoch) <= max_gap;
                    if !within_gap {
                        return Err(StrikeError::StateStale {
                            resource: claim.key().canonical_label(),
                            expected_epoch,
                            current_epoch: current,
                        });
                    }
                }
            }
            epochs.push(LeaseEpoch {
                key: claim.key().clone(),
                is_write: claim.is_write(),
                epoch: current,
            });
        }

        // Phase 2: commit locks across all claims in canonical sorted order.
        let id = LeaseId(self.next_lease_id);
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        for claim in &claims {
            let state = self.resources.entry(claim.key().clone()).or_default();
            if claim.is_write() {
                state.writer = Some(id);
            } else {
                state.readers.insert(id);
            }
        }
        self.leases.insert(
            id,
            ActiveLease {
                id,
                owner: owner.clone(),
                claims,
                advances: HashMap::new(),
            },
        );
        Ok(SchedulerLease { id, owner, epochs })
    }

    fn dispatch_ready(&mut self, now: Instant) {
        self.expire_deadlined_waiters(now);
        loop {
            let mut progressed = false;
            let len = self.pending.len();
            for idx in 0..len {
                let (seq, owner, claims) = {
                    let w = self.pending[idx].lock().unwrap_or_else(|e| e.into_inner());
                    (w.seq, w.owner.clone(), w.claims.clone())
                };
                if !self.can_grant_immediate(&owner, &claims, seq) {
                    continue;
                }
                let waiter = self.pending.remove(idx).unwrap();
                let outcome = self.grant_claims(owner, claims);
                let mut w = waiter.lock().unwrap_or_else(|e| e.into_inner());
                w.result = Some(outcome);
                progressed = true;
                break;
            }
            if !progressed {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authority::StrikeErrorCode;
    use std::sync::Barrier;
    use std::thread;

    #[test]
    fn canonical_claim_sorting_and_validation() {
        let cfg = SchedulerConfig::default();
        let claims = vec![
            ResourceClaim::read(ResourceKey::Clipboard("sys".into())),
            ResourceClaim::write(ResourceKey::Desktop("primary".into()), 0),
            ResourceClaim::read(ResourceKey::Window(42)),
            ResourceClaim::read(ResourceKey::Clipboard("sys".into())), // exact duplicate OK
        ];
        let norm = ResourceScheduler::normalize_claims(&cfg, claims).unwrap();
        assert_eq!(norm.len(), 3);
        assert_eq!(norm[0].key(), &ResourceKey::Desktop("primary".into()));
        assert_eq!(norm[1].key(), &ResourceKey::Window(42));
        assert_eq!(norm[2].key(), &ResourceKey::Clipboard("sys".into()));

        // Write with IgnoreForRead is rejected.
        let bad = ResourceScheduler::normalize_claims(
            &cfg,
            vec![ResourceClaim::write_with_policy(
                ResourceKey::desktop_primary(),
                EpochPolicy::IgnoreForRead,
                true,
            )],
        )
        .unwrap_err();
        assert_eq!(bad.code(), StrikeErrorCode::InvalidRequest);

        // Conflicting duplicate on same key is rejected.
        let conflict = ResourceScheduler::normalize_claims(
            &cfg,
            vec![
                ResourceClaim::read(ResourceKey::Window(1)),
                ResourceClaim::write(ResourceKey::Window(1), 0),
            ],
        )
        .unwrap_err();
        assert_eq!(conflict.code(), StrikeErrorCode::InvalidRequest);
    }

    #[test]
    fn shared_reads_and_fifo_writer_barrier_prevent_starvation() {
        let scheduler = ResourceScheduler::default();
        let key = ResourceKey::desktop_primary();

        // Two concurrent readers share the desktop read lock.
        let r1 = scheduler
            .acquire(
                "reader-1",
                vec![ResourceClaim::read(key.clone())],
                Duration::from_secs(1),
            )
            .unwrap();
        let r2 = scheduler
            .acquire(
                "reader-2",
                vec![ResourceClaim::read(key.clone())],
                Duration::from_secs(1),
            )
            .unwrap();

        // Spawn a writer that must block behind r1 & r2.
        let s_writer = scheduler.clone();
        let k_writer = key.clone();
        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let order_w = Arc::clone(&order);
        let writer_handle = thread::spawn(move || {
            let lease = s_writer
                .acquire(
                    "writer-1",
                    vec![ResourceClaim::write(k_writer.clone(), 0)],
                    Duration::from_secs(2),
                )
                .unwrap();
            order_w.lock().unwrap().push("writer-1");
            s_writer
                .ensure_epoch_advance(lease.id, &k_writer, 0, EpochDispatchState::Started)
                .unwrap();
            s_writer.release(lease.id).unwrap();
        });

        // Wait until writer-1 is queued.
        while scheduler.snapshot().pending_waiters < 1 {
            thread::sleep(Duration::from_millis(2));
        }

        // A third reader arriving AFTER the queued writer MUST wait behind the FIFO writer barrier!
        assert!(
            scheduler
                .try_acquire("reader-3-probe", vec![ResourceClaim::read(key.clone())])
                .unwrap()
                .is_none(),
            "FIFO writer barrier must block new readers once a writer is queued"
        );

        let s_reader3 = scheduler.clone();
        let k_reader3 = key.clone();
        let order_r3 = Arc::clone(&order);
        let reader3_handle = thread::spawn(move || {
            let lease = s_reader3
                .acquire(
                    "reader-3",
                    vec![ResourceClaim::read(k_reader3)],
                    Duration::from_secs(2),
                )
                .unwrap();
            order_r3.lock().unwrap().push("reader-3");
            assert_eq!(
                lease.epochs[0].epoch, 1,
                "reader-3 must observe post-writer epoch"
            );
            s_reader3.release(lease.id).unwrap();
        });

        while scheduler.snapshot().pending_waiters < 2 {
            thread::sleep(Duration::from_millis(2));
        }

        // Release initial readers -> writer-1 runs FIRST, then reader-3 runs SECOND.
        scheduler.release(r1.id).unwrap();
        scheduler.release(r2.id).unwrap();
        writer_handle.join().unwrap();
        reader3_handle.join().unwrap();

        assert_eq!(*order.lock().unwrap(), vec!["writer-1", "reader-3"]);
        assert_eq!(scheduler.current_epoch(&key), 1);
    }

    #[test]
    fn canonical_sorted_multi_claim_avoids_abba_deadlock() {
        let scheduler = ResourceScheduler::default();
        let a = ResourceKey::Display("0".into());
        let b = ResourceKey::Browser("tab-1".into());
        let barrier = Arc::new(Barrier::new(2));

        let s1 = scheduler.clone();
        let a1 = a.clone();
        let b1 = b.clone();
        let bar1 = Arc::clone(&barrier);
        let t1 = thread::spawn(move || {
            bar1.wait();
            for _ in 0..25 {
                let guard = s1
                    .acquire_guard(
                        "worker-a",
                        vec![
                            ResourceClaim::write_with_policy(
                                a1.clone(),
                                EpochPolicy::AuthorizedBoundedGap {
                                    expected_epoch: 0,
                                    max_gap: 100,
                                },
                                true,
                            ),
                            ResourceClaim::write_with_policy(
                                b1.clone(),
                                EpochPolicy::AuthorizedBoundedGap {
                                    expected_epoch: 0,
                                    max_gap: 100,
                                },
                                true,
                            ),
                        ],
                        Duration::from_secs(2),
                    )
                    .unwrap();
                s1.ensure_epoch_advance(guard.id(), &a1, 0, EpochDispatchState::Started)
                    .unwrap();
            }
        });

        let s2 = scheduler.clone();
        let a2 = a.clone();
        let b2 = b.clone();
        let bar2 = Arc::clone(&barrier);
        let t2 = thread::spawn(move || {
            bar2.wait();
            for _ in 0..25 {
                // Deliberately reversed order (b, a) — scheduler sorts canonically!
                let guard = s2
                    .acquire_guard(
                        "worker-b",
                        vec![
                            ResourceClaim::write_with_policy(
                                b2.clone(),
                                EpochPolicy::AuthorizedBoundedGap {
                                    expected_epoch: 0,
                                    max_gap: 100,
                                },
                                true,
                            ),
                            ResourceClaim::write_with_policy(
                                a2.clone(),
                                EpochPolicy::AuthorizedBoundedGap {
                                    expected_epoch: 0,
                                    max_gap: 100,
                                },
                                true,
                            ),
                        ],
                        Duration::from_secs(2),
                    )
                    .unwrap();
                s2.ensure_epoch_advance(guard.id(), &b2, 0, EpochDispatchState::Started)
                    .unwrap();
            }
        });

        t1.join().unwrap();
        t2.join().unwrap();
        assert_eq!(scheduler.current_epoch(&a), 25);
        assert_eq!(scheduler.current_epoch(&b), 25);
        assert_eq!(scheduler.snapshot().active_leases, 0);
    }

    #[test]
    fn ensure_epoch_advance_is_idempotent_and_rejects_state_drift() {
        let scheduler = ResourceScheduler::default();
        let proc_key = ResourceKey::Process(9001);
        let guard = scheduler
            .acquire_guard(
                "owner-1",
                vec![ResourceClaim::write(proc_key.clone(), 0)],
                Duration::from_secs(1),
            )
            .unwrap();

        let first = scheduler
            .ensure_epoch_advance(guard.id(), &proc_key, 0, EpochDispatchState::Started)
            .unwrap();
        assert_eq!(first.before, 0);
        assert_eq!(first.after, 1);

        // Idempotent repeat returns exact same transition without double-bumping epoch.
        let repeat = scheduler
            .ensure_epoch_advance(guard.id(), &proc_key, 0, EpochDispatchState::Started)
            .unwrap();
        assert_eq!(repeat, first);
        assert_eq!(scheduler.current_epoch(&proc_key), 1);

        // Different dispatch_state for same marker fails closed.
        let drift = scheduler
            .ensure_epoch_advance(
                guard.id(),
                &proc_key,
                0,
                EpochDispatchState::OutcomeUncertain,
            )
            .unwrap_err();
        assert_eq!(drift.code(), StrikeErrorCode::ResourceConflict);

        // Next action_index advances to 2.
        let second = scheduler
            .ensure_epoch_advance(
                guard.id(),
                &proc_key,
                1,
                EpochDispatchState::OutcomeUncertain,
            )
            .unwrap();
        assert_eq!(second.before, 1);
        assert_eq!(second.after, 2);
        guard.release().unwrap();

        // Stale epoch claim is rejected cleanly without leaking locks.
        let stale = scheduler
            .acquire(
                "owner-2",
                vec![ResourceClaim::write(proc_key.clone(), 1)],
                Duration::from_secs(1),
            )
            .unwrap_err();
        assert_eq!(stale.code(), StrikeErrorCode::StateStale);
        assert_eq!(scheduler.snapshot().active_leases, 0);

        // AuthorizedBoundedGap within gap=1 from expected=1 succeeds at current=2.
        let bounded = scheduler
            .acquire(
                "owner-2",
                vec![ResourceClaim::write_with_policy(
                    proc_key,
                    EpochPolicy::AuthorizedBoundedGap {
                        expected_epoch: 1,
                        max_gap: 1,
                    },
                    true,
                )],
                Duration::from_secs(1),
            )
            .unwrap();
        scheduler.release(bounded.id).unwrap();
    }

    #[test]
    fn cancellation_and_queue_capacity_limits() {
        let scheduler = ResourceScheduler::new(SchedulerConfig {
            max_pending_global: 1,
            max_pending_per_owner: 1,
            max_pending_per_resource: 1,
            ..Default::default()
        });
        let key = ResourceKey::Clipboard("sys".into());
        let hold = scheduler
            .acquire(
                "holder",
                vec![ResourceClaim::write(key.clone(), 0)],
                Duration::from_secs(1),
            )
            .unwrap();

        let token = CancellationToken::new();
        let s_wait = scheduler.clone();
        let k_wait = key.clone();
        let t_wait = token.clone();
        let h_wait = thread::spawn(move || {
            s_wait.acquire_cancellable(
                "waiter-1",
                vec![ResourceClaim::write(k_wait, 0)],
                Duration::from_secs(5),
                &t_wait,
            )
        });

        while scheduler.snapshot().pending_waiters < 1 {
            thread::sleep(Duration::from_millis(2));
        }

        // Second waiter hits max_pending_global=1 -> retryable QueueFull.
        let full = scheduler
            .acquire(
                "waiter-2",
                vec![ResourceClaim::write(key, 0)],
                Duration::from_secs(1),
            )
            .unwrap_err();
        assert_eq!(full.code(), StrikeErrorCode::QueueFull);
        assert!(full.retryability().is_safe_auto_retry());

        // Cancel waiter-1 -> returns Cancelled promptly.
        token.cancel();
        let cancelled = h_wait.join().unwrap().unwrap_err();
        assert_eq!(cancelled.code(), StrikeErrorCode::Cancelled);

        scheduler.release(hold.id).unwrap();
    }

    #[test]
    fn epoch_advance_many_is_atomic_and_shutdown_wakes_waiters() {
        let scheduler = ResourceScheduler::new(SchedulerConfig {
            allow_bounded_gap: false,
            ..Default::default()
        });
        let a = ResourceKey::Desktop("main".into());
        let b = ResourceKey::Window(7);

        // Bounded gap refused when disabled in config.
        let unsupported = scheduler
            .acquire(
                "o1",
                vec![ResourceClaim::write_with_policy(
                    a.clone(),
                    EpochPolicy::AuthorizedBoundedGap {
                        expected_epoch: 0,
                        max_gap: 2,
                    },
                    true,
                )],
                Duration::from_secs(1),
            )
            .unwrap_err();
        assert_eq!(unsupported.code(), StrikeErrorCode::UnsupportedCapability);

        // Lease holds Write(a) and Read(b). Advancing [a, b] MUST fail atomically without bumping a!
        let lease = scheduler
            .acquire(
                "o1",
                vec![
                    ResourceClaim::write(a.clone(), 0),
                    ResourceClaim::read(b.clone()),
                ],
                Duration::from_secs(1),
            )
            .unwrap();
        assert_eq!(scheduler.lease_owner(lease.id).as_deref(), Some("o1"));

        let err = scheduler
            .ensure_epoch_advance_many(
                lease.id,
                &[a.clone(), b.clone()],
                0,
                EpochDispatchState::Started,
            )
            .unwrap_err();
        assert_eq!(err.code(), StrikeErrorCode::InvalidRequest);
        assert_eq!(
            scheduler.current_epoch(&a),
            0,
            "failed batch epoch advance must not partially mutate earlier keys"
        );

        // Blocked waiter wakes promptly with Cancelled on shutdown.
        let s_bg = scheduler.clone();
        let a_bg = a.clone();
        let waiter = thread::spawn(move || {
            s_bg.acquire(
                "blocked-owner",
                vec![ResourceClaim::write(a_bg, 0)],
                Duration::from_secs(5),
            )
        });
        while scheduler.snapshot().pending_waiters < 1 {
            thread::sleep(Duration::from_millis(2));
        }
        scheduler.shutdown();
        assert_eq!(
            waiter.join().unwrap().unwrap_err().code(),
            StrikeErrorCode::Cancelled
        );
        assert!(scheduler.snapshot().closed);
        assert_eq!(
            scheduler
                .try_acquire("after-close", vec![ResourceClaim::read(a)])
                .unwrap_err()
                .code(),
            StrikeErrorCode::Cancelled
        );
    }
}
