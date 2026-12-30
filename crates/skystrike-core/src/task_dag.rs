//! Evidence-cited DAG task planner, Kahn cycle validation, `ResourceLockSet` parallel
//! scheduling, versioned plan snapshots (`v1..vN`), mid-flight `InjectCorrection` steering,
//! `TurnOutcome` control flow, and `SKILL.md` `SkillLibrary` (`## Planning` / `## Verification`).
//!
//! Pure-Rust zero-`unsafe` orchestration kernel designed to execute disjoint `TerminalUse` and
//! `BrowserUse` steps concurrently while serializing exclusive `ComputerUse` desktop work.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::scheduler::ResourceKey;

/// Maximum number of skills assignable to a single [`PlanStep`].
pub const MAX_ASSIGNED_SKILLS: usize = 3;

/// Maximum length of a step or skill identifier.
pub const MAX_IDENTIFIER_LEN: usize = 128;

/// Maximum length of a skill catalog description.
pub const MAX_SKILL_DESCRIPTION_LEN: usize = 1024;

/// Maximum steps allowed in a single [`TaskDag`] by default.
pub const DEFAULT_MAX_PLAN_STEPS: usize = 32;

/// Execution capability profile governing a [`PlanStep`]'s tool surface and resource locks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepProfile {
    ComputerUse,
    BrowserUse,
    TerminalUse,
}

impl StepProfile {
    /// Canonical string identifier matching `SKILL.md` frontmatter `profiles`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ComputerUse => "computer_use",
            Self::BrowserUse => "browser_use",
            Self::TerminalUse => "terminal_use",
        }
    }

    /// Parses a profile string from `SKILL.md` or plan proposals.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "computer_use" => Some(Self::ComputerUse),
            "browser_use" => Some(Self::BrowserUse),
            "terminal_use" => Some(Self::TerminalUse),
            _ => None,
        }
    }

    /// Default [`ResourceLockSet`] claimed by a step with this profile.
    ///
    /// - `ComputerUse` claims `DESKTOP | TERMINAL | BROWSER | WORKSPACE` because foreground UI
    ///   input can affect any visible browser or terminal window.
    /// - `BrowserUse` claims `BROWSER`.
    /// - `TerminalUse` claims `TERMINAL | WORKSPACE`.
    ///
    /// Consequently, independent `BrowserUse` and `TerminalUse` steps have disjoint lock sets
    /// and execute concurrently in parallel batches.
    pub const fn default_locks(self) -> ResourceLockSet {
        match self {
            Self::ComputerUse => ResourceLockSet::ALL,
            Self::BrowserUse => ResourceLockSet::BROWSER,
            Self::TerminalUse => ResourceLockSet::TERMINAL.union(ResourceLockSet::WORKSPACE),
        }
    }
}

impl fmt::Display for StepProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Compact pure-Rust bitflags describing mutually exclusive execution domains:
/// `DESKTOP | TERMINAL | BROWSER | WORKSPACE`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ResourceLockSet(u8);

impl ResourceLockSet {
    pub const NONE: Self = Self(0);
    pub const DESKTOP: Self = Self(1 << 0);
    pub const TERMINAL: Self = Self(1 << 1);
    pub const BROWSER: Self = Self(1 << 2);
    pub const WORKSPACE: Self = Self(1 << 3);
    pub const ALL: Self = Self(0b0000_1111);

    /// Constructs from raw bits masked to known flags.
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & Self::ALL.0)
    }

    /// Returns the raw underlying bitmask.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` when no locks are held.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` when `self` contains all bits in `other`.
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` when `self` and `other` share at least one lock bit.
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns the union of two lock sets (`const`-friendly).
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the intersection of two lock sets (`const`-friendly).
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Maps active bits to deterministic [`ResourceKey`]s for [`crate::scheduler::ResourceScheduler`].
    pub fn to_resource_keys(self) -> Vec<ResourceKey> {
        let mut keys = Vec::new();
        if self.contains(Self::DESKTOP) {
            keys.push(ResourceKey::desktop_primary());
        }
        if self.contains(Self::BROWSER) {
            keys.push(ResourceKey::Browser("isolated".to_owned()));
        }
        if self.contains(Self::TERMINAL) {
            keys.push(ResourceKey::Process(0));
        }
        if self.contains(Self::WORKSPACE) {
            keys.push(ResourceKey::Desktop("workspace".to_owned()));
        }
        keys
    }
}

impl BitOr for ResourceLockSet {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for ResourceLockSet {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for ResourceLockSet {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for ResourceLockSet {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl fmt::Display for ResourceLockSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("NONE");
        }
        let mut parts = Vec::new();
        if self.contains(Self::DESKTOP) {
            parts.push("DESKTOP");
        }
        if self.contains(Self::TERMINAL) {
            parts.push("TERMINAL");
        }
        if self.contains(Self::BROWSER) {
            parts.push("BROWSER");
        }
        if self.contains(Self::WORKSPACE) {
            parts.push("WORKSPACE");
        }
        f.write_str(&parts.join(" | "))
    }
}

/// Errors produced when validating or mutating a [`TaskDag`] or [`PlanLifecycle`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum DagError {
    #[error("plan must contain at least one step")]
    EmptyPlan,
    #[error("plan contains {count} steps, exceeding maximum {max}")]
    StepLimitExceeded { count: usize, max: usize },
    #[error("invalid step identifier `{0}`")]
    InvalidStepId(String),
    #[error("duplicate step identifier `{0}`")]
    DuplicateStepId(String),
    #[error("step `{step_id}` must provide description and profile unless reuse=true")]
    MissingStepDefinition { step_id: String },
    #[error("step `{step_id}` contains duplicate dependency `{dep_id}`")]
    DuplicateDependency { step_id: String, dep_id: String },
    #[error("step `{step_id}` depends on itself")]
    SelfDependency { step_id: String },
    #[error("step `{step_id}` depends on unknown step `{dep_id}`")]
    UnknownDependency { step_id: String, dep_id: String },
    #[error("plan dependency graph contains a cycle involving: {}", involved.join(", "))]
    CycleDetected { involved: Vec<String> },
    #[error("replacement rejected (invalid_result_reuse): step `{step_id}` cannot be reused")]
    InvalidResultReuse { step_id: String },
    #[error("replacement rejected (step_id_already_attempted): step `{step_id}` already ran")]
    StepIdAlreadyAttempted { step_id: String },
    #[error(
        "replacement rejected (unchanged_failed_plan): step `{step_id}` repeats a failed step unchanged"
    )]
    UnchangedFailedPlan { step_id: String },
    #[error(
        "replacement rejected (unchanged_plan): all steps are reused so no new work is scheduled"
    )]
    UnchangedPlan,
    #[error("skill assignment error for step `{step_id}`: {reason}")]
    SkillAssignment { step_id: String, reason: String },
    #[error("invalid mid-flight correction: {0}")]
    InvalidCorrection(String),
    #[error("no active plan snapshot exists")]
    NoActivePlan,
}

/// Validates a step identifier (`^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$`).
pub fn is_valid_step_id(id: &str) -> bool {
    if id.is_empty() || id.len() > MAX_IDENTIFIER_LEN {
        return false;
    }
    let bytes = id.as_bytes();
    if !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// Individual step node inside a [`TaskDag`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanStep {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<StepProfile>,
    #[serde(default)]
    pub dependencies: Vec<String>,
    #[serde(default)]
    pub reuse: bool,
    #[serde(default)]
    pub skill_ids: Vec<String>,
    /// Optional explicit extra resource locks (e.g. a Browser download writing into `WORKSPACE`).
    #[serde(default)]
    pub extra_locks: ResourceLockSet,
}

impl PlanStep {
    /// Constructs a new non-reused step with description and profile.
    pub fn new(
        id: impl Into<String>,
        profile: StepProfile,
        description: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            description: Some(description.into()),
            profile: Some(profile),
            dependencies: Vec::new(),
            reuse: false,
            skill_ids: Vec::new(),
            extra_locks: ResourceLockSet::NONE,
        }
    }

    /// Constructs a reused reference pointing to a previously completed step ID.
    pub fn reused(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            description: None,
            profile: None,
            dependencies: Vec::new(),
            reuse: true,
            skill_ids: Vec::new(),
            extra_locks: ResourceLockSet::NONE,
        }
    }

    /// Adds step dependencies.
    pub fn with_dependencies(mut self, deps: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.dependencies = deps.into_iter().map(Into::into).collect();
        self
    }

    /// Assigns skill IDs to this step.
    pub fn with_skills(mut self, skills: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.skill_ids = skills.into_iter().map(Into::into).collect();
        self
    }

    /// Adds extra explicit resource locks beyond the profile default.
    pub const fn with_extra_locks(mut self, locks: ResourceLockSet) -> Self {
        self.extra_locks = self.extra_locks.union(locks);
        self
    }

    /// Computes total [`ResourceLockSet`] required to run this step.
    pub const fn effective_locks(&self) -> ResourceLockSet {
        let base = match self.profile {
            Some(profile) => profile.default_locks(),
            None => ResourceLockSet::ALL,
        };
        base.union(self.extra_locks)
    }
}

/// Directed acyclic execution graph validated with Kahn topological sort.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskDag {
    steps: Vec<PlanStep>,
}

impl TaskDag {
    /// Validates `steps` (uniqueness, references, Kahn acyclicity, optional skill library checks)
    /// and constructs a [`TaskDag`].
    pub fn new(steps: Vec<PlanStep>, max_steps: usize) -> Result<Self, DagError> {
        let dag = Self { steps };
        dag.validate(max_steps, None)?;
        Ok(dag)
    }

    /// Validates `steps` against both DAG invariants and a [`SkillLibrary`].
    pub fn new_with_skills(
        steps: Vec<PlanStep>,
        max_steps: usize,
        skills: &SkillLibrary,
    ) -> Result<Self, DagError> {
        let dag = Self { steps };
        dag.validate(max_steps, Some(skills))?;
        Ok(dag)
    }

    /// Immutable slice of steps in plan order.
    pub fn steps(&self) -> &[PlanStep] {
        &self.steps
    }

    /// Mutable access used internally during reuse resolution before re-validation.
    pub fn step(&self, id: &str) -> Option<&PlanStep> {
        self.steps.iter().find(|s| s.id == id)
    }

    /// Returns all step IDs in this DAG.
    pub fn step_ids(&self) -> BTreeSet<String> {
        self.steps.iter().map(|s| s.id.clone()).collect()
    }

    /// Validates structural invariants, Kahn topological acyclicity, and optional skill checks.
    pub fn validate(
        &self,
        max_steps: usize,
        skills: Option<&SkillLibrary>,
    ) -> Result<Vec<String>, DagError> {
        if self.steps.is_empty() {
            return Err(DagError::EmptyPlan);
        }
        if self.steps.len() > max_steps {
            return Err(DagError::StepLimitExceeded {
                count: self.steps.len(),
                max: max_steps,
            });
        }

        let mut ids = BTreeSet::new();
        for step in &self.steps {
            if !is_valid_step_id(&step.id) {
                return Err(DagError::InvalidStepId(step.id.clone()));
            }
            if !ids.insert(step.id.as_str()) {
                return Err(DagError::DuplicateStepId(step.id.clone()));
            }
            if !step.reuse {
                let has_desc = step
                    .description
                    .as_deref()
                    .is_some_and(|d| !d.trim().is_empty());
                if !has_desc || step.profile.is_none() {
                    return Err(DagError::MissingStepDefinition {
                        step_id: step.id.clone(),
                    });
                }
            }
        }

        for step in &self.steps {
            let mut seen_deps = BTreeSet::new();
            for dep in &step.dependencies {
                if dep == &step.id {
                    return Err(DagError::SelfDependency {
                        step_id: step.id.clone(),
                    });
                }
                if !seen_deps.insert(dep.as_str()) {
                    return Err(DagError::DuplicateDependency {
                        step_id: step.id.clone(),
                        dep_id: dep.clone(),
                    });
                }
                if !ids.contains(dep.as_str()) {
                    return Err(DagError::UnknownDependency {
                        step_id: step.id.clone(),
                        dep_id: dep.clone(),
                    });
                }
            }

            if !step.reuse && !step.skill_ids.is_empty() {
                if step.skill_ids.len() > MAX_ASSIGNED_SKILLS {
                    return Err(DagError::SkillAssignment {
                        step_id: step.id.clone(),
                        reason: format!("assign at most {MAX_ASSIGNED_SKILLS} skills per step"),
                    });
                }
                let unique: BTreeSet<&str> = step.skill_ids.iter().map(String::as_str).collect();
                if unique.len() != step.skill_ids.len() {
                    return Err(DagError::SkillAssignment {
                        step_id: step.id.clone(),
                        reason: "assigned skills must be unique".to_owned(),
                    });
                }
                if let (Some(lib), Some(profile)) = (skills, step.profile) {
                    lib.check_assignment(&step.skill_ids, profile)
                        .map_err(|err| DagError::SkillAssignment {
                            step_id: step.id.clone(),
                            reason: err.to_string(),
                        })?;
                }
            }
        }

        self.kahn_topological_order()
    }

    /// Runs deterministic Kahn topological sort (`BTreeSet` zero-indegree frontier).
    /// Returns [`DagError::CycleDetected`] listing every node participating in or blocked by a cycle.
    pub fn kahn_topological_order(&self) -> Result<Vec<String>, DagError> {
        let mut in_degree: BTreeMap<&str, usize> = BTreeMap::new();
        let mut dependents: BTreeMap<&str, Vec<&str>> = BTreeMap::new();

        for step in &self.steps {
            in_degree.insert(step.id.as_str(), step.dependencies.len());
            dependents.entry(step.id.as_str()).or_default();
        }
        for step in &self.steps {
            for dep in &step.dependencies {
                dependents
                    .entry(dep.as_str())
                    .or_default()
                    .push(step.id.as_str());
            }
        }

        let mut ready: BTreeSet<&str> = in_degree
            .iter()
            .filter_map(|(&id, &deg)| (deg == 0).then_some(id))
            .collect();

        let mut order = Vec::with_capacity(self.steps.len());
        while let Some(next) = ready.pop_first() {
            order.push(next.to_owned());
            if let Some(children) = dependents.get(next) {
                for &child in children {
                    if let Some(deg) = in_degree.get_mut(child) {
                        *deg = deg.saturating_sub(1);
                        if *deg == 0 {
                            ready.insert(child);
                        }
                    }
                }
            }
        }

        if order.len() != self.steps.len() {
            let involved: Vec<String> = in_degree
                .into_iter()
                .filter(|&(_, deg)| deg > 0)
                .map(|(id, _)| id.to_owned())
                .collect();
            return Err(DagError::CycleDetected { involved });
        }

        Ok(order)
    }

    /// Selects the maximal conflict-free batch of ready steps that can run concurrently
    /// given `completed`, `in_flight`, currently held `active_locks`, and `max_parallel`.
    pub fn select_ready_batch(
        &self,
        completed: &BTreeSet<String>,
        in_flight: &BTreeSet<String>,
        active_locks: ResourceLockSet,
        max_parallel: usize,
    ) -> Vec<&PlanStep> {
        if max_parallel == 0 {
            return Vec::new();
        }
        let mut batch = Vec::new();
        let mut held = active_locks;

        for step in &self.steps {
            if batch.len() >= max_parallel {
                break;
            }
            if completed.contains(&step.id) || in_flight.contains(&step.id) {
                continue;
            }
            let deps_met = step.dependencies.iter().all(|d| completed.contains(d));
            if !deps_met {
                continue;
            }
            let locks = step.effective_locks();
            if !held.intersects(locks) {
                held |= locks;
                batch.push(step);
            }
        }

        batch
    }

    /// Returns transitive dependencies of `step_id` (useful for scoped step-ledger context).
    pub fn transitive_dependencies(&self, step_id: &str) -> BTreeSet<String> {
        let mut visited = BTreeSet::new();
        let mut stack: Vec<&str> = self
            .step(step_id)
            .map(|s| s.dependencies.iter().map(String::as_str).collect())
            .unwrap_or_default();

        while let Some(dep) = stack.pop() {
            if visited.insert(dep.to_owned())
                && let Some(step) = self.step(dep)
            {
                for parent in &step.dependencies {
                    stack.push(parent.as_str());
                }
            }
        }
        visited
    }
}

/// Terminal disposition returned inside [`TurnOutcome::Terminal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalStatus {
    Completed,
    Blocked,
    Failed,
    Cancelled,
}

/// High-level state-machine transition emitted by each orchestrator turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum TurnOutcome {
    /// Proceed to the next ready batch or replanning pass.
    Continue {
        next_step_ids: Vec<String>,
        reason: String,
    },
    /// Pause cleanly until the user answers a clarification or approval request.
    SuspendForFeedback {
        request_id: String,
        question: String,
        pending_step_ids: Vec<String>,
    },
    /// End the task cleanly with an assessed or halted terminal status.
    Terminal {
        status: TerminalStatus,
        summary: String,
    },
}

/// Monotonic version tag (`v1`, `v2`, ..., `vN`) stamped onto each activated [`PlanSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PlanVersion(pub u32);

impl PlanVersion {
    pub const V1: Self = Self(1);

    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }

    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

impl fmt::Display for PlanVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

/// Immutable versioned snapshot of an activated plan (`v1..vN`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanSnapshot {
    pub version: PlanVersion,
    pub dag: TaskDag,
    pub reason: String,
    pub created_at_ms: u64,
    pub requirements: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correction_id: Option<String>,
}

/// Mid-flight user or critic steering directive injected while a plan is active.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InjectCorrection {
    pub correction_id: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_step_id: Option<String>,
    #[serde(default)]
    pub invalidate_steps: Vec<String>,
    #[serde(default)]
    pub add_requirements: Vec<String>,
    pub injected_at_ms: u64,
}

/// Authoritative recorded definition for any step ever activated, enabling safe reuse or
/// restoration of dropped evidence steps across replan generations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordedStepDefinition {
    pub id: String,
    pub description: String,
    pub profile: StepProfile,
    pub skill_ids: Vec<String>,
    pub extra_locks: ResourceLockSet,
}

/// Tracks versioned plan snapshots (`v1..vN`), step history, and mid-flight [`InjectCorrection`]s.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PlanLifecycle {
    snapshots: Vec<PlanSnapshot>,
    recorded_definitions: BTreeMap<String, RecordedStepDefinition>,
    requirements: Vec<String>,
    pending_corrections: Vec<InjectCorrection>,
    applied_correction_ids: BTreeSet<String>,
    invalidated_steps: BTreeSet<String>,
    needs_replan: bool,
    max_steps: usize,
}

impl PlanLifecycle {
    /// Creates a new lifecycle controller with a step-count ceiling.
    pub fn new(max_steps: usize) -> Self {
        Self {
            snapshots: Vec::new(),
            recorded_definitions: BTreeMap::new(),
            requirements: Vec::new(),
            pending_corrections: Vec::new(),
            applied_correction_ids: BTreeSet::new(),
            invalidated_steps: BTreeSet::new(),
            needs_replan: true,
            max_steps: max_steps.max(1),
        }
    }

    /// Returns all activated snapshots in version order (`v1..vN`).
    pub fn snapshots(&self) -> &[PlanSnapshot] {
        &self.snapshots
    }

    /// Looks up a specific plan snapshot by [`PlanVersion`].
    pub fn snapshot(&self, version: PlanVersion) -> Option<&PlanSnapshot> {
        self.snapshots.iter().find(|s| s.version == version)
    }

    /// Returns the currently active (latest) plan snapshot.
    pub fn active_snapshot(&self) -> Option<&PlanSnapshot> {
        self.snapshots.last()
    }

    /// Returns accumulated user requirements across initial prompt, responses, and corrections.
    pub fn requirements(&self) -> &[String] {
        &self.requirements
    }

    /// Returns `true` when an initial plan or mid-flight correction requires replanning.
    pub const fn needs_replan(&self) -> bool {
        self.needs_replan
    }

    /// Pending mid-flight corrections awaiting incorporation into the next plan version.
    pub fn pending_corrections(&self) -> &[InjectCorrection] {
        &self.pending_corrections
    }

    /// Steps invalidated by mid-flight [`InjectCorrection`]s.
    pub fn invalidated_steps(&self) -> &BTreeSet<String> {
        &self.invalidated_steps
    }

    /// Looks up the authoritative historical definition of any step ID ever activated.
    pub fn recorded_definition(&self, step_id: &str) -> Option<&RecordedStepDefinition> {
        self.recorded_definitions.get(step_id)
    }

    /// Activates the initial `v1` plan snapshot.
    pub fn activate_initial(
        &mut self,
        dag: TaskDag,
        initial_requirements: Vec<String>,
        skills: Option<&SkillLibrary>,
        now_ms: u64,
    ) -> Result<&PlanSnapshot, DagError> {
        dag.validate(self.max_steps, skills)?;
        for step in dag.steps() {
            if step.reuse {
                return Err(DagError::InvalidResultReuse {
                    step_id: step.id.clone(),
                });
            }
        }
        self.merge_requirements(initial_requirements);
        self.record_definitions(dag.steps());
        self.needs_replan = false;

        let snapshot = PlanSnapshot {
            version: PlanVersion::V1,
            dag,
            reason: "initial_plan".to_owned(),
            created_at_ms: now_ms,
            requirements: self.requirements.clone(),
            correction_id: None,
        };
        self.snapshots.push(snapshot);
        Ok(self.snapshots.last().expect("snapshot pushed"))
    }

    /// Queues a mid-flight [`InjectCorrection`] steering message without discarding prior snapshots.
    pub fn inject_correction(&mut self, correction: InjectCorrection) -> Result<(), DagError> {
        if correction.correction_id.trim().is_empty() {
            return Err(DagError::InvalidCorrection(
                "correction_id must be non-empty".to_owned(),
            ));
        }
        if correction.message.trim().is_empty() {
            return Err(DagError::InvalidCorrection(
                "correction message must be non-empty".to_owned(),
            ));
        }
        if self
            .applied_correction_ids
            .contains(&correction.correction_id)
            || self
                .pending_corrections
                .iter()
                .any(|c| c.correction_id == correction.correction_id)
        {
            return Err(DagError::InvalidCorrection(format!(
                "duplicate correction_id `{}`",
                correction.correction_id
            )));
        }
        if let Some(target) = &correction.target_step_id {
            self.invalidated_steps.insert(target.clone());
        }
        for step_id in &correction.invalidate_steps {
            self.invalidated_steps.insert(step_id.clone());
        }
        self.merge_requirements(correction.add_requirements.clone());
        self.pending_corrections.push(correction);
        self.needs_replan = true;
        Ok(())
    }

    /// Validates and activates a replacement plan (`v(N+1)`), resolving `reuse = true` steps
    /// against authoritative recorded definitions and enforcing anti-loop replacement rules.
    #[allow(clippy::too_many_arguments)]
    pub fn activate_replacement(
        &mut self,
        mut proposed_steps: Vec<PlanStep>,
        reason: impl Into<String>,
        new_requirements: Vec<String>,
        reusable_step_ids: &BTreeSet<String>,
        attempted_step_ids: &BTreeSet<String>,
        failed_step_ids: &BTreeSet<String>,
        skills: Option<&SkillLibrary>,
        now_ms: u64,
    ) -> Result<&PlanSnapshot, DagError> {
        let Some(prev_snapshot) = self.snapshots.last().cloned() else {
            let dag = TaskDag::new(proposed_steps, self.max_steps)?;
            return self.activate_initial(dag, new_requirements, skills, now_ms);
        };

        // Resolve reused steps from authoritative history.
        for step in &mut proposed_steps {
            if step.reuse {
                if !reusable_step_ids.contains(&step.id)
                    || self.invalidated_steps.contains(&step.id)
                {
                    return Err(DagError::InvalidResultReuse {
                        step_id: step.id.clone(),
                    });
                }
                let Some(recorded) = self.recorded_definitions.get(&step.id) else {
                    return Err(DagError::InvalidResultReuse {
                        step_id: step.id.clone(),
                    });
                };
                step.description = Some(recorded.description.clone());
                step.profile = Some(recorded.profile);
                step.skill_ids = recorded.skill_ids.clone();
                step.extra_locks = recorded.extra_locks;
            } else if attempted_step_ids.contains(&step.id) {
                return Err(DagError::StepIdAlreadyAttempted {
                    step_id: step.id.clone(),
                });
            }
        }

        // Prevent repeating a failed step unchanged or proposing an all-reused no-op plan.
        for step in &proposed_steps {
            if !step.reuse {
                for prev in prev_snapshot.dag.steps() {
                    if failed_step_ids.contains(&prev.id)
                        && prev.description == step.description
                        && prev.profile == step.profile
                    {
                        return Err(DagError::UnchangedFailedPlan {
                            step_id: step.id.clone(),
                        });
                    }
                }
            }
        }

        if proposed_steps.iter().all(|s| s.reuse) {
            return Err(DagError::UnchangedPlan);
        }

        let dag = match skills {
            Some(lib) => TaskDag::new_with_skills(proposed_steps, self.max_steps, lib)?,
            None => TaskDag::new(proposed_steps, self.max_steps)?,
        };

        self.merge_requirements(new_requirements);
        self.record_definitions(dag.steps());

        let last_correction_id = self
            .pending_corrections
            .last()
            .map(|c| c.correction_id.clone());
        for corr in self.pending_corrections.drain(..) {
            self.applied_correction_ids.insert(corr.correction_id);
        }
        self.invalidated_steps.clear();
        self.needs_replan = false;

        let next_version = prev_snapshot.version.next();
        let snapshot = PlanSnapshot {
            version: next_version,
            dag,
            reason: reason.into(),
            created_at_ms: now_ms,
            requirements: self.requirements.clone(),
            correction_id: last_correction_id,
        };
        self.snapshots.push(snapshot);
        Ok(self.snapshots.last().expect("snapshot pushed"))
    }

    /// Restores dropped completed steps into the active plan as `reuse = true` references
    /// (creating `v(N+1)`) so the Assessor can cite their recorded observations without re-running them.
    pub fn restore_dropped_steps(
        &mut self,
        step_ids: &[String],
        now_ms: u64,
    ) -> Result<&PlanSnapshot, DagError> {
        let Some(prev) = self.snapshots.last().cloned() else {
            return Err(DagError::NoActivePlan);
        };
        let mut steps = prev.dag.steps().to_vec();
        let active_ids = prev.dag.step_ids();

        for step_id in step_ids {
            if active_ids.contains(step_id) {
                continue;
            }
            let Some(recorded) = self.recorded_definitions.get(step_id) else {
                return Err(DagError::InvalidResultReuse {
                    step_id: step_id.clone(),
                });
            };
            steps.push(PlanStep {
                id: recorded.id.clone(),
                description: Some(recorded.description.clone()),
                profile: Some(recorded.profile),
                dependencies: Vec::new(),
                reuse: true,
                skill_ids: recorded.skill_ids.clone(),
                extra_locks: recorded.extra_locks,
            });
        }

        let dag = TaskDag::new(
            steps,
            self.max_steps.max(prev.dag.steps().len() + step_ids.len()),
        )?;
        let snapshot = PlanSnapshot {
            version: prev.version.next(),
            dag,
            reason: "evidence_steps_restored".to_owned(),
            created_at_ms: now_ms,
            requirements: self.requirements.clone(),
            correction_id: None,
        };
        self.snapshots.push(snapshot);
        Ok(self.snapshots.last().expect("snapshot pushed"))
    }

    fn merge_requirements(&mut self, incoming: Vec<String>) {
        for req in incoming {
            let trimmed = req.trim();
            if !trimmed.is_empty() && !self.requirements.iter().any(|existing| existing == trimmed)
            {
                self.requirements.push(trimmed.to_owned());
            }
        }
    }

    fn record_definitions(&mut self, steps: &[PlanStep]) {
        for step in steps {
            if let (Some(desc), Some(profile)) = (&step.description, step.profile) {
                self.recorded_definitions.insert(
                    step.id.clone(),
                    RecordedStepDefinition {
                        id: step.id.clone(),
                        description: desc.clone(),
                        profile,
                        skill_ids: step.skill_ids.clone(),
                        extra_locks: step.extra_locks,
                    },
                );
            }
        }
    }
}

/// Classification of a `SKILL.md` package.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillKind {
    Planning,
    Execution,
}

/// Parsed `SKILL.md` entry with extracted `## Planning` and `## Verification` hooks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillDefinition {
    pub name: String,
    pub description: String,
    pub kind: SkillKind,
    pub profiles: Vec<StepProfile>,
    pub body: String,
    pub planning_hook: Option<String>,
    pub verification_hook: Option<String>,
}

impl SkillDefinition {
    /// Formats the full skill instruction payload handed to an assigned step executor.
    pub fn instructions(&self) -> String {
        if self.body.is_empty() {
            format!("# Skill: {}", self.name)
        } else {
            format!("# Skill: {}\n\n{}", self.name, self.body)
        }
    }
}

/// Compact catalog view shown to the Planner (never dumps full skill bodies).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillCatalogEntry {
    pub name: String,
    pub description: String,
    pub kind: SkillKind,
    pub profiles: Vec<StepProfile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planning_notes: Option<String>,
}

/// Errors encountered while parsing or validating `SKILL.md` definitions.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SkillError {
    #[error("missing YAML frontmatter bounded by --- delimiters")]
    MissingFrontmatter,
    #[error("invalid frontmatter line: {0}")]
    InvalidFrontmatter(String),
    #[error("invalid skill name `{0}` (must match directory and [a-z0-9-]+, <= 64 chars)")]
    InvalidName(String),
    #[error("skill description is required and must be at most {MAX_SKILL_DESCRIPTION_LEN} chars")]
    InvalidDescription,
    #[error("invalid skill kind `{0}` (expected planning or execution)")]
    InvalidKind(String),
    #[error("invalid or empty skill profiles: {0}")]
    InvalidProfiles(String),
    #[error("unknown skill `{0}`")]
    UnknownSkill(String),
    #[error("skill `{skill}` is not available for profile `{profile}`")]
    ProfileMismatch { skill: String, profile: StepProfile },
    #[error("step may assign at most {MAX_ASSIGNED_SKILLS} unique skills")]
    TooManyOrDuplicateSkills,
    #[error("I/O error reading skill library: {0}")]
    Io(String),
}

/// Registry of parsed `SKILL.md` definitions exposing `## Planning` and `## Verification` hooks.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillLibrary {
    skills: BTreeMap<String, SkillDefinition>,
}

impl SkillLibrary {
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads every `<subdir>/SKILL.md` inside `dir`, failing loudly on any malformed skill.
    pub fn load_from_dir(dir: &Path) -> Result<Self, SkillError> {
        let mut library = Self::new();
        if !dir.is_dir() {
            return Ok(library);
        }
        let mut entries: Vec<_> = fs::read_dir(dir)
            .map_err(|e| SkillError::Io(e.to_string()))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| SkillError::Io(e.to_string()))?;
        entries.sort_by_key(|entry| entry.file_name());

        for entry in entries {
            let path = entry.path();
            let skill_file = path.join("SKILL.md");
            if skill_file.is_file() {
                let dir_name = entry.file_name().to_string_lossy().into_owned();
                let raw = fs::read_to_string(&skill_file)
                    .map_err(|e| SkillError::Io(format!("{}: {e}", skill_file.display())))?;
                let parsed = parse_skill_markdown(&raw, Some(&dir_name))?;
                library.skills.insert(parsed.name.clone(), parsed);
            }
        }
        Ok(library)
    }

    /// Parses and registers a `SKILL.md` document directly from markdown text.
    pub fn register_markdown(
        &mut self,
        expected_dir_name: Option<&str>,
        markdown: &str,
    ) -> Result<&SkillDefinition, SkillError> {
        let parsed = parse_skill_markdown(markdown, expected_dir_name)?;
        let name = parsed.name.clone();
        self.skills.insert(name.clone(), parsed);
        Ok(self.skills.get(&name).expect("inserted skill"))
    }

    pub fn get(&self, name: &str) -> Option<&SkillDefinition> {
        self.skills.get(name)
    }

    pub fn len(&self) -> usize {
        self.skills.len()
    }

    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    /// Returns all skills compatible with `profile`.
    pub fn skills_for(&self, profile: StepProfile) -> Vec<&SkillDefinition> {
        self.skills
            .values()
            .filter(|s| s.profiles.contains(&profile))
            .collect()
    }

    /// Returns the planner catalog containing names, descriptions, profiles, and `## Planning` hooks.
    pub fn planner_catalog(&self) -> Vec<SkillCatalogEntry> {
        self.skills
            .values()
            .map(|skill| SkillCatalogEntry {
                name: skill.name.clone(),
                description: skill.description.clone(),
                kind: skill.kind,
                profiles: skill.profiles.clone(),
                planning_notes: skill.planning_hook.clone(),
            })
            .collect()
    }

    /// Validates that `skill_ids` are unique, bounded by [`MAX_ASSIGNED_SKILLS`], exist in the
    /// library, and serve `profile`.
    pub fn check_assignment(
        &self,
        skill_ids: &[String],
        profile: StepProfile,
    ) -> Result<(), SkillError> {
        if skill_ids.len() > MAX_ASSIGNED_SKILLS {
            return Err(SkillError::TooManyOrDuplicateSkills);
        }
        let mut seen = BTreeSet::new();
        for name in skill_ids {
            if !seen.insert(name.as_str()) {
                return Err(SkillError::TooManyOrDuplicateSkills);
            }
            let Some(skill) = self.skills.get(name) else {
                return Err(SkillError::UnknownSkill(name.clone()));
            };
            if !skill.profiles.contains(&profile) {
                return Err(SkillError::ProfileMismatch {
                    skill: name.clone(),
                    profile,
                });
            }
        }
        Ok(())
    }

    /// Collects `## Verification` hooks for each assigned skill to hand to the Assessor.
    pub fn verification_hooks(&self, skill_ids: &[String]) -> BTreeMap<String, String> {
        let mut hooks = BTreeMap::new();
        for name in skill_ids {
            if let Some(skill) = self.skills.get(name)
                && let Some(check) = &skill.verification_hook
            {
                hooks.insert(name.clone(), check.clone());
            }
        }
        hooks
    }

    /// Concatenates full executor instructions for all assigned skills.
    pub fn assigned_instructions(&self, skill_ids: &[String]) -> String {
        let sections: Vec<String> = skill_ids
            .iter()
            .filter_map(|name| self.skills.get(name).map(SkillDefinition::instructions))
            .collect();
        if sections.is_empty() {
            String::new()
        } else {
            format!(
                "Skills assigned to this step (guidance, not evidence of target state):\n\n{}",
                sections.join("\n\n")
            )
        }
    }
}

/// Parses a `SKILL.md` document (pure-Rust YAML frontmatter + Markdown `## Planning` /
/// `## Verification` section extraction).
pub fn parse_skill_markdown(
    raw: &str,
    expected_dir_name: Option<&str>,
) -> Result<SkillDefinition, SkillError> {
    let normalized = raw.replace("\r\n", "\n");
    let rest = normalized
        .strip_prefix("---\n")
        .ok_or(SkillError::MissingFrontmatter)?;
    let (frontmatter, body) = if let Some((fm, after)) = rest.split_once("\n---\n") {
        (fm, after)
    } else if let Some(fm) = rest.strip_suffix("\n---") {
        (fm, "")
    } else {
        return Err(SkillError::MissingFrontmatter);
    };

    let mut name: Option<String> = None;
    let mut description: Option<String> = None;
    let mut kind = SkillKind::Execution;
    let mut profiles: Option<Vec<StepProfile>> = None;
    let mut active_list_key: Option<&str> = None;
    let mut pending_profiles: Vec<String> = Vec::new();

    for raw_line in frontmatter.lines() {
        let stripped = strip_yaml_comment(raw_line).trim();
        if stripped.is_empty() {
            continue;
        }
        if let Some(item) = stripped.strip_prefix("- ") {
            if active_list_key == Some("profiles") {
                pending_profiles.push(unquote_yaml_scalar(item.trim()));
                continue;
            }
            return Err(SkillError::InvalidFrontmatter(raw_line.to_owned()));
        }

        active_list_key = None;
        let Some((key, val)) = stripped.split_once(':') else {
            return Err(SkillError::InvalidFrontmatter(raw_line.to_owned()));
        };
        let key = key.trim();
        let val = val.trim();

        match key {
            "name" => name = Some(unquote_yaml_scalar(val)),
            "description" => description = Some(unquote_yaml_scalar(val)),
            "kind" => {
                let k = unquote_yaml_scalar(val).to_ascii_lowercase();
                kind = match k.as_str() {
                    "planning" => SkillKind::Planning,
                    "execution" => SkillKind::Execution,
                    _ => return Err(SkillError::InvalidKind(k)),
                };
            }
            "profiles" => {
                if val.is_empty() {
                    active_list_key = Some("profiles");
                } else {
                    let parsed_list = parse_yaml_inline_list(val);
                    profiles = Some(parse_profiles(&parsed_list)?);
                }
            }
            _ => {}
        }
    }

    if !pending_profiles.is_empty() {
        profiles = Some(parse_profiles(&pending_profiles)?);
    }

    let resolved_name = name
        .filter(|s| !s.is_empty())
        .or_else(|| expected_dir_name.map(str::to_owned))
        .unwrap_or_default();

    if !is_valid_skill_name(&resolved_name)
        || expected_dir_name.is_some_and(|dir| dir != resolved_name)
    {
        return Err(SkillError::InvalidName(resolved_name));
    }

    let desc = description.unwrap_or_default().trim().to_owned();
    if desc.is_empty() || desc.chars().count() > MAX_SKILL_DESCRIPTION_LEN {
        return Err(SkillError::InvalidDescription);
    }

    let resolved_profiles = profiles.unwrap_or_else(|| {
        vec![
            StepProfile::ComputerUse,
            StepProfile::BrowserUse,
            StepProfile::TerminalUse,
        ]
    });
    if resolved_profiles.is_empty() {
        return Err(SkillError::InvalidProfiles(
            "empty profiles list".to_owned(),
        ));
    }

    let trimmed_body = body.trim().to_owned();
    let planning_hook = if kind == SkillKind::Planning {
        extract_markdown_h2_section(&trimmed_body, "Planning")
    } else {
        None
    };
    let verification_hook = extract_markdown_h2_section(&trimmed_body, "Verification");

    Ok(SkillDefinition {
        name: resolved_name,
        description: desc,
        kind,
        profiles: resolved_profiles,
        body: trimmed_body,
        planning_hook,
        verification_hook,
    })
}

fn is_valid_skill_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 64 {
        return false;
    }
    let bytes = name.as_bytes();
    if !bytes[0].is_ascii_lowercase() && !bytes[0].is_ascii_digit() {
        return false;
    }
    if bytes.last() == Some(&b'-') {
        return false;
    }
    let mut prev_hyphen = false;
    for &b in bytes {
        if b == b'-' {
            if prev_hyphen {
                return false;
            }
            prev_hyphen = true;
        } else if b.is_ascii_lowercase() || b.is_ascii_digit() {
            prev_hyphen = false;
        } else {
            return false;
        }
    }
    true
}

fn strip_yaml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' if !in_single
                && !in_double
                && (idx == 0 || line[..idx].ends_with(char::is_whitespace)) =>
            {
                return &line[..idx];
            }
            _ => {}
        }
    }
    line
}

fn unquote_yaml_scalar(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        trimmed[1..trimmed.len() - 1].to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn parse_yaml_inline_list(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        inner
            .split(',')
            .map(unquote_yaml_scalar)
            .filter(|s| !s.is_empty())
            .collect()
    } else {
        let scalar = unquote_yaml_scalar(trimmed);
        if scalar.is_empty() {
            Vec::new()
        } else {
            vec![scalar]
        }
    }
}

fn parse_profiles(raw: &[String]) -> Result<Vec<StepProfile>, SkillError> {
    if raw.is_empty() {
        return Err(SkillError::InvalidProfiles("empty".to_owned()));
    }
    let mut out = Vec::new();
    for item in raw {
        let Some(profile) = StepProfile::parse(item) else {
            return Err(SkillError::InvalidProfiles(item.clone()));
        };
        if !out.contains(&profile) {
            out.push(profile);
        }
    }
    Ok(out)
}

/// Extracts the body of a level-2 markdown heading (`## <title>`) up to the next `## ` heading.
pub fn extract_markdown_h2_section(markdown: &str, title: &str) -> Option<String> {
    let mut collecting = false;
    let mut collected = Vec::new();

    for line in markdown.lines() {
        if let Some(heading) = line.strip_prefix("## ") {
            if collecting {
                break;
            }
            if heading.trim() == title {
                collecting = true;
            }
            continue;
        }
        if collecting {
            collected.push(line);
        }
    }

    let joined = collected.join("\n").trim().to_owned();
    if joined.is_empty() {
        None
    } else {
        Some(joined)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kahn_topological_sort_orders_valid_dag_and_rejects_cycles() {
        let dag = TaskDag::new(
            vec![
                PlanStep::new("s3", StepProfile::ComputerUse, "Verify result")
                    .with_dependencies(["s1", "s2"]),
                PlanStep::new("s1", StepProfile::TerminalUse, "Build artifact"),
                PlanStep::new("s2", StepProfile::BrowserUse, "Open dashboard"),
            ],
            16,
        )
        .expect("valid DAG");

        let order = dag.kahn_topological_order().unwrap();
        assert_eq!(order, vec!["s1", "s2", "s3"]);

        // 2-node cycle must be rejected cleanly.
        let cycle_err = TaskDag::new(
            vec![
                PlanStep::new("a", StepProfile::TerminalUse, "Step A").with_dependencies(["b"]),
                PlanStep::new("b", StepProfile::BrowserUse, "Step B").with_dependencies(["a"]),
            ],
            16,
        )
        .unwrap_err();
        assert_eq!(
            cycle_err,
            DagError::CycleDetected {
                involved: vec!["a".into(), "b".into()]
            }
        );
    }

    #[test]
    fn resource_lock_set_schedules_disjoint_terminal_and_browser_concurrently() {
        assert!(
            !StepProfile::TerminalUse
                .default_locks()
                .intersects(StepProfile::BrowserUse.default_locks())
        );
        assert!(
            StepProfile::ComputerUse
                .default_locks()
                .intersects(StepProfile::TerminalUse.default_locks())
        );
        assert!(
            StepProfile::ComputerUse
                .default_locks()
                .intersects(StepProfile::BrowserUse.default_locks())
        );

        let dag = TaskDag::new(
            vec![
                PlanStep::new("term_1", StepProfile::TerminalUse, "Run cargo test"),
                PlanStep::new("browser_1", StepProfile::BrowserUse, "Check staging page"),
                PlanStep::new("term_2", StepProfile::TerminalUse, "Archive build"),
                PlanStep::new("desk_1", StepProfile::ComputerUse, "Click final confirm")
                    .with_dependencies(["term_1", "browser_1"]),
            ],
            16,
        )
        .unwrap();

        let completed = BTreeSet::new();
        let in_flight = BTreeSet::new();
        let batch = dag.select_ready_batch(&completed, &in_flight, ResourceLockSet::NONE, 4);
        let ids: Vec<&str> = batch.iter().map(|s| s.id.as_str()).collect();
        // term_1 (TERMINAL|WORKSPACE) + browser_1 (BROWSER) run concurrently; term_2 waits on TERMINAL.
        assert_eq!(ids, vec!["term_1", "browser_1"]);

        // Once term_1 & browser_1 finish, term_2 and desk_1 both become ready,
        // but ComputerUse locks ALL so only term_2 is selected first in plan order.
        let completed: BTreeSet<String> = ["term_1", "browser_1"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let batch2 = dag.select_ready_batch(&completed, &in_flight, ResourceLockSet::NONE, 4);
        assert_eq!(batch2.len(), 1);
        assert_eq!(batch2[0].id, "term_2");
    }

    #[test]
    fn versioned_plan_snapshots_and_mid_flight_inject_correction() {
        let mut lifecycle = PlanLifecycle::new(16);
        let v1_dag = TaskDag::new(
            vec![
                PlanStep::new("step_fetch", StepProfile::TerminalUse, "Fetch data"),
                PlanStep::new("step_upload", StepProfile::BrowserUse, "Upload draft")
                    .with_dependencies(["step_fetch"]),
            ],
            16,
        )
        .unwrap();

        let snap1 = lifecycle
            .activate_initial(v1_dag, vec!["Upload report to portal".into()], None, 100)
            .unwrap();
        assert_eq!(snap1.version, PlanVersion::V1);
        assert_eq!(snap1.version.to_string(), "v1");

        // Mid-flight correction invalidates step_upload and adds a new requirement.
        lifecycle
            .inject_correction(InjectCorrection {
                correction_id: "corr-1".into(),
                message: "Export as PDF before uploading".into(),
                target_step_id: Some("step_upload".into()),
                invalidate_steps: vec![],
                add_requirements: vec!["Output file must be PDF".into()],
                injected_at_ms: 250,
            })
            .unwrap();
        assert!(lifecycle.needs_replan());
        assert!(lifecycle.invalidated_steps().contains("step_upload"));

        // Replan v2 reuses completed step_fetch and introduces new step_pdf + step_upload_v2.
        let reusable: BTreeSet<String> = ["step_fetch".into()].into_iter().collect();
        let attempted: BTreeSet<String> = ["step_fetch".into()].into_iter().collect();
        let failed = BTreeSet::new();

        let snap2 = lifecycle
            .activate_replacement(
                vec![
                    PlanStep::reused("step_fetch"),
                    PlanStep::new(
                        "step_pdf",
                        StepProfile::TerminalUse,
                        "Convert report to PDF",
                    )
                    .with_dependencies(["step_fetch"]),
                    PlanStep::new("step_upload_v2", StepProfile::BrowserUse, "Upload PDF")
                        .with_dependencies(["step_pdf"]),
                ],
                "apply_user_correction",
                vec![],
                &reusable,
                &attempted,
                &failed,
                None,
                300,
            )
            .unwrap();
        assert_eq!(snap2.version, PlanVersion(2));
        assert_eq!(snap2.correction_id.as_deref(), Some("corr-1"));
        assert_eq!(
            snap2.dag.step("step_fetch").unwrap().profile,
            Some(StepProfile::TerminalUse)
        );
        assert_eq!(lifecycle.snapshots().len(), 2);
        assert!(lifecycle.snapshot(PlanVersion::V1).is_some());
        assert!(lifecycle.snapshot(PlanVersion(2)).is_some());
        assert_eq!(lifecycle.requirements().len(), 2);
    }

    #[test]
    fn skill_library_parses_planning_and_verification_hooks_and_validates_assignment() {
        let mut lib = SkillLibrary::new();
        let planning_md = "\
---
name: media-conversion
description: Convert audio/video assets safely with ffmpeg.
kind: planning # affects task splitting
profiles: [terminal_use]
---
Always inspect input streams before transcoding.

## Planning
Split large batch conversions into inspect -> transcode -> verify stages.

## Verification
Check output exit code is 0 and probe stream codec + non-zero duration.
";
        let exec_md = "\
---
name: form-validation
description: Fill multi-step browser forms reliably.
kind: execution
profiles:
  - browser_use
  - computer_use
---
Check every required field before submitting.

## Planning
Ignored on execution skills.

## Verification
Confirm submission banner text and updated URL.
";
        lib.register_markdown(Some("media-conversion"), planning_md)
            .unwrap();
        lib.register_markdown(Some("form-validation"), exec_md)
            .unwrap();

        let catalog = lib.planner_catalog();
        assert_eq!(catalog.len(), 2);
        let media = lib.get("media-conversion").unwrap();
        assert!(
            media
                .planning_hook
                .as_deref()
                .unwrap()
                .contains("inspect -> transcode")
        );
        assert!(
            media
                .verification_hook
                .as_deref()
                .unwrap()
                .contains("non-zero duration")
        );

        // Execution skill must NOT expose ## Planning hook.
        let form = lib.get("form-validation").unwrap();
        assert!(form.planning_hook.is_none());
        assert!(
            form.verification_hook
                .as_deref()
                .unwrap()
                .contains("submission banner")
        );

        // Profile validation rejects assigning terminal-only skill to browser_use step.
        assert!(
            lib.check_assignment(&["media-conversion".into()], StepProfile::TerminalUse)
                .is_ok()
        );
        assert!(matches!(
            lib.check_assignment(&["media-conversion".into()], StepProfile::BrowserUse),
            Err(SkillError::ProfileMismatch { .. })
        ));

        let hooks = lib.verification_hooks(&["media-conversion".into(), "form-validation".into()]);
        assert_eq!(hooks.len(), 2);
    }

    #[test]
    fn turn_outcome_variants_cover_continue_suspend_and_terminal() {
        let cont = TurnOutcome::Continue {
            next_step_ids: vec!["s1".into()],
            reason: "ready".into(),
        };
        let susp = TurnOutcome::SuspendForFeedback {
            request_id: "req-1".into(),
            question: "Which target branch?".into(),
            pending_step_ids: vec!["s2".into()],
        };
        let term = TurnOutcome::Terminal {
            status: TerminalStatus::Completed,
            summary: "All requirements verified.".into(),
        };
        assert!(matches!(cont, TurnOutcome::Continue { .. }));
        assert!(matches!(susp, TurnOutcome::SuspendForFeedback { .. }));
        assert!(matches!(
            term,
            TurnOutcome::Terminal {
                status: TerminalStatus::Completed,
                ..
            }
        ));
    }

    #[test]
    fn replacement_guards_and_dropped_step_restoration_create_clean_versions() {
        let mut lifecycle = PlanLifecycle::new(16);
        let dag_v1 = TaskDag::new(
            vec![
                PlanStep::new("s_collect", StepProfile::TerminalUse, "Collect metrics"),
                PlanStep::new("s_publish", StepProfile::BrowserUse, "Publish metrics")
                    .with_dependencies(["s_collect"]),
            ],
            16,
        )
        .unwrap();
        lifecycle
            .activate_initial(dag_v1, vec!["Publish metrics".into()], None, 10)
            .unwrap();

        let reusable: BTreeSet<String> = ["s_collect".into()].into_iter().collect();
        let attempted: BTreeSet<String> = ["s_collect".into(), "s_publish".into()]
            .into_iter()
            .collect();
        let failed: BTreeSet<String> = ["s_publish".into()].into_iter().collect();

        // Repeating the exact same failed description/profile must fail with UnchangedFailedPlan.
        let err_unchanged_failed = lifecycle
            .activate_replacement(
                vec![
                    PlanStep::reused("s_collect"),
                    PlanStep::new(
                        "s_publish_retry",
                        StepProfile::BrowserUse,
                        "Publish metrics",
                    )
                    .with_dependencies(["s_collect"]),
                ],
                "retry",
                vec![],
                &reusable,
                &attempted,
                &failed,
                None,
                20,
            )
            .unwrap_err();
        assert!(matches!(
            err_unchanged_failed,
            DagError::UnchangedFailedPlan { .. }
        ));

        // Replacement v2 drops s_collect and uses a revised browser approach.
        let snap2 = lifecycle
            .activate_replacement(
                vec![PlanStep::new(
                    "s_publish_v2",
                    StepProfile::BrowserUse,
                    "Refresh auth token then publish metrics",
                )],
                "revised_publish",
                vec![],
                &reusable,
                &attempted,
                &failed,
                None,
                30,
            )
            .unwrap();
        assert_eq!(snap2.version, PlanVersion(2));
        assert!(snap2.dag.step("s_collect").is_none());

        // Assessor restores dropped completed step `s_collect` as a reused reference in v3.
        let snap3 = lifecycle
            .restore_dropped_steps(&["s_collect".into()], 40)
            .unwrap();
        assert_eq!(snap3.version, PlanVersion(3));
        assert_eq!(snap3.version.to_string(), "v3");
        let restored = snap3.dag.step("s_collect").unwrap();
        assert!(restored.reuse);
        assert_eq!(restored.profile, Some(StepProfile::TerminalUse));
    }
}
