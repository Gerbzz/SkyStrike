//! Independent `Assessor` completion gate enforcing evidence-backed task completion.
//!
//! Guarantees four non-negotiable completion invariants:
//! 1. `finish(status=completed|blocked)` MUST be invoked standalone with no sibling tool calls.
//! 2. `Completed` is unconditionally blocked while ANY async terminal/process operation lacks
//!    an observed integer exit code (`exit_code: Some(i32)` paired with terminal status).
//! 3. Every user requirement (`r1..=rN`) MUST be explicitly assessed and—when marked
//!    `Satisfied`—cite at least one valid, eligible [`TargetEvidence`] observation ID belonging
//!    to the active plan (never `step_details`/`load_capability`/`search_tools` and never
//!    missing disk artifacts).
//! 4. Citation/coverage-only gaps (`CORRECTABLE_GAPS`) permit at most
//!    [`MAX_CORRECTABLE_GAPS_ROUNDS`] (`2`) assessor self-correction turns, followed by a single
//!    [`restore_dropped_evidence_steps`] recovery when rejected citations belong cleanly to
//!    completed steps dropped by an intermediate replan.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::parser::VerifierVerdict;

/// Maximum assessor correction rounds allowed when only citation/coverage gaps remain
/// (`CORRECTABLE_GAPS <= 2`).
pub const MAX_CORRECTABLE_GAPS_ROUNDS: usize = 2;

/// Tools whose outputs are reference/discovery metadata and NEVER eligible as target evidence.
pub const NON_EVIDENCE_TOOLS: &[&str] = &[
    "step_details",
    "load_capability",
    "search_tools",
    "search_mcp_tools",
];

/// Terminal status declared by a standalone `finish` tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishStatus {
    Completed,
    Blocked,
}

/// Standalone `finish(status=completed|blocked)` invocation evaluated by [`Assessor`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinishCall {
    pub status: FinishStatus,
    pub summary: String,
    /// Must be `true` (and `sibling_call_count == 0`); bundled `finish` calls are rejected.
    pub standalone: bool,
    pub sibling_call_count: usize,
}

impl FinishCall {
    /// Creates a valid standalone `finish` invocation.
    pub fn standalone(status: FinishStatus, summary: impl Into<String>) -> Self {
        Self {
            status,
            summary: summary.into(),
            standalone: true,
            sibling_call_count: 0,
        }
    }

    /// Returns `true` when this call ran standalone with a non-empty summary.
    pub fn is_valid_standalone(&self) -> bool {
        self.standalone && self.sibling_call_count == 0 && !self.summary.trim().is_empty()
    }
}

/// Lifecycle state of a background/async terminal or process operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsyncOperationStatus {
    Pending,
    Running,
    Completed,
    Failed,
    Cancelled,
    Timeout,
}

/// State of a single async terminal/process operation tracked by the orchestrator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncOperationState {
    pub operation_id: String,
    pub step_id: String,
    pub status: AsyncOperationStatus,
    /// Integer OS exit code; required (`Some(_)`) before the operation is considered settled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
}

impl AsyncOperationState {
    /// Returns `true` ONLY when the operation reached `Completed` or `Failed` AND reported an
    /// explicit integer exit code.
    ///
    /// A `Cancelled` or `Timeout` label without an integer exit code does NOT prove remote/child
    /// process termination and therefore blocks `Completed`.
    pub const fn is_settled(&self) -> bool {
        matches!(
            self.status,
            AsyncOperationStatus::Completed | AsyncOperationStatus::Failed
        ) && self.exit_code.is_some()
    }
}

/// Completion state of a step recorded in the execution ledger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepCompletionStatus {
    Completed,
    Failed,
    AwaitingInput,
    Interrupted,
}

/// Recorded observation produced by an execution step that may serve as citable completion evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetEvidence {
    pub step_id: String,
    pub observation_id: String,
    pub tool_name: String,
    #[serde(default)]
    pub artifact_paths: Vec<String>,
    /// `true` when all referenced disk artifacts (screenshots/files) were verified present.
    pub artifacts_verified_on_disk: bool,
}

impl TargetEvidence {
    /// Returns `true` when this observation is structurally eligible to be cited as target evidence.
    pub fn is_eligible_observation(&self) -> bool {
        !self.observation_id.trim().is_empty()
            && !NON_EVIDENCE_TOOLS.contains(&self.tool_name.as_str())
            && (self.artifact_paths.is_empty() || self.artifacts_verified_on_disk)
    }
}

/// Execution record for a single step inspected by [`Assessor`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepEvidenceRecord {
    pub step_id: String,
    pub status: StepCompletionStatus,
    pub output_completed: bool,
    pub has_uncertain_call: bool,
    pub has_error: bool,
    pub has_pending_human_request: bool,
    #[serde(default)]
    pub async_operations: Vec<AsyncOperationState>,
    #[serde(default)]
    pub observations: Vec<TargetEvidence>,
}

impl StepEvidenceRecord {
    /// Returns all async operation IDs in this step that lack a settled integer exit code.
    pub fn unsettled_operation_ids(&self) -> Vec<String> {
        self.async_operations
            .iter()
            .filter(|op| !op.is_settled())
            .map(|op| op.operation_id.clone())
            .collect()
    }

    /// Returns `true` when this step completed cleanly with no unsettled operations, errors,
    /// uncertain calls, or pending human requests.
    pub fn is_eligible_step(&self) -> bool {
        self.status == StepCompletionStatus::Completed
            && self.output_completed
            && !self.has_uncertain_call
            && !self.has_error
            && !self.has_pending_human_request
            && self
                .async_operations
                .iter()
                .all(AsyncOperationState::is_settled)
    }
}

/// Citation linking a requirement outcome to a specific `(step_id, observation_id)` observation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EvidenceCitation {
    pub step_id: String,
    pub observation_id: String,
}

/// Assessor verdict on a single user requirement (`r1..=rN`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequirementStatus {
    Satisfied,
    Unmet,
    Unknown,
}

/// Individual requirement outcome returned inside an [`AssessmentSubmission`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequirementAssessment {
    pub requirement_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requirement_text: Option<String>,
    pub status: RequirementStatus,
    pub reason: String,
    #[serde(default)]
    pub evidence: Vec<EvidenceCitation>,
}

/// Complete submission evaluated by [`Assessor::evaluate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssessmentSubmission {
    pub finish: FinishCall,
    pub conclusion: String,
    pub requirements: Vec<RequirementAssessment>,
    /// Optional result from SkyStrike's independent visual quality critic for canvas/GUI tasks.
    #[serde(skip)]
    pub visual_critic_verdict: Option<VerifierVerdict>,
}

/// Specific completion gap detected by [`Assessor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompletionGap {
    /// Requirement IDs did not cover `r1..=rN` cleanly.
    RequirementCoverage,
    /// A requirement was marked `Satisfied` without citing any [`TargetEvidence`] ID.
    MissingEvidence,
    /// A cited `(step_id, observation_id)` is not in the active plan's eligible evidence table.
    UnsupportedEvidence,
    /// One or more requirements were marked `Unmet` or `Unknown`.
    UnmetRequirement,
    /// One or more async terminal/process operations lack an observed integer exit code.
    UnsettledAsyncOperations,
    /// `finish` was bundled with sibling calls or carried an empty summary.
    FinishNotStandalone,
    /// Independent visual critic failed the live screenshot.
    VisualCriticFailed,
}

impl CompletionGap {
    /// Returns `true` when this gap is a citation/coverage error belonging to `CORRECTABLE_GAPS`
    /// that the assessor may fix within [`MAX_CORRECTABLE_GAPS_ROUNDS`] without replanning.
    pub const fn is_correctable(self) -> bool {
        matches!(
            self,
            Self::RequirementCoverage | Self::MissingEvidence | Self::UnsupportedEvidence
        )
    }
}

/// Citation rejected during evidence verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedCitation {
    pub requirement_id: String,
    pub step_id: String,
    pub observation_id: String,
}

/// Structured correction feedback returned to the Assessor on correctable gaps.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssessmentFeedback {
    pub completion_gaps: Vec<CompletionGap>,
    pub expected_requirement_ids: Vec<String>,
    pub missing_evidence_requirements: Vec<String>,
    pub rejected_citations: Vec<RejectedCitation>,
    pub eligible_evidence: BTreeMap<String, Vec<String>>,
    pub unsettled_operation_ids: Vec<String>,
}

/// Decision emitted by [`Assessor::evaluate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssessorDecision {
    /// All requirements verified with eligible citations, settled async ops, and standalone finish.
    Approved {
        conclusion: String,
        verified_requirements: Vec<RequirementAssessment>,
    },
    /// Standalone `finish(status=blocked)` accepted cleanly.
    Blocked {
        summary: String,
        unmet_requirements: Vec<String>,
    },
    /// Completion blocked immediately (non-standalone finish or unsettled async operations).
    CompletionBlocked {
        gaps: Vec<CompletionGap>,
        feedback: AssessmentFeedback,
    },
    /// Only correctable citation/coverage gaps remain (`round <= MAX_CORRECTABLE_GAPS_ROUNDS`).
    RequestCorrection {
        round: usize,
        max_rounds: usize,
        feedback: AssessmentFeedback,
    },
    /// After exhausting correction rounds, all rejected citations belong to completed steps
    /// dropped by an intermediate replan; restore those steps as `reuse=true` references once.
    RestoreDroppedEvidenceSteps {
        step_ids: Vec<String>,
        feedback: AssessmentFeedback,
    },
    /// Non-correctable gaps (unmet requirements or visual critic failure) require replanning.
    RequiresReplan {
        gaps: Vec<CompletionGap>,
        reason: String,
        feedback: AssessmentFeedback,
    },
    /// Correction budget exhausted and dropped-step restoration was unavailable or already used.
    RejectedExhausted {
        gaps: Vec<CompletionGap>,
        correction_rounds: usize,
        feedback: AssessmentFeedback,
    },
}

/// Builds the map of eligible `step_id -> sorted observation_ids` restricted to `active_step_ids`.
pub fn eligible_evidence_for_steps(
    active_step_ids: &BTreeSet<String>,
    records: &BTreeMap<String, StepEvidenceRecord>,
) -> BTreeMap<String, Vec<String>> {
    let mut map = BTreeMap::new();
    for step_id in active_step_ids {
        let Some(rec) = records.get(step_id) else {
            continue;
        };
        if !rec.is_eligible_step() {
            continue;
        }
        let obs_ids: Vec<String> = rec
            .observations
            .iter()
            .filter(|o| o.is_eligible_observation())
            .map(|o| o.observation_id.clone())
            .collect();
        map.insert(step_id.clone(), obs_ids);
    }
    map
}

/// Computes dropped completed step IDs that cleanly satisfy EVERY rejected citation, or `None`
/// if any rejected citation is invented, belongs to an active step, or references an ineligible
/// step/observation.
///
/// Restored steps are re-attached to the plan as `reuse = true` references (nothing re-executes).
pub fn restore_dropped_evidence_steps(
    rejected: &[RejectedCitation],
    active_step_ids: &BTreeSet<String>,
    all_records: &BTreeMap<String, StepEvidenceRecord>,
) -> Option<Vec<String>> {
    if rejected.is_empty() {
        return None;
    }

    let mut candidate_steps = BTreeSet::new();
    for item in rejected {
        if active_step_ids.contains(&item.step_id) {
            return None;
        }
        let rec = all_records.get(&item.step_id)?;
        if !rec.is_eligible_step() {
            return None;
        }
        let valid_obs = rec
            .observations
            .iter()
            .any(|obs| obs.observation_id == item.observation_id && obs.is_eligible_observation());
        if !valid_obs {
            return None;
        }
        candidate_steps.insert(item.step_id.clone());
    }

    if candidate_steps.is_empty() {
        None
    } else {
        Some(candidate_steps.into_iter().collect())
    }
}

/// Stateful independent completion gate tracking per-plan correction rounds (`<= 2`) and one-shot
/// dropped-evidence step restoration.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Assessor {
    correction_rounds: usize,
    evidence_recovery_used: bool,
}

impl Assessor {
    pub const fn new() -> Self {
        Self {
            correction_rounds: 0,
            evidence_recovery_used: false,
        }
    }

    /// Resets per-plan citation correction counter when a brand-new plan version activates
    /// (preserves `evidence_recovery_used`, which is strictly one-shot per task).
    pub fn on_new_plan_activated(&mut self) {
        self.correction_rounds = 0;
    }

    pub const fn correction_rounds(&self) -> usize {
        self.correction_rounds
    }

    pub const fn evidence_recovery_used(&self) -> bool {
        self.evidence_recovery_used
    }

    /// Evaluates an [`AssessmentSubmission`] against `user_requirements`, `active_step_ids`,
    /// `all_step_records`, and any detached `global_async_ops`.
    pub fn evaluate(
        &mut self,
        submission: &AssessmentSubmission,
        user_requirements: &[String],
        active_step_ids: &BTreeSet<String>,
        all_step_records: &BTreeMap<String, StepEvidenceRecord>,
        global_async_ops: &[AsyncOperationState],
    ) -> AssessorDecision {
        // 1. Standalone finish gate applies to BOTH completed and blocked finishes.
        if !submission.finish.is_valid_standalone() {
            return AssessorDecision::CompletionBlocked {
                gaps: vec![CompletionGap::FinishNotStandalone],
                feedback: AssessmentFeedback {
                    completion_gaps: vec![CompletionGap::FinishNotStandalone],
                    ..Default::default()
                },
            };
        }

        // 2. Standalone finish(status=blocked) terminates cleanly without pretending success.
        if submission.finish.status == FinishStatus::Blocked {
            let unmet: Vec<String> = submission
                .requirements
                .iter()
                .filter(|r| r.status != RequirementStatus::Satisfied)
                .map(|r| r.requirement_id.clone())
                .collect();
            return AssessorDecision::Blocked {
                summary: submission.finish.summary.trim().to_owned(),
                unmet_requirements: unmet,
            };
        }

        // 3. Block Completed while ANY async terminal/process operation lacks an integer exit code.
        let mut unsettled_ops: BTreeSet<String> = BTreeSet::new();
        for op in global_async_ops {
            if !op.is_settled() {
                unsettled_ops.insert(op.operation_id.clone());
            }
        }
        for rec in all_step_records.values() {
            for op_id in rec.unsettled_operation_ids() {
                unsettled_ops.insert(op_id);
            }
        }
        if !unsettled_ops.is_empty() {
            let unsettled_list: Vec<String> = unsettled_ops.into_iter().collect();
            return AssessorDecision::CompletionBlocked {
                gaps: vec![CompletionGap::UnsettledAsyncOperations],
                feedback: AssessmentFeedback {
                    completion_gaps: vec![CompletionGap::UnsettledAsyncOperations],
                    unsettled_operation_ids: unsettled_list,
                    ..Default::default()
                },
            };
        }

        // 4. Independent visual quality critic gate (composes seamlessly with SkyStrike's critic).
        if let Some(VerifierVerdict::Fail(detail)) = &submission.visual_critic_verdict {
            return AssessorDecision::RequiresReplan {
                gaps: vec![CompletionGap::VisualCriticFailed],
                reason: format!("Visual critic rejected final screenshot: {detail}"),
                feedback: AssessmentFeedback {
                    completion_gaps: vec![CompletionGap::VisualCriticFailed],
                    ..Default::default()
                },
            };
        }

        // 5. Requirement coverage & TargetEvidence citation checks.
        let expected_ids: Vec<String> = (1..=user_requirements.len())
            .map(|idx| format!("r{idx}"))
            .collect();
        let expected_set: BTreeSet<&str> = expected_ids.iter().map(String::as_str).collect();
        let submitted_set: BTreeSet<&str> = submission
            .requirements
            .iter()
            .map(|r| r.requirement_id.as_str())
            .collect();

        let eligible_map = eligible_evidence_for_steps(active_step_ids, all_step_records);
        let mut gaps: BTreeSet<CompletionGap> = BTreeSet::new();
        let mut missing_evidence_reqs: Vec<String> = Vec::new();
        let mut rejected_citations: Vec<RejectedCitation> = Vec::new();

        if expected_ids.is_empty()
            || submission.requirements.len() != expected_ids.len()
            || submitted_set != expected_set
        {
            gaps.insert(CompletionGap::RequirementCoverage);
        }

        for req in &submission.requirements {
            if req.status != RequirementStatus::Satisfied {
                gaps.insert(CompletionGap::UnmetRequirement);
            } else if req.evidence.is_empty() {
                gaps.insert(CompletionGap::MissingEvidence);
                missing_evidence_reqs.push(req.requirement_id.clone());
            }

            for cite in &req.evidence {
                let valid = eligible_map
                    .get(&cite.step_id)
                    .is_some_and(|obs_ids| obs_ids.iter().any(|id| id == &cite.observation_id));
                if !valid {
                    gaps.insert(CompletionGap::UnsupportedEvidence);
                    rejected_citations.push(RejectedCitation {
                        requirement_id: req.requirement_id.clone(),
                        step_id: cite.step_id.clone(),
                        observation_id: cite.observation_id.clone(),
                    });
                }
            }
        }

        if gaps.is_empty() {
            let mut verified = submission.requirements.clone();
            for req in &mut verified {
                if let Some(num) = req
                    .requirement_id
                    .strip_prefix('r')
                    .and_then(|s| s.parse::<usize>().ok())
                    && num >= 1
                    && num <= user_requirements.len()
                {
                    req.requirement_text = Some(user_requirements[num - 1].clone());
                }
            }
            let conclusion = if submission.conclusion.trim().is_empty() {
                submission.finish.summary.trim().to_owned()
            } else {
                submission.conclusion.trim().to_owned()
            };
            return AssessorDecision::Approved {
                conclusion,
                verified_requirements: verified,
            };
        }

        let gap_list: Vec<CompletionGap> = gaps.iter().copied().collect();
        let feedback = AssessmentFeedback {
            completion_gaps: gap_list.clone(),
            expected_requirement_ids: expected_ids,
            missing_evidence_requirements: missing_evidence_reqs,
            rejected_citations: rejected_citations.clone(),
            eligible_evidence: eligible_map,
            unsettled_operation_ids: Vec::new(),
        };

        let all_correctable = gap_list.iter().all(|g| g.is_correctable());
        if all_correctable {
            if self.correction_rounds < MAX_CORRECTABLE_GAPS_ROUNDS {
                self.correction_rounds += 1;
                return AssessorDecision::RequestCorrection {
                    round: self.correction_rounds,
                    max_rounds: MAX_CORRECTABLE_GAPS_ROUNDS,
                    feedback,
                };
            }

            if gap_list == [CompletionGap::UnsupportedEvidence]
                && !self.evidence_recovery_used
                && let Some(step_ids) = restore_dropped_evidence_steps(
                    &rejected_citations,
                    active_step_ids,
                    all_step_records,
                )
            {
                self.evidence_recovery_used = true;
                return AssessorDecision::RestoreDroppedEvidenceSteps { step_ids, feedback };
            }

            return AssessorDecision::RejectedExhausted {
                gaps: gap_list,
                correction_rounds: self.correction_rounds,
                feedback,
            };
        }

        AssessorDecision::RequiresReplan {
            gaps: gap_list,
            reason: "Unmet or unverified requirements remain; replanning required.".to_owned(),
            feedback,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn completed_step(step_id: &str, obs_id: &str, tool: &str) -> StepEvidenceRecord {
        StepEvidenceRecord {
            step_id: step_id.to_owned(),
            status: StepCompletionStatus::Completed,
            output_completed: true,
            has_uncertain_call: false,
            has_error: false,
            has_pending_human_request: false,
            async_operations: vec![],
            observations: vec![TargetEvidence {
                step_id: step_id.to_owned(),
                observation_id: obs_id.to_owned(),
                tool_name: tool.to_owned(),
                artifact_paths: vec![],
                artifacts_verified_on_disk: true,
            }],
        }
    }

    #[test]
    fn rejects_non_standalone_finish_and_accepts_standalone_blocked() {
        let mut assessor = Assessor::new();
        let active: BTreeSet<String> = ["s1".into()].into_iter().collect();
        let mut records = BTreeMap::new();
        records.insert("s1".into(), completed_step("s1", "obs-1", "terminal"));

        let bundled = AssessmentSubmission {
            finish: FinishCall {
                status: FinishStatus::Completed,
                summary: "Done".into(),
                standalone: false,
                sibling_call_count: 1,
            },
            conclusion: "Done".into(),
            requirements: vec![],
            visual_critic_verdict: None,
        };
        assert!(matches!(
            assessor.evaluate(&bundled, &["Goal".into()], &active, &records, &[]),
            AssessorDecision::CompletionBlocked { ref gaps, .. }
                if gaps == &[CompletionGap::FinishNotStandalone]
        ));

        let blocked = AssessmentSubmission {
            finish: FinishCall::standalone(FinishStatus::Blocked, "Missing credentials"),
            conclusion: "Blocked".into(),
            requirements: vec![RequirementAssessment {
                requirement_id: "r1".into(),
                requirement_text: None,
                status: RequirementStatus::Unknown,
                reason: "Auth prompt required".into(),
                evidence: vec![],
            }],
            visual_critic_verdict: None,
        };
        assert!(matches!(
            assessor.evaluate(&blocked, &["Goal".into()], &active, &records, &[]),
            AssessorDecision::Blocked { ref summary, ref unmet_requirements }
                if summary == "Missing credentials" && unmet_requirements == &["r1"]
        ));
    }

    #[test]
    fn blocks_completed_while_any_async_operation_lacks_integer_exit_code() {
        let mut assessor = Assessor::new();
        let active: BTreeSet<String> = ["s1".into()].into_iter().collect();
        let mut rec = completed_step("s1", "obs-1", "terminal");
        // Cancelled/timeout without integer exit_code MUST still block completion!
        rec.async_operations.push(AsyncOperationState {
            operation_id: "op-build-1".into(),
            step_id: "s1".into(),
            status: AsyncOperationStatus::Cancelled,
            exit_code: None,
        });
        let mut records = BTreeMap::new();
        records.insert("s1".into(), rec);

        let submission = AssessmentSubmission {
            finish: FinishCall::standalone(FinishStatus::Completed, "Built project"),
            conclusion: "Built".into(),
            requirements: vec![RequirementAssessment {
                requirement_id: "r1".into(),
                requirement_text: None,
                status: RequirementStatus::Satisfied,
                reason: "Compiled".into(),
                evidence: vec![EvidenceCitation {
                    step_id: "s1".into(),
                    observation_id: "obs-1".into(),
                }],
            }],
            visual_critic_verdict: None,
        };

        let decision = assessor.evaluate(
            &submission,
            &["Build project".into()],
            &active,
            &records,
            &[],
        );
        assert!(matches!(
            decision,
            AssessorDecision::CompletionBlocked { ref gaps, ref feedback }
                if gaps == &[CompletionGap::UnsettledAsyncOperations]
                && feedback.unsettled_operation_ids == vec!["op-build-1"]
        ));

        // Once settled with an integer exit code (e.g. Some(0)), completion is approved.
        records.get_mut("s1").unwrap().async_operations[0] = AsyncOperationState {
            operation_id: "op-build-1".into(),
            step_id: "s1".into(),
            status: AsyncOperationStatus::Completed,
            exit_code: Some(0),
        };
        let approved = assessor.evaluate(
            &submission,
            &["Build project".into()],
            &active,
            &records,
            &[],
        );
        assert!(matches!(approved, AssessorDecision::Approved { .. }));
    }

    #[test]
    fn enforces_correctable_gaps_cap_2_and_restores_dropped_evidence_steps() {
        let mut assessor = Assessor::new();
        let reqs = vec!["Collect CSV".into(), "Upload summary".into()];
        // Active plan v2 dropped earlier completed step `s_collect` and only kept `s_upload`.
        let active_v2: BTreeSet<String> = ["s_upload".into()].into_iter().collect();
        let mut all_records = BTreeMap::new();
        all_records.insert(
            "s_collect".into(),
            completed_step("s_collect", "obs-csv", "terminal"),
        );
        all_records.insert(
            "s_upload".into(),
            completed_step("s_upload", "obs-up", "browser"),
        );

        // Assessor cites dropped step `s_collect/obs-csv` -> UnsupportedEvidence (correctable).
        let submission = AssessmentSubmission {
            finish: FinishCall::standalone(FinishStatus::Completed, "All done"),
            conclusion: "Uploaded CSV summary".into(),
            requirements: vec![
                RequirementAssessment {
                    requirement_id: "r1".into(),
                    requirement_text: None,
                    status: RequirementStatus::Satisfied,
                    reason: "CSV collected".into(),
                    evidence: vec![EvidenceCitation {
                        step_id: "s_collect".into(),
                        observation_id: "obs-csv".into(),
                    }],
                },
                RequirementAssessment {
                    requirement_id: "r2".into(),
                    requirement_text: None,
                    status: RequirementStatus::Satisfied,
                    reason: "Uploaded".into(),
                    evidence: vec![EvidenceCitation {
                        step_id: "s_upload".into(),
                        observation_id: "obs-up".into(),
                    }],
                },
            ],
            visual_critic_verdict: None,
        };

        // Round 1 & Round 2 request citation corrections (CORRECTABLE_GAPS <= 2).
        let r1 = assessor.evaluate(&submission, &reqs, &active_v2, &all_records, &[]);
        assert!(matches!(
            r1,
            AssessorDecision::RequestCorrection {
                round: 1,
                max_rounds: 2,
                ..
            }
        ));
        let r2 = assessor.evaluate(&submission, &reqs, &active_v2, &all_records, &[]);
        assert!(matches!(
            r2,
            AssessorDecision::RequestCorrection {
                round: 2,
                max_rounds: 2,
                ..
            }
        ));

        // After 2 correction rounds, dropped step `s_collect` is restored once!
        let restore = assessor.evaluate(&submission, &reqs, &active_v2, &all_records, &[]);
        assert!(matches!(
            restore,
            AssessorDecision::RestoreDroppedEvidenceSteps { ref step_ids, .. }
                if step_ids == &["s_collect"]
        ));
        assert!(assessor.evidence_recovery_used());

        // Re-evaluating with `s_collect` restored into active steps now approves cleanly!
        let active_v3: BTreeSet<String> = ["s_collect".into(), "s_upload".into()]
            .into_iter()
            .collect();
        let approved = assessor.evaluate(&submission, &reqs, &active_v3, &all_records, &[]);
        match approved {
            AssessorDecision::Approved {
                verified_requirements,
                ..
            } => {
                assert_eq!(
                    verified_requirements[0].requirement_text.as_deref(),
                    Some("Collect CSV")
                );
                assert_eq!(
                    verified_requirements[1].requirement_text.as_deref(),
                    Some("Upload summary")
                );
            }
            other => panic!("expected Approved, got {other:?}"),
        }
    }

    #[test]
    fn rejects_non_evidence_tools_missing_artifacts_and_visual_critic_failure() {
        let mut assessor = Assessor::new();
        let active: BTreeSet<String> = ["s1".into()].into_iter().collect();
        let mut rec = completed_step("s1", "obs-meta", "step_details");
        rec.observations.push(TargetEvidence {
            step_id: "s1".into(),
            observation_id: "obs-missing-png".into(),
            tool_name: "computer".into(),
            artifact_paths: vec!["/artifacts/missing.png".into()],
            artifacts_verified_on_disk: false,
        });
        let mut records = BTreeMap::new();
        records.insert("s1".into(), rec);

        // Eligible evidence map excludes both `step_details` and unverified disk artifacts.
        let eligible = eligible_evidence_for_steps(&active, &records);
        assert!(eligible["s1"].is_empty());

        // Visual critic failure triggers immediate replan.
        let fail_sub = AssessmentSubmission {
            finish: FinishCall::standalone(FinishStatus::Completed, "Drew bat"),
            conclusion: "Bat drawn".into(),
            requirements: vec![],
            visual_critic_verdict: Some(VerifierVerdict::Fail("Outline left unclosed".into())),
        };
        assert!(matches!(
            assessor.evaluate(&fail_sub, &["Draw a baseball bat".into()], &active, &records, &[]),
            AssessorDecision::RequiresReplan { ref gaps, .. }
                if gaps == &[CompletionGap::VisualCriticFailed]
        ));
    }
}
