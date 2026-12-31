//! Replay paired observations through the production verifier without OS input.
use crate::verifier::*;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultPoint {
    StaleId,
    EarlyCapture,
    MissingEvidence,
    NoChange,
    Cancelled,
}
#[derive(Default)]
pub struct FaultScript(pub Vec<FaultPoint>);
pub struct SemanticConformanceSuite;
pub struct VisualConformanceSuite;
fn run(
    condition: VerificationCondition,
    before: VerificationSnapshot,
    mut after: VerificationSnapshot,
    completed: u64,
    faults: &FaultScript,
) -> Result<bool, VerifierError> {
    let mut job = VerifierJob::with_expectation("conformance", Expectation::all(vec![condition])?)?;
    job.record_baseline(before.clone())?;
    job.begin_watching(completed)?;
    for fault in &faults.0 {
        match fault {
            FaultPoint::StaleId => after.observation_id = before.observation_id,
            FaultPoint::EarlyCapture => after.captured_at_ms = completed.saturating_sub(1),
            FaultPoint::MissingEvidence => {
                after.semantic_diff = None;
                after.visual_diff = None;
                after.uia_elements.clear();
            }
            FaultPoint::NoChange => {
                after.semantic_diff = Some(SemanticDiff {
                    status: DiffStatus::Complete,
                    ..Default::default()
                });
                after.uia_elements.clone_from(&before.uia_elements);
                after.visual_diff = Some(VisualDiff {
                    status: DiffStatus::Complete,
                    ..Default::default()
                })
            }
            FaultPoint::Cancelled => {
                job.cancel("fault");
                return Ok(false);
            }
        }
    }
    Ok(matches!(
        job.observe(&after)?,
        ObserveDecision::Settled(VerificationReceipt::VerifiedExpectation { .. })
    ))
}
impl SemanticConformanceSuite {
    pub fn check(
        before: VerificationSnapshot,
        mut after: VerificationSnapshot,
        completed: u64,
        faults: &FaultScript,
    ) -> Result<bool, VerifierError> {
        after.semantic_diff = Some(SemanticDiff::between(
            &before.uia_elements,
            &after.uia_elements,
            before.active_window.as_ref(),
            after.active_window.as_ref(),
        ));
        run(
            VerificationCondition::Semantic(SemanticAssertion::AnySemanticChange),
            before,
            after,
            completed,
            faults,
        )
    }
}
impl VisualConformanceSuite {
    pub fn check(
        before: VerificationSnapshot,
        after: VerificationSnapshot,
        region: VisualRect,
        completed: u64,
        faults: &FaultScript,
    ) -> Result<bool, VerifierError> {
        run(
            VerificationCondition::Visual(VisualAssertion::RegionChanged {
                region: Some(region),
                metric: VisualMetric::PixelRatio,
                threshold: 0.001,
            }),
            before,
            after,
            completed,
            faults,
        )
    }
}
#[test]
fn no_op_stale_early_and_missing_visual_receipts_do_not_verify() {
    let roi = VisualRect {
        x: 0,
        y: 0,
        width: 32,
        height: 32,
    };
    let before = VerificationSnapshot {
        observation_id: 1,
        captured_at_ms: 1,
        ..Default::default()
    };
    let after = VerificationSnapshot {
        observation_id: 2,
        captured_at_ms: 3,
        visual_diff: Some(VisualDiff {
            status: DiffStatus::Complete,
            changed_regions: vec![roi],
            changed_pixel_ratio: 0.5,
            ..Default::default()
        }),
        ..Default::default()
    };
    let check = |script| {
        VisualConformanceSuite::check(before.clone(), after.clone(), roi, 2, &FaultScript(script))
            .unwrap()
    };
    assert!(check(vec![]));
    for f in [
        FaultPoint::StaleId,
        FaultPoint::EarlyCapture,
        FaultPoint::MissingEvidence,
        FaultPoint::Cancelled,
        FaultPoint::NoChange,
    ] {
        assert!(!check(vec![f]));
    }
    assert!(!SemanticConformanceSuite::check(before, after, 2, &FaultScript::default()).unwrap());
}
