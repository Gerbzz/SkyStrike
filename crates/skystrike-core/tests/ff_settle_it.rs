//! Pure-Rust integration tests for `skystrike_core::ff_settle`
//! verified against Freefall's `tests/test_act_or_wait.py` and `tests/test_settle_race.py`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use skystrike_core::ff_settle::{
    ActOrWait, BUSY_ROLES, CARET_PX, CHURN_MARGIN_PX, CHURN_MAX_FRAME_SHARE, ChangedRect,
    DecisionJudge, DecisionReason, EARLY_END_OK, ElementTable, FrameMeta, FrameRingAccess,
    LocalJudge, MAX_EARLY_WAITS, MIN_DECIDER_BUDGET_S, OPEN_S, PredicateAnswer, QUESTIONS, QUIET_S,
    RECENT_WINDOW_S, Rect, SETTLE_EXTRA_S, SPINNER_REPEATS, SPINNER_SHARE, STOP_POLL_S,
    SettleBaseline, SettleClock, SettleElement, SettleFrame, SettleMachine, SettlePoll, SettleStep,
    Signals, StepEndReason, StepPlan, StepWait, UNSURE, View, VirtualClock, VirtualRing,
    WAIT_LINE_QUIET_S, WAIT_THRESHOLD, WaitDecider, WaitJudge, WaitLogEntry, WaitQuestion,
    WaitQuestionKind, WaitRule, agent_acting_question, changing_until, churn_areas,
    early_wait_rule, is_busy_role, is_busy_table, is_caret, is_spinner, is_window_opened,
    may_end_early, may_end_early_commands, page_loading_question, real_changes, rect_inside,
    rects_overlap, settle_rule, sheet_opening_question, shows_after, small_square, wait_line_rule,
    wait_questions, wait_reason,
};
use skystrike_core::{ActionCommand, MouseButton, UiElement};

const W: u32 = 1280;
const H: u32 = 800;

fn approx_eq(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6
}

fn fr(t: f64, rect: Option<[f64; 4]>, windows: Option<usize>, changed: bool) -> SettleFrame {
    let changed_rect = match rect {
        Some([x, y, w, h]) => ChangedRect::Area(Rect::new(x, y, w, h)),
        None => ChangedRect::Unknown,
    };
    SettleFrame::new(0, W, H, t, changed, changed_rect, windows)
}

fn fr_seq(
    seq: u64,
    t: f64,
    rect: Option<[f64; 4]>,
    windows: Option<usize>,
    changed: bool,
) -> SettleFrame {
    let changed_rect = match rect {
        Some([x, y, w, h]) => ChangedRect::Area(Rect::new(x, y, w, h)),
        None => ChangedRect::Unknown,
    };
    SettleFrame::new(seq, W, H, t, changed, changed_rect, windows)
}

fn fr_empty(t: f64, changed: bool) -> SettleFrame {
    SettleFrame::new(0, W, H, t, changed, ChangedRect::Empty, Some(1))
}

struct FixedJudge {
    signals: Signals,
    recheck_s: f64,
    looks: usize,
}

impl FixedJudge {
    fn new(loading: Option<f64>, opening: Option<f64>, other_acting: Option<f64>) -> Self {
        Self {
            signals: Signals {
                loading,
                opening,
                other_acting,
                asks: 0,
                cost_s: 0.0,
            },
            recheck_s: QUIET_S,
            looks: 0,
        }
    }
}

impl WaitJudge for FixedJudge {
    fn name(&self) -> &str {
        "fixed"
    }

    fn recheck_s(&self) -> f64 {
        self.recheck_s
    }

    fn look(&mut self, _view: &View<'_>) -> Signals {
        self.looks += 1;
        self.signals
    }
}

struct ScriptedJudge {
    sequence: Vec<Signals>,
    recheck_s: f64,
    looks: usize,
}

impl ScriptedJudge {
    fn new(sequence: Vec<Signals>, recheck_s: f64) -> Self {
        Self {
            sequence,
            recheck_s,
            looks: 0,
        }
    }
}

impl WaitJudge for ScriptedJudge {
    fn name(&self) -> &str {
        "scripted"
    }

    fn recheck_s(&self) -> f64 {
        self.recheck_s
    }

    fn look(&mut self, _view: &View<'_>) -> Signals {
        let idx = self.looks.min(self.sequence.len().saturating_sub(1));
        self.looks += 1;
        self.sequence.get(idx).copied().unwrap_or_default()
    }
}

struct StubDecider {
    answers: Vec<(String, Option<f64>, f64)>,
    calls: Vec<(Vec<String>, u64, String, Option<f64>)>,
    fail: bool,
    clock: Option<VirtualClock>,
    delay_s: f64,
}

impl StubDecider {
    fn new(answers: &[(&str, f64)]) -> Self {
        Self {
            answers: answers
                .iter()
                .map(|&(k, v)| (k.to_string(), Some(v), 0.0))
                .collect(),
            calls: Vec::new(),
            fail: false,
            clock: None,
            delay_s: 0.0,
        }
    }

    fn with_latencies(answers: &[(&str, Option<f64>, f64)]) -> Self {
        Self {
            answers: answers
                .iter()
                .map(|&(k, v, ms)| (k.to_string(), v, ms))
                .collect(),
            calls: Vec::new(),
            fail: false,
            clock: None,
            delay_s: 0.0,
        }
    }
}

impl WaitDecider for StubDecider {
    fn decide(
        &mut self,
        questions: &[WaitQuestion],
        context: &str,
        frame: &SettleFrame,
        budget_s: Option<f64>,
    ) -> Result<Vec<PredicateAnswer>, String> {
        self.calls.push((
            questions.iter().map(|q| q.name.to_string()).collect(),
            frame.seq,
            context.to_string(),
            budget_s,
        ));
        if let Some(ref clock) = self.clock
            && self.delay_s > 0.0
        {
            let spent = budget_s.map_or(self.delay_s, |b| self.delay_s.min(b));
            clock.advance_by(spent);
            if let Some(b) = budget_s
                && self.delay_s > b
            {
                return Err("decider timeout".to_string());
            }
        }
        if self.fail {
            return Err("decider down".to_string());
        }
        Ok(questions
            .iter()
            .map(|q| {
                let (prob, lat) = self
                    .answers
                    .iter()
                    .find(|(k, _, _)| k == q.name)
                    .map_or((None, 0.0), |(_, p, ms)| (*p, *ms));
                PredicateAnswer::new(q.name, prob).with_latency_ms(lat)
            })
            .collect())
    }
}

fn run_virtual<J: WaitJudge>(
    frames: Vec<SettleFrame>,
    judge: J,
    rule: WaitRule,
) -> (f64, StepWait) {
    let clock = VirtualClock::new(0.0);
    let ring = VirtualRing::new(frames, clock.clone(), 8);
    let mut aow = ActOrWait::new(ring, judge, clock.clone());
    let out = aow.wait(0.0, rule, None);
    (clock.now(), out)
}

// ---------------------------------------------------------------------------
// Constants, labels, questions & wait_reason
// ---------------------------------------------------------------------------

#[test]
fn constants_and_canonical_labels_match_freefall() {
    assert!(approx_eq(QUIET_S, 0.3));
    assert!(approx_eq(OPEN_S, 0.35));
    assert!(approx_eq(SETTLE_EXTRA_S, 1.0));
    assert!(approx_eq(WAIT_THRESHOLD, 0.7));
    assert!(approx_eq(UNSURE, 0.3));
    assert!(approx_eq(CARET_PX, 4.0));
    assert!(approx_eq(SPINNER_SHARE, 0.01));
    assert_eq!(SPINNER_REPEATS, 3);
    assert!(approx_eq(STOP_POLL_S, 0.05));
    assert!(approx_eq(WAIT_LINE_QUIET_S, 0.6));
    assert_eq!(MAX_EARLY_WAITS, 2);
    assert!(approx_eq(CHURN_MARGIN_PX, 8.0));
    assert!(approx_eq(CHURN_MAX_FRAME_SHARE, 0.5));
    assert!(approx_eq(RECENT_WINDOW_S, 1.0));
    assert!(approx_eq(MIN_DECIDER_BUDGET_S, 0.01));
    assert_eq!(QUESTIONS, &["loading", "opening", "other_acting"]);
    assert_eq!(
        BUSY_ROLES,
        &[
            "AXBusyIndicator",
            "AXProgressIndicator",
            "progress bar",
            "progressbar",
            "busy",
        ]
    );
    assert!(EARLY_END_OK.contains(&"el_press"));
    assert!(EARLY_END_OK.contains(&"done"));
    assert!(!EARLY_END_OK.contains(&"click"));
    assert!(!EARLY_END_OK.contains(&"press"));

    for (kind, short, pred) in [
        (WaitQuestionKind::Loading, "loading", "page_loading"),
        (WaitQuestionKind::Opening, "opening", "sheet_opening"),
        (
            WaitQuestionKind::OtherActing,
            "other_acting",
            "agent_acting",
        ),
    ] {
        assert_eq!(kind.as_str(), short);
        assert_eq!(kind.to_string(), short);
        assert_eq!(kind.predicate_name(), pred);
        assert_eq!(WaitQuestionKind::from_predicate_name(pred), Some(kind));
    }
    assert_eq!(WaitQuestionKind::from_predicate_name("step_done"), None);
    assert_eq!(
        WaitQuestionKind::ALL,
        [
            WaitQuestionKind::Loading,
            WaitQuestionKind::Opening,
            WaitQuestionKind::OtherActing,
        ]
    );

    assert_eq!(DecisionReason::Settled.as_str(), "settled");
    assert_eq!(DecisionReason::Settled.to_string(), "settled");
    assert_eq!(
        DecisionReason::from_question(WaitQuestionKind::Loading),
        DecisionReason::Loading
    );
    assert_eq!(
        DecisionReason::from_question(WaitQuestionKind::Opening),
        DecisionReason::Opening
    );
    assert_eq!(
        DecisionReason::from_question(WaitQuestionKind::OtherActing),
        DecisionReason::OtherActing
    );
    assert_eq!(
        DecisionReason::Unsure(WaitQuestionKind::Loading).as_str(),
        "unsure:loading"
    );
    assert_eq!(
        DecisionReason::Unsure(WaitQuestionKind::Opening).as_str(),
        "unsure:opening"
    );
    assert_eq!(
        DecisionReason::Unsure(WaitQuestionKind::OtherActing).as_str(),
        "unsure:other_acting"
    );

    assert_eq!(
        WaitLogEntry::from_decision_reason(DecisionReason::Settled),
        None
    );
    assert_eq!(
        WaitLogEntry::from_decision_reason(DecisionReason::Loading),
        Some(WaitLogEntry::Loading)
    );
    assert_eq!(
        WaitLogEntry::from_decision_reason(DecisionReason::Unsure(WaitQuestionKind::Opening)),
        Some(WaitLogEntry::Unsure(WaitQuestionKind::Opening))
    );
    assert_eq!(WaitLogEntry::Reaction.to_string(), "reaction");
    assert_eq!(WaitLogEntry::Changing.to_string(), "changing");
    assert_eq!(
        WaitLogEntry::Unsure(WaitQuestionKind::OtherActing).to_string(),
        "unsure:other_acting"
    );

    assert_eq!(StepEndReason::Settled.to_string(), "settled");
    assert_eq!(StepEndReason::NoChange.to_string(), "no_change");
    assert_eq!(StepEndReason::Cap.to_string(), "cap");
    assert_eq!(StepEndReason::Stopped.to_string(), "stopped");
}

#[test]
fn three_wait_questions_are_predicates_and_wait_reason_respects_threshold_and_order() {
    let qs = wait_questions();
    assert_eq!(qs[0], page_loading_question());
    assert_eq!(qs[1], sheet_opening_question());
    assert_eq!(qs[2], agent_acting_question());
    assert_eq!(
        qs.iter().map(|q| q.name).collect::<Vec<_>>(),
        vec!["page_loading", "sheet_opening", "agent_acting"]
    );
    assert!(
        qs.iter()
            .all(|q| q.kind == "predicate" && !q.instructions.is_empty())
    );

    let mk = |l: Option<f64>, o: Option<f64>, a: Option<f64>| {
        vec![
            PredicateAnswer::new("page_loading", l),
            PredicateAnswer::new("sheet_opening", o),
            PredicateAnswer::new("agent_acting", a),
        ]
    };

    assert_eq!(wait_reason(&[], WAIT_THRESHOLD), None);
    assert_eq!(wait_reason(&mk(None, None, None), WAIT_THRESHOLD), None);
    assert_eq!(
        wait_reason(&mk(Some(0.69), Some(0.69), Some(0.69)), WAIT_THRESHOLD),
        None
    );
    assert_eq!(
        wait_reason(&mk(Some(0.7), Some(0.1), Some(0.1)), WAIT_THRESHOLD),
        Some(WaitQuestionKind::Loading)
    );
    assert_eq!(
        wait_reason(&mk(Some(0.1), Some(0.9), Some(0.1)), WAIT_THRESHOLD),
        Some(WaitQuestionKind::Opening)
    );
    assert_eq!(
        wait_reason(&mk(Some(0.1), Some(0.1), Some(0.8)), WAIT_THRESHOLD),
        Some(WaitQuestionKind::OtherActing)
    );
    // Unrelated predicates (like step_done) are ignored even at 1.0.
    let unrelated = vec![
        PredicateAnswer::new("step_done", Some(1.0)),
        PredicateAnswer::new("risk", Some(0.95)),
        PredicateAnswer::new("agent_acting", Some(0.75)),
    ];
    assert_eq!(
        wait_reason(&unrelated, WAIT_THRESHOLD),
        Some(WaitQuestionKind::OtherActing)
    );
}

// ---------------------------------------------------------------------------
// Geometry, ChangedRect, small_square, UIA element conversion
// ---------------------------------------------------------------------------

#[test]
fn rect_primitives_and_changed_rect_validity() {
    let r = Rect::new(10.0, 20.0, 100.0, 50.0);
    assert!(r.is_valid());
    assert!(approx_eq(r.area(), 5000.0));
    assert!(!r.is_caret());

    assert!(Rect::new(0.0, 0.0, 4.0, 40.0).is_caret());
    assert!(Rect::new(0.0, 0.0, 40.0, 4.0).is_caret());
    assert!(!Rect::new(0.0, 0.0, 4.1, 4.1).is_caret());
    assert!(is_caret(Rect::new(10.0, 10.0, 2.0, 18.0)));

    assert!(!Rect::new(f64::NAN, 0.0, 10.0, 10.0).is_valid());
    assert!(!Rect::new(0.0, f64::INFINITY, 10.0, 10.0).is_valid());
    assert_eq!(ChangedRect::Unknown.as_rect(), None);
    assert_eq!(ChangedRect::Empty.as_rect(), None);
    assert_eq!(ChangedRect::Area(r).as_rect(), Some(r));
    assert_eq!(
        ChangedRect::Area(Rect::new(0.0, 0.0, f64::NAN, 10.0)).as_rect(),
        None
    );

    // rect_inside with margin
    let outer = Rect::new(100.0, 100.0, 200.0, 200.0);
    assert!(rect_inside(Rect::new(92.0, 92.0, 216.0, 216.0), outer, 8.0));
    assert!(!rect_inside(Rect::new(91.9, 100.0, 50.0, 50.0), outer, 8.0));
    assert!(Rect::new(110.0, 110.0, 20.0, 20.0).inside(outer, 0.0));

    // rects_overlap uses strict inequality: touching edges do not overlap
    let a = Rect::new(0.0, 0.0, 10.0, 10.0);
    let touching_x = Rect::new(10.0, 0.0, 10.0, 10.0);
    let touching_y = Rect::new(0.0, 10.0, 10.0, 10.0);
    let overlapping = Rect::new(9.5, 9.5, 10.0, 10.0);
    assert!(!rects_overlap(a, touching_x));
    assert!(!rects_overlap(a, touching_y));
    assert!(rects_overlap(a, overlapping));
    assert!(a.overlaps(overlapping));
}

#[test]
fn small_square_boundaries_for_caret_area_and_aspect_ratio() {
    // 1280 * 800 = 1_024_000 -> 1% is 10_240 sq px.
    let valid_sq = fr(0.5, Some([100.0, 100.0, 40.0, 40.0]), Some(1), true);
    assert_eq!(
        small_square(&valid_sq),
        Some(Rect::new(100.0, 100.0, 40.0, 40.0))
    );

    // Exact aspect ratio bounds 0.5 and 2.0 are accepted.
    let ratio_half = fr(0.5, Some([0.0, 0.0, 20.0, 40.0]), Some(1), true);
    let ratio_two = fr(0.5, Some([0.0, 0.0, 40.0, 20.0]), Some(1), true);
    assert!(small_square(&ratio_half).is_some());
    assert!(small_square(&ratio_two).is_some());

    // Aspect ratio outside [0.5, 2.0] rejected.
    let too_wide = fr(0.5, Some([0.0, 0.0, 41.0, 20.0]), Some(1), true);
    let too_tall = fr(0.5, Some([0.0, 0.0, 19.0, 40.0]), Some(1), true);
    assert!(small_square(&too_wide).is_none());
    assert!(small_square(&too_tall).is_none());

    // Caret rejected.
    let caret = fr(0.5, Some([0.0, 0.0, 4.0, 4.0]), Some(1), true);
    assert!(small_square(&caret).is_none());

    // Area > 1% of frame (102 * 102 = 10_404 > 10_240) rejected; 100 * 100 = 10_000 accepted.
    let too_big = fr(0.5, Some([0.0, 0.0, 102.0, 102.0]), Some(1), true);
    let just_ok = fr(0.5, Some([0.0, 0.0, 100.0, 100.0]), Some(1), true);
    assert!(small_square(&too_big).is_none());
    assert!(small_square(&just_ok).is_some());

    // Unknown / Empty changed rect rejected.
    assert!(small_square(&fr(0.5, None, Some(1), true)).is_none());
    assert!(small_square(&fr_empty(0.5, true)).is_none());
}

#[test]
fn ui_element_conversion_maps_progress_bar_and_signed_bounds() {
    let uia = [
        UiElement {
            runtime_id: vec![1],
            name: "Loading".into(),
            control_type: "ProgressBar".into(),
            bounds: [100, 200, 400, 212],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        },
        UiElement {
            runtime_id: vec![2],
            name: "Button".into(),
            control_type: "Button".into(),
            bounds: [50, 60, 20, 30], // signed i32::saturating_sub -> -30, -30
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        },
    ];
    let table = ElementTable::from_ui_elements(Some(9), &uia);
    assert_eq!(table.frame_seq, Some(9));
    assert_eq!(table.elements.len(), 2);
    assert_eq!(table.elements[0].role, "progressbar");
    assert!(is_busy_role(&table.elements[0].role));
    assert_eq!(
        table.elements[0].bounds,
        Rect::new(100.0, 200.0, 300.0, 12.0)
    );
    assert_eq!(table.elements[1].role, "Button");
    assert!(!is_busy_role(&table.elements[1].role));
    assert_eq!(
        table.elements[1].bounds,
        Rect::new(50.0, 60.0, -30.0, -30.0)
    );
}

// ---------------------------------------------------------------------------
// Frame timestamp ordering (test_settle_race.py parity)
// ---------------------------------------------------------------------------

#[test]
fn shows_after_mirrors_freefall_capture_and_client_clock_rules() {
    let ack_t = 10.0;
    let at = Some(1.5);

    // Beat the ack (t < ack_t), captured after the input (1.6 > 1.5) -> true.
    let mut beat_ack = fr(9.9, None, Some(1), true);
    beat_ack.meta.captured = Some(1.6);
    assert!(shows_after(&beat_ack, ack_t, at));

    // Arrived after ack (t > ack_t), captured before input (1.4 < 1.5) -> false.
    let mut captured_before = fr(10.5, None, Some(1), true);
    captured_before.meta.captured = Some(1.4);
    assert!(!shows_after(&captured_before, ack_t, at));

    // Exact capture tie (captured == client_t) is strict `>` -> false.
    let mut captured_tie = fr(10.5, None, Some(1), true);
    captured_tie.meta.captured = Some(1.5);
    assert!(!shows_after(&captured_tie, ack_t, at));

    // No `captured`: falls back to session clock when client_ts absent.
    assert!(shows_after(&fr(10.5, None, Some(1), true), ack_t, at));
    assert!(!shows_after(&fr(9.9, None, Some(1), true), ack_t, at));

    // No `client_t`: always uses session clock `t > since`, ignoring `captured`.
    assert!(!shows_after(&beat_ack, ack_t, None));

    // Non-finite `captured` is ignored and falls back to session clock.
    let mut nan_cap = fr(9.9, None, Some(1), true);
    nan_cap.meta.captured = Some(f64::NAN);
    assert!(!shows_after(&nan_cap, ack_t, at));
    let mut inf_cap = fr(10.5, None, Some(1), true);
    inf_cap.meta.captured = Some(f64::INFINITY);
    assert!(shows_after(&inf_cap, ack_t, at));

    // Envelope `client_ts < client_t` rejects late pre-action frame.
    let mut early_env = fr(10.5, None, Some(1), true);
    early_env.meta.client_ts = Some(1.49);
    assert!(!shows_after(&early_env, ack_t, at));

    // Coarse-clock tie `client_ts == client_t` falls back to session clock `t > since`.
    let mut tie_env = fr(10.5, None, Some(1), true);
    tie_env.meta.client_ts = Some(1.5);
    assert!(shows_after(&tie_env, ack_t, at));
    let mut tie_env_before_ack = fr(9.9, None, Some(1), true);
    tie_env_before_ack.meta.client_ts = Some(1.5);
    assert!(!shows_after(&tie_env_before_ack, ack_t, at));
}

// ---------------------------------------------------------------------------
// Churn areas, real_changes, changing_until & frozen SettleBaseline
// ---------------------------------------------------------------------------

#[test]
fn caret_and_repeated_video_churn_are_ignored_while_real_motion_counts() {
    let video = Some([100.0, 100.0, 640.0, 360.0]);
    let frames = vec![
        fr(-1.0, video, Some(1), true),
        fr(-0.5, video, Some(1), true),
        fr(0.2, video, Some(1), true),
        fr(0.4, Some([310.0, 306.0, 2.0, 18.0]), Some(1), true),
    ];
    let view = View::new(0.0, 0.5, &frames);
    assert!(real_changes(&view).is_empty());
    assert_eq!(changing_until(&view, QUIET_S), None);

    // Motion outside the churn area counts and sets changing_until.
    let mut moved = frames.clone();
    moved.push(fr(0.45, Some([900.0, 500.0, 200.0, 60.0]), Some(1), true));
    let moved_view = View::new(0.0, 0.5, &moved);
    let ts: Vec<f64> = real_changes(&moved_view).iter().map(|f| f.t).collect();
    assert_eq!(ts, vec![0.45]);
    assert!(approx_eq(
        changing_until(&moved_view, QUIET_S).unwrap(),
        0.75
    ));
    // Once now >= 0.45 + QUIET_S, screen is still again.
    assert_eq!(changing_until(&View::new(0.0, 0.75, &moved), QUIET_S), None);

    // A single pre-action change is the prior action's reaction, not churn.
    let once = vec![
        fr(-0.5, Some([100.0, 100.0, 300.0, 300.0]), Some(1), true),
        fr(0.2, Some([120.0, 120.0, 100.0, 100.0]), Some(1), true),
    ];
    assert!(churn_areas(&once, 0.0, None).is_empty());
    assert_eq!(real_changes(&View::new(0.0, 0.3, &once)).len(), 1);
}

#[test]
fn large_pre_action_changes_and_carets_never_become_churn() {
    // >= 50% of 1280x800 (512_000 px^2) is never classified as localized churn.
    let big = Some([0.0, 0.0, 1000.0, 600.0]);
    let frames = vec![
        fr(-1.0, big, Some(1), true),
        fr(-0.5, big, Some(1), true),
        fr(0.2, big, Some(1), true),
    ];
    assert!(churn_areas(&frames, 0.0, None).is_empty());
    assert_eq!(real_changes(&View::new(0.0, 0.3, &frames)).len(), 1);

    // Repeated pre-action carets or unchanged frames never become churn.
    let caret_frames = vec![
        fr(-1.0, Some([50.0, 50.0, 2.0, 20.0]), Some(1), true),
        fr(-0.5, Some([50.0, 50.0, 2.0, 20.0]), Some(1), true),
        fr(-0.4, Some([100.0, 100.0, 200.0, 200.0]), Some(1), false),
        fr(-0.2, Some([100.0, 100.0, 200.0, 200.0]), Some(1), false),
    ];
    assert!(churn_areas(&caret_frames, 0.0, None).is_empty());
}

#[test]
fn heartbeat_with_new_pixels_counts_as_change_while_unchanged_does_not() {
    let frames = vec![fr_empty(-0.25, false), fr_empty(0.25, true)];
    let ts: Vec<f64> = real_changes(&View::new(0.0, 0.3, &frames))
        .iter()
        .map(|f| f.t)
        .collect();
    assert_eq!(ts, vec![0.25]);

    let unchanged = vec![fr_empty(0.25, false)];
    assert!(real_changes(&View::new(0.0, 0.3, &unchanged)).is_empty());
}

#[test]
fn frozen_baseline_survives_ring_eviction_of_pre_action_frames() {
    let video = Some([100.0, 100.0, 400.0, 300.0]);
    let initial = vec![
        fr_seq(1, -1.0, video, Some(1), true),
        fr_seq(2, -0.5, video, Some(1), true),
    ];
    let baseline = SettleBaseline::capture(&initial, 0.0, None);
    assert_eq!(baseline.churn.len(), 1);
    assert_eq!(baseline.before.as_ref().map(|f| f.seq), Some(2));

    // Suppose the ring evicted frames 1 and 2, leaving only post-action frames.
    let post_only = vec![fr_seq(3, 0.2, video, Some(2), true)];
    let mut view = View::new(0.0, 0.3, &post_only);
    view.churn = Some(&baseline.churn);
    view.before = baseline.before.as_ref();

    // Churn is still filtered out thanks to frozen baseline.
    assert!(real_changes(&view).is_empty());
    // Window opening (1 -> 2) is still detected thanks to frozen `before`.
    assert!(is_window_opened(&view));
}

// ---------------------------------------------------------------------------
// LocalJudge & local detectors
// ---------------------------------------------------------------------------

#[test]
fn local_judge_detects_spinners_busy_roles_window_openings_and_other_acting() {
    let mut judge = LocalJudge::default();
    assert_eq!(judge.name(), "local");
    assert!(approx_eq(judge.recheck_s(), QUIET_S));

    let spin = Some([620.0, 380.0, 40.0, 40.0]);
    let quiet_frames = vec![
        fr_seq(1, -0.25, None, Some(1), true),
        fr_seq(2, 0.25, Some([400.0, 300.0, 120.0, 40.0]), Some(1), true),
    ];
    let s_quiet = judge.look(&View::new(0.0, 1.0, &quiet_frames));
    assert_eq!(
        s_quiet.items_str(),
        [
            ("loading", Some(0.0)),
            ("opening", Some(0.0)),
            ("other_acting", Some(0.0)),
        ]
    );
    assert_eq!(s_quiet.asks, 0);
    assert!(approx_eq(s_quiet.cost_s, 0.0));

    // 3 post-action small-square repeats within 1s -> spinner.
    let spin_frames = vec![
        fr_seq(1, -0.25, None, Some(1), true),
        fr_seq(2, 0.25, spin, Some(1), true),
        fr_seq(3, 0.5, spin, Some(1), true),
        fr_seq(4, 0.75, spin, Some(1), true),
    ];
    assert!(is_spinner(&View::new(0.0, 0.8, &spin_frames)));
    assert_eq!(
        judge.look(&View::new(0.0, 0.8, &spin_frames)).loading,
        Some(1.0)
    );
    // Once the repeats fall outside RECENT_WINDOW_S (1.0s), spinner clears.
    assert!(!is_spinner(&View::new(0.0, 1.8, &spin_frames)));

    // Only 2 post-action changes at one small square (press + release): not a spinner.
    let btn = Some([600.0, 20.0, 32.0, 32.0]);
    let pressed_frames = vec![
        fr_seq(1, -0.2, btn, Some(1), true),
        fr_seq(2, 0.1, btn, Some(1), true),
        fr_seq(3, 0.25, btn, Some(1), true),
    ];
    assert!(!is_spinner(&View::new(0.0, 0.4, &pressed_frames)));

    // Moving 3px progress bar overlapping each BUSY_ROLES entry counts as loading.
    let filling_frames = vec![
        fr_seq(1, -0.25, None, Some(1), true),
        fr_seq(2, 0.5, Some([300.0, 400.0, 90.0, 3.0]), Some(1), true),
        fr_seq(3, 0.75, Some([300.0, 400.0, 120.0, 3.0]), Some(1), true),
    ];
    for &role in BUSY_ROLES {
        let table = ElementTable {
            frame_seq: Some(3),
            elements: vec![SettleElement::new(
                role,
                Rect::new(300.0, 396.0, 600.0, 10.0),
            )],
        };
        let mut view = View::new(0.0, 1.0, &filling_frames);
        view.table = Some(&table);
        assert!(is_busy_table(&view), "expected busy role {role} to match");
        assert_eq!(judge.look(&view).loading, Some(1.0));
    }

    // Stale table (frame_seq < newest.seq) is ignored.
    let stale_table = ElementTable {
        frame_seq: Some(2),
        elements: vec![SettleElement::new(
            "AXProgressIndicator",
            Rect::new(300.0, 396.0, 600.0, 10.0),
        )],
    };
    let mut stale_view = View::new(0.0, 1.0, &filling_frames);
    stale_view.table = Some(&stale_table);
    assert!(!is_busy_table(&stale_view));

    // Still progress bar elsewhere on screen does NOT count as loading.
    let far_table = ElementTable {
        frame_seq: None,
        elements: vec![SettleElement::new(
            "AXProgressIndicator",
            Rect::new(40.0, 700.0, 300.0, 10.0),
        )],
    };
    let mut still_bar_view = View::new(0.0, 1.0, &quiet_frames);
    still_bar_view.table = Some(&far_table);
    assert!(!is_busy_table(&still_bar_view));

    // Window count increase or decrease within OPEN_S triggers opening; expired does not.
    let sheet_open = vec![
        fr_seq(1, -0.25, None, Some(1), true),
        fr_seq(2, 0.25, Some([340.0, 0.0, 600.0, 400.0]), Some(2), true),
    ];
    assert!(is_window_opened(&View::new(0.0, 0.4, &sheet_open)));
    assert!(!is_window_opened(&View::new(0.0, 0.6, &sheet_open))); // 0.6 - 0.25 == 0.35 == OPEN_S
    assert!(!is_window_opened(&View::new(0.0, 1.0, &sheet_open)));

    let sheet_close = vec![
        fr_seq(1, -0.25, None, Some(2), true),
        fr_seq(2, 0.25, Some([340.0, 0.0, 600.0, 400.0]), Some(1), true),
    ];
    assert!(is_window_opened(&View::new(0.0, 0.4, &sheet_close)));

    // Missing window metadata -> false.
    let no_win = vec![
        fr_seq(1, -0.25, None, None, true),
        fr_seq(2, 0.25, None, Some(2), true),
    ];
    assert!(!is_window_opened(&View::new(0.0, 0.4, &no_win)));

    // Caller's other_acting flag propagates directly.
    let mut other_view = View::new(0.0, 1.0, &[]);
    other_view.other_acting = true;
    assert_eq!(judge.look(&other_view).other_acting, Some(1.0));
}

// ---------------------------------------------------------------------------
// Decision table (StepPlan)
// ---------------------------------------------------------------------------

#[test]
fn step_plan_threshold_priority_and_unsettled_recheck_rules() {
    let frames = [fr_seq(
        1,
        0.5,
        Some([0.0, 0.0, 100.0, 100.0]),
        Some(1),
        true,
    )];
    let view = View::new(0.0, 1.0, &frames);

    // At or above threshold -> wait; below unsure or None -> act.
    assert!(
        !StepPlan::default()
            .decide(
                &view,
                &Signals {
                    loading: Some(0.7),
                    ..Default::default()
                },
                0.3,
            )
            .act
    );
    assert!(
        !StepPlan::default()
            .decide(
                &view,
                &Signals {
                    opening: Some(0.95),
                    ..Default::default()
                },
                0.3,
            )
            .act
    );
    assert!(
        !StepPlan::default()
            .decide(
                &view,
                &Signals {
                    other_acting: Some(1.0),
                    ..Default::default()
                },
                0.3,
            )
            .act
    );
    assert!(
        StepPlan::default()
            .decide(
                &view,
                &Signals {
                    loading: Some(0.1),
                    opening: Some(0.2),
                    other_acting: Some(0.0),
                    ..Default::default()
                },
                0.3,
            )
            .act
    );
    assert!(
        StepPlan::default()
            .decide(&view, &Signals::default(), 0.3)
            .act
    );

    // Priority: Loading > Opening > OtherActing when multiple are >= threshold.
    let multi = Signals {
        loading: Some(0.8),
        opening: Some(0.9),
        other_acting: Some(1.0),
        ..Default::default()
    };
    let d = StepPlan::default().decide(&view, &multi, 0.3);
    assert!(!d.act);
    assert_eq!(d.reason, DecisionReason::Loading);

    // Confident wait on a later question beats an unsure answer on an earlier question.
    let unsure_and_sure = Signals {
        loading: Some(0.5),
        opening: Some(0.8),
        ..Default::default()
    };
    let d2 = StepPlan::default().decide(&view, &unsure_and_sure, 0.3);
    assert!(!d2.act);
    assert_eq!(d2.reason, DecisionReason::Opening);

    // Each question gets its own single unsure recheck, then acts.
    let mut plan = StepPlan::default();
    let unsure_both = Signals {
        loading: Some(0.5),
        opening: Some(0.4),
        ..Default::default()
    };
    let r1 = plan.decide(&view, &unsure_both, 0.3);
    assert!(!r1.act);
    assert_eq!(r1.reason, DecisionReason::Unsure(WaitQuestionKind::Loading));
    assert!(approx_eq(r1.wake_at.unwrap(), 1.3));

    let r2 = plan.decide(&view, &unsure_both, 0.3);
    assert!(!r2.act);
    assert_eq!(r2.reason, DecisionReason::Unsure(WaitQuestionKind::Opening));

    let r3 = plan.decide(&view, &unsure_both, 0.3);
    assert!(r3.act);
    assert_eq!(r3.reason, DecisionReason::Settled);
    assert_eq!(r3.wake_at, None);

    // A sure wait never degrades into an act regardless of repeat count.
    let sure = Signals {
        loading: Some(0.9),
        ..Default::default()
    };
    for _ in 0..5 {
        assert!(!plan.decide(&view, &sure, 0.3).act);
    }
}

#[test]
fn step_plan_opening_wake_clamps_to_open_s_only_when_in_future() {
    // Fresh frame at t=0.9, now=1.0 -> newest.t + OPEN_S = 1.25 < 1.0 + 0.3 = 1.3.
    let fresh = [fr_seq(
        1,
        0.9,
        Some([0.0, 0.0, 200.0, 200.0]),
        Some(2),
        true,
    )];
    let d_fresh = StepPlan::default().decide(
        &View::new(0.0, 1.0, &fresh),
        &Signals {
            opening: Some(0.9),
            ..Default::default()
        },
        0.3,
    );
    assert!(!d_fresh.act);
    assert_eq!(d_fresh.reason, DecisionReason::Opening);
    assert!(approx_eq(d_fresh.wake_at.unwrap(), 1.25));

    // Old frame at t=0.2, now=1.0 -> newest.t + OPEN_S = 0.55 <= now -> keeps now + recheck_s = 1.3.
    let old = [fr_seq(
        1,
        0.2,
        Some([0.0, 0.0, 200.0, 200.0]),
        Some(2),
        true,
    )];
    let d_old = StepPlan::default().decide(
        &View::new(0.0, 1.0, &old),
        &Signals {
            opening: Some(0.9),
            ..Default::default()
        },
        0.3,
    );
    assert!(!d_old.act);
    assert!(approx_eq(d_old.wake_at.unwrap(), 1.3));
}

// ---------------------------------------------------------------------------
// DecisionJudge
// ---------------------------------------------------------------------------

#[test]
fn decision_judge_caches_per_frame_preserves_caller_flag_and_tracks_cost() {
    let decider = StubDecider::with_latencies(&[
        ("page_loading", Some(0.9), 15.0),
        ("sheet_opening", Some(0.1), 42.0),
        ("agent_acting", Some(0.05), 30.0),
    ]);
    let counter = Arc::new(AtomicUsize::new(0));
    let c_ref = Arc::clone(&counter);
    let mut judge = DecisionJudge::new(decider)
        .with_recheck_s(0.4)
        .with_context_fn(move || {
            let n = c_ref.fetch_add(1, Ordering::SeqCst) + 1;
            format!("ctx-{n}")
        });
    assert_eq!(judge.name(), "decision");
    assert!(approx_eq(judge.recheck_s(), 0.4));

    // Empty frames -> default signals, zero decider calls.
    let empty = judge.look(&View::new(0.0, 0.5, &[]));
    assert_eq!(empty, Signals::default());
    assert_eq!(judge.decider().calls.len(), 0);

    let f7 = [fr_seq(
        7,
        0.25,
        Some([0.0, 0.0, 100.0, 100.0]),
        Some(1),
        true,
    )];
    let mut v1 = View::new(0.0, 0.5, &f7);
    v1.deadline = Some(2.0);
    let a = judge.look(&v1);

    let mut v2 = View::new(0.0, 0.8, &f7);
    v2.other_acting = true;
    let b = judge.look(&v2);

    let c = judge.look(&View::new(0.0, 0.9, &f7));

    assert_eq!(judge.decider().calls.len(), 1);
    assert_eq!(
        judge.decider().calls[0].0,
        vec!["page_loading", "sheet_opening", "agent_acting"]
    );
    assert_eq!(judge.decider().calls[0].1, 7);
    assert_eq!(judge.decider().calls[0].2, "ctx-1");
    assert!(approx_eq(judge.decider().calls[0].3.unwrap(), 1.5));

    assert_eq!(
        (a.loading, a.opening, a.other_acting, a.asks),
        (Some(0.9), Some(0.1), Some(0.05), 1)
    );
    assert!(approx_eq(a.cost_s, 0.042)); // max latency across answers
    assert_eq!(b.other_acting, Some(1.0));
    assert_eq!(b.asks, 0);
    assert_eq!(c.other_acting, Some(0.05));
    assert_eq!(c.asks, 0);

    // New frame seq triggers a fresh decider call; past deadline clamps budget to MIN_DECIDER_BUDGET_S.
    let f8 = [fr_seq(
        8,
        1.0,
        Some([0.0, 0.0, 100.0, 100.0]),
        Some(1),
        true,
    )];
    let mut v4 = View::new(0.0, 2.5, &f8);
    v4.deadline = Some(2.0);
    let d = judge.look(&v4);
    assert_eq!(judge.decider().calls.len(), 2);
    assert_eq!(judge.decider().calls[1].1, 8);
    assert_eq!(judge.decider().calls[1].2, "ctx-2");
    assert!(approx_eq(
        judge.decider().calls[1].3.unwrap(),
        MIN_DECIDER_BUDGET_S
    ));
    assert_eq!(d.asks, 1);
}

#[test]
fn decision_judge_failed_request_fails_closed_and_caches_per_frame() {
    let mut decider = StubDecider::new(&[]);
    decider.fail = true;
    let mut judge = DecisionJudge::new(decider);

    let frames = [fr_seq(3, 0.25, None, Some(1), true)];
    let mut v1 = View::new(0.0, 1.0, &frames);
    v1.other_acting = true;
    let first = judge.look(&v1);
    let second = judge.look(&View::new(0.0, 1.3, &frames));

    assert_eq!(judge.decider().calls.len(), 1);
    assert_eq!(first.loading, Some(1.0));
    assert_eq!(first.other_acting, Some(1.0));
    assert_eq!(first.asks, 1);
    assert_eq!(second.loading, Some(1.0));
    assert_eq!(second.other_acting, None);
    assert_eq!(second.asks, 0);
}

#[test]
fn decision_judge_seed_avoids_query_for_seeded_seq_only() {
    let decider = StubDecider::new(&[("page_loading", 0.99)]);
    let mut judge = DecisionJudge::new(decider).with_context("seed-test");
    judge.seed(
        5,
        &[
            PredicateAnswer::new("page_loading", Some(0.05)),
            PredicateAnswer::new("sheet_opening", Some(0.02)),
            PredicateAnswer::new("agent_acting", Some(0.01)),
        ],
    );

    let f5 = [fr_seq(5, 0.25, None, Some(1), true)];
    let s5 = judge.look(&View::new(0.0, 0.5, &f5));
    assert_eq!(judge.decider().calls.len(), 0);
    assert_eq!(s5.loading, Some(0.05));
    assert_eq!(s5.asks, 0);

    // Different frame seq still queries the decider.
    let f6 = [fr_seq(6, 0.6, None, Some(1), true)];
    let s6 = judge.look(&View::new(0.0, 0.8, &f6));
    assert_eq!(judge.decider().calls.len(), 1);
    assert_eq!(s6.loading, Some(0.99));
    assert_eq!(s6.asks, 1);
}

// ---------------------------------------------------------------------------
// Rule builders & early-end predicates
// ---------------------------------------------------------------------------

#[test]
fn rule_builders_and_may_end_early_match_freefall_invariants() {
    let sr = settle_rule(1.5);
    assert!(approx_eq(sr.react_s, 1.5));
    assert!(approx_eq(sr.cap_s, 1.5 + SETTLE_EXTRA_S));
    assert!(sr.need_reaction);
    assert!(sr.trust_first);
    assert_eq!(sr.min_changes, 1);
    assert_eq!(sr.quiet_s, None);

    let er = early_wait_rule();
    assert!(approx_eq(er.react_s, 0.0));
    assert!(approx_eq(er.cap_s, SETTLE_EXTRA_S + QUIET_S));
    assert!(!er.need_reaction);
    assert!(!er.trust_first);
    assert_eq!(er.min_changes, 0);

    // wait_line_rule clamps quiet_s to [QUIET_S, WAIT_LINE_QUIET_S] using cap_s / 4.
    assert!(approx_eq(wait_line_rule(0.5).quiet_s.unwrap(), QUIET_S));
    assert!(approx_eq(wait_line_rule(1.0).quiet_s.unwrap(), QUIET_S));
    assert!(approx_eq(wait_line_rule(2.0).quiet_s.unwrap(), 0.5));
    assert!(approx_eq(
        wait_line_rule(5.0).quiet_s.unwrap(),
        WAIT_LINE_QUIET_S
    ));
    let wr = wait_line_rule(3.0);
    assert!(!wr.need_reaction);
    assert!(!wr.trust_first);
    assert_eq!(wr.min_changes, 2);

    // Verb-based early end check.
    assert!(may_end_early(Some(EARLY_END_OK)));
    assert!(may_end_early(Some(&["el_press", "done"])));
    assert!(may_end_early(Some(&["el_type", "say", "wait"])));
    assert!(!may_end_early(None));
    assert!(!may_end_early(Some(&[])));
    for verb in [
        "click", "double", "drag", "scroll", "move", "press", "type", "hold",
    ] {
        assert!(!may_end_early(Some(&["el_press", verb])), "verb={verb}");
    }

    // Typed ActionCommand early end check.
    assert!(may_end_early_commands(Some(&[
        ActionCommand::ClickElement { id: 1 },
        ActionCommand::TypeElement {
            id: 2,
            text: "hi".into(),
        },
        ActionCommand::InvokeElement {
            name: "Submit".into(),
        },
        ActionCommand::Say {
            text: "working".into(),
        },
        ActionCommand::AskUser {
            question: "ok?".into(),
        },
        ActionCommand::Wait { ms: 200 },
        ActionCommand::Done {
            summary: "ok".into(),
        },
    ])));
    assert!(!may_end_early_commands(None));
    assert!(!may_end_early_commands(Some(&[])));

    let forbidden = [
        ActionCommand::Click {
            x: 10,
            y: 20,
            button: MouseButton::Left,
            count: 1,
        },
        ActionCommand::DoubleClick { x: 10, y: 20 },
        ActionCommand::RightClick { x: 10, y: 20 },
        ActionCommand::Drag {
            x1: 0,
            y1: 0,
            x2: 10,
            y2: 10,
        },
        ActionCommand::Move { x: 10, y: 20 },
        ActionCommand::Scroll {
            x: None,
            y: None,
            dx: 0,
            dy: -3,
        },
        ActionCommand::Type {
            text: "hello".into(),
        },
        ActionCommand::Press {
            combo: "Return".into(),
        },
    ];
    for cmd in forbidden {
        assert!(
            !may_end_early_commands(Some(&[ActionCommand::ClickElement { id: 1 }, cmd.clone()])),
            "expected {cmd:?} to disallow early end"
        );
    }
}

// ---------------------------------------------------------------------------
// Sans-I/O SettleMachine transitions
// ---------------------------------------------------------------------------

#[test]
fn settle_machine_zero_react_and_deduplicated_wait_log() {
    let pre = [fr_seq(1, -0.25, None, Some(1), false)];

    // react_s = 0, need_reaction = true -> immediate NoChange (or Stopped).
    let mut m_no_change = SettleMachine::new(
        0.0,
        0.0,
        &pre,
        WaitRule {
            react_s: 0.0,
            cap_s: 1.0,
            need_reaction: true,
            trust_first: false,
            min_changes: 1,
            quiet_s: None,
        },
        QUIET_S,
        WAIT_THRESHOLD,
        None,
    );
    match m_no_change.poll(0.0, &pre, false) {
        SettlePoll::Done(sw) => assert_eq!(sw.reason, StepEndReason::NoChange),
        other => panic!("expected Done(NoChange), got {other:?}"),
    }
    // Polling a finished machine stays finished.
    match m_no_change.poll(0.5, &pre, false) {
        SettlePoll::Done(sw) => assert_eq!(sw.reason, StepEndReason::NoChange),
        other => panic!("expected Done(NoChange), got {other:?}"),
    }

    let mut m_stopped = SettleMachine::new(
        0.0,
        0.0,
        &pre,
        WaitRule {
            react_s: 0.0,
            cap_s: 1.0,
            need_reaction: true,
            trust_first: false,
            min_changes: 1,
            quiet_s: None,
        },
        QUIET_S,
        WAIT_THRESHOLD,
        None,
    );
    match m_stopped.poll(0.0, &pre, true) {
        SettlePoll::Done(sw) => assert_eq!(sw.reason, StepEndReason::Stopped),
        other => panic!("expected Done(Stopped), got {other:?}"),
    }

    // Consecutive Reaction and Changing polls are deduplicated in waits log.
    let mut m_wait_line = SettleMachine::new(
        0.0,
        0.0,
        &pre,
        WaitRule {
            react_s: 0.0,
            cap_s: 2.0,
            need_reaction: false,
            trust_first: false,
            min_changes: 2,
            quiet_s: Some(0.3),
        },
        QUIET_S,
        WAIT_THRESHOLD,
        None,
    );
    assert!(approx_eq(m_wait_line.deadline(), 2.0));
    assert!(matches!(
        m_wait_line.poll(0.1, &pre, false),
        SettlePoll::WaitUntil { .. }
    ));
    assert!(matches!(
        m_wait_line.poll(0.2, &pre, false),
        SettlePoll::WaitUntil { .. }
    ));

    let two_changes = [
        pre[0].clone(),
        fr_seq(2, 0.3, Some([0.0, 0.0, 300.0, 300.0]), Some(1), true),
        fr_seq(3, 0.4, Some([0.0, 0.0, 300.0, 300.0]), Some(1), true),
    ];
    assert!(matches!(
        m_wait_line.poll(0.45, &two_changes, false),
        SettlePoll::WaitUntil { .. }
    ));
    assert!(matches!(
        m_wait_line.poll(0.55, &two_changes, false),
        SettlePoll::WaitUntil { .. }
    ));
    assert!(matches!(
        m_wait_line.poll(0.7, &two_changes, false),
        SettlePoll::NeedJudge { .. }
    ));
    match m_wait_line.apply_signals(0.7, Some(0.4), Signals::default(), QUIET_S, 0.72) {
        SettleStep::Act(sw) => {
            assert_eq!(sw.reason, StepEndReason::Settled);
            assert!(approx_eq(sw.waited_s, 0.72));
            assert_eq!(sw.looks, 1);
            assert_eq!(
                sw.waits,
                vec![WaitLogEntry::Reaction, WaitLogEntry::Changing]
            );
        }
        other => panic!("expected Act, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// ActOrWait full driver scenarios (test_act_or_wait.py parity)
// ---------------------------------------------------------------------------

#[test]
fn act_or_wait_wrong_wait_and_never_settling_screen_end_at_hard_cap() {
    let (t1, out1) = run_virtual(
        vec![
            fr(-0.5, None, Some(1), true),
            fr(0.25, Some([0.0, 0.0, 300.0, 300.0]), Some(1), true),
        ],
        FixedJudge::new(Some(0.99), None, None),
        WaitRule {
            react_s: 1.5,
            cap_s: 4.0,
            need_reaction: true,
            trust_first: false,
            min_changes: 1,
            quiet_s: None,
        },
    );
    assert_eq!(out1.reason, StepEndReason::Cap);
    assert!(approx_eq(t1, 4.0));
    assert!(out1.waits.contains(&WaitLogEntry::Loading));
    assert!(
        out1.waits
            .iter()
            .all(|w| matches!(w, WaitLogEntry::Changing | WaitLogEntry::Loading))
    );

    let mut continuous = vec![fr(-0.5, None, Some(1), true)];
    for i in 1..40 {
        continuous.push(fr(
            0.25 * f64::from(i),
            Some([0.0, 0.0, 900.0, 700.0]),
            Some(1),
            true,
        ));
    }
    let (t2, out2) = run_virtual(
        continuous,
        FixedJudge::new(None, None, None),
        WaitRule {
            react_s: 1.5,
            cap_s: 2.0,
            need_reaction: true,
            trust_first: false,
            min_changes: 1,
            quiet_s: None,
        },
    );
    assert_eq!(out2.reason, StepEndReason::Cap);
    assert!(approx_eq(t2, 2.0));
}

#[test]
fn act_or_wait_no_reaction_reports_no_change_without_consulting_judge() {
    let clock = VirtualClock::new(0.0);
    let ring = VirtualRing::new(vec![fr(-0.5, None, Some(1), true)], clock.clone(), 8);
    let mut aow = ActOrWait::new(ring, FixedJudge::new(None, None, None), clock.clone());
    let out = aow.wait(
        0.0,
        WaitRule {
            react_s: 1.5,
            cap_s: 4.0,
            need_reaction: true,
            trust_first: false,
            min_changes: 1,
            quiet_s: None,
        },
        None,
    );
    assert_eq!(out.reason, StepEndReason::NoChange);
    assert!(out.changed.is_none());
    assert!(approx_eq(clock.now(), 1.5));
    assert_eq!(aow.judge.looks, 0);
}

#[test]
fn trust_first_acts_immediately_when_settled_and_requires_quiet_after_wait() {
    let frames = vec![
        fr(-0.5, None, Some(1), true),
        fr(0.25, Some([400.0, 300.0, 120.0, 40.0]), Some(1), true),
    ];
    let (t_fast, out_fast) = run_virtual(frames.clone(), LocalJudge::default(), settle_rule(1.5));
    assert_eq!(out_fast.reason, StepEndReason::Settled);
    assert!(approx_eq(t_fast, 0.25));

    // Without trust_first, screen must also remain still for quiet_s.
    let (t_quiet, out_quiet) = run_virtual(
        frames,
        LocalJudge::default(),
        WaitRule {
            react_s: 1.5,
            cap_s: 4.0,
            need_reaction: false,
            trust_first: false,
            min_changes: 1,
            quiet_s: None,
        },
    );
    assert_eq!(out_quiet.reason, StepEndReason::Settled);
    assert!(approx_eq(t_quiet, 0.25 + QUIET_S));

    // When trust_first=true and the judge says wait on the first frame, `first`
    // clears so any subsequent motion must also become still for quiet_s.
    let frames_two = vec![
        fr(-0.5, None, Some(1), true),
        fr(0.25, Some([400.0, 300.0, 120.0, 40.0]), Some(1), true),
        fr(0.40, Some([400.0, 300.0, 180.0, 40.0]), Some(1), true),
    ];
    let judge = ScriptedJudge::new(
        vec![
            Signals {
                loading: Some(0.9),
                ..Default::default()
            },
            Signals {
                loading: Some(0.0),
                ..Default::default()
            },
        ],
        QUIET_S,
    );
    let (t_after_wait, out_after_wait) = run_virtual(frames_two, judge, settle_rule(1.5));
    assert_eq!(out_after_wait.reason, StepEndReason::Settled);
    assert!(approx_eq(t_after_wait, 0.40 + QUIET_S));
    assert_eq!(
        out_after_wait.waits,
        vec![WaitLogEntry::Loading, WaitLogEntry::Changing]
    );
}

#[test]
fn wait_line_rule_requires_two_changes_and_holds_when_loading() {
    // 0 changes -> full cap.
    let (t0, o0) = run_virtual(
        vec![fr(-0.5, None, Some(1), true)],
        LocalJudge::default(),
        wait_line_rule(0.5),
    );
    assert_eq!(o0.reason, StepEndReason::Cap);
    assert!(approx_eq(t0, 0.5));

    // 1 change -> still full cap.
    let (t1, o1) = run_virtual(
        vec![
            fr(-0.5, None, Some(1), true),
            fr(0.1, Some([0.0, 0.0, 600.0, 400.0]), Some(1), true),
        ],
        LocalJudge::default(),
        wait_line_rule(0.5),
    );
    assert_eq!(o1.reason, StepEndReason::Cap);
    assert!(approx_eq(t1, 0.5));

    // 2 changes by 0.2s on a 3.0s wait -> settles at 0.2 + WAIT_LINE_QUIET_S (0.6) = 0.8s.
    let two = vec![
        fr(-0.5, None, Some(1), true),
        fr(0.1, Some([0.0, 0.0, 600.0, 400.0]), Some(1), true),
        fr(0.2, Some([0.0, 0.0, 600.0, 400.0]), Some(1), true),
    ];
    let (t2, o2) = run_virtual(two.clone(), LocalJudge::default(), wait_line_rule(3.0));
    assert_eq!(o2.reason, StepEndReason::Settled);
    assert!(approx_eq(t2, 0.8));

    // Same 2 changes, but judge says loading -> holds to cap (0.9s).
    let (t3, o3) = run_virtual(
        two,
        FixedJudge::new(Some(0.9), None, None),
        wait_line_rule(0.9),
    );
    assert_eq!(o3.reason, StepEndReason::Cap);
    assert!(approx_eq(t3, 0.9));
    assert!(o3.waits.contains(&WaitLogEntry::Loading));
}

#[test]
fn slow_decider_and_old_opening_frame_respect_cap_without_spinning() {
    // Slow decider bounded by remaining deadline budget never outlasts cap_s.
    let clock = VirtualClock::new(0.0);
    let ring = VirtualRing::new(
        vec![fr(0.0, Some([0.0, 0.0, 300.0, 300.0]), Some(1), true)],
        clock.clone(),
        8,
    );
    let mut decider = StubDecider::new(&[("page_loading", 0.0)]);
    decider.clock = Some(clock.clone());
    decider.delay_s = 5.0;
    let mut aow = ActOrWait::new(ring, DecisionJudge::new(decider), clock.clone());
    let out = aow.wait(
        -0.5,
        WaitRule {
            react_s: 0.3,
            cap_s: 0.4,
            need_reaction: false,
            trust_first: false,
            min_changes: 1,
            quiet_s: None,
        },
        None,
    );
    assert_eq!(out.reason, StepEndReason::Cap);
    assert!(out.waited_s <= 0.4 + 1e-6);

    // Old frame saying sheet_opening=0.9 never spins the loop and queries decider once.
    let clock2 = VirtualClock::new(2.0);
    let ring2 = VirtualRing::new(
        vec![
            fr_empty(0.0, false),
            fr(1.0, Some([0.0, 0.0, 300.0, 300.0]), Some(1), true),
        ],
        clock2.clone(),
        8,
    );
    let decider2 = StubDecider::new(&[
        ("page_loading", 0.0),
        ("sheet_opening", 0.9),
        ("agent_acting", 0.0),
    ]);
    let mut aow2 = ActOrWait::new(ring2, DecisionJudge::new(decider2), clock2);
    let out2 = aow2.wait(
        0.5,
        WaitRule {
            react_s: 0.5,
            cap_s: 0.6,
            need_reaction: false,
            trust_first: false,
            min_changes: 1,
            quiet_s: None,
        },
        None,
    );
    assert_eq!(out2.reason, StepEndReason::Cap);
    assert!(out2.looks < 10);
    assert_eq!(aow2.judge.decider().calls.len(), 1);
}

#[test]
fn stop_flag_interrupts_both_reaction_and_settling_within_stop_poll_s() {
    // Stop during reaction wait (no frames after action).
    let clock1 = VirtualClock::new(0.0);
    let ring1 = VirtualRing::new(vec![fr(-0.5, None, Some(1), true)], clock1.clone(), 8);
    let stop_clock1 = clock1.clone();
    let mut aow1 = ActOrWait::new(ring1, LocalJudge::default(), clock1)
        .with_stopped(move || stop_clock1.now() >= 0.15);
    let out1 = aow1.wait(0.0, settle_rule(1.5), None);
    assert_eq!(out1.reason, StepEndReason::Stopped);
    assert!(out1.waited_s <= 0.15 + STOP_POLL_S + 1e-6);

    // Stop during settling wait while judge keeps saying loading.
    let clock2 = VirtualClock::new(0.0);
    let ring2 = VirtualRing::new(
        vec![
            fr(-0.5, None, Some(1), true),
            fr(0.1, Some([0.0, 0.0, 300.0, 300.0]), Some(1), true),
        ],
        clock2.clone(),
        8,
    );
    let flag = Arc::new(AtomicBool::new(false));
    let flag_ref = Arc::clone(&flag);
    let stop_clock2 = clock2.clone();
    let mut aow2 = ActOrWait::new(ring2, FixedJudge::new(Some(1.0), None, None), clock2)
        .with_stopped(move || {
            if stop_clock2.now() >= 0.2 {
                flag_ref.store(true, Ordering::SeqCst);
            }
            flag_ref.load(Ordering::SeqCst)
        });
    let out2 = aow2.wait(0.0, settle_rule(1.5), None);
    assert_eq!(out2.reason, StepEndReason::Stopped);
    assert!(out2.waited_s <= 0.2 + STOP_POLL_S + 1e-6);
}

#[test]
fn act_or_wait_client_clock_race_frame_before_ack_and_stale_frame_after_ack() {
    // Frame beat the ack (t=0.9 < since=1.0), but captured=10.6 > client_t=10.5 -> settles at once.
    let clock1 = VirtualClock::new(1.0);
    let mut beat = fr(0.9, Some([100.0, 100.0, 200.0, 200.0]), Some(1), true);
    beat.meta.captured = Some(10.6);
    let ring1 = VirtualRing::new(vec![beat], clock1.clone(), 8);
    let mut aow1 = ActOrWait::new(ring1, LocalJudge::default(), clock1);
    let out1 = aow1.wait(1.0, settle_rule(1.5), Some(10.5));
    assert_eq!(out1.reason, StepEndReason::Settled);
    assert!(approx_eq(out1.waited_s, 0.0));
    assert!(out1.changed.is_some());

    // Frame arrived after ack (t=1.2 > since=1.0), but captured=10.4 < client_t=10.5 -> no_change.
    let clock2 = VirtualClock::new(1.0);
    let mut stale = fr(1.2, Some([100.0, 100.0, 200.0, 200.0]), Some(1), true);
    stale.meta.captured = Some(10.4);
    let ring2 = VirtualRing::new(vec![stale], clock2.clone(), 8);
    let mut aow2 = ActOrWait::new(ring2, LocalJudge::default(), clock2);
    let out2 = aow2.wait(1.0, settle_rule(1.5), Some(10.5));
    assert_eq!(out2.reason, StepEndReason::NoChange);
    assert!(out2.changed.is_none());
    assert!(approx_eq(out2.waited_s, 1.5));
}

#[test]
fn act_or_wait_with_dynamic_table_and_other_acting_callbacks_settles_once_clear() {
    let clock = VirtualClock::new(0.0);
    let ring = VirtualRing::new(
        vec![
            fr(-0.2, None, Some(1), true),
            fr(0.1, Some([300.0, 400.0, 100.0, 3.0]), Some(1), true),
            fr(0.5, Some([300.0, 400.0, 150.0, 3.0]), Some(1), true),
        ],
        clock.clone(),
        8,
    );
    let act_clock = clock.clone();
    let mut aow = ActOrWait::new(ring, LocalJudge::default(), clock.clone())
        .with_quiet_s(0.2)
        .with_threshold(WAIT_THRESHOLD)
        .with_table(|f| {
            // Busy progress bar present on seq 2, gone by seq 3.
            if f.seq == 2 {
                Some(ElementTable {
                    frame_seq: Some(f.seq),
                    elements: vec![SettleElement::new(
                        "progressbar",
                        Rect::new(300.0, 396.0, 600.0, 10.0),
                    )],
                })
            } else {
                Some(ElementTable {
                    frame_seq: Some(f.seq),
                    elements: Vec::new(),
                })
            }
        })
        .with_other_acting(move || act_clock.now() < 0.8);

    let out = aow.wait(0.0, settle_rule(1.5), None);
    assert_eq!(out.reason, StepEndReason::Settled);
    assert!(out.waits.contains(&WaitLogEntry::Loading));
    assert!(out.waits.contains(&WaitLogEntry::OtherActing));
    assert!(clock.now() >= 0.8);
    assert!(clock.now() < 2.5);
}

#[test]
fn virtual_ring_and_step_wait_edge_cases() {
    let empty_sw = StepWait::new(StepEndReason::Settled);
    assert!(approx_eq(empty_sw.waited_s, 0.0));
    assert_eq!(empty_sw.looks, 0);
    assert_eq!(empty_sw.asks, 0);
    assert!(empty_sw.waits.is_empty());

    // VirtualRing sorts unsorted frames, assigns 1..=N seqs when 0, and respects capacity.
    let clock = VirtualClock::default();
    let ring = VirtualRing::new(
        vec![
            fr(0.3, None, Some(1), true),
            fr(0.1, None, Some(1), true),
            fr(0.2, None, Some(1), true),
        ],
        clock.clone(),
        2,
    );
    assert_eq!(ring.seq(), 0);
    assert!(ring.latest(0).is_empty());
    assert!(ring.latest(4).is_empty());

    clock.advance_to(0.25);
    let vis = ring.latest(10);
    assert_eq!(vis.len(), 2);
    assert_eq!(vis[0].seq, 1);
    assert_eq!(vis[1].seq, 2);
    assert_eq!(ring.seq(), 2);

    clock.advance_by(0.1); // 0.35 -> frame 3 visible, frame 1 evicted due to size=2
    let vis2 = ring.latest(10);
    assert_eq!(vis2.len(), 2);
    assert_eq!(vis2[0].seq, 2);
    assert_eq!(vis2[1].seq, 3);
    assert_eq!(ring.latest(1).len(), 1);
    assert_eq!(ring.latest(1)[0].seq, 3);
    assert_eq!(FrameMeta::default().changed_rect, ChangedRect::Unknown);
}
