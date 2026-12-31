use super::*;

fn click() -> ActionCommand {
    ActionCommand::Click {
        x: 14,
        y: 12,
        button: MouseButton::Left,
        count: 1,
    }
}
fn control(id: i32) -> UiElement {
    UiElement {
        runtime_id: vec![1, id],
        name: format!("Test {id}"),
        control_type: "CheckBox".into(),
        bounds: [10 * id, 10, 10 * id + 9, 30],
        is_enabled: true,
        is_password: false,
        is_checked: Some(false),
        is_selected: None,
        is_expanded: None,
    }
}
fn fixture() -> Session {
    let mut state = LiveSessionSnapshot::new(std::env::temp_dir(), None, None, false);
    state.tts_muted = true;
    let mut s = Session::new(state, SafetyHookState::new(), None);
    s.submit("say init", "Typed", 0.);
    s.s.busy = true;
    s.s.mode = AgentMode::Drive;
    s.s.safe_check = false;
    s.live = true;
    s.model_turn = true;
    s.round = 1;
    s.begin_turn_authority(GrantOwner::Tui);
    let target = ForegroundTarget {
        hwnd: 101,
        pid: 23,
        creation_time_100ns: 12,
        process_name: "Test.exe".into(),
        title: "Test".into(),
    };
    let window = target_id(&target);
    s.desktop.generation = 2;
    s.desktop.capture_ms = now_epoch_ms();
    s.origin = Some(window);
    s.desktop.target = Some(target);
    s.s.latest_ui_elements = vec![control(1), control(2)];
    s.desktop.click_anchor = Some(s.click_anchor(&click()).expect("unique visible control"));
    s.wave_c.arm_post_action_verifier(
        &s.s.latest_ui_elements,
        s.desktop.target.as_ref().map(target_window_info).as_ref(),
        None,
    );
    s.wave_c.mark_action_complete();
    s.desktop.pending_observation = Some(PendingObservation {
        review: None,
        turn: s.turn,
        target: window,
        request: SnapshotRequest {
            hwnd: 101,
            id: 7,
            requested_ms: now_epoch_ms(),
            since: Instant::now(),
        },
    });
    s.plan = VecDeque::from([
        ActionCommand::Type {
            text: "private-test-string".into(),
        },
        ActionCommand::Done {
            summary: "unearned success".into(),
        },
    ]);
    s.s.turn_log[0].commands_executed = 1;
    s
}
fn review(s: &mut Session, stamp: u64) -> bool {
    let anchor = s
        .desktop
        .pending_observation
        .take()
        .unwrap()
        .review
        .unwrap();
    let (diff, receipt) = s.wave_c.observe_post_action_verifier(
        s.desktop.target.as_ref().map(target_window_info).as_ref(),
        Some((&s.s.latest_ui_elements, stamp)),
    );
    s.settle_click_review(anchor, diff.as_ref(), receipt.as_ref())
}
#[test]
fn fresh_same_control_change_requests_replan_without_replaying_the_tail() {
    let mut s = fixture();
    s.uncertain_click(1, "sent".into());
    assert!(s.s.busy && s.plan.is_empty());
    s.s.latest_ui_elements[0].is_checked = Some(true);
    assert!(review(&mut s, now_epoch_ms() + 1));
    assert!(s.plan.is_empty() && !s.round_mutated && !s.work_verified_ok);
    assert_eq!(s.round, 2);
    assert_eq!(s.s.turn_log[0].commands_executed, 1);
    assert_eq!(s.original_elements[0].is_checked, Some(true));
    let guard = s.desktop.reviewed_click.as_ref().unwrap();
    assert!(guard.repeats(&click(), &s.original_elements));
    assert!(!guard.repeats(
        &ActionCommand::DoubleClick { x: 25, y: 15 },
        &s.original_elements
    ));
    assert!(s.click_anchor(&click()).is_none());
    assert!(
        s.s.run_events
            .iter()
            .any(|r| r.message.contains("Discarded after click · type → report"))
    );
    assert!(
        !s.s.run_events
            .iter()
            .any(|r| r.message.contains("private-test-string") || r.message.contains("unearned"))
    );
    s.event(Event::ReviewTargetLost(s.turn));
    assert!(!s.s.busy && s.desktop.reviewed_click.is_none());
}
#[test]
fn no_op_stale_or_unrelated_change_never_releases_more_input() {
    for case in 0..10 {
        let mut s = fixture();
        s.uncertain_click(1, "sent".into());
        assert!(s.enqueue_task("say do not run", "Typed", 0., None));
        let mut stamp = now_epoch_ms() + 1;
        s.s.latest_ui_elements[0].is_checked = Some(true);
        match case {
            0 => s.s.latest_ui_elements[0].is_checked = Some(false),
            1 => {
                s.s.latest_ui_elements[0].is_checked = Some(false);
                s.s.latest_ui_elements[1].is_checked = Some(true);
            }
            2 => s.s.latest_ui_elements[0].runtime_id.push(8),
            3 => s.s.latest_ui_elements[0].bounds[0] += 1,
            4 => stamp = 0,
            5 => s.s.latest_ui_elements[0].is_password = true,
            6 => s.s.latest_ui_elements[0].is_checked = None,
            7 => s.s.latest_ui_elements.push(control(1)),
            8 => s.desktop.target.as_mut().unwrap().creation_time_100ns += 1,
            _ => s.release_turn_authority(),
        }
        assert!(!review(&mut s, stamp), "case {case}");
        assert_eq!(s.s.turn_log.len(), 1);
        assert!(!s.s.busy && s.plan.is_empty() && s.task_queue.is_empty());
        assert_eq!(s.s.turn_log[0].commands_executed, 1);
    }
}
#[test]
fn privacy_guide_unknown_controls_and_cancellation_do_not_rearm() {
    let mut s = fixture();
    s.s.mode = AgentMode::Guide;
    assert!(s.click_anchor(&click()).is_none());
    s.s.mode = AgentMode::Drive;
    s.s.private_target = Some("private.exe".into());
    assert!(s.click_anchor(&click()).is_none());
    s.s.private_target = None;
    s.s.latest_ui_elements[0].runtime_id.clear();
    assert!(s.click_anchor(&click()).is_none());
    s.s.latest_ui_elements[0] = control(1);
    s.s.latest_ui_elements.push(control(1));
    assert!(s.click_anchor(&click()).is_none());
    s.uncertain_click(1, "sent".into());
    s.cancel_turn("Stopped");
    assert!(
        !s.s.busy
            && s.desktop.pending_observation.is_none()
            && s.desktop.click_anchor.is_none()
            && s.plan.is_empty()
    );
}
#[test]
fn missing_pixels_and_expired_request_stop_in_place() {
    let mut s = fixture();
    s.uncertain_click(0, "Click dispatched".into());
    assert!(!s.s.busy && s.plan.is_empty());
    let mut s = fixture();
    s.uncertain_click(1, "sent".into());
    s.desktop
        .pending_observation
        .as_mut()
        .unwrap()
        .request
        .since = Instant::now() - Duration::from_millis(700);
    s.desktop.last_poll = Instant::now();
    assert!(s.tick());
    assert!(!s.s.busy && s.plan.is_empty() && s.desktop.pending_observation.is_none());
}
