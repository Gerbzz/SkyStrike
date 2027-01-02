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

fn page_fixture() -> Session {
    let mut s = fixture();
    s.desktop.target.as_mut().unwrap().process_name = "chrome.exe".into();
    let mut button = control(1);
    button.control_type = "Button".into();
    button.is_checked = None;
    button.name = "Export".into();
    s.s.latest_ui_elements = vec![button];
    s.original_elements = s.s.latest_ui_elements.clone();
    s.desktop.click_anchor = s.click_anchor(&click());
    s.wave_c.arm_post_action_verifier(
        &s.original_elements,
        s.desktop.target.as_ref().map(target_window_info).as_ref(),
        None,
    );
    s.wave_c.mark_action_complete();
    s
}

// Synthetic session only. Drive the same verifier used by the actor, without
// starting a provider process, reading the desktop or sending OS input.
pub(super) fn quiet_button() -> Session {
    let mut s = page_fixture();
    let model = ActiveModelConfig {
        route: Some(ProviderRoute::ChatGptCodex),
        model_id: Some("gpt-6.2-sol".into()),
        served_model: Some("gpt-6.2-sol".into()),
        locality: ModelLocality::Cloud,
        verification: Verification::Verified {
            latency_ms: 42,
            verified_at_epoch_s: now_epoch_ms() / 1000,
        },
        ..Default::default()
    };
    s.s.settings.cloud_consent_destinations = vec![destination(&model)];
    s.s.settings.active_model = model;
    s.last_vision = Some(VisionGeometry {
        monitor_rect: [0, 0, 1024, 768],
        frame_w: 1024,
        frame_h: 768,
    });
    s.turn_request = "Find the preview after opening the export panel".into();
    s.turn_ever_mutated = true;
    s.round_mutated = true;
    s.pending_done_summary = Some("unearned success".into());
    assert!(s.enqueue_task("say do not run", "Typed", 0., None));
    s.uncertain_click(1, "sent".into());
    assert!(s.s.busy && s.plan.is_empty());
    s
}

#[test]
fn quiet_button_rechecks_original_goal_once_without_replay() {
    let mut s = quiet_button();
    let goal = s.turn_request.clone();
    let selected = s.s.active_model.clone();
    let window = s.origin;
    assert!(review(&mut s, now_epoch_ms() + 1));
    assert!(s.flow.recheck.is_some() && s.s.busy);
    assert_eq!(s.round, 2);
    assert_eq!(s.origin, window);
    assert_eq!(s.turn_request, goal);
    assert_eq!(s.s.active_model, selected);
    assert!(s.checking_click() && s.recheck_context_ok());
    assert!(!s.quiet_review(window.unwrap(), (14, 12), None));
    assert_eq!(s.round, 2);
    assert!(s.task_queue.is_empty() && s.s.queued_tasks.is_empty());
    assert!(s.plan.is_empty() && s.pending_done_summary.is_none());
    assert!(!s.work_verified_ok && !s.round_mutated);
    assert_eq!(s.s.turn_log[0].commands_executed, 1);
    assert!(s.click_anchor(&click()).is_none());
    assert!(
        !s.round_steps
            .iter()
            .any(|step| step.contains("private-test-string") || step.contains("unearned success"))
    );
    s.cancel_turn("Stop");
    assert!(s.flow.recheck.is_none() && s.plan.is_empty() && !s.s.busy);
}

#[test]
fn selected_model_and_authority_must_still_match_after_the_fresh_frame() {
    for case in ["model", "consent", "takeover", "expired", "window"] {
        let mut s = quiet_button();
        let frame = s.last_vision.unwrap();
        assert!(review(&mut s, now_epoch_ms() + 1));
        s.event(Event::VisionCaptured(s.turn, frame, None, false));
        assert!(s.recheck_context_ok());
        match case {
            "model" => {
                let m = &mut s.s.settings.active_model;
                m.model_id = Some("gpt-6.1-terra".into());
                m.served_model = m.model_id.clone();
                assert!(m.is_verified());
                assert!(s.s.allows(&s.s.active_model));
            }
            "consent" => s.s.settings.cloud_consent_destinations.clear(),
            "takeover" => {
                s.hooks.set_driving(true);
                assert!(s.hooks.record_physical_input());
            }
            "expired" => s.release_turn_authority(),
            "window" => s.desktop.target.as_mut().unwrap().creation_time_100ns += 1,
            _ => unreachable!(),
        }
        assert!(!s.recheck_context_ok(), "{case}");
        assert!(!s.guard_next_step(&click()), "{case}");
        assert_eq!(s.s.turn_log[0].commands_executed, 1);
    }
}

#[test]
fn quiet_click_recheck_requires_fresh_same_target_and_authority() {
    for case in [
        "stale",
        "window",
        "process",
        "recycled",
        "control",
        "moved",
        "password",
        "disabled",
        "ambiguous",
        "guide",
        "privacy",
        "expired",
        "takeover",
        "stop",
        "missing frame",
        "unverified",
        "no consent",
        "no goal",
        "round limit",
    ] {
        let mut s = quiet_button();
        let mut stamp = now_epoch_ms() + 1;
        match case {
            "stale" => stamp = 0,
            "window" => s.desktop.target.as_mut().unwrap().hwnd += 1,
            "process" => s.desktop.target.as_mut().unwrap().pid += 1,
            "recycled" => s.desktop.target.as_mut().unwrap().creation_time_100ns += 1,
            "control" => s.s.latest_ui_elements[0].runtime_id.push(7),
            "moved" => s.s.latest_ui_elements[0].bounds[0] += 1,
            "password" => s.s.latest_ui_elements[0].is_password = true,
            "disabled" => s.s.latest_ui_elements[0].is_enabled = false,
            "ambiguous" => {
                s.s.latest_ui_elements
                    .push(s.s.latest_ui_elements[0].clone())
            }
            "guide" => s.s.mode = AgentMode::Guide,
            "privacy" => s.s.private_target = Some("private.exe".into()),
            "expired" => s.release_turn_authority(),
            "takeover" => {
                s.hooks.set_driving(true);
                assert!(s.hooks.record_physical_input());
            }
            "stop" => s.hooks.abort_with(AbortReason::StopRequested),
            "missing frame" => s.last_vision = None,
            "unverified" => s.s.settings.active_model.reset_verification(),
            "no consent" => s.s.settings.cloud_consent_destinations.clear(),
            "no goal" => s.turn_request.clear(),
            "round limit" => s.round = MAX_AGENT_ROUNDS,
            _ => unreachable!(),
        }
        assert!(!review(&mut s, stamp), "{case}");
        assert!(
            !s.s.busy && s.flow.recheck.is_none() && !s.work_verified_ok,
            "{case}"
        );
        assert!(s.task_queue.is_empty() && s.plan.is_empty(), "{case}");
        assert_eq!(s.s.turn_log[0].commands_executed, 1, "{case}");
    }
}

#[test]
fn quiet_click_requires_complete_diff_and_post_action_receipt() {
    for case in [
        "missing diff",
        "no receipt",
        "focus",
        "unreliable",
        "cancelled",
    ] {
        let mut s = quiet_button();
        let anchor = s
            .desktop
            .pending_observation
            .take()
            .unwrap()
            .review
            .unwrap();
        let (mut diff, mut receipt) = s.wave_c.observe_post_action_verifier(
            s.desktop.target.as_ref().map(target_window_info).as_ref(),
            Some((&s.s.latest_ui_elements, now_epoch_ms() + 1)),
        );
        assert!(matches!(
            receipt,
            Some(VerificationReceipt::AppliedUnverified {
                progress_observed: false,
                ..
            })
        ));
        assert_eq!(diff.as_ref().unwrap().status, DiffStatus::Complete);
        match case {
            "missing diff" => diff = None,
            "no receipt" => receipt = None,
            "focus" => diff.as_mut().unwrap().focus_changed = true,
            "unreliable" => diff.as_mut().unwrap().status = DiffStatus::Unreliable,
            "cancelled" => {
                receipt = Some(VerificationReceipt::Cancelled {
                    job_id: "test".into(),
                    reason: "cancelled".into(),
                })
            }
            _ => unreachable!(),
        }
        assert!(
            !s.settle_click_review(anchor, diff.as_ref(), receipt.as_ref()),
            "{case}"
        );
        assert!(
            !s.s.busy && s.flow.recheck.is_none() && !s.work_verified_ok,
            "{case}"
        );
        assert!(s.task_queue.is_empty() && s.plan.is_empty(), "{case}");
        assert_eq!(s.s.turn_log[0].commands_executed, 1, "{case}");
    }
}

#[test]
fn quiet_recheck_needs_a_new_full_frame_bound_to_this_turn() {
    for case in ["missing", "other turn", "zoom", "resized", "moved", "fresh"] {
        let mut s = quiet_button();
        let mut frame = s.last_vision.unwrap();
        assert!(review(&mut s, now_epoch_ms() + 1));
        let mut turn = s.turn;
        match case {
            "missing" | "fresh" | "zoom" => (),
            "other turn" => turn += 1,
            "resized" => frame.frame_w -= 1,
            "moved" => {
                frame.monitor_rect[0] -= 20;
                frame.monitor_rect[2] -= 20;
            }
            _ => unreachable!(),
        }
        if case != "missing" {
            s.event(Event::VisionCaptured(turn, frame, None, case == "zoom"));
        }
        // A clarification can pass the observation gate without ever asking
        // the OS to dispatch a command. Stale replies must be discarded.
        let question = "Which preview is intended?";
        s.accept_model_plan(vec![ActionCommand::AskUser {
            question: question.into(),
        }]);
        assert_eq!(
            s.s.turn_log[0].action_summary.contains(question),
            case == "fresh",
            "{case}"
        );
        assert!(!s.s.busy && !s.work_verified_ok && s.plan.is_empty());
        assert_eq!(s.s.turn_log[0].commands_executed, 1);
    }
}

#[test]
fn quiet_recheck_distinguishes_new_controls_and_bounds_observation_scrolls() {
    let mut s = quiet_button();
    let frame = s.last_vision.unwrap();
    assert!(review(&mut s, now_epoch_ms() + 1));
    s.event(Event::VisionCaptured(s.turn, frame, None, false));
    let scroll = |x, dx, dy| ActionCommand::Scroll { x, y: None, dx, dy };
    for dy in [-600, -360, -5, -1, 1, 5, 120, 600] {
        assert!(s.distinct_proposal(&scroll(None, 0, dy)));
    }
    for cmd in [
        scroll(None, 0, 0),
        scroll(None, 0, 6),
        scroll(None, 0, -6),
        scroll(None, 0, 601),
        scroll(None, 0, -720),
        scroll(None, 1, 1),
        scroll(Some(99), 0, 1),
        click(),
        ActionCommand::ClickElement { id: 1 },
    ] {
        assert!(!s.distinct_proposal(&cmd), "{cmd:?}");
    }
    let mut preview = control(12);
    preview.control_type = "Button".into();
    preview.name = "Preview".into();
    preview.is_checked = None;
    let (x, y) = preview.center();
    let by_id = ActionCommand::ClickElement { id: 2 };
    let by_point = ActionCommand::Click {
        x,
        y,
        button: MouseButton::Left,
        count: 1,
    };
    for case in [
        "new",
        "moved export",
        "same identity",
        "disabled",
        "private",
        "near",
    ] {
        let mut next = preview.clone();
        match case {
            "new" => (),
            "moved export" => next.name = "Export".into(),
            "same identity" => next.runtime_id = s.s.latest_ui_elements[0].runtime_id.clone(),
            "disabled" => next.is_enabled = false,
            "private" => next.is_password = true,
            "near" => next.bounds = [30, 10, 39, 30],
            _ => unreachable!(),
        }
        s.s.latest_ui_elements.push(next);
        for proposal in [&by_id, &by_point] {
            assert_eq!(
                s.distinct_proposal(proposal),
                case == "new",
                "{case} {proposal:?}"
            );
        }
        s.s.latest_ui_elements.pop();
    }
    assert!(s.plan.is_empty() && !s.proposed_after_click());
    assert_eq!(s.s.turn_log[0].commands_executed, 1);
}

#[test]
fn quiet_click_recheck_rejects_repeated_activation_and_claimed_success() {
    for response in [
        click(),
        ActionCommand::DoubleClick { x: 15, y: 14 },
        ActionCommand::ClickElement { id: 1 },
        ActionCommand::InvokeElement {
            name: "Export".into(),
        },
        ActionCommand::Press {
            combo: "enter".into(),
        },
        ActionCommand::Done {
            summary: "unearned success".into(),
        },
    ] {
        let mut s = quiet_button();
        let frame = s.last_vision.unwrap();
        assert!(review(&mut s, now_epoch_ms() + 1));
        s.event(Event::VisionCaptured(s.turn, frame, None, false));
        assert!(s.flow.recheck.is_some());
        s.accept_model_plan(vec![response.clone()]);
        assert!(
            !s.s.busy && s.plan.is_empty() && !s.work_verified_ok,
            "{response:?}"
        );
        assert!(
            s.flow.recheck.is_none() && s.task_queue.is_empty(),
            "{response:?}"
        );
        assert_eq!(s.s.turn_log[0].commands_executed, 1, "{response:?}");
    }
}

#[test]
fn stable_button_with_changed_page_discards_stale_tail_and_replans_once() {
    let mut s = page_fixture();
    s.uncertain_click(1, "sent".into());
    assert!(s.s.busy && s.plan.is_empty());
    let mut result = control(15);
    result.control_type = "Heading".into();
    result.name = "Available exports".into();
    s.s.latest_ui_elements.push(result);
    assert!(review(&mut s, now_epoch_ms() + 5));
    assert!(
        s.desktop
            .reviewed_click
            .as_ref()
            .unwrap()
            .repeats(&click(), &s.original_elements)
    );
    assert_eq!(s.round, 2);
    assert_eq!(s.s.turn_log[0].commands_executed, 1);
    assert!(!s.work_verified_ok && s.pending_done_summary.is_none());
    assert!(
        s.round_steps
            .last()
            .unwrap()
            .contains("Page content changed")
    );
}
#[test]
fn stale_private_noop_and_focus_loss_do_not_repeat_button() {
    for case in 0..5 {
        let mut s = page_fixture();
        s.uncertain_click(1, "sent".into());
        let mut result = control(9);
        result.control_type = "Document".into();
        if case == 1 {
            result.is_password = true
        }
        if case == 2 {
            s.desktop.target.as_mut().unwrap().hwnd += 1
        }
        if case == 3 {
            s.release_turn_authority()
        }
        if case != 0 {
            s.s.latest_ui_elements.push(result)
        }
        assert!(
            !review(&mut s, if case == 4 { 0 } else { now_epoch_ms() + 5 }),
            "{case}"
        );
        assert!(!s.s.busy && s.plan.is_empty());
        assert_eq!(s.s.turn_log[0].commands_executed, 1);
    }
}
#[test]
fn near_miss_is_recentered_before_policy_without_covering_a_neighbor() {
    let mut b = control(1);
    b.control_type = "Button".into();
    b.name = "Export".into();
    b.is_checked = None;
    b.bounds = [100, 100, 185, 150];
    let a = ActionCommand::Click {
        x: 94,
        y: 110,
        button: MouseButton::Left,
        count: 1,
    };
    let fix = |els: &[UiElement]| continuity::recenter("Click the Export button", &a, els);
    assert_eq!(
        fix(&[b.clone()]),
        Some(ActionCommand::ClickElement { id: 1 })
    );
    let mut neighbor = control(9);
    neighbor.bounds = [86, 91, 97, 128];
    assert!(fix(&[b.clone(), neighbor]).is_none());
    assert!(fix(&[b.clone(), b.clone()]).is_none());
    b.bounds[0] = 121;
    assert!(fix(&[b]).is_none());
}
#[test]
fn visible_route_is_independent_of_research_keyword() {
    for text in [
        "Show me cats on Google",
        "Research avionics on Google",
        "Compare these prices in my browser",
        "look through this tab",
    ] {
        assert!(continuity::visible_destination(text), "{text}")
    }
    for text in [
        "Research notes",
        "What is on Google?",
        "How do I search on Google?",
        "Do not type in my browser",
    ] {
        assert!(!continuity::visible_destination(text), "{text}")
    }
}
#[test]
fn blender_instruction_does_not_split_during_live_drive() {
    let mut s = fixture();
    s.s.busy = false;
    let out = TranscriptionOutput {
        text: "Open up Blender and draw a 3D bat".into(),
        engine_used: SpeechEngineKind::ParakeetV3,
        stt_ms: 20.,
        accelerator_label: "CPU".into(),
    };
    assert!(!s.try_dispatch_live_leading_clause(&out));
    assert!(s.audio.live_dispatched_clause.is_none());
    assert!(
        matches!(split_leading_live_clause(&out.text,&s.instant),Some((ActionCommand::LaunchApp{target},rest)) if target=="Blender" && rest=="draw a 3D bat")
    );
    assert!(drawing_request("draw a bat in Blender"));
    assert!(drawing_request("draw a bat"));
}
#[test]
fn focus_loss_clears_queued_input_and_cancellation_invalidates_recovery() {
    let mut s = page_fixture();
    s.wait_for_original();
    assert!(s.flow.switched.is_some() && s.plan.is_empty());
    s.cancel_turn("Stop now");
    assert!(s.flow.switched.is_none() && s.desktop.click_anchor.is_none());
    assert_eq!(s.s.turn_log[0].commands_executed, 1);
}
#[test]
fn diagnostics_never_write_free_text() {
    let dir = std::env::temp_dir().join(format!(
        "sky-stage-test-{}-{}",
        std::process::id(),
        now_epoch_ms()
    ));
    let mut s = fixture();
    s.wave_c.telemetry_ledger =
        Some(skystrike_core::telemetry_ledger::JsonlLedger::new(dir.clone()).unwrap());
    s.turn_request = "private words".into();
    s.stage(TurnStage::Planning);
    s.stage(TurnStage::ModelFailed);
    let log = std::fs::read_dir(dir)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let data = std::fs::read_to_string(log).unwrap();
    assert_eq!(data.lines().count(), 2);
    assert!(
        data.contains("model_failed") && !data.contains("private") && !data.contains("Test.exe")
    );
}

#[test]
fn verified_editor_focus_reopens_the_goal_without_replaying_an_old_type() {
    for role in ["Edit", "Document"] {
        for case in [
            "ok",
            "unfocused",
            "different",
            "password",
            "disabled",
            "stale",
        ] {
            let mut s = fixture();
            let mut el = control(1);
            el.control_type = role.into();
            el.name.clear();
            el.is_checked = None;
            s.s.latest_ui_elements = vec![el.clone()];
            s.original_elements = s.s.latest_ui_elements.clone();
            s.desktop.click_anchor = Some(s.click_anchor(&click()).unwrap());
            s.wave_c.arm_post_action_verifier(
                &s.original_elements,
                s.desktop.target.as_ref().map(target_window_info).as_ref(),
                None,
            );
            s.wave_c.mark_action_complete();
            s.uncertain_click(1, "sent".into());
            match case {
                "different" => el.runtime_id.push(2),
                "password" => el.is_password = true,
                "disabled" => el.is_enabled = false,
                _ => (),
            }
            s.desktop.focused = (case != "unfocused").then_some(el);
            let stamp = if case == "stale" {
                1
            } else {
                now_epoch_ms() + 5
            };
            assert_eq!(review(&mut s, stamp), case == "ok", "{role}: {case}");
            assert!(s.plan.is_empty());
            assert_eq!(s.s.turn_log[0].commands_executed, 1);
        }
    }
}
#[test]
fn final_audio_required_for_dictation_launch_and_questions_but_not_stop() {
    for text in [
        "Type in hello from Gerbs",
        "Open Blender",
        "Open Blender and make a baseball bat",
        "Could you type the following?",
        "type one two three four five six",
    ] {
        assert!(continuity::needs_final_audio(text), "{text}");
    }
    for text in ["no, no, no, stop", "go scroll down"] {
        assert!(!continuity::needs_final_audio(text), "{text}");
    }
    for t in [
        "Can you type stuff? Type, type, type.",
        "Can't you type in Notepad?",
        "Can you not type a notepad?",
        "Type ity type type. You can't type, can you?",
        "Can you type in Notepad?",
    ] {
        assert!(continuity::typing_question(t), "{t}");
    }
    for t in [
        "type hello",
        "Can you type in hello from Gerbs",
        "type in \"can you type in Notepad?\"",
        "Can you type \"why can't you type?\"",
    ] {
        assert!(!continuity::typing_question(t), "{t}");
    }
    for t in [
        "Type in Notepad",
        "type in the password box",
        "type in Note Pad.",
    ] {
        assert!(
            !matches!(
                match_instant(t, &InstantContext::default()),
                Some(ActionCommand::Type { .. })
            ),
            "{t}"
        );
    }
}

#[test]
fn stale_coordinates_do_not_adopt_a_new_target_at_the_same_position() {
    let s = fixture();
    let window = s.origin.unwrap();
    let old = vec![control(1)];
    let mut new = old.clone();
    assert!(!changed_target(window, &click(), &old, &new));
    new[0].runtime_id.push(4);
    assert!(changed_target(window, &click(), &old, &new));
    assert!(changed_target(window, &click(), &old, &[]));
    let mut moved = old.clone();
    moved[0].bounds[0] += 1;
    assert!(changed_target(window, &click(), &old, &moved));
    assert!(changed_target(window, &click(), &[], &old));
    let mut toggled = old.clone();
    toggled[0].is_checked = Some(true);
    for cmd in [click(), ActionCommand::ClickElement { id: 1 }] {
        assert!(changed_target(window, &cmd, &old, &toggled));
    }
}

#[test]
fn menu_expansion_and_tab_selection_wake_review_before_page_children_arrive() {
    for role in ["MenuItem", "TabItem"] {
        let mut s = fixture();
        let mut el = control(1);
        el.control_type = role.into();
        el.is_checked = None;
        el.is_expanded = (role == "MenuItem").then_some(false);
        el.is_selected = (role == "TabItem").then_some(false);
        s.s.latest_ui_elements = vec![el];
        s.original_elements = s.s.latest_ui_elements.clone();
        s.desktop.click_anchor = s.click_anchor(&click());
        s.wave_c.arm_post_action_verifier(
            &s.original_elements,
            s.desktop.target.as_ref().map(target_window_info).as_ref(),
            None,
        );
        s.wave_c.mark_action_complete();
        s.uncertain_click(1, "sent".into());
        let anchor = s
            .desktop
            .pending_observation
            .as_ref()
            .unwrap()
            .review
            .as_ref()
            .unwrap();
        assert!(anchor.page());
        if role == "MenuItem" {
            s.s.latest_ui_elements[0].is_expanded = Some(true);
        } else {
            s.s.latest_ui_elements[0].is_selected = Some(true);
        }
        let after = &s.s.latest_ui_elements;
        let d = SemanticDiff::between(&s.original_elements, after, None, None);
        assert!(anchor.should_refresh_now(after, &d));
        assert!(review(&mut s, now_epoch_ms() + 1));
        assert_eq!(s.s.turn_log[0].commands_executed, 1);
        assert!(s.plan.is_empty() && !s.work_verified_ok && !s.checking_click());
    }
}

#[test]
fn changed_label_and_hover_only_get_one_bounded_fresh_observation() {
    for rename in [true, false] {
        let mut s = quiet_button();
        let anchor = s
            .desktop
            .pending_observation
            .as_mut()
            .unwrap()
            .review
            .as_mut()
            .unwrap();
        anchor.reacted = !rename;
        if rename {
            s.s.latest_ui_elements[0].name = "Preparing file".into();
        }
        let after = &s.s.latest_ui_elements;
        let d = SemanticDiff::between(&s.original_elements, after, None, None);
        assert_eq!(anchor.should_refresh_now(after, &d), rename);
        assert!(review(&mut s, now_epoch_ms() + 1));
        assert!(s.checking_click() && s.plan.is_empty() && !s.work_verified_ok);
        assert_eq!(s.s.turn_log[0].commands_executed, 1);
        assert!(!s.distinct_proposal(&click()));
        assert!(!s.can_recheck(s.origin.unwrap()));
    }
}

#[test]
fn reflow_cannot_replay_a_click_by_coordinate_number_or_keyboard() {
    let s = page_fixture();
    let anchor = s.desktop.click_anchor.as_ref().unwrap();
    let mut button = s.s.latest_ui_elements[0].clone();
    button.bounds = [100, 100, 200, 120];
    let mut editor = control(3);
    editor.control_type = "Edit".into();
    editor.is_checked = None;
    for remounted in [false, true] {
        if remounted {
            button.runtime_id.push(8);
        }
        let now = vec![button.clone(), editor.clone()];
        let at_button = ActionCommand::Click {
            x: 130,
            y: 111,
            button: MouseButton::Left,
            count: 1,
        };
        assert!(anchor.repeats(&at_button, &now));
        assert!(anchor.repeats(&ActionCommand::ClickElement { id: 1 }, &now));
        assert!(!anchor.repeats(&ActionCommand::ClickElement { id: 2 }, &now));
        for key in ["enter", "shift+return", "{ret}", "spacebar"] {
            let cmd = ActionCommand::Press { combo: key.into() };
            assert!(anchor.repeats_with_focus(&cmd, &now, Some(&button)));
            assert!(anchor.repeats_with_focus(&cmd, &now, None));
            assert!(!anchor.repeats_with_focus(&cmd, &now, Some(&editor)));
        }
    }
}

#[test]
fn shifting_counters_and_ambiguous_nodes_do_not_prove_page_navigation() {
    let s = page_fixture();
    let anchor = s.desktop.click_anchor.as_ref().unwrap();
    let progress = |after: &[UiElement]| {
        let d = SemanticDiff::between(&s.original_elements, after, None, None);
        anchor.should_refresh_now(after, &d)
    };
    let mut after = s.original_elements.clone();
    for id in [11, 12] {
        let mut el = control(id);
        el.control_type = "Text".into();
        el.is_checked = None;
        after.push(el);
    }
    assert!(!progress(&after));
    after[1].control_type = "Button".into();
    assert!(progress(&after));
    after.push(after[1].clone());
    assert!(!progress(&after));
    after.pop();
    after[1].bounds = [1, 1, 1, 1];
    assert!(!progress(&after));
}

#[test]
fn parallel_click_probe_only_shortens_settle_on_fresh_bound_evidence() {
    for scenario in ["changed", "old", "other", "quiet", "stop", "late"] {
        let mut s = fixture();
        let existing = s.desktop.pending_observation.take().unwrap();
        let wake = Arc::new(AtomicBool::new(false));
        let started =
            Instant::now() - Duration::from_millis(if scenario == "late" { 360 } else { 30 });
        s.flow.probe = Some(EarlyProbe {
            request: existing.request,
            window: existing.target,
            wake: wake.clone(),
            started,
        });
        s.desktop.request_id = existing.request.id;
        s.desktop.capture_ms = existing.request.requested_ms;
        s.original_elements = s.s.latest_ui_elements.clone();
        s.s.latest_ui_elements[0].is_checked = Some(true);
        match scenario {
            "old" => s.desktop.request_id -= 1,
            "other" => s.origin = None,
            "quiet" => s.s.latest_ui_elements[0].is_checked = Some(false),
            "stop" => s.s.busy = false,
            _ => {}
        }
        let before = s.plan.clone();
        s.poll_early_probe();
        assert_eq!(
            wake.load(Ordering::Acquire),
            scenario == "changed",
            "{scenario}"
        );
        assert_eq!(s.plan, before);
        assert!(s.desktop.reviewed_click.is_none());
    }
}

#[test]
fn verified_local_follow_keeps_text_exact_and_does_not_autosubmit() {
    let follow = |utterance: &str, spoken| {
        let (head, tail) = split_leading_live_clause(utterance, &InstantContext::default())?;
        continuity::local_follow(&head, &tail, spoken)
    };
    let typed = follow("open Notepad and type in hello from Gerbs", false);
    assert_eq!(
        typed,
        Some(ActionCommand::Type {
            text: "hello from Gerbs".into()
        })
    );
    assert_eq!(
        follow("Open Notepad and type in hello from Gerbs.", true),
        typed
    );
    assert_eq!(
        follow("open Notepad and type in hello from Gerbs.", false),
        Some(ActionCommand::Type {
            text: "hello from Gerbs.".into()
        })
    );
    assert!(matches!(
        follow("open Chrome and scroll down", false),
        Some(ActionCommand::Scroll { .. })
    ));
    for bad in [
        "open Notepad and type hello and send",
        "open Notepad and type that",
        "open Notepad and type hello then press enter",
        "open Notepad and type in Notepad?",
        "open Chrome and click Download",
        "open Paint and draw a dog",
        "open example.org and scroll down",
        "open Notepad and press enter",
    ] {
        assert_eq!(follow(bad, false), None, "{bad}");
    }
    let mut editor = control(1);
    editor.control_type = "Document".into();
    assert!(continuity::follow_target_ok(
        typed.as_ref(),
        Some(&editor),
        std::slice::from_ref(&editor)
    ));
    assert!(!continuity::follow_target_ok(
        typed.as_ref(),
        None,
        std::slice::from_ref(&editor)
    ));
    assert!(!continuity::follow_target_ok(
        typed.as_ref(),
        Some(&editor),
        &[editor.clone(), editor.clone()]
    ));
    editor.is_password = true;
    assert!(!continuity::follow_target_ok(
        typed.as_ref(),
        Some(&editor),
        std::slice::from_ref(&editor)
    ));
}

#[test]
fn named_control_budget_brings_late_candidates_forward_with_their_original_ids() {
    let mut data: Vec<_> = (1..=120).map(control).collect();
    data[113].name = "Export report".into();
    data[101].name = "Export preview".into();
    data[102].is_password = true;
    data[102].name = "Export secret".into();
    let query = parse_ui_target_query("click Export report").unwrap();
    let screen = Some([0, 0, 1600, 1000]);
    let old = format_compact_ui_controls(&data, screen);
    let compact = planner_controls(&data, screen, false, Some(&query.target_phrase));
    assert!(!old.contains("Export report"));
    assert!(
        compact.contains("114|CheckBox|Export report|")
            && compact.contains("102|CheckBox|Export preview|")
    );
    assert!(!compact.contains("secret"));
    assert!(compact.len() * 2 < old.len());
    assert_eq!(
        old,
        planner_controls(&data, screen, false, Some("unmatched"))
    );
    assert_eq!(old, planner_controls(&data, screen, false, Some("Test")));
    println!(
        "Unnamed broad list {} bytes, named filtered list {} bytes",
        old.len(),
        compact.len()
    );
}
#[test]
fn browser_wait_requires_one_label() {
    let parse = skystrike_core::parser::parse_action_line;
    assert!(
        matches!(parse(r#"browser wait_for "Archive ready""#),Ok(ActionCommand::BrowserAct{op,target,value:None}) if op=="wait_for" && target=="Archive ready")
    );
    for bad in [
        "browser wait_for",
        r#"browser wait_for """#,
        r#"browser wait_for "A" "B""#,
    ] {
        assert!(parse(bad).is_err());
    }
}

#[test]
fn hud_handoff_once_requires_unmodified_explicit_drive_target() {
    for case in 0..12 {
        let mut s = fixture();
        let expected = s.origin.unwrap();
        s.round = 0;
        s.s.turn_log[0].commands_executed = 0;
        s.flow.hud_at_submit = Some((90, expected));
        s.desktop.pending_observation = None;
        s.desktop.click_anchor = None;
        s.model_turn = false;
        s.record_voice_dispatch("test request");
        match case {
            0 | 1 | 11 => (),
            2 => s.desktop.target.as_mut().unwrap().creation_time_100ns += 1,
            3 => s.origin.as_mut().unwrap().pid += 1,
            4 => s.s.mode = AgentMode::Guide,
            5 => s.hooks.abort_with(AbortReason::StopRequested),
            6 => s.round = 2,
            7 => s.s.turn_log[0].commands_executed = 1,
            8 => s.s.private_target = Some("test".into()),
            9 => s.turn_ever_mutated = true,
            10 => s.release_turn_authority(),
            _ => unreachable!(),
        }
        let mut count = 0;
        let ok = s.handoff_once(|hud, id, session| {
            count += 1;
            assert_eq!(hud, 90);
            assert_eq!(id, expected);
            if case == 11 {
                session.release_turn_authority();
            }
            case == 0 || case == 11
        });
        assert_eq!(count, usize::from(case < 2 || case == 11), "case {case}");
        assert_eq!(ok, case == 0);
        assert!(s.handoff_once(|_, _, _| panic!("must not retry")));
        if !ok {
            assert!(!s.s.busy && s.plan.is_empty() && s.task_queue.is_empty());
            assert!(s.s.provider_notice.as_deref().unwrap().contains("window"));
            if case == 1 {
                assert!(!s.should_suppress_duplicate_voice("test request", false));
            }
            if case == 7 {
                assert!(s.should_suppress_duplicate_voice("test request", false));
            }
        }
    }
}

#[test]
fn pause_after_spoken_prefix_keeps_only_the_payload() {
    let raw = "Type in, hello from Gerbs.";
    let normalized = continuity::spoken_instruction(raw);
    assert_eq!(normalized, "Type in hello from Gerbs");
    assert_eq!(
        match_instant(&normalized, &InstantContext::default()),
        Some(ActionCommand::Type {
            text: "hello from Gerbs".into()
        })
    );
    for s in [
        "Type \"in, hello.\"",
        "Type in London, Paris.",
        "Don't type in, this.",
        "Why can't you type in, Notepad?",
    ] {
        assert_eq!(continuity::spoken_instruction(s), s);
    }
    assert_eq!(
        continuity::spoken_instruction("Type in, \"a, b.\""),
        "Type in \"a, b.\""
    );
    assert!(
        match_instant(
            &continuity::spoken_instruction("type in, the password box."),
            &InstantContext::default()
        )
        .is_none()
    );
}
