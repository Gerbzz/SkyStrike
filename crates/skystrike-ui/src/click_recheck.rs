//! One bounded look after a delivered left click with an inconclusive result.
//! A fresh image can support a new proposal. It cannot prove delivery or
//! authorize repeating a click. The manual gate reviews any new activation.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Waiting,
    Observed,
    Proposed,
    Approved,
    Continued,
}

pub(in super::super) struct Recheck {
    window: WindowIdentity,
    layout: Option<continuity::Placement>,
    frame: VisionGeometry,
    model: ActiveModelConfig,
    prior: Option<UiElement>,
    point: (i32, i32),
    phase: Phase,
}

// The planner can express ticks, but Windows consumes WHEEL_DELTA units.
// Accept the parser's "scroll down" form too. Never expand the 5-tick limit.
fn review_scroll_delta(dy: i32) -> Option<i32> {
    match dy.unsigned_abs() {
        1..=5 => Some(dy * 120),
        120 | 240 | 360 | 480 | 600 => Some(dy),
        _ => None,
    }
}

impl Recheck {
    fn repeats(&self, cmd: &ActionCommand, elements: &[UiElement]) -> bool {
        use ActionCommand::*;
        let target = target_element(cmd, elements);
        if let Some(control) = &self.prior
            && (target.is_some_and(|e| {
                e.runtime_id == control.runtime_id
                    || e.name.trim().eq_ignore_ascii_case(control.name.trim())
            }) || matches!(cmd, GroundClick{query,..} if query.trim().eq_ignore_ascii_case(control.name.trim())))
        {
            return true;
        }
        if let Some(control) = &self.prior
            && matches!(cmd,InvokeElement{name} if name.trim().eq_ignore_ascii_case(control.name.trim()))
        {
            return true;
        }
        let Some((x, y)) = click_point(cmd, target) else {
            return false;
        };
        if let Some(el) = target
            && contains(el.bounds, self.point.0, self.point.1)
        {
            return true;
        }
        self.prior.as_ref().is_some_and(|el| {
            contains(el.bounds, x, y)
                || elements.iter().any(|now| {
                    contains(now.bounds, x, y)
                        && (now.runtime_id == el.runtime_id
                            || now.name.trim().eq_ignore_ascii_case(el.name.trim()))
                })
        }) || (x.abs_diff(self.point.0) <= 32 && y.abs_diff(self.point.1) <= 32)
    }
    fn matches_model(&self, m: &ActiveModelConfig) -> bool {
        self.model.route == m.route
            && self.model.model_id == m.model_id
            && self.model.base_url == m.base_url
            && self.model.remote_origin == m.remote_origin
            && self.model.reasoning_effort == m.reasoning_effort
            && self.model.effective_locality() == m.effective_locality()
            && self.model.served_model == m.served_model
            && m.is_verified()
    }
}

impl Session {
    pub(in super::super) fn checking_click(&self) -> bool {
        self.flow
            .recheck
            .as_ref()
            .is_some_and(|r| matches!(r.phase, Phase::Waiting | Phase::Observed))
    }

    pub(in super::super) fn check_frame(&mut self, geom: VisionGeometry, zoom: bool) {
        if let Some(r) = self.flow.recheck.as_mut()
            && r.phase == Phase::Waiting
            && !zoom
            && geom == r.frame
        {
            r.phase = Phase::Observed;
        }
    }

    pub(in super::super) fn can_recheck(&self, window: WindowIdentity) -> bool {
        let m = &self.s.active_model;
        self.flow.recheck.is_none()
            && self.review_allowed(window)
            && !self.hooks.emergency_stop_latched()
            && self.round < MAX_AGENT_ROUNDS
            && self.round > 0
            && self.attached.is_none()
            && self.operator_run.is_none()
            && !self.round_had_canvas_mutation
            && !self.round_saw_ask_user
            && !self.round_saw_done
            && self.s.pending_confirmation.is_none()
            && self.desktop.pending.is_none()
            && self.capture_monitor_override.is_none()
            && self.pending_zoom_crop.is_none()
            && self.turn_ever_mutated
            && !self.turn_request.trim().is_empty()
            && self.last_vision.is_some()
            && self.s.allows(m)
            && m.is_verified()
            && m.route.is_some()
            && m.route != Some(ProviderRoute::GeminiCli)
            && self.desktop.emergency_seq == self.hooks.emergency_stop_seq()
            && self.flow.geometry == continuity::placement(window.hwnd)
    }

    pub(in super::super) fn review_pixel_click(
        &mut self,
        window: WindowIdentity,
        point: (i32, i32),
    ) -> bool {
        self.stage(TurnStage::ClickNoAnchor);
        let left = outline(self.plan.iter());
        self.run_evidence(
            self.turn,
            format!("No unique Windows control. Discarded after click · {left}"),
            false,
        );
        self.plan.clear();
        self.replies.clear();
        self.pending_done_summary = None;
        self.spoken_reply_override = None;
        if self.quiet_review(window, point, None) {
            return true;
        }
        self.stop_unconfirmed_click(
            "The click had no reliable control to check. No further input sent.".into(),
        );
        false
    }

    pub(super) fn quiet_review(
        &mut self,
        window: WindowIdentity,
        point: (i32, i32),
        prior: Option<UiElement>,
    ) -> bool {
        let Some(frame) = self.last_vision else {
            return false;
        };
        if !self.can_recheck(window) {
            return false;
        }
        self.flow.recheck = Some(Recheck {
            window,
            layout: self.flow.geometry,
            frame,
            model: self.s.active_model.clone(),
            prior,
            point,
            phase: Phase::Waiting,
        });
        self.flow.pin = Some(window);
        self.clear_task_queue();
        self.work_verified_ok = false;
        self.desktop.pending_observation = None;
        self.wave_c.verifier_job = None;
        self.discard_speech_frame();
        self.original_elements = self.s.latest_ui_elements.clone();
        self.round += 1;
        self.round_mutated = false;
        self.round_steps.push("Click sent once. Effect unknown. Keep the original goal. Inspect a fresh screen and never repeat that click or assume it succeeded.".into());
        self.stage(TurnStage::ClickRecheck);
        self.run_evidence(
            self.turn,
            "Click inconclusive. Checking the same window once with the selected model.".into(),
            false,
        );
        true
    }

    pub(in super::super) fn recheck_context_ok(&self) -> bool {
        self.flow.recheck.as_ref().is_some_and(|r| {
            self.review_allowed(r.window)
                && !self.hooks.emergency_stop_latched()
                && self.s.allows(&self.s.active_model)
                && r.matches_model(&self.s.active_model)
                && self.attached.is_none()
                && self.operator_run.is_none()
                && self.desktop.emergency_seq == self.hooks.emergency_stop_seq()
                && self.flow.geometry == r.layout
                && continuity::placement(r.window.hwnd) == r.layout
                && self.last_vision == Some(r.frame)
        })
    }

    pub(super) fn accept_recheck(&mut self, mut commands: Vec<ActionCommand>) {
        self.clear_task_queue();
        if !self.recheck_context_ok()
            || self
                .flow
                .recheck
                .as_ref()
                .is_none_or(|r| r.phase != Phase::Observed)
        {
            self.stop_unconfirmed_click(
                "The window, model or permission changed during the second look.".into(),
            );
            return;
        }
        let [cmd] = commands.as_mut_slice() else {
            self.stop_unconfirmed_click(
                "I couldn't isolate a safe next step after that click.".into(),
            );
            return;
        };
        if let ActionCommand::AskUser { question } = cmd {
            self.stop_unconfirmed_click(format!(
                "Click unverified. {}",
                truncate_preview(question, 220)
            ));
            return;
        }
        if let ActionCommand::Scroll { dy, .. } = cmd
            && let Some(delta) = review_scroll_delta(*dy)
        {
            *dy = delta;
        }
        if !self.distinct_proposal(cmd) {
            self.stop_unconfirmed_click(
                "I checked again and couldn't verify a safe next step. I didn't repeat the click."
                    .into(),
            );
            return;
        }
        self.flow.recheck.as_mut().unwrap().phase = Phase::Proposed;
        self.run_evidence(
            self.turn,
            "Fresh screen yielded a different next step. Normal safety checks still apply.".into(),
            false,
        );
        self.plan = commands.into();
        self.advance();
    }

    pub(super) fn distinct_proposal(&self, cmd: &ActionCommand) -> bool {
        use ActionCommand::*;
        let Some(r) = &self.flow.recheck else {
            return false;
        };
        let els = &self.s.latest_ui_elements;
        if r.repeats(cmd, els) {
            return false;
        }
        match cmd {
            Scroll {
                x: None,
                y: None,
                dx: 0,
                dy,
            } => review_scroll_delta(*dy).is_some() && r.prior.is_some(),
            Click {
                button: MouseButton::Left,
                count: 1,
                ..
            }
            | ClickElement { .. } => {
                let Some((x, y)) = click_point(cmd, target_element(cmd, els)) else {
                    return false;
                };
                if els
                    .iter()
                    .any(|e| contains(e.bounds, x, y) && (e.is_password || !e.is_enabled))
                {
                    return false;
                }
                if let Some(old) = &r.prior
                    && els.iter().any(|e| {
                        contains(e.bounds, x, y)
                            && (e.runtime_id == old.runtime_id
                                || e.name.trim().eq_ignore_ascii_case(old.name.trim()))
                    })
                {
                    return false;
                }
                Anchor::for_click(r.window, cmd, els).is_some()
                    || (r.prior.is_none()
                        && matches!(cmd, Click { .. })
                        && !els.iter().any(|e| {
                            contains(e.bounds, x, y)
                                && !matches!(
                                    e.control_type.as_str(),
                                    "Window" | "Pane" | "Group" | "Document"
                                )
                        }))
            }
            _ => false,
        }
    }

    pub(in super::super) fn proposed_after_click(&self) -> bool {
        self.flow
            .recheck
            .as_ref()
            .is_some_and(|r| matches!(r.phase, Phase::Proposed | Phase::Approved))
    }

    // Only called after the normal gate verified a physical approval for
    // this exact pending command and checked the fresh control identities.
    pub(in super::super) fn mark_recheck_approval(&mut self, cmd: &ActionCommand) {
        if self.plan.front() == Some(cmd)
            && let Some(r) = self.flow.recheck.as_mut()
            && r.phase == Phase::Proposed
        {
            r.phase = Phase::Approved;
        }
    }

    pub(in super::super) fn guard_next_step(&mut self, cmd: &ActionCommand) -> bool {
        let Some(r) = &self.flow.recheck else {
            return true;
        };
        if self.origin == Some(r.window) && r.repeats(cmd, &self.s.latest_ui_elements) {
            // Retain this check even after progressing to a later round.
            return false;
        }
        if r.phase == Phase::Continued {
            // A scroll can leave keyboard focus on the originally clicked
            // control. Enter or Space would activate it without a click.
            if self.origin == Some(r.window)
                && activation_key(cmd)
                && self
                    .desktop
                    .focused
                    .as_ref()
                    .and_then(|f| safety::verified_focus(f, &self.s.latest_ui_elements))
                    .is_none_or(|f| {
                        r.prior.as_ref().is_none_or(|c| {
                            f.runtime_id == c.runtime_id
                                || f.name.trim().eq_ignore_ascii_case(c.name.trim())
                        }) || !matches!(f.control_type.as_str(), "Edit" | "ComboBox" | "Document")
                            || f.is_password
                            || !f.is_enabled
                    })
            {
                return false;
            }
            return true;
        }
        if !self.proposed_after_click()
            || self.plan.front() != Some(cmd)
            || (r.phase != Phase::Approved && !matches!(cmd, ActionCommand::Scroll { .. }))
            || !self.recheck_context_ok()
            || !self.distinct_proposal(cmd)
        {
            return false;
        }
        self.flow.recheck.as_mut().unwrap().phase = Phase::Continued;
        self.stage(TurnStage::ClickResumed);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::quiet_button;
    use super::*;

    #[test]
    fn recheck_normalizes_ticks_once_and_accepts_the_normal_parser() {
        for (line, delta) in [
            ("scroll down", -360),
            ("scroll up", 360),
            ("scroll 0 -5", -600),
            ("scroll 0 1", 120),
        ] {
            let ActionCommand::Scroll { dy, .. } = parse_action_line(line).unwrap() else {
                panic!("expected scroll")
            };
            assert_eq!(review_scroll_delta(dy), Some(delta));
            assert_eq!(review_scroll_delta(delta), Some(delta));
        }
        for dy in [0, -6, 119, 121, 601, -720, i32::MIN, i32::MAX] {
            assert_eq!(review_scroll_delta(dy), None);
        }
    }

    fn point(x: i32, y: i32) -> ActionCommand {
        ActionCommand::Click {
            x,
            y,
            button: MouseButton::Left,
            count: 1,
        }
    }
    fn pixel_session() -> Session {
        let mut s = quiet_button();
        s.desktop.pending_observation = None;
        s.s.latest_ui_elements.clear();
        s.plan.push_back(ActionCommand::Press {
            combo: "enter".into(),
        });
        s.plan.push_back(ActionCommand::Done {
            summary: "premature".into(),
        });
        let goal = s.turn_request.clone();
        assert!(s.review_pixel_click(s.origin.unwrap(), (55, 65)));
        assert_eq!(s.turn_request, goal);
        assert_eq!(s.round, 2);
        assert!(s.checking_click() && s.recheck_context_ok());
        assert!(s.plan.is_empty() && s.task_queue.is_empty());
        assert!(s.desktop.pending_observation.is_none() && s.flow.pin == s.origin);
        let frame = s.last_vision.unwrap();
        s.event(Event::VisionCaptured(s.turn, frame, None, false));
        s
    }

    #[test]
    fn pixel_only_recheck_delivers_a_question_only_for_an_identified_selected_model() {
        for (model, clean, question) in [
            ("gpt-6.2-sol", true, true),
            ("gpt-6.1-terra", true, false),
            ("gpt-6.2-sol", false, false),
        ] {
            let mut s = pixel_session();
            s.s.thinking_summary = Some("Rechecking".into());
            s.event(Event::Delta(
                s.turn,
                "<actions>\nsay \"premature\"\n".into(),
            ));
            assert_eq!(s.streamed_action_count, 0);
            s.event(Event::Planned(
                s.turn,
                Ok(StreamCompletionResult {
                    text: "<actions>\nask \"Which view is intended?\"\n</actions>".into(),
                    served_model: Some(model.into()),
                    latency_ms: 24,
                    completed_cleanly: clean,
                }),
            ));
            assert_eq!(
                s.s.turn_log[0]
                    .action_summary
                    .contains("Which view is intended?"),
                question
            );
            assert_eq!(s.s.turn_log[0].commands_executed, 1);
            assert!(
                !s.s.busy && s.plan.is_empty() && !s.work_verified_ok && s.task_queue.is_empty()
            );
        }
    }

    #[test]
    fn new_pixel_target_needs_its_own_approval_and_remains_bound() {
        for case in ["wrong", "no", "exact", "stop", "window", "model"] {
            let mut s = pixel_session();
            let alt = point(400, 500);
            assert!(!s.distinct_proposal(&point(60, 69)));
            assert!(s.distinct_proposal(&alt));
            s.flow.recheck.as_mut().unwrap().phase = Phase::Proposed;
            s.plan.push_back(alt.clone());
            match case {
                "wrong" => s.mark_recheck_approval(&point(410, 500)),
                "no" => (),
                _ => s.mark_recheck_approval(&alt),
            };
            match case {
                "stop" => s.hooks.abort_with(AbortReason::StopRequested),
                "window" => s.desktop.target.as_mut().unwrap().creation_time_100ns += 1,
                "model" => s.s.settings.active_model.model_id = Some("gpt-6.1-terra".into()),
                _ => (),
            };
            assert_eq!(s.guard_next_step(&alt), case == "exact", "{case}");
            assert!(!s.guard_next_step(&point(55, 65)));
            assert_eq!(s.s.turn_log[0].commands_executed, 1);
        }
    }

    #[test]
    fn a_safe_scroll_does_not_release_old_keyboard_or_coordinate_activation() {
        let mut s = quiet_button();
        let button = s.s.latest_ui_elements[0].clone();
        assert!(s.quiet_review(s.origin.unwrap(), button.center(), Some(button.clone())));
        let flow = s.flow.recheck.as_mut().unwrap();
        flow.phase = Phase::Proposed;
        let scroll = ActionCommand::Scroll {
            x: None,
            y: None,
            dx: 0,
            dy: -2,
        };
        s.plan.push_back(scroll.clone());
        assert!(s.guard_next_step(&scroll));
        s.desktop.focused = Some(button.clone());
        for combo in ["enter", "space", "shift+return", "{ret}", "spacebar"] {
            assert!(!s.guard_next_step(&ActionCommand::Press {
                combo: combo.into()
            }));
        }
        s.s.latest_ui_elements[0].bounds = [400, 440, 500, 470];
        assert!(!s.guard_next_step(&point(421, 450)));
        assert!(!s.quiet_review(s.origin.unwrap(), button.center(), Some(button)));
    }
}
