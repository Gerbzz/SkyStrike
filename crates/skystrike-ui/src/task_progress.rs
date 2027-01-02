//! Keep verified app transitions and the rest of the goal in one turn.
//! No automatic replay. One malformed response may be replanned before effects.
use super::*;

#[derive(Default)]
pub(super) struct Progress {
    pub(super) retry_used: bool,
    reported_speech: bool,
    handoff: Option<(WindowIdentity, ActionCommand, String)>,
}

impl Progress {
    pub(super) fn verified_transition(
        &mut self,
        original: &str,
        context: &InstantContext,
        actual: &ActionCommand,
        window: Option<WindowIdentity>,
    ) {
        self.handoff = window.and_then(|id| {
            let (expected, remaining) = split_leading_live_clause(original, context)?;
            (expected == *actual
                && matches!(
                    expected,
                    ActionCommand::LaunchApp { .. } | ActionCommand::FocusWindow { .. }
                )
                && !remaining.trim().is_empty())
            .then_some((id, expected, remaining))
        });
    }
    pub(super) fn remaining(&self, window: Option<WindowIdentity>) -> Option<&str> {
        self.handoff
            .as_ref()
            .filter(|(id, _, _)| Some(*id) == window)
            .map(|(_, _, tail)| tail.as_str())
    }
}

pub(super) fn goal(raw: &str) -> Option<String> {
    match split_leading_live_clause(raw, &InstantContext::default()) {
        Some((ActionCommand::LaunchApp { .. } | ActionCommand::FocusWindow { .. }, tail)) => {
            Some(tail)
        }
        None => Some(raw.to_owned()),
        _ => None,
    }
}

fn directed(raw: &str, context: &InstantContext) -> bool {
    let n = normalize_voice_dedup_key(raw);
    let w = n.split_whitespace().next().unwrap_or("");
    is_stop_command(raw)
        || detect_busy_preemption(raw, context.active_app.as_deref()).is_some()
        || explicit_followup(raw).is_some()
        || matches!(
            w,
            "stop"
                | "wait"
                | "pause"
                | "cancel"
                | "abort"
                | "halt"
                | "quit"
                | "hold"
                | "no"
                | "don't"
                | "don’t"
                | "never"
                | "nevermind"
                | "enough"
        )
        || n.starts_with("skystrike ")
        || n.starts_with("hey skystrike ")
        || n.starts_with("sky strike ")
        || n.starts_with("hey sky strike ")
        || [
            "can you ",
            "could you ",
            "would you ",
            "please ",
            "i want you to ",
            "instead ",
            "actually ",
            "change ",
            "make ",
            "add ",
            "remove ",
            "redo ",
            "draw ",
            "sketch ",
            "switch ",
            "open ",
            "launch ",
            "focus ",
            "go to ",
        ]
        .iter()
        .any(|p| n.starts_with(p))
        || match_instant(raw, context).is_some()
        || split_leading_live_clause(raw, context).is_some()
}

impl Session {
    pub(super) fn unrelated_during_work(&mut self, raw: &str) -> bool {
        if !self.s.busy
            || self.s.ptt_mode
            || self.s.mode != AgentMode::Drive
            || !self.model_turn
            || self.attached.is_some()
            || self.s.pending_confirmation.is_some()
            || !(self.flow.first_stroke_sent
                || self.s.verifying_summary.is_some()
                || self.flow.progress.remaining(self.origin).is_some())
            || directed(raw, &self.instant)
        {
            return false;
        }
        if !self.flow.progress.reported_speech {
            self.flow.progress.reported_speech = true;
            self.stage(TurnStage::AmbientSpeechIgnored);
            self.run_evidence(
                self.turn,
                "Continuing the task. Say Stop to interrupt or start a new request with SkyStrike."
                    .into(),
                false,
            );
        }
        true
    }

    pub(super) fn work_frame_current(&self) -> bool {
        self.origin.is_some()
            && self
                .desktop
                .target
                .as_ref()
                .is_some_and(|t| self.origin == Some(target_id(t)))
            && (!self.live
                || (self.flow.geometry.is_some()
                    && self.origin.and_then(|w| continuity::placement(w.hwnd))
                        == self.flow.geometry
                    && capture_foreground_window(std::process::id())
                        .as_ref()
                        .map(target_id)
                        == self.origin))
    }

    fn at_handoff(&self) -> bool {
        self.flow.progress.remaining(self.origin).is_some()
            && self
                .s
                .turn_log
                .front()
                .is_some_and(|t| t.commands_executed == 1)
    }
    pub(super) fn expects_effect(&self) -> bool {
        if !self.at_handoff() {
            return false;
        }
        let tail = self
            .flow
            .progress
            .remaining(self.origin)
            .unwrap_or_default();
        let text = skystrike_core::instant::clean_command(tail).to_ascii_lowercase();
        matches!(
            text.split_whitespace().next(),
            Some(
                "click"
                    | "draw"
                    | "type"
                    | "write"
                    | "enter"
                    | "make"
                    | "model"
                    | "create"
                    | "sketch"
                    | "paint"
                    | "build"
                    | "select"
                    | "scroll"
                    | "open"
                    | "navigate"
                    | "go"
                    | "search"
            )
        )
    }
    fn correcting_paths(&self) -> bool {
        self.flow.first_stroke_sent
            && self.flow.illustration
            && self.last_verifier_feedback.is_some()
    }

    // Only a verified, complete model exchange is eligible. Refusals, transport
    // errors, incomplete replies and safety failures never enter this path.
    pub(super) fn retry_invalid_step(&mut self) -> bool {
        if !self.model_turn
            || !self.s.busy
            || !self.live
            || self.s.mode != AgentMode::Drive
            || self.attached.is_some()
            || self.s.settings.grounded_targets
            || self.s.private_target.is_some()
            || self.s.safe_check
            || self.s.pending_confirmation.is_some()
            || self.desktop.pending.is_some()
            || self.checking_click()
            || !self.plan.is_empty()
            || self.round >= MAX_AGENT_ROUNDS
            || !self.s.active_model.is_verified()
            || !self.s.allows(&self.s.active_model)
            || self.flow.progress.retry_used
            || (self.turn_ever_mutated && !self.at_handoff() && !self.correcting_paths())
        {
            return false;
        }
        if self.hooks.is_aborted()
            || self.hooks.physical_takeover_detected()
            || self.hooks.turn_cancel_gen() != self.turn_cancel_gen
            || !self.work_frame_current()
            || self.foreground_protection_state().1
        {
            self.cancel_turn("The target changed. No further input sent.");
            return true;
        }
        self.flow.progress.retry_used = true;
        self.stage(TurnStage::PlanRetry);
        self.run_evidence(
            self.turn,
            "That response sent no input. Checking the current window once more.".into(),
            false,
        );
        self.round_steps.push("The last response was invalid and sent no input. Use a complete <actions> block with only the safe remaining action(s) or ask a question. Never repeat earlier effects.".into());
        self.round += 1;
        self.round_mutated = false;
        self.round_had_canvas_mutation = false;
        self.round_saw_done = false;
        self.pending_done_summary = None;
        self.replies.clear();
        self.invalidate_speech_pixels();
        self.plan_with_model(&self.turn_request.clone());
        true
    }

    pub(super) fn reject_invalid_followup(&mut self, actions: &[ActionCommand]) -> bool {
        if self.checking_click()
            || !self.model_turn
            || self.s.mode != AgentMode::Drive
            || self.attached.is_some()
            || self.s.private_target.is_some()
            || self.s.safe_check
        {
            return false;
        }
        // Opening a window alone does not fulfill the remaining requested effect.
        // Preserve explicit requests for user clarification.
        let no_work = self.expects_effect()
            && actions.iter().all(|a| {
                matches!(
                    a,
                    ActionCommand::Done { .. }
                        | ActionCommand::Say { .. }
                        | ActionCommand::Wait { .. }
                )
            });
        let relaunch = self.at_handoff()
            && self
                .flow
                .progress
                .handoff
                .as_ref()
                .is_some_and(|(_, cmd, _)| actions.contains(cmd));
        let unsafe_repair = self.correcting_paths()
            && !matches!(actions, [ActionCommand::AskUser { .. }])
            && !actions
                .iter()
                .all(|a| matches!(a, ActionCommand::Stroke { .. }));
        if !relaunch && !unsafe_repair && !no_work {
            return false;
        }
        if !self.retry_invalid_step() {
            self.planner_problem(
                "The model did not return a safe next action. No further input sent.".into(),
                "I couldn't finish the task.",
            );
        }
        true
    }
}
