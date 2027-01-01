//! Keep a selected-model Paint illustration bound to its verified window.
//! No automatic redraws. A malformed response gets one fresh, bounded replan.
use super::*;

#[derive(Default)]
pub(super) struct Progress {
    pub(super) planning: bool,
    pub(super) retry_used: bool,
    reported_speech: bool,
}

pub(super) fn goal(raw: &str) -> Option<String> {
    match split_leading_live_clause(raw, &InstantContext::default()) {
        Some((ActionCommand::LaunchApp { target }, tail))
            if matches!(
                target.to_ascii_lowercase().as_str(),
                "paint" | "mspaint" | "mspaint.exe" | "ms paint" | "microsoft paint"
            ) =>
        {
            Some(tail)
        }
        None => Some(raw.to_owned()),
        _ => None,
    }
}

// Keep launch receipts out of the instructions for an already verified Paint
// window. The session retains the original goal for independent verification.
pub(super) fn progress(repair: bool, retry: bool) -> String {
    let mut s = if repair {
        "Paint is already open. The existing illustration is on screen. Add only the missing details from the review, using the same fitted area. Do not repeat any strokes. If there is no safe addition, ask."
    } else {
        "Paint is already open. The remaining task is the complete artwork. Use the current canvas. Do not reopen Paint, narrate, or return done."
    }.to_owned();
    if retry {
        s.push_str(" The last batch was not executed. Return one complete <actions> block. Start with a curve, loop or oval using fit L T R B, then use same only within this block. If blocked, ask a short question.");
    }
    s
}

fn directed(raw: &str, context: &InstantContext) -> bool {
    let n = normalize_voice_dedup_key(raw);
    let w = n.split_whitespace().next().unwrap_or("");
    is_stop_command(raw)
        || detect_busy_preemption(raw, Some("mspaint.exe")).is_some()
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
    pub(super) fn unrelated_during_drawing(&mut self, raw: &str) -> bool {
        if !self.s.busy
            || self.s.ptt_mode
            || self.s.mode != AgentMode::Drive
            || !self.model_turn
            || self.attached.is_some()
            || self.s.pending_confirmation.is_some()
            || !(self.flow.paint.planning || self.flow.illustration)
            || directed(raw, &self.instant)
        {
            return false;
        }
        if !self.flow.paint.reported_speech {
            self.flow.paint.reported_speech = true;
            self.stage(TurnStage::SketchSpeechIgnored);
            self.run_evidence(self.turn, "Continuing the drawing. Say Stop to interrupt or start a new request with SkyStrike.".into(),false);
        }
        true
    }

    pub(super) fn paint_frame_current(&self) -> bool {
        self.origin.is_some()
            && self.desktop.target.as_ref().is_some_and(|t| {
                is_paint_process(&t.process_name) && self.origin == Some(target_id(t))
            })
            && (!self.live
                || (self.flow.geometry.is_some()
                    && self.origin.and_then(|w| continuity::placement(w.hwnd))
                        == self.flow.geometry
                    && capture_foreground_window(std::process::id())
                        .as_ref()
                        .map(target_id)
                        == self.origin))
    }

    // Only a verified, complete model exchange is eligible. Refusals, transport
    // errors, incomplete replies and safety failures never enter this path.
    pub(super) fn retry_sketch(&mut self) -> bool {
        if !self.flow.paint.planning
            || !self.model_turn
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
            || self.flow.paint.retry_used
            || (self.flow.first_stroke_sent && self.last_verifier_feedback.is_none())
        {
            return false;
        }
        if self.hooks.is_aborted()
            || self.hooks.physical_takeover_detected()
            || self.hooks.turn_cancel_gen() != self.turn_cancel_gen
            || !self.paint_frame_current()
            || self.foreground_protection_state().1
        {
            self.cancel_turn("The drawing target changed. No further input sent.");
            return true;
        }
        self.flow.paint.retry_used = true;
        self.stage(TurnStage::SketchRetry);
        self.run_evidence(
            self.turn,
            "No marks sent from that response. Retrying once on the current canvas.".into(),
            false,
        );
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

    pub(super) fn skip_empty_artwork(&mut self, actions: &[ActionCommand]) -> bool {
        if !self.flow.paint.planning || self.checking_click() {
            return false;
        }
        // An answer or another launch cannot satisfy an illustration request.
        // Preserve explicit requests for user clarification.
        let no_work = actions.iter().all(|a| {
            matches!(
                a,
                ActionCommand::Done { .. } | ActionCommand::Say { .. } | ActionCommand::Wait { .. }
            )
        });
        let relaunch = actions.iter().any(|a| {
            matches!(
                a,
                ActionCommand::LaunchApp { .. }
                    | ActionCommand::OpenUrl { .. }
                    | ActionCommand::FocusWindow { .. }
            )
        });
        let repair = self.last_verifier_feedback.is_some();
        let unsafe_repair = repair
            && !matches!(actions, [ActionCommand::AskUser { .. }])
            && !actions
                .iter()
                .all(|a| matches!(a, ActionCommand::Stroke { .. }));
        if !relaunch && !unsafe_repair && !no_work {
            return false;
        }
        if !self.retry_sketch() {
            self.planner_problem("Paint is open, but the model didn't return a safe drawing step. No further input sent.".into(),"I couldn't finish the artwork.");
        }
        true
    }
}
