//! Session-owned scrolling. No detached input, no catch-up after a stalled tick.
use super::*;

pub(super) struct Glide {
    started: Instant,
    next: Instant,
    period: Duration,
    delta: i32,
    ticks: u32,
}

impl Session {
    pub(super) fn begin_glide(&mut self, delta: i32, period: u32) {
        if self.s.mode != AgentMode::Drive
            || self.model_turn
            || self.plan.len() != 1
            || self.attached.is_some()
            || self.operator_run.is_some()
            || self.s.private_target.is_some()
            || self.s.safe_check
            || delta == 0
        {
            self.cancel_turn("Continuous scrolling needs a standalone Drive command.");
            return;
        }
        let now = Instant::now();
        self.plan.pop_front();
        self.glide = Some(Glide {
            started: now,
            next: now,
            period: Duration::from_millis(period.clamp(16, 2000) as u64),
            delta: delta.clamp(-120, 120),
            ticks: 0,
        });
        self.poll_glide(now);
    }

    pub(super) fn end_glide(&mut self) {
        self.s.scroll_status = None;
        if self.glide.take().is_some() {
            self.stage(TurnStage::ScrollStopped);
        }
    }

    pub(super) fn spoken_or_typed_stop(&mut self, msg: &str) {
        if self.glide.is_none() {
            self.stop(msg);
            return;
        }
        // Keep an existing local listening session. Never start or reopen a mic.
        let keep = self.s.listening
            && !self.s.ptt_pressed
            && !self.s.ptt_mode
            && !self.s.live_stream_enabled
            && self.live_bridge.is_none()
            && !self.hooks.emergency_stop_latched()
            && !self.s.safe_check;
        self.interrupt_task("Stopped scrolling.", keep);
        if keep && self.s.listening {
            self.s.voice_feedback = VoiceFeedback::Idle;
        }
    }

    pub(super) fn poll_glide(&mut self, now: Instant) -> bool {
        let Some(run) = &self.glide else { return false };
        if now.duration_since(run.started) >= Duration::from_secs(90) {
            self.cancel_turn("Stopped after 90 seconds. Say scroll again to continue.");
            return true;
        }
        let first = run.ticks == 0;
        // A full detent moves even applications that accumulate small wheel deltas.
        let dy = if first {
            run.delta.signum() * 120
        } else {
            run.delta
        };
        if !self.s.busy
            || !self.desktop.driving
            || self.s.mode != AgentMode::Drive
            || self.s.safe_check
            || self.s.private_target.is_some()
            || self.s.hook_error.is_some()
            || self.hooks.is_aborted()
            || self.hooks.physical_takeover_detected()
            || self.hooks.turn_cancel_gen() != self.turn_cancel_gen
            || self
                .active_grant
                .as_ref()
                .is_none_or(|l| self.authority.verify_lease(l, now).is_err())
            || !self.desktop.policy_gate.settings.blocked_regions.is_empty()
            || self.foreground_protection_state().1
            || self.origin != self.desktop.target.as_ref().map(target_id)
            || (self.live && self.origin.is_none())
        {
            self.stage(TurnStage::ScrollBlocked);
            self.cancel_turn("Stopped scrolling. The target or permission changed.");
            return true;
        }
        // Check cancellation and window drift even between steps. Never sleep in the actor.
        if now < run.next {
            return false;
        }
        if self.live
            && let Some(w) = self.origin
        {
            let injector =
                WinInputInjector::for_turn(self.hooks.clone(), self.turn_cancel_gen).with_window(w);
            if injector.scroll_tick(w, dy, first).is_err() {
                self.stage(TurnStage::ScrollBlocked);
                self.cancel_turn("Stopped scrolling. Check the active window and pointer.");
                return true;
            }
        }
        #[cfg(test)]
        if !self.live
            && let Some(out) = self.desktop.wheel_fixture.as_mut()
        {
            out.push(dy);
        }
        let run = self.glide.as_mut().expect("active");
        run.ticks += 1;
        run.next = now + run.period;
        if first {
            self.stage(TurnStage::ScrollStarted);
            self.s.turn_log[0].commands_executed += 1;
            let status = match (dy < 0, self.s.listening && !self.s.ptt_mode) {
                (true, true) => "Scrolling down · Say “stop” or press Esc twice",
                (false, true) => "Scrolling up · Say “stop” or press Esc twice",
                (true, false) => "Scrolling down · Press Esc twice to stop",
                (false, false) => "Scrolling up · Press Esc twice to stop",
            };
            self.s.scroll_status = Some(status);
            self.s.status_message = status.into();
            self.s.turn_log[0].action_summary = self.s.status_message.clone();
            self.sync_caption_banner();
        }
        first
    }
}
