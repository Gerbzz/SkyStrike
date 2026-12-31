//! A quiet or animated click region is inconclusive. Only evidence from the
//! original named control can justify a new observation and a fresh plan.
use super::*;
#[cfg(test)]
#[path = "click_review_tests.rs"]
mod tests;
use skystrike_core::verifier::{DiffStatus, SemanticChangeKind, SemanticDiff};

pub(super) struct Anchor {
    pub(super) window: WindowIdentity,
    control: UiElement,
}

fn contains(bounds: [i32; 4], x: i32, y: i32) -> bool {
    let [l, t, r, b] = bounds;
    (l..r).contains(&x) && (t..b).contains(&y)
}

impl Anchor {
    fn for_click(
        window: WindowIdentity,
        cmd: &ActionCommand,
        elements: &[UiElement],
    ) -> Option<Self> {
        let hit = match cmd {
            ActionCommand::Click {
                x,
                y,
                button: MouseButton::Left,
                count: 1,
            } => {
                let mut hits = elements.iter().filter(|e| {
                    contains(e.bounds, *x, *y)
                        && !matches!(
                            e.control_type.to_ascii_lowercase().as_str(),
                            "group" | "pane" | "window" | "toolbar"
                        )
                });
                let hit = hits.next()?;
                if hits.next().is_some() {
                    return None;
                }
                hit
            }
            ActionCommand::ClickElement { .. } => target_element(cmd, elements)?,
            _ => return None,
        };
        if hit.is_password
            || !hit.is_enabled
            || hit.runtime_id.is_empty()
            || hit.name.trim().is_empty()
            || elements
                .iter()
                .filter(|e| e.runtime_id == hit.runtime_id)
                .count()
                != 1
            || [hit.is_selected, hit.is_checked, hit.is_expanded]
                .iter()
                .all(Option::is_none)
        {
            return None;
        }
        Some(Self {
            window,
            control: hit.clone(),
        })
    }

    fn changed(&self, after: &[UiElement], diff: &SemanticDiff) -> bool {
        use SemanticChangeKind::StateChanged;
        let before = &self.control;
        if diff.focus_changed
            || diff.status != DiffStatus::Complete
            || !diff.changes.iter().any(|c| {
                c.change == StateChanged
                    && c.runtime_id == before.runtime_id
                    && c.name == before.name
                    && c.control_type == before.control_type
            })
        {
            return false;
        }
        let mut matches = after.iter().filter(|e| e.runtime_id == before.runtime_id);
        let Some(now) = matches.next() else {
            return false;
        };
        matches.next().is_none()
            && same_plan_element(before, now)
            && [
                (before.is_checked, now.is_checked),
                (before.is_selected, now.is_selected),
                (before.is_expanded, now.is_expanded),
            ]
            .into_iter()
            .any(|(a, b)| matches!((a,b),(Some(x),Some(y)) if x!=y))
    }

    pub(super) fn repeats(&self, cmd: &ActionCommand, elements: &[UiElement]) -> bool {
        use ActionCommand::*;
        match cmd {
            Click { x, y, .. } | DoubleClick { x, y } | RightClick { x, y } => {
                contains(self.control.bounds, *x, *y)
            }
            ClickElement { .. } | InvokeElement { .. } | TypeElement { .. } => {
                target_element(cmd, elements).is_some_and(|e| {
                    e.runtime_id == self.control.runtime_id
                        || contains(self.control.bounds, e.center().0, e.center().1)
                })
            }
            GroundClick { query, .. } => {
                query.trim().eq_ignore_ascii_case(self.control.name.trim())
            }
            _ => false,
        }
    }
}

// Keep the plan visible in the local run inspector without copying typed
// content, paths, URLs, model prose or control labels into event data.
fn summary(cmd: &ActionCommand) -> &'static str {
    use ActionCommand::*;
    match cmd {
        Click { .. }
        | RightClick { .. }
        | DoubleClick { .. }
        | ClickElement { .. }
        | GroundClick { .. } => "click",
        InvokeElement { .. } => "activate control",
        LaunchApp { .. } => "launch",
        FocusWindow { .. } => "focus",
        CloseWindow { .. } => "close window",
        OpenUrl { .. } => "open link",
        BrowserAct { .. } => "browser",
        Press { .. } => "key",
        Type { .. } | TypeElement { .. } => "type",
        Wait { .. } => "wait",
        SetPlan { .. } => "checklist",
        CompletePlanStep { .. } => "update checklist",
        ExpectWindow { .. } | ExpectText { .. } | ExpectGone { .. } | ExpectChange { .. } => {
            "check"
        }
        Look { .. } | Zoom { .. } => "look",
        Say { .. } => "say",
        Done { .. } => "report",
        AskUser { .. } => "ask",
        Scroll { .. } | AutoScroll { .. } => "scroll",
        Stroke { .. } => "stroke",
        Drag { .. } => "drag",
        Move { .. } => "move",
        _ => "other",
    }
}
fn outline<'a>(commands: impl ExactSizeIterator<Item = &'a ActionCommand>) -> String {
    let n = commands.len();
    if n == 0 {
        return "none".into();
    }
    let mut steps = commands
        .take(8)
        .map(summary)
        .collect::<Vec<_>>()
        .join(" → ");
    if n > 8 {
        steps.push_str(&format!(" (+{})", n - 8));
    }
    steps
}

impl Session {
    pub(super) fn accept_model_plan(&mut self, commands: Vec<ActionCommand>) {
        self.run_evidence(
            self.turn,
            format!(
                "Round {} proposed · {}",
                self.round,
                outline(commands.iter())
            ),
            false,
        );
        self.plan = commands.into();
        self.advance()
    }
    pub(super) fn click_anchor(&self, cmd: &ActionCommand) -> Option<Anchor> {
        if !self.live
            || !self.model_turn
            || self.s.mode != AgentMode::Drive
            || self.s.safe_check
            || self.s.private_target.is_some()
            || self.attached.is_some()
            || self.foreground_protection_state().1
            || self.desktop.generation == 0
            || self.desktop.reviewed_click.is_some()
            || self.round >= MAX_AGENT_ROUNDS
            || self.round_saw_done
            || self.round_saw_ask_user
            || self.round_had_canvas_mutation
            || self.capture_monitor_override.is_some()
            || now_epoch_ms()
                .checked_sub(self.desktop.capture_ms)
                .is_none_or(|age| age > 1000)
        {
            return None;
        }
        let target = self.origin?;
        if self.desktop.target.as_ref().map(target_id) != Some(target) {
            return None;
        }
        Anchor::for_click(target, cmd, &self.s.latest_ui_elements)
    }
    pub(super) fn uncertain_click(&mut self, status: u8, message: String) {
        let left = outline(self.plan.iter());
        self.run_evidence(self.turn, format!("Discarded after click · {left}"), true);
        self.plan.clear();
        self.replies.clear();
        self.pending_done_summary = None;
        self.spoken_reply_override = None;
        if status == 1
            && let Some(anchor) = self.desktop.click_anchor.take()
            && let Some(p) = self.desktop.pending_observation.as_mut()
            && p.turn == self.turn
            && p.target == anchor.window
            && self.origin == Some(anchor.window)
        {
            p.review = Some(anchor);
            self.s.status_message = "Checking the clicked control…".into();
            self.run_evidence(
                self.turn,
                "Click area inconclusive. Checking the same control.".into(),
                false,
            );
            return;
        }
        self.stop_unconfirmed_click(message);
    }
    pub(super) fn stop_unconfirmed_click(&mut self, message: String) {
        self.clear_task_queue();
        self.wave_c.verifier_job = None;
        self.run_evidence(
            self.turn,
            "No reliable target change. Stopped without repeating the click.".into(),
            true,
        );
        self.spoken_reply_override =
            Some("I sent the click, but couldn't confirm the result. I stopped there.".into());
        self.finish(message, true);
    }
    pub(super) fn review_allowed(&self, window: WindowIdentity) -> bool {
        self.s.busy
            && self.live
            && self.model_turn
            && self.s.mode == AgentMode::Drive
            && self.s.private_target.is_none()
            && !self.s.safe_check
            && self.s.hook_error.is_none()
            && self.origin == Some(window)
            && self.desktop.target.as_ref().map(target_id) == Some(window)
            && !self.foreground_protection_state().1
            && !self.hooks.is_aborted()
            && !self.hooks.physical_takeover_detected()
            && self.hooks.turn_cancel_gen() == self.turn_cancel_gen
            && self
                .active_grant
                .as_ref()
                .is_some_and(|g| self.authority.verify_lease(g, Instant::now()).is_ok())
    }
    pub(super) fn settle_click_review(
        &mut self,
        anchor: Anchor,
        diff: Option<&SemanticDiff>,
        receipt: Option<&VerificationReceipt>,
    ) -> bool {
        if !self.review_allowed(anchor.window)
            || !matches!(
                receipt,
                Some(VerificationReceipt::AppliedUnverified {
                    progress_observed: true,
                    ..
                })
            )
            || !diff.is_some_and(|d| anchor.changed(&self.s.latest_ui_elements, d))
        {
            self.stop_unconfirmed_click(
                "Click dispatched · no confirmed change to the same control. Stopped here.".into(),
            );
            return false;
        }
        self.run_evidence(
            self.turn,
            "The clicked control changed state. Getting a fresh plan. Goal still unverified."
                .into(),
            false,
        );
        self.append("Click dispatched · control state changed".into());
        self.round_steps.push("The clicked control changed state. The goal is unverified. Remaining commands were discarded. Inspect the new screen and continue only from visible evidence. Never repeat this click.".into());
        self.desktop.reviewed_click = Some(anchor);
        self.original_elements = self.s.latest_ui_elements.clone();
        self.pending_zoom_crop = None;
        self.round += 1;
        self.round_mutated = false;
        true
    }
}
