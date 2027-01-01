//! A quiet or animated click region is inconclusive. Only evidence from the
//! bound window can justify another observation. Never replay a stale tail.
use super::*;
#[path = "click_recheck.rs"]
mod recheck;
pub(super) use recheck::Recheck;
#[cfg(test)]
#[path = "click_review_tests.rs"]
mod tests;
use skystrike_core::verifier::{DiffStatus, SemanticChangeKind, SemanticDiff};

// Start a local control read as soon as the button is up. This probe can
// shorten the pixel wait, never accept an action or advance a plan. The
// existing review still requires a new post-dispatch observation.
pub(super) struct EarlyProbe {
    request: SnapshotRequest,
    window: WindowIdentity,
    wake: Arc<AtomicBool>,
    started: Instant,
}
impl Session {
    pub(super) fn begin_early_probe(&mut self, wake: Arc<AtomicBool>) {
        if let Some(anchor) = &self.desktop.click_anchor
            && self.review_allowed(anchor.window)
            && let Some(request) = self.desktop.request(anchor.window.hwnd)
        {
            self.flow.probe = Some(EarlyProbe {
                request,
                window: anchor.window,
                wake,
                started: Instant::now(),
            });
        }
    }
    pub(super) fn poll_early_probe(&mut self) {
        let Some(mut probe) = self.flow.probe.take() else {
            return;
        };
        let Some(anchor) = self.desktop.click_anchor.as_ref() else {
            return;
        };
        if anchor.window != probe.window
            || !self.review_allowed(probe.window)
            || probe.started.elapsed() >= Duration::from_millis(350)
            || probe.wake.load(Ordering::Acquire)
        {
            return;
        }
        if self.desktop.ready(probe.request) {
            let after = &self.s.latest_ui_elements;
            let diff = SemanticDiff::between(&self.original_elements, after, None, None);
            if probe.started.elapsed() >= Duration::from_millis(20)
                && (anchor.wider_change(after, &diff)
                    || anchor.changed(after, &diff)
                    || anchor.focused_editor(self.desktop.focused.as_ref(), after))
            {
                probe.wake.store(true, Ordering::Release);
                return;
            }
            if probe.request.since.elapsed() >= Duration::from_millis(60) {
                let Some(next) = self.desktop.request(probe.window.hwnd) else {
                    return;
                };
                probe.request = next;
            }
        }
        self.flow.probe = Some(probe);
    }
}
pub(super) struct Anchor {
    pub(super) window: WindowIdentity,
    control: UiElement,
    page: bool,
    editor: bool,
    pub(super) started: Instant,
    pub(super) last_probe: Instant,
    pub(super) reacted: bool,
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
        browser: bool,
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
                            "group" | "pane" | "window" | "toolbar" | "document"
                        )
                });
                let hit = hits.next().or_else(|| {
                    let mut docs = elements
                        .iter()
                        .filter(|e| e.control_type == "Document" && contains(e.bounds, *x, *y));
                    let hit = docs.next()?;
                    docs.next().is_none().then_some(hit)
                })?;
                if hits.next().is_some() {
                    return None;
                }
                hit
            }
            ActionCommand::ClickElement { .. } => target_element(cmd, elements)?,
            _ => return None,
        };
        let page = matches!(
            hit.control_type.to_ascii_lowercase().as_str(),
            "button" | "hyperlink" | "link" | "menuitem" | "tabitem"
        ) && (browser
            || hit.is_checked.is_none() && hit.is_selected.is_none() && hit.is_expanded.is_none());
        let editor = matches!(hit.control_type.as_str(), "Edit" | "Document" | "ComboBox");
        if hit.is_password
            || !hit.is_enabled
            || hit.runtime_id.is_empty()
            || (!editor && hit.name.trim().is_empty())
            || elements
                .iter()
                .filter(|e| e.runtime_id == hit.runtime_id)
                .count()
                != 1
            || !page
                && !editor
                && [hit.is_selected, hit.is_checked, hit.is_expanded]
                    .iter()
                    .all(Option::is_none)
        {
            return None;
        }
        Some(Self {
            window,
            control: hit.clone(),
            page,
            editor,
            started: Instant::now(),
            last_probe: Instant::now(),
            reacted: false,
        })
    }

    pub(super) fn focused_editor(&self, focus: Option<&UiElement>, els: &[UiElement]) -> bool {
        self.editor
            && focus
                .filter(|e| e.is_enabled && !e.is_password)
                .and_then(|e| safety::verified_focus(e, els))
                .is_some_and(|e| same_plan_element(&self.control, e))
    }
    pub(super) fn page(&self) -> bool {
        self.page
    }
    pub(super) fn wider_change(&self, after: &[UiElement], diff: &SemanticDiff) -> bool {
        if !self.page || diff.focus_changed || diff.status != DiffStatus::Complete {
            return false;
        }
        let mut new_nodes = 0;
        for c in &diff.changes {
            if c.change != SemanticChangeKind::Added
                || c.name.trim().is_empty()
                || c.runtime_id.is_empty()
            {
                continue;
            }
            let Some(el) = after
                .iter()
                .find(|e| e.runtime_id == c.runtime_id && e.name == c.name && !e.is_password)
            else {
                continue;
            };
            let kind = el.control_type.to_ascii_lowercase();
            if matches!(
                kind.as_str(),
                "document" | "dialog" | "heading" | "menu" | "statusbar"
            ) {
                return true;
            }
            if matches!(
                kind.as_str(),
                "button" | "hyperlink" | "text" | "link" | "listitem" | "menuitem"
            ) && !contains(self.control.bounds, el.center().0, el.center().1)
            {
                new_nodes += 1;
            }
        }
        new_nodes >= 2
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

pub(super) fn changed_target(
    window: WindowIdentity,
    cmd: &ActionCommand,
    prior: &[UiElement],
    current: &[UiElement],
) -> bool {
    let Some(old) = Anchor::for_click(window, cmd, prior, false) else {
        return false;
    };
    Anchor::for_click(window, cmd, current, false)
        .is_none_or(|new| !same_plan_element(&old.control, &new.control))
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
pub(super) fn outline<'a>(commands: impl ExactSizeIterator<Item = &'a ActionCommand>) -> String {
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
    pub(super) fn accept_model_plan(&mut self, mut commands: Vec<ActionCommand>) {
        if self.checking_click() {
            self.accept_recheck(commands);
            return;
        }
        // A premature trailing done adds no artwork. Keep a valid batch
        // of correction strokes and still require independent visual review.
        if self.flow.paint.planning
            && let Some((ActionCommand::Done { .. }, paths)) = commands.split_last()
            && !paths.is_empty()
            && paths
                .iter()
                .all(|a| matches!(a, ActionCommand::Stroke { .. }))
        {
            commands.pop();
        }
        if self.skip_empty_artwork(&commands) {
            return;
        }
        self.flow.illustration = self.model_illustration(&commands);
        if self.attached.is_none()
            && !self.s.settings.grounded_targets
            && self.s.private_target.is_none()
            && matches!(self.s.mode, AgentMode::Drive | AgentMode::DryRun)
        {
            let n = sketch_layers::compose(
                &self.turn_request,
                self.desktop
                    .target
                    .as_ref()
                    .map(|app| app.process_name.as_str()),
                &mut commands,
            );
            if n > 0 {
                self.run_evidence(
                    self.turn,
                    format!("Clipped hidden segments on {n} drawing paths before input review."),
                    false,
                );
            }
        }
        let isolated=commands.iter().any(|cmd|matches!(cmd,ActionCommand::BrowserAct{op,..} if matches!(op.as_str(),"open"|"new_tab"|"scan"|"wait_for"|"click"|"scroll_to"|"observe"|"switch_tab"|"close_tab"|"type"|"select"|"refresh"|"back"|"scroll"|"options")));
        if isolated
            && continuity::visible_destination(&self.turn_request)
            && self.live
            && self.s.mode == AgentMode::Drive
        {
            if !self.request_visible_action(true) {
                self.finish(
                    "This task requires the visible browser. No isolated actions ran.".into(),
                    false,
                );
            }
            return;
        }
        if commands
            .iter()
            .all(|c| matches!(c, ActionCommand::Done { .. } | ActionCommand::Say { .. }))
            && !commands.iter().filter_map(extract_spoken_reply).any(|s| {
                s.contains('?')
                    || ["need ", "cannot", "can't", "blocked", "unable"]
                        .iter()
                        .any(|p| s.to_ascii_lowercase().contains(p))
            })
            && self.request_visible_action(false)
        {
            return;
        }
        if self.s.mode == AgentMode::Drive
            && self.attached.is_none()
            && self
                .desktop
                .target
                .as_ref()
                .is_some_and(|t| skystrike_core::instant::is_browser_app(&t.process_name))
            && let Some(cmd) = commands.first_mut()
            && let Some(centered) =
                continuity::recenter(&self.turn_request, cmd, &self.original_elements)
        {
            *cmd = centered;
            self.run_evidence(
                self.turn,
                "Re-aimed at the unique named control before safety review.".into(),
                false,
            );
        }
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
            || self
                .desktop
                .reviewed_click
                .as_ref()
                .is_some_and(|a| a.repeats(cmd, &self.s.latest_ui_elements))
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
        Anchor::for_click(
            target,
            cmd,
            &self.s.latest_ui_elements,
            self.desktop
                .target
                .as_ref()
                .is_some_and(|t| skystrike_core::instant::is_browser_app(&t.process_name)),
        )
    }
    pub(super) fn uncertain_click(&mut self, status: u8, message: String) {
        let left = outline(self.plan.iter());
        self.run_evidence(self.turn, format!("Discarded after click · {left}"), true);
        self.plan.clear();
        self.replies.clear();
        self.pending_done_summary = None;
        self.spoken_reply_override = None;
        if matches!(status, 1 | 2)
            && let Some(mut anchor) = self.desktop.click_anchor.take()
            && let Some(p) = self.desktop.pending_observation.as_mut()
            && p.turn == self.turn
            && p.target == anchor.window
            && self.origin == Some(anchor.window)
        {
            anchor.started = Instant::now();
            anchor.last_probe = anchor.started;
            anchor.reacted = status == 2;
            p.review = Some(anchor);
            self.s.status_message = "Checking the control and the rest of the window…".into();
            self.run_evidence(
                self.turn,
                "Checking fresh evidence across the same window.".into(),
                false,
            );
            return;
        }
        self.stage(if status == 0 {
            TurnStage::ClickNoFrame
        } else if self.desktop.pending_observation.is_none() {
            TurnStage::ClickNoSnapshot
        } else {
            TurnStage::ClickNoAnchor
        });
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
        self.stage(TurnStage::Unconfirmed);
        self.spoken_reply_override = None;
        self.finish(message, false);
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
        let page = diff.is_some_and(|d| anchor.wider_change(&self.s.latest_ui_elements, d));
        let focused = anchor
            .focused_editor(self.desktop.focused.as_ref(), &self.s.latest_ui_elements)
            && diff.is_some_and(|d| d.status == DiffStatus::Complete && !d.focus_changed)
            && matches!(receipt, Some(VerificationReceipt::AppliedUnverified { .. }));
        let visual = anchor.reacted
            && anchor.page
            && diff.is_some_and(|d| d.status == DiffStatus::Complete && !d.focus_changed);
        if !self.review_allowed(anchor.window)
            || (!visual
                && !focused
                && !matches!(
                    receipt,
                    Some(VerificationReceipt::AppliedUnverified {
                        progress_observed: true,
                        ..
                    })
                ))
            || !(visual
                || focused
                || page
                || diff.is_some_and(|d| anchor.changed(&self.s.latest_ui_elements, d)))
        {
            // A quiet page is inconclusive. Only re-open the original goal
            // after a valid post-dispatch snapshot of the same control.
            if anchor.page
                && !anchor.reacted
                && matches!(receipt, Some(VerificationReceipt::AppliedUnverified { .. }))
                && diff.is_some_and(|d| d.status == DiffStatus::Complete && !d.focus_changed)
                && self
                    .s
                    .latest_ui_elements
                    .iter()
                    .filter(|e| e.runtime_id == anchor.control.runtime_id)
                    .count()
                    == 1
                && self
                    .s
                    .latest_ui_elements
                    .iter()
                    .any(|e| same_plan_element(&anchor.control, e))
                && self.quiet_review(
                    anchor.window,
                    anchor.control.center(),
                    Some(anchor.control.clone()),
                )
            {
                self.flow.last_click = self.desktop.reviewed_click.replace(anchor);
                return true;
            }
            self.stop_unconfirmed_click(
                "Click dispatched · no confirmed change to the same control. Stopped here.".into(),
            );
            return false;
        }
        let evidence = if focused {
            "The intended editor has keyboard focus. Use plain type for requested text without clicking again"
        } else if page {
            "Page content changed"
        } else if visual {
            "The target area reacted"
        } else {
            "The clicked control changed state"
        };
        self.stage(TurnStage::Redraw);
        self.run_evidence(
            self.turn,
            format!("{evidence}. Checking the goal on a fresh screen."),
            false,
        );
        self.append(evidence.into());
        self.round_steps.push(format!("{evidence}. The goal is unverified. Remaining commands were discarded. Inspect the new screen and continue only from visible evidence. Never repeat this click."));
        self.flow.last_click = self.desktop.reviewed_click.replace(anchor);
        self.original_elements = self.s.latest_ui_elements.clone();
        self.pending_zoom_crop = None;
        self.round += 1;
        self.round_mutated = false;
        true
    }
}
