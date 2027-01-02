//! Foreground ownership and fresh observations across planner rounds.
use super::*;
use skystrike_core::instant::is_browser_app;
#[cfg(all(windows, not(feature = "portable-backend")))]
pub(super) use skystrike_win::input::{Placement, click_bound, placement};
#[cfg(any(not(windows), feature = "portable-backend"))]
pub(super) type Placement = ();
#[cfg(any(not(windows), feature = "portable-backend"))]
pub(super) fn placement(_: isize) -> Option<Placement> {
    None
}
#[cfg(any(not(windows), feature = "portable-backend"))]
pub(super) fn click_bound(
    x: i32,
    y: i32,
    b: MouseButton,
    n: u8,
    abort: &AtomicBool,
    valid: impl Fn() -> bool,
) -> Result<(), WinError> {
    if !valid() {
        return Err(WinError::Aborted(DRIFT.into()));
    }
    skystrike_win::input::click_with_mouse_borrow(x, y, b, n, abort)
}

#[derive(Default)]
pub(super) struct Flow {
    pub(super) progress: task_progress::Progress,
    pub(super) visible_link: Option<usize>,
    pub(super) reading: tools::web::Reading,
    #[cfg(all(windows, not(feature = "portable-backend")))]
    pub(super) browser: visible_browser::State,
    pub(super) sketch: Option<sketch_layers::Canvas>,
    pub(super) illustration: bool,
    pub(super) first_stroke_sent: bool,
    pub(super) hud_at_submit: Option<(isize, WindowIdentity)>,
    pub(super) local_follow: bool,
    pub(super) probe: Option<click_review::EarlyProbe>,
    pub(super) switched: Option<Instant>,
    pub(super) geometry: Option<Placement>,
    pub(super) rediscovered: bool,
    pub(super) pin: Option<WindowIdentity>,
    pub(super) prior_page: Option<(WindowIdentity, String)>,
    pub(super) opening: Option<Instant>,
    pub(super) prompted: bool,
    pub(super) action_pending: bool,
    pub(super) last_click: Option<click_review::Anchor>,
    pub(super) recheck: Option<click_review::Recheck>,
}

pub(super) fn visible_destination(text: &str) -> bool {
    let s = skystrike_core::instant::clean_command(text).to_ascii_lowercase();
    let words = s.trim_matches(|c: char| !c.is_alphanumeric());
    ![
        "how ",
        "why ",
        "what is ",
        "what does ",
        "explain ",
        "don't ",
        "do not ",
    ]
    .iter()
    .any(|w| words.starts_with(w))
        && [
            "on google",
            "using google",
            "in my browser",
            "in the browser",
            "on this page",
            "on this site",
            "on the current page",
            "on my screen",
            "this tab",
            "in chrome",
            "in edge",
            "in firefox",
            "on bing",
            "in this window",
            "in this browser",
            "in my current tab",
        ]
        .iter()
        .any(|w| words.contains(w))
}

pub(super) fn recenter(
    text: &str,
    cmd: &ActionCommand,
    els: &[UiElement],
) -> Option<ActionCommand> {
    let ActionCommand::Click {
        x,
        y,
        button: MouseButton::Left,
        count: 1,
    } = cmd
    else {
        return None;
    };
    let q = parse_ui_target_query(text)?;
    if q.verb != UiTargetVerb::Click {
        return None;
    }
    let hit = resolve_ui_target_from_elements(&q, els)?.element;
    let [l, t, r, b] = hit.bounds;
    if hit.is_password
        || !hit.is_enabled
        || hit.runtime_id.is_empty()
        || l >= r
        || t >= b
        || !matches!(
            hit.control_type.to_ascii_lowercase().as_str(),
            "button" | "hyperlink" | "link" | "tabitem" | "menuitem"
        )
        || !((l.saturating_sub(10)..r.saturating_add(10)).contains(x)
            && (t.saturating_sub(10)..b.saturating_add(10)).contains(y))
        || ((l..r).contains(x) && (t..b).contains(y))
    {
        return None;
    }
    if els.iter().any(|e| {
        let [a, b, c, d] = e.bounds;
        (a..c).contains(x)
            && (b..d).contains(y)
            && !matches!(
                e.control_type.to_ascii_lowercase().as_str(),
                "pane" | "group" | "document" | "window"
            )
    }) {
        return None;
    }
    let id = els.iter().position(|e| same_plan_element(&hit, e))? + 1;
    resolve_numbered_target(id, els)?;
    Some(ActionCommand::ClickElement { id })
}

#[cfg(all(windows, not(feature = "portable-backend")))]
pub(super) use skystrike_win::uia_worker::foreground_hud;
#[cfg(any(not(windows), feature = "portable-backend"))]
pub(super) fn foreground_hud() -> Option<isize> {
    None
}

impl Session {
    fn handoff_active(&self) -> bool {
        self.s.busy
            && self.s.mode == AgentMode::Drive
            && self.s.private_target.is_none()
            && self.attached.is_none()
            && self.operator_run.is_none()
            && self.s.hook_error.is_none()
            && !self.s.safe_check
            && self.s.pending_confirmation.is_none()
            && self.round == 0
            && !self.turn_ever_mutated
            && self
                .s
                .turn_log
                .front()
                .is_some_and(|r| r.commands_executed == 0)
            && !self.hooks.is_aborted()
            && !self.hooks.emergency_stop_latched()
            && !self.hooks.physical_takeover_detected()
            && self.hooks.turn_cancel_gen() == self.turn_cancel_gen
            && self.desktop.emergency_seq == self.hooks.emergency_stop_seq()
            && self
                .active_grant
                .as_ref()
                .is_some_and(|g| self.authority.verify_lease(g, Instant::now()).is_ok())
            && !self.foreground_protection_state().1
    }
    pub(super) fn prepare_foreground(&mut self) -> bool {
        self.handoff_once(|hud, expected, session| {
            #[cfg(all(windows, not(feature = "portable-backend")))]
            {
                match skystrike_win::uia_worker::yield_hud_checked(hud, expected, || {
                    session.handoff_active()
                }) {
                    Ok(()) => true,
                    Err(reason) => {
                        session.run_evidence(session.turn, reason.to_owned(), true);
                        false
                    }
                }
            }
            #[cfg(any(not(windows), feature = "portable-backend"))]
            {
                let _ = (hud, expected, session);
                false
            }
        })
    }
    pub(super) fn handoff_once(
        &mut self,
        activate: impl FnOnce(isize, WindowIdentity, &mut Session) -> bool,
    ) -> bool {
        let Some((hud, expected)) = self.flow.hud_at_submit.take() else {
            return true;
        };
        self.discard_speech_frame();
        if self.origin != Some(expected)
            || self.desktop.target.as_ref().map(target_id) != Some(expected)
        {
            self.run_evidence(
                self.turn,
                "The original target changed before the HUD released focus.".into(),
                true,
            );
        } else if !self.handoff_active() {
            self.run_evidence(
                self.turn,
                "The turn no longer allows a focus change.".into(),
                true,
            );
        } else if activate(hud, expected, self) {
            if self.handoff_active() {
                self.stage(TurnStage::HudRestored);
                return true;
            }
            self.run_evidence(
                self.turn,
                "Control ended while the HUD was releasing focus.".into(),
                true,
            );
        }
        self.stage(TurnStage::HudBlocked);
        self.report_focus_loss();
        false
    }
    pub(super) fn report_focus_loss(&mut self) {
        let silent = self.hooks.is_aborted()
            || self.hooks.physical_takeover_detected()
            || self.hooks.emergency_stop_seq() != self.desktop.emergency_seq;
        let sent = self.turn_ever_mutated
            || self
                .s
                .turn_log
                .front()
                .is_some_and(|r| r.commands_executed > 0);
        let hint = if sent {
            "The window changed. Check the result before continuing."
        } else {
            // An explicit retry, even inside the normal duplicate cooldown, is safe
            // only if the original command never reached the desktop.
            self.audio.last_voice_dispatch = None;
            "I lost the target window. Bring it to the front and ask again."
        };
        self.spoken_reply_override = None;
        self.cancel_turn(hint);
        self.s.provider_notice = Some(hint.to_string());
        if self.live
            && !silent
            && !self.s.tts_muted
            && self.s.settings.tts_muted != Some(true)
            && !self.audio.vad.is_active()
            && !self.hooks.emergency_stop_latched()
        {
            self.speak(hint.to_string(), Some(self.turn), None);
        }
    }
    pub(super) fn stage(&self, stage: TurnStage) {
        if let Some(log) = &self.wave_c.telemetry_ledger {
            let _ = log.record_stage(now_epoch_ms(), self.turn, stage);
        }
    }
    pub(super) fn planner_problem(&mut self, message: String, feedback: &str) {
        self.clear_task_queue();
        self.s.provider_notice = Some(message.clone());
        self.run_evidence(self.turn, feedback.to_owned(), true);
        self.spoken_reply_override = None;
        self.finish(message, false);
        if self.live
            && !self.s.tts_muted
            && self.s.settings.tts_muted != Some(true)
            && !self.audio.vad.is_active()
            && !self.hooks.is_aborted()
        {
            self.speak(feedback.to_owned(), Some(self.turn), None);
        }
    }
    pub(super) fn request_visible_action(&mut self, wrong_route: bool) -> bool {
        if !self.live
            || !self.model_turn
            || self.s.mode != AgentMode::Drive
            || self.s.safe_check
            || self.s.private_target.is_some()
            || self.attached.is_some()
            || self.turn_ever_mutated
            || !visible_destination(&self.turn_request)
        {
            return false;
        }
        if self.flow.prompted || self.round >= MAX_AGENT_ROUNDS {
            if wrong_route {
                self.finish(
                    "The planner selected an isolated tab. No visible action was taken.".into(),
                    false,
                );
            }
            return wrong_route;
        }
        self.flow.prompted = true;
        self.new_view("The requested visible browser work has not started. Work in the requested visible window using desktop actions or open_url. Inspect results. Ask if the target is ambiguous or the task is blocked.");
        true
    }
    pub(super) fn new_view(&mut self, note: &str) {
        let left = click_review::outline(self.plan.iter());
        if left != "none" {
            self.run_evidence(self.turn, format!("Retired stale steps · {left}"), false)
        }
        self.plan.clear();
        self.replies.clear();
        self.pending_done_summary = None;
        self.spoken_reply_override = None;
        self.desktop.pending_observation = None;
        self.desktop.click_anchor = None;
        self.wave_c.verifier_job = None;
        self.round_saw_done = false;
        self.round_mutated = false;
        self.round_had_canvas_mutation = false;
        self.original_elements = self.s.latest_ui_elements.clone();
        self.pending_zoom_crop = None;
        // A window transition invalidates every old pixel. An empty worker
        // has no screen or prompt and can still serve this same utterance.
        self.invalidate_speech_pixels();
        self.flow.illustration = false;
        self.flow.sketch = None;
        self.flow.pin = self.origin;
        self.round_steps.push(note.to_owned());
        if self.round >= MAX_AGENT_ROUNDS {
            self.finish_unverified();
            return;
        }
        self.round += 1;
        let text = self.turn_request.clone();
        self.plan_with_model(&text)
    }
    pub(super) fn wait_for_original(&mut self) {
        self.stage(TurnStage::TargetChanged);
        self.plan.clear();
        self.replies.clear();
        self.pending_done_summary = None;
        self.spoken_reply_override = None;
        self.desktop.click_observation = None;
        self.desktop.pending_observation = None;
        self.wave_c.verifier_job = None;
        if self.model_turn
            && self.attached.is_none()
            && self.desktop.click_anchor.is_some()
            && self.origin.is_some()
            && self.s.private_target.is_none()
            && !self.s.safe_check
        {
            self.flow.switched = Some(Instant::now());
            self.s.status_message =
                "Focus changed. Return to the original window to resume.".into();
            self.run_evidence(self.turn,"Window changed after input. Waiting for the original window without touching the new one.".into(),false);
        } else {
            self.cancel_turn("A different window took focus. No further input sent.")
        }
    }
    pub(super) fn check_original(&mut self) {
        let Some(start) = self.flow.switched else {
            return;
        };
        let Some(id) = self.origin else {
            self.cancel_turn(DRIFT);
            return;
        };
        if start.elapsed() > Duration::from_secs(4)
            || !self.s.busy
            || self.s.mode != AgentMode::Drive
            || self.s.private_target.is_some()
            || !skystrike_win::uia_worker::same_window(id)
        {
            self.cancel_turn("The original window is no longer active. No further input sent.");
            return;
        }
        if !self.review_allowed(id)
            || capture_foreground_window(std::process::id())
                .as_ref()
                .map(target_id)
                != Some(id)
        {
            return;
        }
        if let Some(req) = self.desktop.refreshing {
            if self.desktop.ready(req) {
                self.flow.switched = None;
                self.desktop.refreshing = None;
                self.flow.last_click = self.desktop.reviewed_click.take();
                self.desktop.reviewed_click = self.desktop.click_anchor.take();
                self.new_view("The original window returned after an unexpected switch. The prior click may have taken effect. Do not repeat it. Check the goal and ask if uncertain.");
            }
        } else {
            self.desktop.refreshing = self.desktop.request(id.hwnd)
        }
    }
    pub(super) fn wait_browser(&mut self) {
        let Some(start) = self.flow.opening else {
            return;
        };
        if start.elapsed() > Duration::from_secs(5)
            || !self.s.busy
            || self.s.mode != AgentMode::Drive
            || self.foreground_protection_state().1
            || self.s.private_target.is_some()
            || self.s.hook_error.is_some()
            || self
                .active_grant
                .as_ref()
                .is_none_or(|g| self.authority.verify_lease(g, Instant::now()).is_err())
        {
            self.cancel_turn(
                "No new browser page could be confirmed. The previous screen was discarded.",
            );
            return;
        }
        let Some(t) = self.desktop.target.as_ref() else {
            return;
        };
        let id = target_id(t);
        if !is_browser_app(&t.process_name)
            || t.title.is_empty()
            || t.title.to_ascii_lowercase().starts_with("new tab")
            || self
                .flow
                .prior_page
                .as_ref()
                .is_some_and(|(was, title)| id == *was && *title == t.title)
            || capture_foreground_window(std::process::id())
                .as_ref()
                .map(target_id)
                != Some(id)
        {
            return;
        }
        if self.origin.is_none() {
            self.origin = Some(id);
            self.desktop.refreshing = self.desktop.request(id.hwnd);
            return;
        }
        if self.origin != Some(id) {
            self.cancel_turn(DRIFT);
            return;
        }
        if self
            .desktop
            .refreshing
            .is_some_and(|r| !self.desktop.ready(r))
        {
            return;
        }
        if start.elapsed() < Duration::from_millis(180) {
            return;
        }
        self.flow.opening = None;
        self.desktop.refreshing = None;
        self.stage(TurnStage::Redraw);
        self.new_view("Windows opened a browser. Verify the intended destination from the new screen before any interaction. The original goal remains active.")
    }
    pub(super) fn recover_geometry(&mut self) {
        self.stage(TurnStage::LayoutChanged);
        if let Some(id) = self.origin
            && self.review_allowed(id)
            && self.model_turn
            && self.attached.is_none()
            && !self.flow.rediscovered
            && self.desktop.pending.is_none()
            && !self.round_had_canvas_mutation
            && capture_foreground_window(std::process::id())
                .as_ref()
                .map(target_id)
                == Some(id)
            && let Some(request) = self.desktop.request(id.hwnd)
        {
            self.flow.rediscovered = true;
            self.flow.action_pending = true;
            self.desktop.refreshing = Some(request);
            self.plan.clear();
            self.run_evidence(
                self.turn,
                "Window moved. Reacquiring controls before input.".into(),
                false,
            );
            return;
        }
        self.cancel_turn("The window moved or changed display. Stale input was discarded.")
    }
}

/// Keep fast reflexes for short local commands. A short pause inside dictation
/// or a compound goal is not enough evidence to discard the remaining audio.
pub(super) fn empty_dictation(raw: &str) -> bool {
    let clean = skystrike_core::instant::clean_command(raw);
    matches!(
        clean
            .trim_end_matches(['.', ',', ':', '…', ' '])
            .to_ascii_lowercase()
            .as_str(),
        "type" | "type in" | "dictate"
    )
}

pub(super) fn unfinished_clause(raw: &str) -> bool {
    empty_dictation(raw)
        || matches!(
            raw.split_whitespace()
                .next_back()
                .unwrap_or_default()
                .trim_end_matches(['.', ',', ':', '…'])
                .to_ascii_lowercase()
                .as_str(),
            "and" | "then" | "or" | "but" | "with" | "from" | "the" | "a" | "an"
        )
}

pub(super) fn needs_final_audio(raw: &str) -> bool {
    let text = skystrike_core::instant::clean_command(raw).to_ascii_lowercase();
    let mut parts = text.split_whitespace();
    let first = parts.next().unwrap_or("");
    matches!(
        first,
        "type" | "write" | "dictate" | "enter" | "open" | "launch" | "focus"
    ) || raw.contains('?')
        || text.contains(" and ")
        || text.contains(" then ")
        || parts.count() >= 6
}

/// A pause after the instruction can be transcribed as a comma. Restrict
/// normalization to the recognized prefix. Never edit the quoted/typed data.
pub(super) fn spoken_instruction(raw: &str) -> String {
    use skystrike_core::instant::{clean_command, spoken_shortcut};
    let mut text = raw.to_owned();
    if raw.contains(',') {
        let clean = clean_command(raw);
        if clean
            .get(..9)
            .is_some_and(|s| s.eq_ignore_ascii_case("type in, "))
            && raw.ends_with(&clean)
            && clean.len() > 9
        {
            text.remove(raw.len() - clean.len() + 7);
        }
    }
    spoken_shortcut(&text).to_owned()
}

pub(super) fn typing_question(raw: &str) -> bool {
    let t = raw.trim().to_ascii_lowercase().replace('’', "'");
    if !t.contains("type") {
        return false;
    }
    let cleaned = skystrike_core::instant::clean_command(&t);
    if cleaned.starts_with("type \"") || cleaned.starts_with("type in \"") {
        return false;
    }
    let words = cleaned.trim_matches(|c: char| !c.is_alphanumeric());
    let question = t.contains('?')
        || [
            "can't you ",
            "can you not ",
            "couldn't you ",
            "why ",
            "how ",
        ]
        .iter()
        .any(|p| t.starts_with(p));
    question
        && (words == "type"
            || words.starts_with("type in ")
            || words.starts_with("type stuff")
            || words.starts_with("type a ")
            || t.contains("can't type")
            || t.contains("can't you type")
            || t.contains("can you not type")
            || t.contains("couldn't you type")
            || t.starts_with("why ")
            || t.starts_with("how "))
}

// Only explicit, single-action tails qualify. Never infer a click, a submit,
// a destination, or instructions from a page. The session still validates the
// newly foregrounded window and the normal policy at dispatch.
pub(super) fn local_follow(
    first: &ActionCommand,
    tail: &str,
    spoken: bool,
) -> Option<ActionCommand> {
    if !matches!(
        first,
        ActionCommand::LaunchApp { .. } | ActionCommand::FocusWindow { .. }
    ) || tail.len() > 320
        || tail.chars().any(char::is_control)
        || typing_question(tail)
    {
        return None;
    }
    let normalized;
    let raw = if spoken {
        normalized = spoken_instruction(tail);
        normalized.as_str()
    } else {
        tail
    };
    let command = match_instant(raw, &InstantContext::default())?;
    match &command {
        ActionCommand::Scroll {
            x: None, y: None, ..
        } if is_fast_shortcut_safe(raw, &command) => Some(command),
        ActionCommand::Type { text }
            if raw.to_ascii_lowercase().starts_with("type ")
                && !text.is_empty()
                && !text.chars().any(char::is_control) =>
        {
            let payload = raw[5..].trim();
            let payload = if payload
                .get(..3)
                .is_some_and(|p| p.eq_ignore_ascii_case("in "))
            {
                payload[3..].trim()
            } else {
                payload
            };
            let quoted = payload
                .strip_prefix('"')
                .and_then(|p| p.strip_suffix('"'))
                .is_some_and(|p| p == text && !p.contains('"'));
            if !quoted
                && (payload != text
                    || text.len() > 160
                    || text.split_whitespace().count() > 12
                    || text.contains([',', ';', '?', '"', '!'])
                    || text.trim_end_matches('.').contains('.')
                    || text.split_whitespace().any(|w| {
                        matches!(
                            w.to_ascii_lowercase().as_str(),
                            "and"
                                | "then"
                                | "after"
                                | "before"
                                | "next"
                                | "into"
                                | "in"
                                | "press"
                                | "click"
                                | "send"
                                | "submit"
                                | "instead"
                                | "except"
                                | "unless"
                                | "but"
                                | "when"
                                | "if"
                                | "it"
                                | "that"
                                | "this"
                                | "something"
                                | "stuff"
                        )
                    }))
            {
                return None;
            }
            Some(command)
        }
        _ => None,
    }
}
pub(super) fn follow_target_ok(
    cmd: Option<&ActionCommand>,
    focus: Option<&UiElement>,
    elements: &[UiElement],
) -> bool {
    match cmd {
        Some(ActionCommand::Type { .. }) => focus
            .and_then(|f| safety::verified_focus(f, elements))
            .is_some_and(|f| matches!(f.control_type.as_str(), "Edit" | "Document")),
        Some(ActionCommand::Scroll {
            x: None, y: None, ..
        }) => true,
        _ => false,
    }
}
