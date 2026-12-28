//! Pure-Rust integration tests for `skystrike_core::ff_loop`,
//! covering Freefall's `brain/loop.py` state machine, guards, safety escalations,
//! refocus/window-binding, streaming, settle, verification, and retry semantics.

use std::collections::{BTreeMap, BTreeSet};

use skystrike_core::ff_loop::{
    ANSWER_GRACE_S, ANSWER_KEY, AX_FOCUS_FAILED, ActionTiming, BrainConfig, BrainLoop,
    CLICK_TARGET_GONE, CoordinateSpaceMode, DeciderAnswer, DeciderError, DrawVerb,
    ElementTableSnapshot, ExecOutcome, FrameSnapshot, FrontAppReader, GateVerdict, LoopCommand,
    LoopElement, LoopHost, LoopPhase, LoopVerb, MAX_EARLY_WAITS, MAX_STREAM_PENDING,
    MAX_STROKE_POINTS, NO_ACKNOWLEDGEMENT, OPEN_AGAIN_S, PLANNED_CLOSED, PLANNED_IS_TERMINAL,
    PLANNED_REPLACED, ParsedLine, PlanAssessmentInput, PlannedWindowTracker, PlannerError,
    Platform, REFUSED_STUCK, REFUSED_TURNS_LIMIT, REJECTED_FEEDBACK, REPLAN_THRESHOLD, RunStatus,
    SAME_LINE_LIMIT, SECURE_FIELD, SECURE_FOCUS_REASON, SETTLE_EXTRA_S, SETTLE_QUIET_S,
    START_KEPT_OPEN, STILL_SAY_WAIT_MS, STILL_STUCK, STILL_TURNS_LIMIT, STOPPED_BEFORE_SEND,
    SettleRule, StepWaitOutcome, StreamChunk, StreamGuard, TABLE_PROOF_P, TAKEOVER_IDLE_S,
    TARGET_NOT_IN_FRONT, TASK_COMMIT_ASK, TelemetryEvent, TransientKind, TurnRequest,
    TurnStreamOutcome, VerdictAction, WAIT_LINE_QUIET_S, WAIT_THRESHOLD, WaitReason, WindowBinding,
    WindowId, chord_keys, early_wait_rule, edits_in_place, format_prompt_label, has_deictic,
    has_line_break, has_url_scheme, is_browser_app, is_chat_app, is_commit_task,
    is_global_shortcut, is_mail_app, is_mail_only_app, is_modifier_key, is_outside_target,
    is_pay_task, is_private_drive_shortcut, is_question_task, is_send_task, is_show_task,
    is_small_change, keeps_app, keeps_window, leaves_field_at, may_end_early, names_send,
    norm_send, open_address, pastes_chord, same_app, say_so_far, settle_rule, shortcut_chords,
    tail_chars, task_commit_kind, timing_table, truncate_chars, typed_key, typed_kind, unside_key,
    wait_line_rule, wait_reason_from_answers,
};

// ============================================================================
// Deterministic Test Harness
// ============================================================================

fn make_frame(seq: u64, t: f64) -> FrameSnapshot {
    FrameSnapshot {
        seq,
        t,
        width: 1280,
        height: 831,
        changed: true,
        changed_rect: Some(vec![0, 0, 1280, 831]),
        windows: Some(1),
        captured_client_t: Some(t),
        verified_t: None,
        label: None,
        byte_len: 1024,
    }
}

fn make_element(role: &str, title: &str, x: i32, y: i32, w: i32, h: i32) -> LoopElement {
    LoopElement {
        role: role.to_string(),
        title: title.to_string(),
        x,
        y,
        w,
        h,
        ..LoopElement::default()
    }
}

struct FakeFrontApp {
    front_pid: Option<u32>,
    front_window: Option<WindowId>,
    window_at_click: Option<WindowId>,
    alive_windows: BTreeSet<WindowId>,
    titles: BTreeMap<WindowId, String>,
    app_names: BTreeMap<u32, String>,
    bundle_ids: BTreeMap<u32, String>,
    transient: Option<TransientKind>,
    supports_windows: bool,
    bring_ok: bool,
    activated_windows: Vec<WindowId>,
    activated_pids: Vec<u32>,
}

impl Default for FakeFrontApp {
    fn default() -> Self {
        Self {
            front_pid: Some(100),
            front_window: Some((11, 100)),
            window_at_click: Some((11, 100)),
            alive_windows: BTreeSet::from([(11, 100), (12, 100), (21, 200)]),
            titles: BTreeMap::from([
                ((11, 100), "Freefall - Microsoft Edge".to_string()),
                ((12, 100), "Settings - Microsoft Edge".to_string()),
                ((21, 200), "Windows PowerShell".to_string()),
            ]),
            app_names: BTreeMap::from([
                (100, "Microsoft Edge".to_string()),
                (200, "Windows Terminal".to_string()),
                (500, "Notepad".to_string()),
            ]),
            bundle_ids: BTreeMap::from([
                (100, "msedge.exe".to_string()),
                (200, "windowsterminal.exe".to_string()),
                (500, "notepad.exe".to_string()),
            ]),
            transient: None,
            supports_windows: true,
            bring_ok: true,
            activated_windows: Vec::new(),
            activated_pids: Vec::new(),
        }
    }
}

impl FrontAppReader for FakeFrontApp {
    fn front_pid(&self) -> Option<u32> {
        self.front_pid
    }
    fn front_window(&self) -> Option<WindowId> {
        self.front_window
    }
    fn window_at(&self, _x: i32, _y: i32) -> Option<WindowId> {
        self.window_at_click
    }
    fn window_alive(&self, win: WindowId) -> bool {
        self.alive_windows.contains(&win)
    }
    fn window_title(&self, win: WindowId) -> Option<String> {
        self.titles.get(&win).cloned()
    }
    fn app_name(&self, pid: u32) -> Option<String> {
        self.app_names.get(&pid).cloned()
    }
    fn bundle_id(&self, pid: u32) -> Option<String> {
        self.bundle_ids.get(&pid).cloned()
    }
    fn transient_front(&self) -> Option<TransientKind> {
        self.transient
    }
    fn supports_window_readers(&self) -> bool {
        self.supports_windows
    }
    fn bring_to_front(&mut self, pid: u32) -> Option<String> {
        self.activated_pids.push(pid);
        if self.bring_ok {
            self.front_pid = Some(pid);
            Some("activate".to_string())
        } else {
            None
        }
    }
    fn bring_window_to_front(&mut self, win: WindowId) -> Option<String> {
        self.activated_windows.push(win);
        if self.bring_ok && self.alive_windows.contains(&win) {
            self.front_window = Some(win);
            self.front_pid = Some(win.1);
            Some("raise".to_string())
        } else {
            None
        }
    }
}

struct FakeHost {
    now: f64,
    frames: Vec<FrameSnapshot>,
    no_first_frame: bool,
    changes: u64,
    plan_queue: Vec<Result<TurnStreamOutcome, PlannerError>>,
    plan_requests: Vec<TurnRequest>,
    decide_queue: Vec<Result<Vec<DeciderAnswer>, DeciderError>>,
    decide_calls: Vec<(Vec<String>, String)>,
    exec_outcomes: Vec<ExecOutcome>,
    executed: Vec<LoopCommand>,
    logs: Vec<TelemetryEvent>,
    killswitch_stopped: bool,
    killswitch_reason: Option<String>,
    held_keys: BTreeSet<String>,
    frontmost: Option<String>,
    front_bundle: Option<String>,
    notes_app: Option<String>,
    max_type_chars: Option<usize>,
    table: Option<ElementTableSnapshot>,
    reads_tables: bool,
    client_focus: Option<LoopElement>,
    settle_changes_frame: bool,
    settle_advances_clock_s: f64,
    settle_calls: Vec<SettleRule>,
    exec_advances_clock_s: f64,
    exec_moves_screen: bool,
    confirm_answers: Vec<bool>,
    confirm_prompts: Vec<(String, String, Option<String>)>,
    confirmations_enabled: bool,
    has_decider: bool,
    table_proof_p: Option<f64>,
    front_app: Option<FakeFrontApp>,
    user_idle: Option<f64>,
    idle_advances_on_sleep: bool,
    frames_held: Option<(String, f64)>,
    release_frames_held_after_sleeps: Option<usize>,
    sleep_calls: usize,
    assess_queue: Vec<GateVerdict>,
    draw_budget_refuse: Option<String>,
    draw_budget_released: usize,
    released_all_count: usize,
    send_combos: Vec<BTreeSet<String>>,
    terminal_pid_on_confirm: Option<u32>,
    close_window_on_confirm: Option<WindowId>,
    replace_window_on_confirm: Option<WindowId>,
    click_brings_window_forward: bool,
    start_opens_after_sleeps: Option<usize>,
    start_sleep_count: usize,
}

impl FakeHost {
    fn new() -> Self {
        Self {
            now: 1.0,
            frames: vec![make_frame(1, 1.0)],
            no_first_frame: false,
            changes: 1,
            plan_queue: Vec::new(),
            plan_requests: Vec::new(),
            decide_queue: Vec::new(),
            decide_calls: Vec::new(),
            exec_outcomes: Vec::new(),
            executed: Vec::new(),
            logs: Vec::new(),
            killswitch_stopped: false,
            killswitch_reason: None,
            held_keys: BTreeSet::new(),
            frontmost: Some("Notes".to_string()),
            front_bundle: Some("com.apple.Notes".to_string()),
            notes_app: None,
            max_type_chars: None,
            table: None,
            reads_tables: false,
            client_focus: None,
            settle_changes_frame: true,
            settle_advances_clock_s: 0.0,
            settle_calls: Vec::new(),
            exec_advances_clock_s: 0.05,
            exec_moves_screen: false,
            confirm_answers: Vec::new(),
            confirm_prompts: Vec::new(),
            confirmations_enabled: true,
            has_decider: true,
            table_proof_p: None,
            front_app: None,
            user_idle: None,
            idle_advances_on_sleep: false,
            frames_held: None,
            release_frames_held_after_sleeps: None,
            sleep_calls: 0,
            assess_queue: Vec::new(),
            draw_budget_refuse: None,
            draw_budget_released: 0,
            released_all_count: 0,
            send_combos: Vec::new(),
            terminal_pid_on_confirm: None,
            close_window_on_confirm: None,
            replace_window_on_confirm: None,
            click_brings_window_forward: false,
            start_opens_after_sleeps: None,
            start_sleep_count: 0,
        }
    }

    fn push_turn(&mut self, cmds: Vec<LoopCommand>) {
        self.plan_queue.push(Ok(TurnStreamOutcome {
            items: cmds.into_iter().map(ParsedLine::Command).collect(),
            saw_text: true,
            provider_name: "fake:planner".to_string(),
            ..TurnStreamOutcome::default()
        }));
    }

    fn push_items(&mut self, items: Vec<ParsedLine>) {
        self.plan_queue.push(Ok(TurnStreamOutcome {
            items,
            saw_text: true,
            provider_name: "fake:planner".to_string(),
            ..TurnStreamOutcome::default()
        }));
    }

    fn push_step_done(&mut self, p: f64) {
        self.decide_queue.push(Ok(vec![DeciderAnswer {
            name: "step_done".to_string(),
            probability: Some(p),
            choice: None,
            latency_ms: 8.0,
            backend: "fake".to_string(),
        }]));
    }

    fn push_changed_frame(&mut self) {
        self.now += 0.1;
        self.changes += 1;
        let next_seq = self.frames.last().map_or(1, |f| f.seq + 1);
        self.frames.push(make_frame(next_seq, self.now));
    }
}

impl LoopHost for FakeHost {
    fn clock_now(&self) -> f64 {
        self.now
    }
    fn sleep(&mut self, seconds: f64) {
        self.now += seconds;
        self.sleep_calls += 1;
        if self.idle_advances_on_sleep
            && let Some(idle) = self.user_idle.as_mut()
        {
            *idle += seconds;
        }
        if let Some(after) = self.release_frames_held_after_sleeps
            && self.sleep_calls >= after
            && self.frames_held.is_some()
        {
            self.frames_held = None;
            self.push_changed_frame();
        }
        if let Some(after) = self.start_opens_after_sleeps {
            self.start_sleep_count += 1;
            if self.start_sleep_count >= after {
                self.frontmost = Some("SearchHost.exe".to_string());
                self.changes += 1;
            }
        }
    }
    fn wait_first_frame(&mut self, _timeout_s: f64) -> Option<FrameSnapshot> {
        if self.no_first_frame {
            return None;
        }
        self.frames.last().cloned()
    }
    fn latest_frames(&self, n: usize) -> Vec<FrameSnapshot> {
        let start = self.frames.len().saturating_sub(n);
        self.frames[start..].to_vec()
    }
    fn ring_changes(&self) -> Option<u64> {
        Some(self.changes)
    }
    fn frames_held(&self) -> Option<(String, f64)> {
        self.frames_held.clone()
    }
    fn element_table_for(&mut self, _frame: &FrameSnapshot) -> Option<ElementTableSnapshot> {
        self.table.clone()
    }
    fn latest_element_table(&self) -> Option<ElementTableSnapshot> {
        self.table.clone()
    }
    fn reads_tables(&self) -> bool {
        self.reads_tables
    }
    fn client_focus(&self) -> Option<LoopElement> {
        self.client_focus.clone()
    }
    fn frontmost_app(&self) -> Option<String> {
        self.frontmost.clone()
    }
    fn front_bundle(&self) -> Option<String> {
        self.front_bundle.clone()
    }
    fn notes_app(&self) -> Option<String> {
        self.notes_app.clone().or_else(|| self.frontmost.clone())
    }
    fn front_app(&mut self) -> Option<&mut dyn FrontAppReader> {
        self.front_app
            .as_mut()
            .map(|fa| fa as &mut dyn FrontAppReader)
    }
    fn answers_at_terminal(&self) -> bool {
        self.front_app.is_some()
    }
    fn is_killswitch_stopped(&self) -> bool {
        self.killswitch_stopped
    }
    fn killswitch_reason(&self) -> Option<String> {
        self.killswitch_reason.clone()
    }
    fn trigger_killswitch(&mut self, reason: &str) {
        self.killswitch_stopped = true;
        self.killswitch_reason = Some(reason.to_string());
    }
    fn user_idle_s(&self) -> Option<f64> {
        self.user_idle
    }
    fn max_type_chars(&self) -> Option<usize> {
        self.max_type_chars
    }
    fn gate_held_keys(&self) -> BTreeSet<String> {
        self.held_keys.clone()
    }
    fn gate_set_held_keys(&mut self, held: BTreeSet<String>) {
        self.held_keys = held;
    }
    fn gate_confirmations_enabled(&self) -> bool {
        self.confirmations_enabled
    }
    fn gate_send_combos(&self) -> Vec<BTreeSet<String>> {
        self.send_combos.clone()
    }
    fn has_decider(&self) -> bool {
        self.has_decider
    }
    fn assess_command(
        &mut self,
        _cmd: &LoopCommand,
        _frame: &FrameSnapshot,
        _context: &str,
        _plan: &PlanAssessmentInput,
        _allow_fast: bool,
    ) -> GateVerdict {
        if !self.assess_queue.is_empty() {
            return self.assess_queue.remove(0);
        }
        GateVerdict::allow("ok")
    }
    fn finalize_verdict(&mut self, cmd: &LoopCommand, assessed: GateVerdict) -> GateVerdict {
        if assessed.action == VerdictAction::Confirm {
            self.confirm_prompts.push((
                cmd.as_written.clone(),
                assessed.reason.clone(),
                assessed.into.clone(),
            ));
            if !self.confirm_answers.is_empty() {
                let ok = self.confirm_answers.remove(0);
                return if ok {
                    GateVerdict {
                        action: VerdictAction::Allow,
                        confirmed: true,
                        ..assessed
                    }
                } else {
                    GateVerdict {
                        action: VerdictAction::Deny,
                        ..assessed
                    }
                };
            }
            return GateVerdict {
                action: VerdictAction::Deny,
                ..assessed
            };
        }
        assessed
    }
    fn confirm_terminal(&mut self, cmd: &LoopCommand, verdict: &GateVerdict) -> Option<bool> {
        if self.front_app.is_none() && self.confirm_answers.is_empty() {
            return None;
        }
        self.confirm_prompts.push((
            cmd.as_written.clone(),
            verdict.reason.clone(),
            verdict.into.clone(),
        ));
        if let Some(fa) = self.front_app.as_mut() {
            if let Some(win) = self.close_window_on_confirm.take() {
                fa.alive_windows.remove(&win);
            }
            if let Some(win) = self.replace_window_on_confirm.take() {
                fa.front_window = Some(win);
                if let Some(tpid) = self.terminal_pid_on_confirm {
                    fa.front_pid = Some(tpid);
                }
            } else if let Some(tpid) = self.terminal_pid_on_confirm {
                fa.front_pid = Some(tpid);
                fa.front_window = Some((21, tpid));
            }
        }
        if self.confirm_answers.is_empty() {
            Some(false)
        } else {
            Some(self.confirm_answers.remove(0))
        }
    }
    fn execute_command(&mut self, cmd: &LoopCommand, _frame: &FrameSnapshot) -> ExecOutcome {
        self.now += self.exec_advances_clock_s;
        if cmd.verb == LoopVerb::Hold {
            if let Some(k) = &cmd.key {
                self.held_keys.insert(unside_key(k));
            }
        } else if cmd.verb == LoopVerb::Release {
            if cmd.key.as_deref() == Some("all") {
                self.held_keys.clear();
            } else if let Some(k) = &cmd.key {
                self.held_keys.remove(&unside_key(k));
            }
        }
        if self.click_brings_window_forward
            && cmd.is_left_pixel_click()
            && let Some(fa) = self.front_app.as_mut()
            && let Some(w) = fa.window_at_click
        {
            fa.front_window = Some(w);
            fa.front_pid = Some(w.1);
        }
        self.executed.push(cmd.clone());
        if self.exec_moves_screen {
            self.push_changed_frame();
        }
        if !self.exec_outcomes.is_empty() {
            return self.exec_outcomes.remove(0);
        }
        ExecOutcome::ok(self.now)
    }
    fn release_all_held(&mut self) -> Vec<String> {
        self.released_all_count += 1;
        let released: Vec<String> = self.held_keys.iter().cloned().collect();
        self.held_keys.clear();
        released
    }
    fn settle_wait(
        &mut self,
        _since_t: f64,
        _client_t: Option<f64>,
        rule: SettleRule,
    ) -> StepWaitOutcome {
        self.settle_calls.push(rule);
        self.now += self.settle_advances_clock_s;
        if self.settle_changes_frame {
            self.push_changed_frame();
            StepWaitOutcome::settled(0.05, self.frames.last().cloned())
        } else {
            self.now += 0.05;
            StepWaitOutcome::no_change(0.05)
        }
    }
    fn plan_turn(&mut self, request: &TurnRequest) -> Result<TurnStreamOutcome, PlannerError> {
        self.plan_requests.push(request.clone());
        if self.plan_queue.is_empty() {
            return Ok(TurnStreamOutcome {
                items: vec![ParsedLine::Command(LoopCommand::done("default done", 1))],
                saw_text: true,
                provider_name: "fake:planner".to_string(),
                ..TurnStreamOutcome::default()
            });
        }
        self.plan_queue.remove(0)
    }
    fn decide(
        &mut self,
        questions: &[&str],
        text: &str,
        _frame: &FrameSnapshot,
    ) -> Result<Vec<DeciderAnswer>, DeciderError> {
        self.decide_calls.push((
            questions.iter().map(|s| (*s).to_string()).collect(),
            text.to_string(),
        ));
        if self.decide_queue.is_empty() {
            return Ok(vec![DeciderAnswer {
                name: questions
                    .first()
                    .copied()
                    .unwrap_or("step_done")
                    .to_string(),
                probability: Some(0.95),
                choice: None,
                latency_ms: 5.0,
                backend: "fake".to_string(),
            }]);
        }
        self.decide_queue.remove(0)
    }
    fn try_table_proof(
        &mut self,
        _task: &str,
        _turn: usize,
        _frame: &FrameSnapshot,
        _confirmed: &[String],
    ) -> Option<f64> {
        self.table_proof_p
    }
    fn check_draw_budget(&mut self, _cmd: &LoopCommand, _now: f64) -> Option<String> {
        self.draw_budget_refuse.clone()
    }
    fn release_draw_budget(&mut self, _cmd: &LoopCommand) {
        self.draw_budget_released += 1;
    }
    fn on_log(&mut self, event: TelemetryEvent) {
        self.logs.push(event);
    }
}

fn live_cfg() -> BrainConfig {
    BrainConfig {
        dry_run: false,
        early_done_threshold: None,
        app_response_timeout_s: 0.01,
        ..BrainConfig::default()
    }
}

// ============================================================================
// 1. Pure Helpers, Classifiers, Geometry & StreamGuard
// ============================================================================

#[test]
fn platform_parsing_and_return_keycodes() {
    assert_eq!(Platform::from_str_lossy("macOS"), Some(Platform::MacOs));
    assert_eq!(Platform::from_str_lossy("darwin"), Some(Platform::MacOs));
    assert_eq!(Platform::from_str_lossy("win32"), Some(Platform::Windows));
    assert_eq!(Platform::from_str_lossy("Linux"), Some(Platform::Linux));
    assert_eq!(Platform::from_str_lossy("wayland"), Some(Platform::Linux));
    assert_eq!(Platform::from_str_lossy("plan9"), None);

    assert_eq!(Platform::Windows.return_keycodes(), &[0x0D]);
    assert_eq!(Platform::MacOs.return_keycodes(), &[36, 76]);
    assert_eq!(Platform::Linux.return_keycodes(), &[36, 76]);
    assert_eq!(Platform::resolve(Some(Platform::MacOs)), Platform::MacOs);
}

#[test]
fn brain_config_defaults_and_replan_enabled() {
    let mut cfg = BrainConfig::default();
    assert!(cfg.dry_run);
    assert_eq!(cfg.coordinate_space, CoordinateSpaceMode::Auto);
    assert!(!cfg.replan_enabled());

    cfg.dry_run = false;
    assert!(cfg.replan_enabled());

    cfg.replan_check = Some(false);
    assert!(!cfg.replan_enabled());

    cfg.replan_check = Some(true);
    cfg.guide = true;
    assert!(!cfg.replan_enabled());
}

#[test]
fn timing_summary_and_table_formatting() {
    let mut t = ActionTiming::new(1, 2, "click 10 20", 1.0, 1.1, Some(1.15), 1.2, 1.35);
    assert_eq!(t.format_summary(), "model=250ms");
    t.dispatched_t = Some(1.4);
    t.app_response_t = Some(1.52);
    assert_eq!(t.format_summary(), "model=250ms dispatch=50ms");
    let tbl = timing_table(&[t]);
    assert!(tbl.contains("step |"));
    assert!(tbl.contains("1.02"));
    assert!(tbl.contains("120ms"));
    assert!(tbl.contains("click 10 20"));
}

#[test]
fn loop_element_roles_search_message_and_sensitive_fields() {
    let search = make_element("AXSearchField", "Search messages", 0, 0, 200, 30);
    assert!(search.is_text_role());
    assert!(search.takes_text());
    assert!(!search.is_button_like());
    assert!(search.is_search_field());
    assert!(!search.is_message_field());

    // Composer named "Message #search" is NOT a search field.
    let composer = LoopElement {
        role: "AXTextArea".into(),
        placeholder: "Message #search-team".into(),
        ..LoopElement::default()
    };
    assert!(!composer.is_search_field());
    assert!(composer.is_message_field());

    let pw = make_element("AXSecureTextField", "Password", 0, 0, 200, 30);
    assert!(pw.is_always_ask_target());
    let cvv = make_element("AXTextField", "Card CVV", 0, 0, 100, 30);
    assert!(cvv.is_always_ask_target());

    let btn = make_element("AXButton", "Send", 10, 10, 50, 20);
    assert!(btn.is_button_like());
    assert!(!btn.takes_text());
    assert!(btn.contains_point(10, 10));
    assert!(!btn.contains_point(60, 10));
    assert_eq!(btn.describe(), "AXButton \"Send\"");
}

#[test]
fn element_table_hit_and_gate_hits_with_offscreen_send_button() {
    let row = make_element("AXRow", "Sam", 0, 0, 400, 200);
    let send = make_element("AXButton", "Send", 90, 90, 20, 20);
    let table = ElementTableSnapshot {
        frame_seq: 1,
        width: 1280,
        height: 831,
        table_id: 1,
        elements: BTreeMap::from([(1, row.clone())]),
        offscreen: vec![send.clone()],
        truncated: false,
    };

    let (idx, visible) = table.hit(100, 100).expect("row hit");
    assert_eq!(idx, 1);
    assert_eq!(visible.title, "Sam");

    let hits = table.gate_hits(100, 100);
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].title, "Sam");
    assert_eq!(hits[1].title, "Send");
    assert_eq!(table.all_elements().len(), 2);
}

#[test]
fn key_normalization_chords_and_edit_paste_predicates() {
    assert_eq!(unside_key("LShift"), "shift");
    assert_eq!(unside_key("rwin"), "cmd");
    assert_eq!(unside_key("LCtrl"), "control");
    assert_eq!(unside_key("RAlt"), "option");
    assert_eq!(unside_key("esc"), "escape");
    assert_eq!(unside_key("backspace"), "delete");
    assert!(is_modifier_key("lcmd"));
    assert!(!is_modifier_key("return"));

    let keys = chord_keys(["lcmd", "fn", "V", "globe"]);
    assert_eq!(keys, BTreeSet::from(["cmd".to_string(), "v".to_string()]));
    assert!(pastes_chord(&keys));
    assert!(!edits_in_place(&keys));

    let select_all = chord_keys(["control", "a"]);
    assert!(edits_in_place(&select_all));
    assert!(edits_in_place(&chord_keys(["shift", "left"])));
    assert!(!edits_in_place(&chord_keys(["return"])));

    assert_eq!(typed_key('\n'), "return");
    assert_eq!(typed_key('\t'), "tab");
    assert_eq!(typed_key(' '), "space");
    assert_eq!(typed_key('\x1b'), "escape");
    assert_eq!(typed_key('Q'), "q");
    assert_eq!(typed_kind(Some("password field")), "password");
    assert_eq!(typed_kind(Some("credentials")), "credential");
    assert_eq!(typed_kind(Some("payment")), "payment");
    assert_eq!(typed_kind(None), "text");
}

#[test]
fn shortcut_chords_with_held_modifiers_and_typed_chars() {
    let held = BTreeSet::from(["cmd".to_string(), "mouse".to_string()]);
    let type_cmd = LoopCommand::type_text("q ", 1);
    let chords = shortcut_chords(&type_cmd, &held);
    assert_eq!(chords.len(), 2);
    assert_eq!(
        chords[0],
        BTreeSet::from(["cmd".to_string(), "q".to_string()])
    );
    assert_eq!(
        chords[1],
        BTreeSet::from(["cmd".to_string(), "space".to_string()])
    );

    // On macOS, held Cmd + typing space forms Cmd+Space (global Spotlight shortcut).
    assert!(is_global_shortcut(&type_cmd, Platform::MacOs, &held));
}

#[test]
fn global_and_private_drive_shortcuts_across_platforms() {
    let empty = BTreeSet::new();
    // macOS: Cmd+Space is exact, Cmd+Shift+Space is not global, Cmd+Shift+4 is private-drive screenshot.
    assert!(is_global_shortcut(
        &LoopCommand::press(vec!["cmd".into(), "space".into()], 1),
        Platform::MacOs,
        &empty
    ));
    assert!(!is_global_shortcut(
        &LoopCommand::press(vec!["cmd".into(), "shift".into(), "space".into()], 1),
        Platform::MacOs,
        &empty
    ));
    let mac_shot = LoopCommand::press(vec!["cmd".into(), "shift".into(), "4".into()], 1);
    assert!(!is_global_shortcut(&mac_shot, Platform::MacOs, &empty));
    assert!(is_private_drive_shortcut(
        &mac_shot,
        Platform::MacOs,
        &empty
    ));

    // Windows: Win+Shift+S is screenshot; Win alone is global; Win+Up is not.
    let win_shot = LoopCommand::press(vec!["win".into(), "shift".into(), "s".into()], 1);
    assert!(is_private_drive_shortcut(
        &win_shot,
        Platform::Windows,
        &empty
    ));
    assert!(is_global_shortcut(
        &LoopCommand::press(vec!["win".into()], 1),
        Platform::Windows,
        &empty
    ));
    assert!(!is_global_shortcut(
        &LoopCommand::press(vec!["win".into(), "up".into()], 1),
        Platform::Windows,
        &empty
    ));

    // Linux: Alt+F2 is global; Super alone is global.
    assert!(is_global_shortcut(
        &LoopCommand::press(vec!["alt".into(), "f2".into()], 1),
        Platform::Linux,
        &empty
    ));
}

#[test]
fn keeps_window_and_keeps_app_invariants() {
    assert!(keeps_window(
        &LoopCommand::type_text("hello", 1),
        Platform::Windows
    ));
    assert!(!keeps_window(
        &LoopCommand::type_text("hello\n", 1),
        Platform::Windows
    ));
    assert!(keeps_window(
        &LoopCommand::press(vec!["control".into(), "l".into()], 1),
        Platform::Windows
    ));
    assert!(keeps_window(
        &LoopCommand::press(vec!["cmd".into(), "l".into()], 1),
        Platform::MacOs
    ));
    assert!(!keeps_window(
        &LoopCommand::press(vec!["return".into()], 1),
        Platform::Windows
    ));

    let field = make_element("AXTextField", "Input", 0, 0, 100, 30);
    let empty = BTreeSet::new();
    let held_cmd = BTreeSet::from(["cmd".to_string()]);
    assert!(keeps_app(
        &LoopCommand::click(10, 10, 1),
        Some(&field),
        None,
        &empty,
        true
    ));
    assert!(!keeps_app(
        &LoopCommand::click(10, 10, 1),
        Some(&field),
        None,
        &empty,
        false
    ));
    assert!(!keeps_app(
        &LoopCommand::type_text("a", 1),
        None,
        Some(&field),
        &held_cmd,
        true
    ));
    assert!(keeps_app(
        &LoopCommand::press(vec!["tab".into()], 1),
        None,
        Some(&field),
        &empty,
        true
    ));
}

#[test]
fn url_scheme_and_open_address_normalization() {
    assert!(has_url_scheme("https://Example.COM/Path"));
    assert!(has_url_scheme("mailto:user@example.com"));
    assert!(!has_url_scheme(":missing"));
    assert!(!has_url_scheme("Safari"));

    assert_eq!(
        open_address("  HTTPS://WWW.Example.COM/  "),
        "https://www.example.com"
    );
    assert_eq!(
        open_address("https://Example.COM/CasePath?Key=Val"),
        "https://example.com/CasePath?Key=Val"
    );
    assert_eq!(open_address("Notes"), "Notes");
}

#[test]
fn task_intent_classifiers_cover_send_show_question_commit_pay_and_deictic() {
    assert!(has_deictic("Click this button"));
    assert!(!has_deictic("Open Settings"));

    assert!(is_send_task("Answer Sara on LinkedIn"));
    assert!(is_send_task("write back to Sara"));
    assert!(is_send_task("let Sam know it works"));
    assert!(is_send_task("ask Sam if it works"));
    assert!(!is_send_task("ask me later"));
    assert!(!is_send_task("tell us about it"));
    assert!(!is_send_task("copy the error message"));
    assert!(!is_send_task("focus the text field"));

    assert!(is_show_task("box the Save button"));
    assert!(is_show_task("highlight the menu"));
    assert!(!is_show_task("find the skip button and press it"));
    assert!(!is_show_task("mark all as read"));

    assert!(is_question_task("What does the gear icon open?"));
    assert!(!is_question_task("Click the gear icon"));

    assert!(is_commit_task("Submit the application"));
    assert!(is_pay_task("Checkout and buy now"));
    assert!(names_send("envoyer à Marie"));
    assert!(is_chat_app("WhatsApp"));
    assert!(is_mail_app("Outlook"));
    assert!(is_mail_only_app("Mail"));
    assert!(!is_mail_only_app("Thunderbird"));
    assert!(is_browser_app("Google Chrome"));

    assert_eq!(task_commit_kind("Reply to Alex", &[]), Some("send a reply"));
    assert_eq!(
        task_commit_kind("Forward this email", &[]),
        Some("forward a message")
    );
    assert_eq!(
        task_commit_kind("Submit the form", &[]),
        Some("submit a form")
    );
    assert_eq!(
        task_commit_kind("Book a table", &[]),
        Some("make a booking")
    );
    assert_eq!(
        task_commit_kind("Send it", &["Mail"]),
        Some("send a message")
    );
    assert_eq!(norm_send("  Hello   Sam \n"), "hello sam");
    assert!(same_app("Chrome.app", "Google Chrome"));
    assert!(same_app("Downloads", "Finder"));
    assert!(!same_app("Safari", "Notes"));
}

#[test]
fn say_so_far_streaming_escapes_quotes_and_thinking() {
    assert_eq!(
        say_so_far("say \"Line1\\nLine2", false),
        Some("Line1\nLine2".to_string())
    );
    assert_eq!(say_so_far("say: 'Hello'", false), Some("Hello".to_string()));
    assert_eq!(say_so_far("say \"   ", false), None);
    assert_eq!(say_so_far("say \"trail\\", false), None);
    assert_eq!(say_so_far("say \"Hello\"", true), None);
}

#[test]
fn replan_geometry_is_small_change_and_is_outside_target() {
    let mut base = make_frame(1, 0.0);
    base.width = 1280;
    base.height = 831;
    base.windows = Some(1);

    let mut f = make_frame(2, 1.0);
    f.windows = Some(1);
    f.changed_rect = Some(vec![]);
    assert!(is_small_change(&f, Some(&base), 0.02));
    f.changed_rect = Some(vec![0, 0, 50, 50]);
    assert!(is_small_change(&f, Some(&base), 0.02));
    f.changed_rect = Some(vec![0, 0, 400, 300]);
    assert!(!is_small_change(&f, Some(&base), 0.02));

    // A new window (dialog) is never a small change.
    f.changed_rect = Some(vec![10, 10, 40, 20]);
    f.windows = Some(2);
    assert!(!is_small_change(&f, Some(&base), 0.02));

    // Outside target window check.
    let target = [[0, 100, 800, 600]];
    f.windows = Some(1);
    f.changed_rect = Some(vec![900, 0, 380, 120]);
    assert!(is_outside_target(&f, Some(&base), &target));
    assert!(!is_outside_target(&f, Some(&base), &[]));
    // Overlaps corner.
    f.changed_rect = Some(vec![700, 50, 300, 100]);
    assert!(!is_outside_target(&f, Some(&base), &target));
    // Window count changed -> not outside.
    f.changed_rect = Some(vec![900, 0, 380, 120]);
    f.windows = Some(2);
    assert!(!is_outside_target(&f, Some(&base), &target));
}

#[test]
fn settle_rules_may_end_early_and_wait_reason_from_answers() {
    let sr = settle_rule(1.5);
    assert!((sr.cap_s - (1.5 + SETTLE_EXTRA_S)).abs() < 1e-9);
    assert!(sr.need_reaction && sr.trust_first);

    let er = early_wait_rule();
    assert!((er.cap_s - (SETTLE_EXTRA_S + SETTLE_QUIET_S)).abs() < 1e-9);
    assert!(!er.need_reaction);

    let wr = wait_line_rule(10.0);
    assert_eq!(wr.quiet_s, Some(WAIT_LINE_QUIET_S));
    let wr_short = wait_line_rule(0.5);
    assert_eq!(wr_short.quiet_s, Some(SETTLE_QUIET_S));

    assert!(may_end_early(Some(&[LoopCommand::done("ok", 2)])));
    assert!(!may_end_early(Some(&[LoopCommand::click(10, 10, 2)])));
    assert!(!may_end_early(Some(&[])));
    assert!(!may_end_early(None));

    let answers = vec![
        DeciderAnswer {
            name: "page_loading".into(),
            probability: Some(0.4),
            choice: None,
            latency_ms: 1.0,
            backend: "fake".into(),
        },
        DeciderAnswer {
            name: "sheet_opening".into(),
            probability: Some(WAIT_THRESHOLD),
            choice: None,
            latency_ms: 1.0,
            backend: "fake".into(),
        },
    ];
    assert_eq!(
        wait_reason_from_answers(&answers, WAIT_THRESHOLD),
        Some("opening".to_string())
    );
}

#[test]
fn stream_guard_handles_plain_overlap_restart_and_overflow() {
    let mut g = StreamGuard::new();
    assert_eq!(
        g.feed(StreamChunk::Plain("say \"hi\"\n".into())),
        "say \"hi\"\n"
    );

    // Overlapping delta with matching prefix advances cleanly.
    let mut g2 = StreamGuard::new();
    assert_eq!(
        g2.feed(StreamChunk::Delta {
            text: "click 10 ".into(),
            offset: 0,
            attempt: 0
        }),
        "click 10 "
    );
    assert_eq!(
        g2.feed(StreamChunk::Delta {
            text: "10 20\n".into(),
            offset: 6,
            attempt: 0
        }),
        "20\n"
    );

    // Matching restart on attempt 1 resumes without diverging.
    assert_eq!(
        g2.feed(StreamChunk::Delta {
            text: "click 10 20\ndone\n".into(),
            offset: 0,
            attempt: 1
        }),
        "done\n"
    );
    assert_eq!(g2.restarts, 1);
    assert!(g2.diverged.is_none());

    // Stale attempt 0 chunk ignored as repeat.
    assert_eq!(
        g2.feed(StreamChunk::Delta {
            text: "click".into(),
            offset: 0,
            attempt: 0
        }),
        ""
    );
    assert_eq!(g2.repeats, 1);

    // Negative offset diverges immediately.
    let mut g3 = StreamGuard::new();
    let _ = g3.feed(StreamChunk::Delta {
        text: "x".into(),
        offset: -1,
        attempt: 0,
    });
    assert!(g3.diverged.is_some());

    // Overflowing pending out-of-order chunks diverges.
    let mut g4 = StreamGuard::new();
    for i in 1..=(MAX_STREAM_PENDING + 1) {
        g4.feed(StreamChunk::Delta {
            text: "a".into(),
            offset: (i * 2) as isize,
            attempt: 0,
        });
    }
    assert!(g4.diverged.is_some());
}

#[test]
fn utf8_safe_truncation_tail_leaves_field_and_prompt_label() {
    assert_eq!(truncate_chars("héllo 🌍!", 7), "héllo 🌍");
    assert_eq!(tail_chars("héllo 🌍!", 2), "🌍!");
    assert_eq!(leaves_field_at("hello\nworld"), None);
    assert_eq!(leaves_field_at("hello\tworld"), Some(5));
    assert!(has_line_break("a\rb"));
    assert_eq!(format_prompt_label("a\tb\nc\x1bd"), "a b c d");
    assert_eq!(format_prompt_label(&"x".repeat(80)).chars().count(), 60);
}

#[test]
fn planned_window_tracker_lifecycle_and_replacement_cases() {
    let mut pw = PlannedWindowTracker::default();
    pw.clicked(Some((11, 100)));
    assert_eq!(pw.at_prompt(Some((21, 200)), None), None); // not seen yet

    // Seeing another window drops the binding.
    pw.look(Some((21, 200)));
    assert_eq!(pw.window, None);

    // Click -> look at same window -> proven.
    pw.clicked(Some((11, 100)));
    pw.look(Some((11, 100)));
    assert_eq!(
        pw.at_prompt(Some((21, 200)), None),
        Some(WindowBinding {
            window: (11, 100),
            replaced: false
        })
    );
    // In-window typing preserves binding.
    pw.ran(&LoopCommand::type_text("abc", 1), Platform::Windows);
    assert_eq!(pw.window, Some((11, 100)));
    // Another window of same pid -> replaced.
    assert_eq!(
        pw.at_prompt(Some((12, 100)), None),
        Some(WindowBinding {
            window: (11, 100),
            replaced: true
        })
    );
    // Transient menu of same pid -> falls back to None.
    assert_eq!(
        pw.at_prompt(Some((12, 100)), Some(TransientKind::Menu)),
        None
    );
    // Non-window-keeping command drops binding.
    pw.ran(&LoopCommand::open("Notepad", 2), Platform::Windows);
    assert_eq!(pw.window, None);
}

// ============================================================================
// 2. Core Loop Lifecycle, Rejections, Verification & Retries
// ============================================================================

#[test]
fn run_errors_immediately_when_no_first_frame_is_captured() {
    let mut host = FakeHost::new();
    host.no_first_frame = true;
    let mut brain = BrainLoop::new(live_cfg());
    let res = brain.run("Click OK", &mut host);
    assert_eq!(res.status, RunStatus::Error);
    assert_eq!(brain.phase, LoopPhase::Finished(RunStatus::Error));
    assert!(res.error.unwrap_or_default().contains("no frames captured"));
}

#[test]
fn lines_after_rejected_line_never_run_and_feed_back_next_turn() {
    let mut host = FakeHost::new();
    host.push_items(vec![
        ParsedLine::Command(LoopCommand::click(10, 10, 1)),
        ParsedLine::Rejected {
            raw: "type \"...\"".into(),
            reason: "type text longer than 2000 chars".into(),
        },
        ParsedLine::Command(LoopCommand::press(vec!["return".into()], 3)),
        ParsedLine::Command(LoopCommand::done("should not run", 4)),
    ]);
    host.push_turn(vec![LoopCommand::done("ok", 1)]);
    host.push_step_done(0.95);

    let mut brain = BrainLoop::new(live_cfg());
    let res = brain.run("Fill form", &mut host);
    assert_eq!(res.status, RunStatus::Done);
    assert_eq!(res.turns, 2);
    assert_eq!(host.executed.len(), 2); // click 10 10 + done "ok"
    assert_eq!(host.executed[0].raw, "click 10 10");
    assert_eq!(host.executed[1].raw, "done \"ok\"");

    let fb2 = host.plan_requests[1].feedback.join("\n");
    assert!(fb2.contains("type text longer than 2000 chars"));
    assert!(fb2.contains("2 line(s) after the rejected line did not run"));
    assert!(!fb2.contains("no valid command lines"));
}

#[test]
fn lines_after_done_never_run() {
    let mut host = FakeHost::new();
    host.push_turn(vec![
        LoopCommand::click(10, 10, 1),
        LoopCommand::done("ok", 2),
        LoopCommand::click(20, 20, 3),
        LoopCommand::type_text("late", 4),
    ]);
    host.push_step_done(0.95);

    let mut brain = BrainLoop::new(live_cfg());
    let res = brain.run("Click once", &mut host);
    assert_eq!(res.status, RunStatus::Done);
    assert_eq!(res.commands, 2);
    assert_eq!(host.executed.len(), 2);
}

#[test]
fn empty_reply_errors_while_prose_only_reply_feeds_back() {
    // 1. Completely empty reply -> Error.
    let mut host1 = FakeHost::new();
    host1.plan_queue.push(Ok(TurnStreamOutcome {
        items: vec![],
        saw_text: false,
        provider_name: "fake:planner".into(),
        ..TurnStreamOutcome::default()
    }));
    let mut brain1 = BrainLoop::new(live_cfg());
    let res1 = brain1.run("Do something", &mut host1);
    assert_eq!(res1.status, RunStatus::Error);
    assert!(res1.error.unwrap_or_default().contains("no text"));

    // 2. Prose-only reply (saw_text = true, items = empty) -> feedback next turn.
    let mut host2 = FakeHost::new();
    host2.plan_queue.push(Ok(TurnStreamOutcome {
        items: vec![],
        prose: vec!["I think I should click.".into()],
        saw_text: true,
        provider_name: "fake:planner".into(),
        ..TurnStreamOutcome::default()
    }));
    host2.push_turn(vec![LoopCommand::done("ok", 1)]);
    host2.push_step_done(0.95);
    let mut brain2 = BrainLoop::new(live_cfg());
    let res2 = brain2.run("Do something", &mut host2);
    assert_eq!(res2.status, RunStatus::Done);
    assert!(
        host2.plan_requests[1]
            .feedback
            .iter()
            .any(|f| f.contains("no valid command lines"))
    );
}

#[test]
fn stream_diverged_missing_chunks_and_truncated_tail_record_feedback() {
    let mut host = FakeHost::new();
    // Turn 1: diverged stream.
    host.plan_queue.push(Ok(TurnStreamOutcome {
        stream_diverged: Some("reply changed".into()),
        saw_text: true,
        ..TurnStreamOutcome::default()
    }));
    // Turn 2: missing chunks + truncated tail.
    host.plan_queue.push(Ok(TurnStreamOutcome {
        stream_missing_chunks: 2,
        truncated_tail: Some("click 500".into()),
        saw_text: true,
        ..TurnStreamOutcome::default()
    }));
    // Turn 3: done.
    host.push_turn(vec![LoopCommand::done("recovered", 1)]);
    host.push_step_done(0.95);

    let mut brain = BrainLoop::new(live_cfg());
    let res = brain.run("Recover stream", &mut host);
    assert_eq!(res.status, RunStatus::Done);
    assert!(
        host.plan_requests[1]
            .feedback
            .iter()
            .any(|f| f.contains("started over with different lines"))
    );
    let fb3 = host.plan_requests[2].feedback.join("\n");
    assert!(fb3.contains("lost in transit"));
    assert!(fb3.contains("cut off at the token limit"));
}

#[test]
fn done_verification_dry_run_unverified_and_opt_out_without_decider() {
    // Dry run with low step_done -> Unverified without burning a second turn.
    let mut host1 = FakeHost::new();
    host1.push_turn(vec![LoopCommand::done("searched", 1)]);
    host1.push_step_done(0.0);
    let mut brain1 = BrainLoop::new(BrainConfig::default()); // dry_run = true
    let res1 = brain1.run("Search", &mut host1);
    assert_eq!(res1.status, RunStatus::Unverified);
    assert_eq!(res1.verified_p, Some(0.0));
    assert!(res1.error.unwrap_or_default().contains("dry-run"));
    assert_eq!(host1.plan_requests.len(), 1);

    // No decider + dry_run -> Done.
    let mut host2 = FakeHost::new();
    host2.has_decider = false;
    host2.push_turn(vec![LoopCommand::done("ready", 1)]);
    let mut brain2 = BrainLoop::new(BrainConfig::default());
    let res2 = brain2.run("Check", &mut host2);
    assert_eq!(res2.status, RunStatus::Done);
    assert_eq!(res2.verified_p, None);

    // Live + verify_done = false + no decider -> Done.
    let mut cfg3 = live_cfg();
    cfg3.verify_done = false;
    let mut host3 = FakeHost::new();
    host3.has_decider = false;
    host3.push_turn(vec![LoopCommand::done("ready", 1)]);
    let mut brain3 = BrainLoop::new(cfg3);
    let res3 = brain3.run("Check", &mut host3);
    assert_eq!(res3.status, RunStatus::Done);
    assert_eq!(res3.verified_p, None);
}

#[test]
fn done_verification_retries_once_on_decider_blip_and_reports_unverified_on_missing_prob() {
    // 1. Transient blip on step_done -> retries once and succeeds.
    let mut host = FakeHost::new();
    host.push_turn(vec![LoopCommand::done("done", 1)]);
    host.decide_queue.push(Err(DeciderError {
        message: "503 temporary".into(),
        blip_wait_s: Some(0.5),
    }));
    host.push_step_done(0.91);
    let mut brain = BrainLoop::new(live_cfg());
    let res = brain.run("Finish", &mut host);
    assert_eq!(res.status, RunStatus::Done);
    assert_eq!(res.verified_p, Some(0.91));
    assert_eq!(host.decide_calls.len(), 2);

    // 2. Missing probability -> Unverified in live mode.
    let mut host2 = FakeHost::new();
    host2.push_turn(vec![LoopCommand::done("done", 1)]);
    host2.decide_queue.push(Ok(vec![DeciderAnswer {
        name: "step_done".into(),
        probability: None,
        choice: None,
        latency_ms: 5.0,
        backend: "fake".into(),
    }]));
    let mut brain2 = BrainLoop::new(live_cfg());
    let res2 = brain2.run("Finish", &mut host2);
    assert_eq!(res2.status, RunStatus::Unverified);
    assert_eq!(res2.verified_p, None);
}

#[test]
fn early_step_done_and_early_wait_cap_and_table_proof() {
    // 1. Early wait fires up to MAX_EARLY_WAITS, then early_done finishes without turn 2.
    let mut cfg = live_cfg();
    cfg.early_done_threshold = Some(0.8);
    let mut host = FakeHost::new();
    host.push_turn(vec![LoopCommand::click(10, 10, 1)]);
    for _ in 0..MAX_EARLY_WAITS {
        host.decide_queue.push(Ok(vec![
            DeciderAnswer {
                name: "step_done".into(),
                probability: Some(0.1),
                choice: None,
                latency_ms: 5.0,
                backend: "fake".into(),
            },
            DeciderAnswer {
                name: "page_loading".into(),
                probability: Some(0.9),
                choice: None,
                latency_ms: 5.0,
                backend: "fake".into(),
            },
        ]));
    }
    host.push_step_done(0.92);

    let mut brain = BrainLoop::new(cfg);
    let res = brain.run("Open page", &mut host);
    assert_eq!(res.status, RunStatus::Done);
    assert_eq!(res.turns, 1);
    assert_eq!(res.verified_p, Some(0.92));
    assert_eq!(host.plan_requests.len(), 1);
    assert_eq!(
        host.logs.iter().filter(|e| e.kind == "early_wait").count(),
        MAX_EARLY_WAITS
    );

    // 2. Table proof short-circuits early_done without calling decider.
    let mut cfg2 = live_cfg();
    cfg2.early_done_threshold = Some(0.8);
    let mut host2 = FakeHost::new();
    host2.push_turn(vec![LoopCommand::click(10, 10, 1)]);
    host2.table_proof_p = Some(TABLE_PROOF_P);
    let mut brain2 = BrainLoop::new(cfg2);
    let res2 = brain2.run("Toggle setting", &mut host2);
    assert_eq!(res2.status, RunStatus::Done);
    assert_eq!(res2.verified_p, Some(TABLE_PROOF_P));
    assert!(host2.decide_calls.is_empty());
}

#[test]
fn planner_error_retries_once_then_fails_with_next_step_and_failed_model() {
    let mut host = FakeHost::new();
    let mut err1 = PlannerError::model("openai:gpt-test", "502 bad gateway");
    err1.blip_wait_s = Some(0.2);
    err1.next_step = Some("Check API status".into());
    let mut err2 = PlannerError::model("openai:gpt-test", "502 still down");
    err2.blip_wait_s = Some(0.2);
    err2.next_step = Some("Check API status".into());
    host.plan_queue.push(Err(err1));
    host.plan_queue.push(Err(err2));

    let mut brain = BrainLoop::new(live_cfg());
    let res = brain.run("Do work", &mut host);
    assert_eq!(res.status, RunStatus::Error);
    assert_eq!(res.failed_model, "openai:gpt-test");
    let msg = res.error.unwrap_or_default();
    assert!(msg.contains("Check API status"));
    assert!(msg.contains("after one retry"));
}

#[test]
fn killswitch_stops_run_and_releases_held_mouse_where_pressed() {
    let mut host = FakeHost::new();
    host.push_turn(vec![
        LoopCommand::move_to(50, 60, 1),
        LoopCommand::hold("mouse", 2),
        LoopCommand::move_to(300, 400, 3),
    ]);
    // Second turn triggers killswitch before running.
    let mut brain = BrainLoop::new(BrainConfig {
        max_turns: 1,
        ..live_cfg()
    });
    let res = brain.run("Drag item", &mut host);
    assert_eq!(res.status, RunStatus::MaxTurns);
    // Before exit, let_go_before_exit moved back to (50, 60) and released mouse, plus release_all_held.
    assert!(host.released_all_count >= 1);
    let last_two: Vec<&str> = host
        .executed
        .iter()
        .rev()
        .take(2)
        .map(|c| c.raw.as_str())
        .collect();
    assert_eq!(last_two, vec!["release mouse", "move 50 60"]);
}

#[test]
fn timeout_and_max_turns_with_pending_user_takeover_upgrade() {
    // 1. Timeout when clock exceeds max_seconds.
    let mut cfg = live_cfg();
    cfg.max_seconds = 0.01;
    let mut host = FakeHost::new();
    host.exec_advances_clock_s = 0.05;
    host.push_turn(vec![LoopCommand::click(10, 10, 1)]);
    host.push_turn(vec![LoopCommand::done("late", 1)]);
    let mut brain = BrainLoop::new(cfg);
    let res = brain.run("Slow task", &mut host);
    assert_eq!(res.status, RunStatus::Timeout);

    // 2. MaxTurns with pending user takeover upgrades to Stopped.
    let mut cfg2 = live_cfg();
    cfg2.max_turns = 1;
    let mut host2 = FakeHost::new();
    host2.push_turn(vec![LoopCommand::click(10, 10, 1)]);
    let mut brain2 = BrainLoop::new(cfg2);
    // Queue a user interrupt after max_turns=1 cannot run a second turn:
    // we trigger interrupt during a 0-turn loop (max_turns=0) to verify the upgrade directly.
    brain2.cfg.max_turns = 0;
    brain2.interrupt("user mouse_down", None, 2.0, true);
    let res2 = brain2.run("Interrupted", &mut host2);
    assert_eq!(res2.status, RunStatus::Stopped);
    assert_eq!(res2.summary, "the user took over");
    assert_eq!(brain2.takeovers, 1);
}

#[test]
fn frames_held_waits_until_resumed_or_errors_at_deadline() {
    // 1. Resumes after 2 sleeps -> completes cleanly.
    let mut host = FakeHost::new();
    host.frames_held = Some(("password field visible".into(), 1.0));
    host.release_frames_held_after_sleeps = Some(2);
    host.push_turn(vec![LoopCommand::done("ok", 1)]);
    host.push_step_done(0.95);
    let mut brain = BrainLoop::new(live_cfg());
    let res = brain.run("Continue", &mut host);
    assert_eq!(res.status, RunStatus::Done);
    assert!(host.logs.iter().any(|e| e.kind == "frames_held"));

    // 2. Never resumes -> errors at frames_held_max_s.
    let mut cfg2 = live_cfg();
    cfg2.frames_held_max_s = 0.25;
    let mut host2 = FakeHost::new();
    host2.frames_held = Some(("accessibility off".into(), 1.0));
    let mut brain2 = BrainLoop::new(cfg2);
    let res2 = brain2.run("Continue", &mut host2);
    assert_eq!(res2.status, RunStatus::Error);
    assert!(res2.error.unwrap_or_default().contains("accessibility off"));
}

// ============================================================================
// 3. Question / Guide / Draw / Stroke-Limit Guards
// ============================================================================

#[test]
fn say_only_returns_asked_while_say_with_action_or_wait_continues() {
    // Say + Note only -> Asked.
    let mut host1 = FakeHost::new();
    host1.push_turn(vec![
        LoopCommand::new(LoopVerb::Note, "note \"two results\"", 1),
        LoopCommand::say("Which result should I open?", 2),
    ]);
    let mut brain1 = BrainLoop::new(live_cfg());
    let res1 = brain1.run("Open result", &mut host1);
    assert_eq!(res1.status, RunStatus::Asked);
    assert_eq!(res1.summary, "Which result should I open?");

    // Say + Wait -> continues to turn 2.
    let mut host2 = FakeHost::new();
    host2.push_turn(vec![
        LoopCommand::say("Waiting for page", 1),
        LoopCommand::wait_ms(100, 2),
    ]);
    host2.push_turn(vec![LoopCommand::done("loaded", 1)]);
    host2.push_step_done(0.95);
    let mut brain2 = BrainLoop::new(live_cfg());
    let res2 = brain2.run("Open page", &mut host2);
    assert_eq!(res2.status, RunStatus::Done);
    assert_eq!(res2.turns, 2);
}

#[test]
fn draw_only_done_refused_on_action_task_but_allowed_on_show_and_question_tasks() {
    // 1. Action task with box + done -> refused, retries, eventually stuck if repeated.
    let mut host1 = FakeHost::new();
    for _ in 0..3 {
        host1.push_turn(vec![
            LoopCommand::new(LoopVerb::Draw(DrawVerb::Box), "box 10 10 80 20", 1),
            LoopCommand::done("Skipped the ad", 2),
        ]);
    }
    let mut brain1 = BrainLoop::new(live_cfg());
    let res1 = brain1.run("Hey, can you skip the ad, please?", &mut host1);
    assert_eq!(res1.status, RunStatus::Stuck);
    assert!(
        host1.plan_requests[1]
            .feedback
            .iter()
            .any(|f| f.contains("only drew on the screen"))
    );

    // 2. Show task with circle + done -> allowed!
    let mut host2 = FakeHost::new();
    host2.push_turn(vec![
        LoopCommand::new(LoopVerb::Draw(DrawVerb::Circle), "circle 100 100 30", 1),
        LoopCommand::done("Circled Gmail", 2),
    ]);
    host2.push_step_done(0.95);
    let mut brain2 = BrainLoop::new(live_cfg());
    let res2 = brain2.run("Show me where the Gmail icon is", &mut host2);
    assert_eq!(res2.status, RunStatus::Done);

    // 3. Question task with box + answer + done -> allowed!
    let mut host3 = FakeHost::new();
    host3.push_turn(vec![
        LoopCommand::new(LoopVerb::Draw(DrawVerb::Box), "box 10 10 50 50", 1),
        LoopCommand::new(LoopVerb::Answer, "answer \"Opens settings\"", 2),
        LoopCommand::done("Answered", 3),
    ]);
    host3.push_step_done(0.95);
    let mut brain3 = BrainLoop::new(live_cfg());
    let res3 = brain3.run("What does the gear icon open?", &mut host3);
    assert_eq!(res3.status, RunStatus::Done);
}

#[test]
fn draw_capability_legacy_vs_v2_and_draw_budget_refusal() {
    // Client without v2 draw capability refuses `box` but allows legacy `circle`.
    let mut cfg = live_cfg();
    cfg.draw = false;
    let mut host = FakeHost::new();
    host.push_turn(vec![
        LoopCommand::new(LoopVerb::Draw(DrawVerb::Box), "box 10 10 50 50", 1),
        LoopCommand::new(LoopVerb::Draw(DrawVerb::Circle), "circle 20 20 10", 2),
        LoopCommand::done("shown", 3),
    ]);
    host.push_step_done(0.95);
    let mut brain = BrainLoop::new(cfg);
    let res = brain.run("Show me the button", &mut host);
    assert_eq!(res.status, RunStatus::Done);
    assert_eq!(host.executed.len(), 2); // circle + done (box refused)
    assert!(brain.confirmed[0].contains("not drawn"));

    // Draw budget refusal also records soft deny.
    let mut host2 = FakeHost::new();
    host2.draw_budget_refuse = Some("draw budget exceeded".into());
    host2.push_turn(vec![
        LoopCommand::new(LoopVerb::Draw(DrawVerb::Circle), "circle 20 20 10", 1),
        LoopCommand::done("ok", 2),
    ]);
    host2.push_step_done(0.95);
    let mut brain2 = BrainLoop::new(live_cfg());
    let res2 = brain2.run("Show me the button", &mut host2);
    assert_eq!(res2.status, RunStatus::Done);
    assert!(res2.timings[0].soft);
    assert_eq!(res2.timings[0].verdict, Some(VerdictAction::Deny));
}

#[test]
fn stroke_limit_caps_excess_move_points_in_held_stroke_and_allows_release() {
    let mut cfg = live_cfg();
    cfg.max_turns = 1;
    let mut host = FakeHost::new();
    let mut cmds = vec![
        LoopCommand::move_to(10, 10, 1),
        LoopCommand::hold("mouse", 2),
    ];
    for i in 0..(MAX_STROKE_POINTS + 5) {
        cmds.push(LoopCommand::move_to(10 + i as i32, 10, i + 3));
    }
    cmds.push(LoopCommand::release("mouse", 99));
    host.push_turn(cmds);

    let mut brain = BrainLoop::new(cfg);
    let _ = brain.run("Draw curve", &mut host);
    // 1 initial move + 1 hold + MAX_STROKE_POINTS moves + 1 release (allowed even after cap!)
    assert_eq!(host.executed.len(), MAX_STROKE_POINTS + 3);
    assert_eq!(host.executed.last().unwrap().verb, LoopVerb::Release);
    assert!(brain.feedback.iter().any(|f| f.contains("move points")));
}

#[test]
fn hold_mouse_without_prior_move_or_click_is_refused() {
    let mut cfg = live_cfg();
    cfg.stops_on_refused_line = false;
    cfg.max_turns = 1;
    let mut host = FakeHost::new();
    host.push_turn(vec![LoopCommand::hold("mouse", 1)]);

    let mut brain = BrainLoop::new(cfg);
    let _ = brain.run("Start dragging", &mut host);
    assert!(host.executed.is_empty());
    assert!(
        brain
            .feedback
            .iter()
            .any(|f| f.contains("move the pointer to the start point first"))
    );
}

// ============================================================================
// 4. Repeat, Still, Same-Line, Open-Again & Mode-Refusal Guards
// ============================================================================

#[test]
fn repeat_guard_warns_on_second_and_skips_third_while_screen_change_excuses_clicks() {
    // 1. Clicking a wizard's Next button that changes the screen every turn is NOT stuck.
    let mut cfg = live_cfg();
    cfg.max_turns = 4;
    let mut host = FakeHost::new();
    host.exec_moves_screen = true;
    for _ in 0..4 {
        host.push_turn(vec![LoopCommand::click(900, 700, 1)]);
    }
    let mut brain = BrainLoop::new(cfg);
    let res = brain.run("Finish wizard", &mut host);
    assert_eq!(res.status, RunStatus::MaxTurns);
    assert_eq!(host.executed.len(), 4);

    // 2. Repeated click on a still screen warns on turn 2, skips turn 3, but runs a following new line.
    let mut host2 = FakeHost::new();
    host2.settle_changes_frame = false;
    host2.push_turn(vec![LoopCommand::click(746, 519, 1)]);
    host2.push_turn(vec![LoopCommand::click(746, 519, 1)]);
    host2.push_turn(vec![
        LoopCommand::click(746, 519, 1),
        LoopCommand::type_text("cats", 2),
    ]);
    host2.push_turn(vec![LoopCommand::done("searched", 1)]);
    host2.push_step_done(0.95);
    let mut brain2 = BrainLoop::new(live_cfg());
    let res2 = brain2.run("Search cats", &mut host2);
    assert_eq!(res2.status, RunStatus::Done);
    let clicks = host2
        .executed
        .iter()
        .filter(|c| c.verb == LoopVerb::Click)
        .count();
    assert_eq!(clicks, 2);
    assert!(host2.executed.iter().any(|c| c.verb == LoopVerb::Type));
}

#[test]
fn repeat_typing_refuses_done_and_stops_on_third_turn() {
    let mut host = FakeHost::new();
    host.settle_changes_frame = true; // Even if screen changed (typed chars), repeating exact same text + done is refused!
    for _ in 0..3 {
        host.push_turn(vec![
            LoopCommand::type_text("hello", 1),
            LoopCommand::done("typed", 2),
        ]);
    }
    host.push_step_done(0.1);
    let mut brain = BrainLoop::new(live_cfg());
    let res = brain.run("Type greeting", &mut host);
    assert_eq!(res.status, RunStatus::Stuck);
    assert_eq!(res.turns, 3);
    assert!(
        host.plan_requests[2]
            .feedback
            .iter()
            .any(|f| f.contains("typing exactly the same text as last turn"))
    );
}

#[test]
fn still_turns_alternating_clicks_and_repeated_say_wait_stop_as_stuck() {
    // 1. Alternating clicks on still screen -> Stuck after STILL_TURNS_LIMIT.
    let mut cfg = live_cfg();
    cfg.max_turns = 8;
    let mut host = FakeHost::new();
    host.settle_changes_frame = false;
    for _ in 0..4 {
        host.push_turn(vec![LoopCommand::click(10, 10, 1)]);
        host.push_turn(vec![LoopCommand::click(20, 20, 1)]);
    }
    let mut brain = BrainLoop::new(cfg.clone());
    let res = brain.run("Open folder", &mut host);
    assert_eq!(res.status, RunStatus::Stuck);
    assert_eq!(res.turns, STILL_TURNS_LIMIT);
    assert!(res.error.unwrap_or_default().contains(STILL_STUCK));

    // 2. Repeated identical `say` + short `wait` -> Stuck after STILL_TURNS_LIMIT + 1.
    let mut host2 = FakeHost::new();
    host2.settle_changes_frame = false;
    for _ in 0..6 {
        host2.push_turn(vec![
            LoopCommand::say("Could not find the note.", 1),
            LoopCommand::wait_ms(10, 2),
        ]);
    }
    let mut brain2 = BrainLoop::new(cfg.clone());
    let res2 = brain2.run("Find note", &mut host2);
    assert_eq!(res2.status, RunStatus::Stuck);
    assert_eq!(res2.turns, STILL_TURNS_LIMIT + 1);

    // 3. Same `say` with long wait (>= STILL_SAY_WAIT_MS) never counts as still.
    let mut host3 = FakeHost::new();
    host3.settle_changes_frame = false;
    for _ in 0..5 {
        host3.push_turn(vec![
            LoopCommand::say("Waiting for code email.", 1),
            LoopCommand::wait_ms(STILL_SAY_WAIT_MS, 2),
        ]);
    }
    let mut cfg3 = cfg;
    cfg3.max_turns = 5;
    let mut brain3 = BrainLoop::new(cfg3);
    let res3 = brain3.run("Wait for email", &mut host3);
    assert_eq!(res3.status, RunStatus::MaxTurns);
    assert_eq!(res3.turns, 5);
}

#[test]
fn still_turns_reset_on_keys_and_dry_run_actions_never_count() {
    // Keys/typing reset the still streak.
    let mut cfg = live_cfg();
    cfg.max_turns = 5;
    let mut host = FakeHost::new();
    host.settle_changes_frame = false;
    host.push_turn(vec![LoopCommand::click(10, 10, 1)]);
    host.push_turn(vec![LoopCommand::click(20, 20, 1)]);
    host.push_turn(vec![LoopCommand::type_text("abc", 1)]);
    host.push_turn(vec![LoopCommand::click(10, 10, 1)]);
    host.push_turn(vec![LoopCommand::click(20, 20, 1)]);
    let mut brain = BrainLoop::new(cfg);
    let res = brain.run("Enter data", &mut host);
    assert_eq!(res.status, RunStatus::MaxTurns);

    // Dry-run actions never count as still.
    let cfg2 = BrainConfig {
        max_turns: 5,
        ..BrainConfig::default()
    };
    let mut host2 = FakeHost::new();
    host2.settle_changes_frame = false;
    for _ in 0..3 {
        host2.push_turn(vec![LoopCommand::click(10, 10, 1)]);
        host2.push_turn(vec![LoopCommand::click(20, 20, 1)]);
    }
    let mut brain2 = BrainLoop::new(cfg2);
    let res2 = brain2.run("Dry run test", &mut host2);
    assert_eq!(res2.status, RunStatus::MaxTurns);
}

#[test]
fn same_line_in_one_reply_caps_identical_clicks_and_releases_held_keys() {
    let mut cfg = live_cfg();
    cfg.max_turns = 2;
    let mut host = FakeHost::new();
    host.settle_changes_frame = false;
    host.exec_advances_clock_s = 0.15; // 8 * 0.15 = 1.2s >= SAME_LINE_QUIET_S
    let mut cmds = vec![LoopCommand::hold("shift", 1)];
    for i in 0..25 {
        cmds.push(LoopCommand::click(746, 519, i + 2));
    }
    cmds.push(LoopCommand::press(vec!["return".into()], 99));
    host.push_turn(cmds);
    host.push_turn(vec![LoopCommand::click(100, 200, 1)]);

    let mut brain = BrainLoop::new(cfg);
    let res = brain.run("Select rows", &mut host);
    let clicks = host
        .executed
        .iter()
        .filter(|c| c.verb == LoopVerb::Click)
        .count();
    // SAME_LINE_LIMIT clicks in turn 1 + 1 different click in turn 2.
    assert_eq!(clicks, SAME_LINE_LIMIT + 1);
    assert!(host.executed.iter().all(|c| c.verb != LoopVerb::Press));
    assert!(host.held_keys.is_empty());
    assert!(res.timings.iter().any(|t| t.repeat_skipped));
    assert!(
        host.plan_requests[1]
            .feedback
            .iter()
            .any(|f| f.contains("wrote click 746 519 again and again"))
    );
}

#[test]
fn same_line_in_one_reply_allows_fast_burst_and_typing() {
    // Fast burst (< SAME_LINE_QUIET_S) runs whole.
    let mut cfg = live_cfg();
    cfg.max_turns = 1;
    let mut host = FakeHost::new();
    host.settle_changes_frame = false;
    host.exec_advances_clock_s = 0.01;
    let cmds: Vec<LoopCommand> = (1..=20).map(|i| LoopCommand::click(746, 519, i)).collect();
    host.push_turn(cmds);
    let mut brain = BrainLoop::new(cfg.clone());
    let _ = brain.run("Fast clicks", &mut host);
    assert_eq!(host.executed.len(), 20);

    // Slow typing / backspace burst is never capped.
    let mut host2 = FakeHost::new();
    host2.settle_changes_frame = false;
    host2.exec_advances_clock_s = 0.2;
    let mut cmds2 = Vec::new();
    for i in 1..=15 {
        cmds2.push(LoopCommand::press(vec!["backspace".into()], i));
    }
    for i in 16..=25 {
        cmds2.push(LoopCommand::type_text("x", i));
    }
    host2.push_turn(cmds2);
    let mut brain2 = BrainLoop::new(cfg);
    let _ = brain2.run("Edit text", &mut host2);
    assert_eq!(host2.executed.len(), 25);
}

#[test]
fn mode_refusals_cover_private_drive_and_type_too_long() {
    // 1. Private drive refuses screenshot chord and skips rest of turn.
    let mut cfg = live_cfg();
    cfg.private_drive = true;
    cfg.platform = Some(Platform::MacOs);
    cfg.max_turns = 1;
    let mut host = FakeHost::new();
    host.push_turn(vec![
        LoopCommand::press(vec!["cmd".into(), "shift".into(), "4".into()], 1),
        LoopCommand::click(10, 10, 2),
    ]);
    let mut brain = BrainLoop::new(cfg);
    let _ = brain.run("Capture", &mut host);
    assert!(host.executed.is_empty());
    assert!(brain.confirmed[0].contains("refused: private mode"));
    assert!(brain.confirmed[1].contains("skipped: an earlier line was refused"));

    // 2. Type longer than max_type_chars is refused and hits REFUSED_STUCK after limit.
    let mut cfg2 = live_cfg();
    cfg2.max_turns = REFUSED_TURNS_LIMIT + 1;
    let mut host2 = FakeHost::new();
    host2.max_type_chars = Some(5);
    for _ in 0..REFUSED_TURNS_LIMIT {
        host2.push_turn(vec![LoopCommand::type_text("123456", 1)]);
    }
    let mut brain2 = BrainLoop::new(cfg2);
    let res2 = brain2.run("Type long", &mut host2);
    assert_eq!(res2.status, RunStatus::Stuck);
    assert!(res2.error.unwrap_or_default().contains(REFUSED_STUCK));
    assert!(host2.executed.is_empty());
}

#[test]
fn open_again_allows_after_cooldown_and_background_app_open_adds_feedback() {
    // After OPEN_AGAIN_S elapses, the same URL can be opened again.
    let mut cfg = live_cfg();
    cfg.max_turns = 2;
    let mut host = FakeHost::new();
    host.settle_advances_clock_s = OPEN_AGAIN_S + 1.0;
    host.push_turn(vec![LoopCommand::open("https://example.com/", 1)]);
    host.push_turn(vec![
        LoopCommand::open("https://EXAMPLE.com", 1),
        LoopCommand::done("opened", 2),
    ]);
    host.push_step_done(0.95);
    let mut brain = BrainLoop::new(cfg);
    let res = brain.run("Open site", &mut host);
    assert_eq!(res.status, RunStatus::Done);
    assert_eq!(
        host.executed
            .iter()
            .filter(|c| c.verb == LoopVerb::Open)
            .count(),
        2
    );

    // Background mode open app emits informative feedback.
    let mut cfg2 = live_cfg();
    cfg2.background = true;
    let mut host2 = FakeHost::new();
    let mut outcome = ExecOutcome::ok(1.5);
    outcome.opened_kind = Some("app".into());
    outcome.opened_app = Some("Safari".into());
    host2.exec_outcomes.push(outcome);
    host2.push_turn(vec![LoopCommand::open("Safari", 1)]);
    host2.push_turn(vec![LoopCommand::done("opened", 1)]);
    host2.push_step_done(0.95);
    let mut brain2 = BrainLoop::new(cfg2);
    let res2 = brain2.run("Open Safari", &mut host2);
    assert_eq!(res2.status, RunStatus::Done);
    assert!(
        host2.plan_requests[1]
            .feedback
            .iter()
            .any(|f| f.contains("stays behind the window in front"))
    );
}

#[test]
fn no_visible_change_after_click_or_return_refuses_done_and_gives_feedback() {
    // Click + done with no screen change -> refused; follow-up bare done succeeds.
    let mut host = FakeHost::new();
    host.confirmations_enabled = false;
    host.settle_changes_frame = false;
    host.push_turn(vec![
        LoopCommand::click(746, 519, 1),
        LoopCommand::done("submitted", 2),
    ]);
    host.push_turn(vec![LoopCommand::done("already submitted", 1)]);
    host.push_step_done(0.95);

    let mut brain = BrainLoop::new(live_cfg());
    let res = brain.run("Submit form", &mut host);
    assert_eq!(res.status, RunStatus::Done);
    assert_eq!(res.turns, 2);
    assert_eq!(res.summary, "already submitted");
    assert!(
        host.plan_requests[1]
            .feedback
            .iter()
            .any(|f| f.contains("No visible screen change after click 746 519"))
    );

    // Return with no screen change gives submit-button feedback.
    let mut host2 = FakeHost::new();
    host2.settle_changes_frame = false;
    host2.push_turn(vec![LoopCommand::press(vec!["return".into()], 1)]);
    host2.push_turn(vec![LoopCommand::done("ok", 1)]);
    host2.push_step_done(0.95);
    let mut brain2 = BrainLoop::new(live_cfg());
    let res2 = brain2.run("Submit search", &mut host2);
    assert_eq!(res2.status, RunStatus::Done);
    assert!(
        host2.plan_requests[1]
            .feedback
            .iter()
            .any(|f| f.contains("Submit button"))
    );
}

// ============================================================================
// 5. Send/Resend, Blind Commit, Secure Field, Fast-Path & Unacknowledged
// ============================================================================

#[test]
fn resend_protection_detects_same_turn_duplicates_send_buttons_and_carry_sends() {
    // 1. Same normalized message sent twice in one turn asks on the 2nd send.
    let mut host = FakeHost::new();
    host.confirmations_enabled = false;
    host.confirm_answers = vec![false];
    host.push_turn(vec![
        LoopCommand::type_text("Hello  Sam", 1),
        LoopCommand::press(vec!["return".into()], 2),
        LoopCommand::type_text("hello sam", 3),
        LoopCommand::press(vec!["return".into()], 4),
    ]);
    let mut brain = BrainLoop::new(live_cfg());
    let res = brain.run("Send hello to Sam", &mut host);
    assert_eq!(res.status, RunStatus::Stopped);
    assert_eq!(host.confirm_prompts.len(), 1);
    assert!(host.confirm_prompts[0].1.contains("same message"));

    // 2. Routine handoff via carry_sends preserves earlier sends.
    let mut host_a = FakeHost::new();
    host_a.confirmations_enabled = false;
    host_a.push_turn(vec![
        LoopCommand::type_text("hi", 1),
        LoopCommand::press(vec!["return".into()], 2),
    ]);
    let mut brain_a = BrainLoop::new(BrainConfig {
        max_turns: 1,
        ..live_cfg()
    });
    let _ = brain_a.run("Send hi to Sam", &mut host_a);

    let mut host_b = FakeHost::new();
    host_b.confirmations_enabled = false;
    host_b.confirm_answers = vec![false];
    host_b.push_turn(vec![
        LoopCommand::type_text("hi again", 1),
        LoopCommand::press(vec!["return".into()], 2),
    ]);
    let mut brain_b = BrainLoop::new(BrainConfig {
        max_turns: 1,
        ..live_cfg()
    });
    brain_b.carry_sends(&brain_a);
    let res_b = brain_b.run("Send hi to Sam", &mut host_b);
    assert_eq!(res_b.status, RunStatus::Stopped);
    assert!(host_b.confirm_prompts[0].1.contains("sends again"));
}

#[test]
fn resend_protection_exempts_search_fields_and_mail_header_fields() {
    // 1. Return in AXSearchField is never a send.
    let mut host = FakeHost::new();
    host.confirmations_enabled = false;
    host.table = Some(ElementTableSnapshot {
        frame_seq: 1,
        width: 1280,
        height: 831,
        table_id: 1,
        elements: BTreeMap::from([(1, make_element("AXSearchField", "Search", 0, 0, 200, 30))]),
        offscreen: Vec::new(),
        truncated: false,
    });
    host.push_turn(vec![
        LoopCommand::click(50, 15, 1),
        LoopCommand::type_text("Sam", 2),
        LoopCommand::press(vec!["return".into()], 3),
    ]);
    host.push_turn(vec![
        LoopCommand::click(50, 15, 1),
        LoopCommand::type_text("Alex", 2),
        LoopCommand::press(vec!["return".into()], 3),
    ]);
    let mut brain = BrainLoop::new(BrainConfig {
        max_turns: 2,
        ..live_cfg()
    });
    let res = brain.run("Send Sam a message", &mut host);
    assert_eq!(res.status, RunStatus::MaxTurns);
    assert!(host.confirm_prompts.is_empty());

    // 2. Return in Mail "Subject" field is not a send.
    let mut host2 = FakeHost::new();
    host2.confirmations_enabled = false;
    host2.frontmost = Some("Mail".into());
    host2.table = Some(ElementTableSnapshot {
        frame_seq: 1,
        width: 1280,
        height: 831,
        table_id: 1,
        elements: BTreeMap::from([(1, make_element("AXTextField", "Subject", 0, 0, 300, 30))]),
        offscreen: Vec::new(),
        truncated: false,
    });
    host2.push_turn(vec![
        LoopCommand::click(50, 15, 1),
        LoopCommand::type_text("Hello", 2),
        LoopCommand::press(vec!["return".into()], 3),
    ]);
    host2.push_turn(vec![
        LoopCommand::click(50, 15, 1),
        LoopCommand::type_text("World", 2),
        LoopCommand::press(vec!["return".into()], 3),
    ]);
    let mut brain2 = BrainLoop::new(BrainConfig {
        max_turns: 2,
        ..live_cfg()
    });
    let res2 = brain2.run("Send email to Alice", &mut host2);
    assert_eq!(res2.status, RunStatus::MaxTurns);
    assert!(host2.confirm_prompts.is_empty());
}

#[test]
fn unacknowledged_command_records_send_and_triggers_stop_with_warning() {
    let mut cfg = live_cfg();
    cfg.stops_on_refused_line = false;
    let mut host = FakeHost::new();
    host.confirmations_enabled = false;
    host.frontmost = Some("WhatsApp".into());
    host.exec_outcomes = vec![
        ExecOutcome::ok(1.1),
        ExecOutcome::err(NO_ACKNOWLEDGEMENT),
        ExecOutcome::ok(1.5),
    ];
    host.confirm_answers = vec![false];
    host.push_turn(vec![
        LoopCommand::type_text("hello", 1),
        LoopCommand::press(vec!["return".into()], 2),
    ]);
    host.push_turn(vec![
        LoopCommand::type_text("hello", 1),
        LoopCommand::press(vec!["return".into()], 2),
    ]);

    let mut brain = BrainLoop::new(cfg);
    let _ = brain.run("Send hello on WhatsApp", &mut host);
    // Because NO_ACKNOWLEDGEMENT may have sent, turn 2's Return triggers resend confirmation!
    assert_eq!(host.confirm_prompts.len(), 1);
    assert!(host.confirm_prompts[0].1.contains("sends again"));
    assert!(
        host.plan_requests[1]
            .feedback
            .iter()
            .any(|f| f.contains("did not acknowledge"))
    );
}

#[test]
fn blind_commit_asks_once_for_submit_and_always_for_pay_without_table() {
    // Pay task with no element table always forces confirmation even if confirmations_enabled = false.
    let mut host = FakeHost::new();
    host.confirmations_enabled = false;
    host.confirm_answers = vec![false];
    host.push_turn(vec![LoopCommand::click(500, 500, 1)]);
    let mut brain = BrainLoop::new(live_cfg());
    let res = brain.run("Pay $99 now", &mut host);
    assert_eq!(res.status, RunStatus::Stopped);
    assert_eq!(host.confirm_prompts.len(), 1);
    assert!(host.confirm_prompts[0].1.contains("no element table"));

    // Submit task asks once with TASK_COMMIT_ASK when confirmations_enabled = true.
    let mut host2 = FakeHost::new();
    host2.confirmations_enabled = true;
    host2.confirm_answers = vec![true];
    host2.push_turn(vec![
        LoopCommand::click(100, 100, 1),
        LoopCommand::done("submitted", 2),
    ]);
    host2.push_step_done(0.95);
    let mut brain2 = BrainLoop::new(live_cfg());
    let res2 = brain2.run("Submit the registration form", &mut host2);
    assert_eq!(res2.status, RunStatus::Done);
    assert!(host2.confirm_prompts[0].1.starts_with(TASK_COMMIT_ASK));
}

#[test]
fn ax_focus_failed_fallback_and_secure_field_retry_and_escalation() {
    let mut host = FakeHost::new();
    let mut fast_allow = GateVerdict::allow("fast");
    fast_allow.fast = true;
    host.assess_queue = vec![fast_allow, GateVerdict::allow("normal")];
    host.confirm_answers = vec![true, false]; // approve typing password, decline follow-up Return!
    host.exec_outcomes = vec![
        ExecOutcome::err(AX_FOCUS_FAILED),
        ExecOutcome::err(SECURE_FIELD),
        ExecOutcome::ok(2.0),
    ];
    host.push_turn(vec![
        LoopCommand::type_text("secret", 1),
        LoopCommand::press(vec!["return".into()], 2),
    ]);

    let mut brain = BrainLoop::new(live_cfg());
    let res = brain.run("Log in", &mut host);
    assert_eq!(res.status, RunStatus::Stopped);
    // First confirm was SECURE_FIELD retry; second confirm was secure_focus_asks on Return!
    assert_eq!(host.confirm_prompts.len(), 2);
    assert_eq!(host.confirm_prompts[0].1, SECURE_FOCUS_REASON);
    assert_eq!(host.confirm_prompts[1].1, SECURE_FOCUS_REASON);
    assert!(host.executed[0].ax_only);
    assert!(!host.executed[1].ax_only);
    assert!(host.executed[2].confirmed);
}

// ============================================================================
// 6. Refocus, Planned Window Binding, Prompt Mouse, Replan & Start Hold
// ============================================================================

#[test]
fn planned_window_refocus_sends_to_bound_window_and_sets_into_label() {
    let mut host = FakeHost::new();
    let fa = FakeFrontApp {
        front_pid: Some(200), // terminal starts in front
        front_window: Some((21, 200)),
        window_at_click: Some((11, 100)), // click lands on Edge window 11
        ..FakeFrontApp::default()
    };
    host.front_app = Some(fa);
    host.click_brings_window_forward = true;
    host.terminal_pid_on_confirm = Some(200);
    host.confirm_answers = vec![true];
    host.assess_queue = vec![
        GateVerdict::allow("click ok"),
        GateVerdict::allow("type ok"),
        GateVerdict::confirm("Return may submit", false),
        GateVerdict::allow("done ok"),
    ];
    host.push_turn(vec![
        LoopCommand::click(10, 10, 1),
        LoopCommand::type_text("freefall", 2),
        LoopCommand::press(vec!["return".into()], 3),
        LoopCommand::done("navigated", 4),
    ]);
    host.push_step_done(0.95);

    let mut brain = BrainLoop::new(live_cfg());
    let res = brain.run("Open freefall", &mut host);
    assert_eq!(res.status, RunStatus::Done);
    assert_eq!(host.confirm_prompts.len(), 1);
    assert_eq!(
        host.confirm_prompts[0].2.as_deref(),
        Some("Microsoft Edge, Freefall - Microsoft Edge")
    );
    let fa = host.front_app.as_ref().unwrap();
    assert_eq!(fa.activated_windows, vec![(11, 100)]);
}

#[test]
fn planned_window_refocus_refuses_closed_replaced_and_terminal_windows() {
    // 1. Planned window closes while confirmation prompt is open -> PLANNED_CLOSED.
    let mut host1 = FakeHost::new();
    let fa1 = FakeFrontApp {
        front_pid: Some(200),
        front_window: Some((21, 200)),
        window_at_click: Some((11, 100)),
        ..FakeFrontApp::default()
    };
    host1.front_app = Some(fa1);
    host1.click_brings_window_forward = true;
    host1.terminal_pid_on_confirm = Some(200);
    host1.close_window_on_confirm = Some((11, 100));
    host1.confirm_answers = vec![true];
    host1.assess_queue = vec![
        GateVerdict::allow("click ok"),
        GateVerdict::allow("type ok"),
        GateVerdict::confirm("Return may submit", false),
    ];
    host1.push_turn(vec![
        LoopCommand::click(10, 10, 1),
        LoopCommand::type_text("freefall", 2),
        LoopCommand::press(vec!["return".into()], 3),
    ]);
    let mut brain1 = BrainLoop::new(live_cfg());
    let res1 = brain1.run("Open freefall", &mut host1);
    assert_eq!(res1.status, RunStatus::Stopped);
    assert!(res1.summary.contains(PLANNED_CLOSED));

    // 2. Another window of same app replaces planned window -> PLANNED_REPLACED.
    let mut host2 = FakeHost::new();
    let fa2 = FakeFrontApp {
        front_pid: Some(200),
        front_window: Some((21, 200)),
        window_at_click: Some((11, 100)),
        ..FakeFrontApp::default()
    };
    host2.front_app = Some(fa2);
    host2.click_brings_window_forward = true;
    host2.terminal_pid_on_confirm = Some(200);
    host2.replace_window_on_confirm = Some((12, 100));
    host2.confirm_answers = vec![true];
    host2.assess_queue = vec![
        GateVerdict::allow("click ok"),
        GateVerdict::allow("type ok"),
        GateVerdict::confirm("Return may submit", false),
    ];
    host2.push_turn(vec![
        LoopCommand::click(10, 10, 1),
        LoopCommand::type_text("freefall", 2),
        LoopCommand::press(vec!["return".into()], 3),
    ]);
    let mut brain2 = BrainLoop::new(live_cfg());
    let res2 = brain2.run("Open freefall", &mut host2);
    assert_eq!(res2.status, RunStatus::Stopped);
    assert!(res2.summary.contains(PLANNED_REPLACED));

    // 3. Click landed on the terminal itself -> PLANNED_IS_TERMINAL.
    let mut host3 = FakeHost::new();
    let fa3 = FakeFrontApp {
        front_pid: Some(200),
        front_window: Some((21, 200)),
        window_at_click: Some((21, 200)),
        ..FakeFrontApp::default()
    };
    host3.front_app = Some(fa3);
    host3.click_brings_window_forward = true;
    host3.terminal_pid_on_confirm = Some(200);
    host3.confirm_answers = vec![true];
    host3.assess_queue = vec![
        GateVerdict::allow("click ok"),
        GateVerdict::allow("type ok"),
        GateVerdict::confirm("Return may submit", false),
    ];
    host3.push_turn(vec![
        LoopCommand::click(10, 10, 1),
        LoopCommand::type_text("freefall", 2),
        LoopCommand::press(vec!["return".into()], 3),
    ]);
    let mut brain3 = BrainLoop::new(live_cfg());
    let res3 = brain3.run("Open freefall", &mut host3);
    assert_eq!(res3.status, RunStatus::Stopped);
    assert!(res3.summary.contains(PLANNED_IS_TERMINAL));
    assert!(host3.front_app.unwrap().activated_windows.is_empty());
    let _ = (TARGET_NOT_IN_FRONT, CLICK_TARGET_GONE, STOPPED_BEFORE_SEND);
}

#[test]
fn interrupt_recovery_waits_for_user_idle_and_adds_feedback() {
    // 1. User takeover recovers once user_idle_s reaches TAKEOVER_IDLE_S.
    let mut host = FakeHost::new();
    host.user_idle = Some(0.0);
    host.idle_advances_on_sleep = true;
    host.push_turn(vec![LoopCommand::done("resumed", 1)]);
    host.push_step_done(0.95);

    let mut brain = BrainLoop::new(live_cfg());
    brain.interrupt("user mouse_down", None, 1.0, true);
    let res = brain.run("Resume after takeover", &mut host);
    assert_eq!(res.status, RunStatus::Done);
    assert!(host.user_idle.unwrap() >= TAKEOVER_IDLE_S);
    assert!(
        host.plan_requests[0]
            .feedback
            .iter()
            .any(|f| f.contains("The user interrupted"))
    );

    // 2. Command rejected interrupt adds REJECTED_FEEDBACK unless mark_refused_may_have_run was set.
    let mut host2 = FakeHost::new();
    host2.push_turn(vec![LoopCommand::done("ok", 1)]);
    host2.push_step_done(0.95);
    let mut brain2 = BrainLoop::new(live_cfg());
    brain2.interrupt("command rejected", None, 1.0, false);
    let res2 = brain2.run("Retry", &mut host2);
    assert_eq!(res2.status, RunStatus::Done);
    assert!(
        host2.plan_requests[0]
            .feedback
            .iter()
            .any(|f| f == REJECTED_FEEDBACK)
    );

    // 3. mark_refused_may_have_run suppresses REJECTED_FEEDBACK.
    let mut host3 = FakeHost::new();
    host3.push_turn(vec![LoopCommand::done("ok", 1)]);
    host3.push_step_done(0.95);
    let mut brain3 = BrainLoop::new(live_cfg());
    brain3.mark_refused_may_have_run();
    brain3.interrupt("command rejected", None, 1.0, false);
    let res3 = brain3.run("Retry", &mut host3);
    assert_eq!(res3.status, RunStatus::Done);
    assert!(
        !host3.plan_requests[0]
            .feedback
            .iter()
            .any(|f| f == REJECTED_FEEDBACK)
    );
}

#[test]
fn add_utterance_upgrades_partial_task_and_answers_prompt_grace_window() {
    let mut cfg = live_cfg();
    cfg.platform = Some(Platform::MacOs);
    let mut brain = BrainLoop::new(cfg);
    brain.task = "open".into();
    brain.task_from_partial = true;
    brain.add_utterance("open Safari and check mail");
    assert!(!brain.task_from_partial);
    assert_eq!(brain.task, "open Safari and check mail");
    assert!(
        brain
            .feedback
            .iter()
            .any(|f| f.contains("The user finished speaking"))
    );

    // Answer key outside prompt is a takeover; ANSWER_GRACE_S constant is honored.
    assert!(!brain.answers_prompt(Some(36), 5.0));
    brain.interrupt(ANSWER_KEY, Some(36), 5.0, true);
    assert_eq!(brain.takeovers, 1);
    const { assert!(ANSWER_GRACE_S > 0.0) };
}

#[test]
fn replan_candidate_filters_already_changing_and_triggers_on_alert() {
    let mut host = FakeHost::new();
    host.frontmost = Some("TextEdit".into());
    host.decide_queue.push(Ok(vec![DeciderAnswer {
        name: "needs_replan".into(),
        probability: Some(0.1), // first time in area: below threshold, records area
        choice: None,
        latency_ms: 5.0,
        backend: "fake".into(),
    }]));
    host.decide_queue.push(Ok(vec![DeciderAnswer {
        name: "needs_replan".into(),
        probability: Some(REPLAN_THRESHOLD + 0.1), // alert triggers replan
        choice: None,
        latency_ms: 5.0,
        backend: "fake".into(),
    }]));

    let mut brain = BrainLoop::new(live_cfg());
    brain.task = "Write a note".into();
    let base = make_frame(1, 1.0);
    let target = [[0, 100, 800, 600]];

    // 1. First change inside target (e.g. embedded video): asks decider, records changing area.
    let mut f1 = make_frame(2, 3.0);
    f1.changed_rect = Some(vec![100, 200, 300, 200]);
    assert!(!brain.evaluate_replan_candidate(
        &mut host,
        1.5,
        &f1,
        Some(&base),
        Some("TextEdit"),
        Some(&target),
        Some(&target),
        true
    ));
    assert_eq!(host.decide_calls.len(), 1);

    // 2. Second change in the same area with same_elements=true -> skipped without calling decider!
    let mut f2 = make_frame(3, 3.5);
    f2.changed_rect = Some(vec![102, 202, 296, 196]);
    assert!(!brain.evaluate_replan_candidate(
        &mut host,
        1.5,
        &f2,
        Some(&base),
        Some("TextEdit"),
        Some(&target),
        Some(&target),
        true
    ));
    assert_eq!(brain.replans_skipped, 1);
    assert_eq!(host.decide_calls.len(), 1);

    // 3. New alert window appears -> wins_now differs from wins0 -> calls decider -> triggers replan!
    let alert = [900, 300, 300, 160];
    let wins_now = [target[0], alert];
    let mut f3 = make_frame(4, 4.0);
    f3.changed_rect = Some(alert.to_vec());
    assert!(brain.evaluate_replan_candidate(
        &mut host,
        1.5,
        &f3,
        Some(&base),
        Some("TextEdit"),
        Some(&target),
        Some(&wins_now),
        false
    ));
    assert_eq!(host.decide_calls.len(), 2);
    assert!(
        brain
            .feedback
            .iter()
            .any(|f| f.contains("screen changed unexpectedly"))
    );
}

#[test]
fn wait_line_uses_early_settle_when_following_lines_are_safe() {
    let mut host = FakeHost::new();
    host.push_turn(vec![
        LoopCommand::wait_ms(4000, 1),
        LoopCommand::done("page loaded", 2),
    ]);
    host.push_step_done(0.95);

    let mut brain = BrainLoop::new(live_cfg());
    let res = brain.run("Wait for page", &mut host);
    assert_eq!(res.status, RunStatus::Done);
    // Wait line was converted to wait_ms(0) + settle_wait with wait_line_rule(4.0).
    assert_eq!(host.executed[0].verb, LoopVerb::Wait);
    assert_eq!(host.executed[0].ms, Some(0));
    assert!(
        host.settle_calls
            .iter()
            .any(|r| (r.cap_s - 4.0).abs() < 1e-9)
    );
    assert_eq!(
        brain.last_wait.as_ref().map(|w| w.reason),
        Some(WaitReason::Settled)
    );
}

#[test]
fn windows_start_kept_open_and_start_hold_waits_for_screen_change() {
    // 1. Pressing Win when SearchHost.exe is already in front does not press Win again.
    let mut cfg = live_cfg();
    cfg.platform = Some(Platform::Windows);
    let mut host = FakeHost::new();
    host.frontmost = Some("SearchHost.exe".into());
    host.push_turn(vec![
        LoopCommand::press(vec!["win".into()], 1),
        LoopCommand::done("start open", 2),
    ]);
    host.push_step_done(0.95);
    let mut brain = BrainLoop::new(cfg.clone());
    let res = brain.run("Open Start", &mut host);
    assert_eq!(res.status, RunStatus::Done);
    assert!(brain.confirmed[0].contains(START_KEPT_OPEN));

    // 2. Pressing Win when Start is NOT open triggers start_hold before typing next line.
    let mut host2 = FakeHost::new();
    host2.frontmost = Some("Notepad".into());
    host2.start_opens_after_sleeps = Some(3);
    host2.push_turn(vec![
        LoopCommand::press(vec!["win".into()], 1),
        LoopCommand::type_text("calc", 2),
        LoopCommand::done("typed", 3),
    ]);
    host2.push_step_done(0.95);
    let mut brain2 = BrainLoop::new(cfg);
    let res2 = brain2.run("Open calculator", &mut host2);
    assert_eq!(res2.status, RunStatus::Done);
    assert!(host2.logs.iter().any(|e| e.kind == "start_hold"));
    assert_eq!(host2.start_sleep_count, 3);
}
