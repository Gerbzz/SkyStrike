//! The pipe listener never waits for the actor. The OS supplies the client PID.
//! Each sequence is admitted once and can only be polled, never re-submitted.
use super::*;
use skyproto::pipe::{ControlRequest as Q, ControlResponse as R};
use std::sync::atomic::{AtomicU8, Ordering};
const DENIED: u8 = 1;
const DISPATCHED: u8 = 2;
#[derive(Clone)]
pub struct Step {
    cmd: ActionCommand,
    target: Option<WindowIdentity>,
    generation: u64,
    expires: Instant,
    state: Arc<AtomicU8>,
}
impl std::fmt::Debug for Step {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Attached desktop request")
    }
}
impl Step {
    fn resolve(&self, ok: bool) {
        let _ = self.state.compare_exchange(
            0,
            if ok { DISPATCHED } else { DENIED },
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}
struct Client {
    ledger: skystrike_core::ledger::RequestLedger<u64, String, u8>,
    drive: bool,
    last: Instant,
    seq: u64,
    receipt: Arc<AtomicU8>,
}
impl Drop for Client {
    fn drop(&mut self) {
        let _ = self
            .receipt
            .compare_exchange(0, DENIED, Ordering::AcqRel, Ordering::Acquire);
    }
}
#[derive(Default)]
pub(super) struct Registrations(HashMap<u32, Client>);
pub(super) fn ready(s: &LiveSessionSnapshot, h: &SafetyHookState, drive: bool) -> bool {
    !s.busy
        && !s.listening
        && !s.safe_check
        && s.pending_confirmation.is_none()
        && !h.is_aborted()
        && !h.emergency_stop_latched()
        && !h.physical_takeover_detected()
        && s.private_target.is_none()
        && s.mode != AgentMode::Background
        && s.settings.boundaries == BoundariesConfig::default()
        && (!drive
            || (s.mode == AgentMode::Drive
                && s.permission != PermissionMode::RequestReview
                && s.hook_error.is_none()))
}
fn valid(cmd: &ActionCommand) -> bool {
    use ActionCommand::*;
    match cmd {
        Wait { ms } => *ms <= 3000,
        Click { count, .. } => (1..=3).contains(count),
        Press { combo } => !combo.is_empty() && combo.len() <= 128,
        Move { .. } | Drag { .. } => true,
        Type { text } => !text.is_empty() && text.len() <= 4096,
        Scroll { dx, dy, .. } => dx.unsigned_abs() <= 12000 && dy.unsigned_abs() <= 12000,
        Stroke { points } => (2..=64).contains(&points.len()),
        _ => false,
    }
}
impl Registrations {
    pub(super) fn handle(
        &mut self,
        peer: Option<u32>,
        q: Q,
        s: &LiveSessionSnapshot,
        h: &SafetyHookState,
        tx: &SessionTx,
        blocked: bool,
    ) -> R {
        let error = || R::Error("Attached request expired, blocked or out of sequence".into());
        let status = |state: &str| R::StatusReport {
            state: state.into(),
            paused: false,
        };
        let Some(pid) = peer else { return error() };
        self.0
            .retain(|_, r| r.last.elapsed() < Duration::from_secs(1800));
        if let Q::RegisterMcp { host_pid, drive } = q {
            if host_pid != std::process::id()
                || blocked
                || !ready(s, h, drive)
                || self.0.len() >= 32
                || self.0.contains_key(&pid)
            {
                return error();
            }
            self.0.insert(
                pid,
                Client {
                    drive,
                    last: Instant::now(),
                    seq: 0,
                    ledger: Default::default(),
                    receipt: Arc::new(AtomicU8::new(DENIED)),
                },
            );
            return status("registered");
        }
        let Some(c) = self.0.get_mut(&pid) else {
            return error();
        };
        c.last = Instant::now();
        let state = c.receipt.load(Ordering::Acquire);
        if state != 0 {
            let _ = c.ledger.settle(&c.seq, state, 96, None);
        }
        if blocked || s.private_target.is_some() || s.mode == AgentMode::Background {
            c.ledger.revoke_privacy();
            if !matches!(q, Q::UnregisterMcp) {
                return error();
            }
        }
        match q {
            Q::UnregisterMcp => {
                self.0.remove(&pid);
                status("closed")
            }
            Q::McpReceipt { seq } if seq > 0 => {
                use skystrike_core::ledger::RequestEntryState;
                match c
                    .ledger
                    .get(&seq)
                    .map(|(r, _)| match r {
                        RequestEntryState::Settled(val) => *val,
                        RequestEntryState::Pending => 0,
                    })
                    .unwrap_or(DENIED)
                {
                    DISPATCHED => status("dispatched_unverified"),
                    0 => status("pending"),
                    _ => error(),
                }
            }
            Q::McpStep { seq, payload }
                if c.drive
                    && !blocked
                    && ready(s, h, true)
                    && Some(seq) == c.seq.checked_add(1)
                    && c.receipt.load(Ordering::Acquire) != 0
                    && payload.len() <= 16384 =>
            {
                let Ok((cmd, target)) =
                    serde_json::from_slice::<(ActionCommand, Option<WindowIdentity>)>(&payload)
                else {
                    return error();
                };
                if !valid(&cmd)
                    || (!matches!(cmd, ActionCommand::Wait { .. })
                        && target.is_none_or(|w| {
                            w.hwnd == 0 || w.pid == 0 || w.creation_time_100ns == 0
                        }))
                {
                    return error();
                }
                let digest = skystrike_core::ledger::json_codec::sha256_hex(&payload);
                if !matches!(
                    c.ledger.reserve(seq, digest, 96),
                    Ok(skystrike_core::ledger::RequestReserveOutcome::Reserved)
                ) {
                    return error();
                }
                let state = Arc::new(AtomicU8::new(0));
                if tx
                    .send(LiveSessionCommand::AttachedStep(Step {
                        cmd,
                        target,
                        generation: h.turn_cancel_gen(),
                        expires: Instant::now() + Duration::from_secs(2),
                        state: state.clone(),
                    }))
                    .is_err()
                {
                    return error();
                }
                c.receipt = state;
                c.seq = seq;
                status("pending")
            }
            _ => error(),
        }
    }
}
impl Session {
    pub(super) fn settle_attached(&mut self, ok: bool) {
        if let Some(step) = self.attached.take() {
            step.resolve(ok)
        }
    }
    pub(super) fn attached_valid(&self) -> bool {
        self.attached.as_ref().is_none_or(|r| {
            Instant::now() < r.expires
                && r.state.load(Ordering::Acquire) == 0
                && self.hooks.turn_cancel_gen() == r.generation
                && self.s.mode == AgentMode::Drive
                && self.s.permission != PermissionMode::RequestReview
                && self.s.private_target.is_none()
                && !self.s.listening
                && !self.s.safe_check
                && self.s.settings.boundaries == BoundariesConfig::default()
                && !self.hooks.emergency_stop_latched()
                && (matches!(r.cmd, ActionCommand::Wait { .. })
                    || self.desktop.target.as_ref().map(target_id) == r.target)
        })
    }
    pub(super) fn begin_attached(&mut self, r: Step) {
        if !ready(&self.s, &self.hooks, true)
            || self.attached.is_some()
            || self.active_grant.is_some()
            || self.operator_run.is_some()
            || self.s.speaking
            || self.s.operator_running.is_some()
            || self.s.busy
            || !self.plan.is_empty()
            || r.generation != self.hooks.turn_cancel_gen()
            || r.expires <= Instant::now()
            || !valid(&r.cmd)
        {
            r.resolve(false);
            return;
        }
        self.desktop.poll(&mut self.s);
        let origin = self.desktop.target.as_ref().map(target_id);
        let (fg, protected) = self.foreground_protection_state();
        if protected
            || (!matches!(r.cmd, ActionCommand::Wait { .. })
                && (origin.is_none() || origin != r.target))
            || !matches!(self.action_policy(&r.cmd), SafetyDecision::Allow)
        {
            r.resolve(false);
            return;
        }
        self.turn += 1;
        self.begin_turn_authority(GrantOwner::Mcp);
        self.model_turn = false;
        self.round = 0;
        self.round_mutated = false;
        self.turn_ever_mutated = false;
        self.turn_request = "Attached desktop action".into();
        self.s.last_transcript = self.turn_request.clone();
        self.started = Instant::now();
        self.origin = origin;
        self.original_elements = self.s.latest_ui_elements.clone();
        self.s.busy = true;
        self.replies.clear();
        self.reset_stream_state();
        self.spoken_reply_override = None;
        self.work_verified_ok = false;
        self.pending_done_summary = None;
        self.s.active_plan_steps.clear();
        self.wave_c.on_turn_start_checked(
            self.turn,
            &self.turn_request,
            self.s.mode,
            fg.as_deref(),
            protected,
        );
        self.s.turn_log.push_front(SessionTurnRecord {
            started_ms: crate::session::current_epoch_ms(),
            id: self.turn,
            transcript: self.turn_request.clone(),
            action_summary: String::new(),
            path_summary: "MCP · supervised host".into(),
            commands_executed: 0,
            latency: TurnLatencyMetrics {
                engine_used: "MCP".into(),
                ..Default::default()
            },
            spoken_reply: None,
            speech: SpeechState::Muted,
            served_model: None,
            attribution_line: String::new(),
        });
        self.s.turn_log.truncate(MAX_TURN_LOG);
        self.desktop.driving = true;
        self.turn_cancel_gen = self.hooks.begin_input_turn(false);
        self.plan.push_back(r.cmd.clone());
        self.attached = Some(r);
        self.advance();
    }
}
