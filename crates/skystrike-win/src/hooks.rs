use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use skystrike_core::hold::{
    CleanupStatus, ControlTimeline, ControlTimelineEvent, HeldInput, InputLedger, Modifier,
    MotionOrigin, MotionRing, MotionSample, PressOutcome, ReleaseScope, TakeoverAuditSummary,
    TakeoverSource,
};

/// Unique `dwExtraInfo` tag (`"SKYS"`) identifying SkyStrike's synthetic `SendInput` events.
pub const SKYSTRIKE_EXTRA_INFO: usize = 0x534B_5953;
/// Maximum interval (600 ms) between two physical `Esc` presses to fire emergency kill.
pub const DOUBLE_ESC_WINDOW_MS: u64 = 600;
/// Retained for compatibility with diagnostics. Physical input always wins immediately.
pub const TAKEOVER_GRACE_MS: u64 = 0;
pub const PHYSICAL_MOUSE_TAKEOVER_THRESHOLD_PX: i32 = 0;
/// Maximum queued PTT edge events retained if the consumer hasn't polled yet.
const MAX_PTT_EVENT_QUEUE: usize = 64;

/// Edge transition emitted by physical `Right Ctrl` (`VK_RCONTROL`) push-to-talk presses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PttEvent {
    Pressed,
    Released,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AbortReason {
    None = 0,
    DoubleEsc = 1,
    StopRequested = 2,
    BargeIn = 3,
}

impl AbortReason {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::DoubleEsc,
            2 => Self::StopRequested,
            3 => Self::BargeIn,
            _ => Self::None,
        }
    }

    pub fn message(self) -> &'static str {
        match self {
            Self::DoubleEsc => "aborted by <=600 ms double-Esc kill switch",
            Self::StopRequested => "aborted by stop request",
            Self::BargeIn => "aborted by voice barge-in",
            Self::None => "aborted",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputOrigin {
    Physical,
    SkyStrike,
    OtherInjected,
}

pub fn classify_input_origin(injected: bool, extra: usize) -> InputOrigin {
    if injected && extra == SKYSTRIKE_EXTRA_INFO {
        InputOrigin::SkyStrike
    } else if injected {
        InputOrigin::OtherInjected
    } else {
        InputOrigin::Physical
    }
}

/// Safety state shared between `THREAD_PRIORITY_HIGHEST` LL hooks and the agent loop.
#[derive(Debug)]
pub struct SafetyHookState {
    aborted: AtomicBool,
    user_takeover: AtomicBool,
    takeover_generation: AtomicU64,
    agent_driving: AtomicBool,
    enter_down: AtomicBool,
    submit_release: AtomicBool,
    ptt_held: AtomicBool,
    ptt_edge_seq: AtomicU64,
    ptt_events: Mutex<VecDeque<PttEvent>>,
    abort_reason: AtomicU8,
    abort_gen: AtomicU64,
    emergency_stop_seq: AtomicU64,
    emergency_stop_latched: AtomicBool,
    approval_down: AtomicBool,
    waiting_prompt_id: AtomicU64,
    armed_prompt_id: AtomicU64,
    consumed_prompt_id: AtomicU64,
    swallow_f8: AtomicBool,
    approval_seq: AtomicU64,
    f8_approval_seq: AtomicU64,
    f8_consumed_seq: AtomicU64,
    esc_down: AtomicBool,
    esc_press_seq: AtomicU64,
    last_esc_ms: AtomicU64,
    last_physical_mouse_pos: Mutex<Option<(i32, i32)>>,
    motion_ring: Mutex<MotionRing>,
    input_ledger: Mutex<InputLedger>,
    modifier_gens: Mutex<std::collections::HashMap<u16, u64>>,
    timeline: Mutex<ControlTimeline>,
    timeline_origin: Instant,
    motion_base_ms: AtomicU64,
    last_takeover_ns: AtomicU64,
    held_modifiers: Mutex<BTreeSet<u16>>,
    drag_origin: Mutex<Option<DragOrigin>>,
}

impl Default for SafetyHookState {
    fn default() -> Self {
        Self {
            aborted: AtomicBool::new(false),
            user_takeover: AtomicBool::new(false),
            takeover_generation: AtomicU64::new(0),
            agent_driving: AtomicBool::new(false),
            enter_down: AtomicBool::new(false),
            submit_release: AtomicBool::new(false),
            ptt_held: AtomicBool::new(false),
            ptt_edge_seq: AtomicU64::new(0),
            ptt_events: Mutex::new(VecDeque::new()),
            abort_reason: AtomicU8::new(0),
            abort_gen: AtomicU64::new(0),
            emergency_stop_seq: AtomicU64::new(0),
            emergency_stop_latched: AtomicBool::new(false),
            approval_down: AtomicBool::new(false),
            waiting_prompt_id: AtomicU64::new(0),
            armed_prompt_id: AtomicU64::new(0),
            consumed_prompt_id: AtomicU64::new(0),
            swallow_f8: AtomicBool::new(false),
            approval_seq: AtomicU64::new(0),
            f8_approval_seq: AtomicU64::new(0),
            f8_consumed_seq: AtomicU64::new(0),
            esc_down: AtomicBool::new(false),
            esc_press_seq: AtomicU64::new(0),
            last_esc_ms: AtomicU64::new(0),
            last_physical_mouse_pos: Mutex::new(None),
            motion_ring: Mutex::new(MotionRing::new()),
            input_ledger: Mutex::new(InputLedger::new()),
            modifier_gens: Mutex::new(std::collections::HashMap::new()),
            timeline: Mutex::new(ControlTimeline::with_capacity(128)),
            timeline_origin: Instant::now(),
            motion_base_ms: AtomicU64::new(0),
            last_takeover_ns: AtomicU64::new(0),
            held_modifiers: Mutex::new(BTreeSet::new()),
            drag_origin: Mutex::new(None),
        }
    }
}

fn vk_to_held_input(vk: u16) -> HeldInput {
    match vk {
        0x10 | 0xA0 | 0xA1 => HeldInput::Modifier(Modifier::Shift),
        0x11 | 0xA2 | 0xA3 => HeldInput::Modifier(Modifier::Control),
        0x12 | 0xA4 | 0xA5 => HeldInput::Modifier(Modifier::Alt),
        0x5B | 0x5C => HeldInput::Modifier(Modifier::Meta),
        other => HeldInput::Key(format!("vk_{other:02x}")),
    }
}

#[derive(Debug)]
pub(crate) struct DragOrigin {
    button: u8,
    x: i32,
    y: i32,
    turn_generation: u64,
    pub(crate) clipped: bool,
    cancel_with_escape: bool,
}

impl SafetyHookState {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Capture once at turn start. Clearing a latch cannot revive an older operation.
    pub fn turn_cancel_gen(&self) -> u64 {
        self.abort_gen.load(Ordering::SeqCst)
    }

    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::SeqCst)
    }

    pub fn is_user_takeover(&self) -> bool {
        self.user_takeover.load(Ordering::SeqCst)
    }

    pub(crate) fn takeover_generation(&self) -> u64 {
        self.takeover_generation.load(Ordering::SeqCst)
    }

    #[cfg(windows)]
    pub(crate) fn may_restore_pointer(&self, generation: u64) -> bool {
        !self.is_user_takeover() && self.takeover_generation() == generation
    }

    /// Returns `true` when physical mouse movement (> threshold) or physical keyboard/click input
    /// was detected during active Drive execution.
    pub fn physical_takeover_detected(&self) -> bool {
        self.user_takeover.load(Ordering::SeqCst)
    }

    /// Atomically consumes and clears the physical takeover flag so Drive mode pauses cleanly.
    pub fn take_physical_takeover(&self) -> bool {
        self.user_takeover.swap(false, Ordering::SeqCst)
    }

    pub fn is_ptt_held(&self) -> bool {
        self.ptt_held.load(Ordering::SeqCst)
    }

    /// Returns `true` while physical `Right Ctrl` (`VK_RCONTROL`) is held down.
    pub fn ptt_pressed(&self) -> bool {
        self.ptt_held.load(Ordering::SeqCst)
    }

    /// Monotonic counter incremented on every real `Right Ctrl` press/release edge (auto-repeat filtered).
    pub fn ptt_edge_seq(&self) -> u64 {
        self.ptt_edge_seq.load(Ordering::SeqCst)
    }

    /// Drains queued physical `Right Ctrl` edge transitions (`Pressed` / `Released`) in FIFO order.
    pub fn take_ptt_events(&self) -> Vec<PttEvent> {
        self.ptt_events
            .lock()
            .map(|mut q| q.drain(..).collect())
            .unwrap_or_default()
    }

    /// Monotonic sequence incremented each time physical `Esc×2` (`<= 600 ms`) trips emergency stop.
    pub fn emergency_stop_seq(&self) -> u64 {
        self.emergency_stop_seq.load(Ordering::SeqCst)
    }

    /// Returns `true` while the emergency-stop latch from `Esc×2` is active.
    pub fn emergency_stop_latched(&self) -> bool {
        self.emergency_stop_latched.load(Ordering::SeqCst)
    }

    /// Clears the `Esc×2` emergency-stop latch and abort state once the session is idle so
    /// subsequent turns execute cleanly without requiring a manual restart.
    pub fn clear_emergency_stop_latch(&self) {
        self.emergency_stop_latched.store(false, Ordering::SeqCst);
        self.aborted.store(false, Ordering::SeqCst);
        self.abort_reason
            .store(AbortReason::None as u8, Ordering::SeqCst);
        self.last_esc_ms.store(0, Ordering::SeqCst);
    }

    pub fn abort_reason(&self) -> AbortReason {
        AbortReason::from_u8(self.abort_reason.load(Ordering::SeqCst))
    }

    pub fn abort_message(&self) -> &'static str {
        self.abort_reason().message()
    }

    pub fn abort_with(&self, reason: AbortReason) {
        self.abort_reason.store(reason as u8, Ordering::SeqCst);
        self.abort_gen.fetch_add(1, Ordering::SeqCst);
        if reason == AbortReason::DoubleEsc {
            self.emergency_stop_seq.fetch_add(1, Ordering::SeqCst);
            self.emergency_stop_latched.store(true, Ordering::SeqCst);
        }
        self.aborted.store(true, Ordering::SeqCst);
    }

    /// Swallow early presses without granting approval or triggering takeover.
    pub fn await_approval_display(&self, prompt_id: u64) {
        self.armed_prompt_id.store(0, Ordering::Release);
        self.consumed_prompt_id.store(0, Ordering::Release);
        self.waiting_prompt_id.store(prompt_id, Ordering::Release);
    }

    pub fn arm_approval(&self, prompt_id: u64) -> Result<u64, String> {
        let seq = self.approval_seq.load(Ordering::SeqCst);
        // The session is the sole writer of the waiting ID. Publish the armed
        // ID first so the hook never sees an idle gap during presentation.
        if prompt_id == 0 || self.waiting_prompt_id.load(Ordering::Acquire) != prompt_id {
            return Err("No matching hardware F8 approval is waiting".into());
        }
        self.armed_prompt_id.store(prompt_id, Ordering::Release);
        self.waiting_prompt_id.store(0, Ordering::Release);
        Ok(seq)
    }

    pub fn disarm_approval(&self) {
        self.armed_prompt_id.store(0, Ordering::Release);
        self.waiting_prompt_id.store(0, Ordering::Release);
        self.consumed_prompt_id.store(0, Ordering::Release);
    }

    pub fn consumed_prompt_id(&self) -> u64 {
        self.consumed_prompt_id.load(Ordering::Acquire)
    }

    pub fn approval_sequence(&self) -> u64 {
        self.approval_seq.load(Ordering::SeqCst)
    }

    /// Dedicated monotonic counter incremented ONLY on physical non-injected `F8` keydowns
    /// (filtering auto-repeat), allowing `session.rs` to consume one fresh confirmation per action.
    pub fn f8_approval_seq(&self) -> u64 {
        self.f8_approval_seq.load(Ordering::SeqCst)
    }

    /// Atomically consumes at most one fresh physical `F8` approval strictly newer than `since_seq`
    /// so a single physical `F8` press can never confirm multiple pending dangerous actions.
    pub fn try_consume_fresh_f8(&self, since_seq: u64) -> Option<u64> {
        let current = self.f8_approval_seq.load(Ordering::SeqCst);
        if current <= since_seq {
            return None;
        }
        loop {
            let consumed = self.f8_consumed_seq.load(Ordering::SeqCst);
            if consumed >= current {
                return None;
            }
            if self
                .f8_consumed_seq
                .compare_exchange(consumed, current, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                return Some(current);
            }
        }
    }

    /// Handles physical-only (`LLKHF_INJECTED == 0`) `F8` hardware confirmation.
    /// Counts physical down edges except repeats and cancelled callbacks.
    /// Only an edge that consumes its own prompt increments [`Self::approval_sequence`].
    pub fn handle_physical_f8(&self, origin: InputOrigin, down: bool) -> bool {
        if origin != InputOrigin::Physical {
            return false;
        }
        self.physical_f8_edge(down, || {})
    }

    fn physical_f8_edge(&self, down: bool, after_latch: impl FnOnce()) -> bool {
        // Only this first sample can authorize the edge. If arming races
        // the two reads, the second armed read is for swallowing alone.
        let pid = self.armed_prompt_id.load(Ordering::Acquire);
        let swallow = pid != 0
            || self.waiting_prompt_id.load(Ordering::Acquire) != 0
            || self.armed_prompt_id.load(Ordering::Acquire) != 0;
        let was_down = self.approval_down.swap(down, Ordering::SeqCst);
        if !down {
            return self.swallow_f8.swap(false, Ordering::SeqCst);
        }
        if !was_down {
            self.swallow_f8.store(swallow, Ordering::SeqCst);
            after_latch();
            if pid == 0 {
                self.f8_approval_seq.fetch_add(1, Ordering::SeqCst);
            } else if self
                .armed_prompt_id
                .compare_exchange(pid, 0, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                self.consumed_prompt_id.store(pid, Ordering::Release);
                self.f8_approval_seq.fetch_add(1, Ordering::SeqCst);
                self.approval_seq.fetch_add(1, Ordering::SeqCst);
            }
        }
        self.swallow_f8.load(Ordering::SeqCst)
    }

    /// Records a `Right Ctrl` key transition, filtering auto-repeat and emitting [`PttEvent`] edges.
    pub fn record_ptt_key(&self, down: bool) {
        let prev = self.ptt_held.swap(down, Ordering::SeqCst);
        if prev != down {
            self.ptt_edge_seq.fetch_add(1, Ordering::SeqCst);
            if let Ok(mut q) = self.ptt_events.lock() {
                if q.len() >= MAX_PTT_EVENT_QUEUE {
                    q.pop_front();
                }
                q.push_back(if down {
                    PttEvent::Pressed
                } else {
                    PttEvent::Released
                });
            }
        }
    }

    /// Handles `Right Ctrl` (`VK_RCONTROL`) only when `origin == InputOrigin::Physical`.
    /// Returns `true` when a real edge transition occurred.
    pub fn handle_physical_ptt_key(&self, origin: InputOrigin, down: bool) -> bool {
        if origin != InputOrigin::Physical {
            return false;
        }
        let before = self.ptt_edge_seq.load(Ordering::SeqCst);
        self.record_ptt_key(down);
        self.ptt_edge_seq.load(Ordering::SeqCst) != before
    }

    /// Processes physical `Esc` key-down timestamp (ms), filtering key auto-repeat.
    /// Returns `true` when `Esc×2` trips inside `<= 600 ms`.
    pub fn record_physical_esc(&self, now_ms: u64) -> bool {
        if self.esc_down.swap(true, Ordering::SeqCst) {
            return false;
        }
        self.esc_press_seq.fetch_add(1, Ordering::SeqCst);
        let prev = self.last_esc_ms.swap(now_ms, Ordering::SeqCst);
        if prev != 0 && now_ms.saturating_sub(prev) <= DOUBLE_ESC_WINDOW_MS {
            self.last_esc_ms.store(0, Ordering::SeqCst);
            self.abort_with(AbortReason::DoubleEsc);
            self.let_go_records();
            return true;
        }
        false
    }

    /// Single physical Escape cancels a confirmation even with another window focused.
    pub fn esc_press_seq(&self) -> u64 {
        self.esc_press_seq.load(Ordering::SeqCst)
    }

    pub fn record_physical_esc_up(&self) {
        self.esc_down.store(false, Ordering::SeqCst);
    }

    /// Arm before polling or planning. Only the release of an already held
    /// submit key belongs to the command that just started.
    pub fn begin_input_turn(&self, typed: bool) -> u64 {
        let generation = self.turn_cancel_gen();
        self.submit_release.store(
            typed && self.enter_down.load(Ordering::SeqCst),
            Ordering::SeqCst,
        );
        self.set_driving(true);
        generation
    }

    fn physical_key(&self, vk: u32, down: bool) -> bool {
        match vk {
            0xa3 => {
                self.handle_physical_ptt_key(InputOrigin::Physical, down);
                return false;
            }
            0x77 if self.handle_physical_f8(InputOrigin::Physical, down) => return true,
            0x1b if down => {
                self.record_physical_esc(now_epoch_ms());
            }
            0x1b => self.record_physical_esc_up(),
            0x0d => {
                self.enter_down.store(down, Ordering::SeqCst);
                if self.submit_release.swap(false, Ordering::SeqCst) && !down {
                    return false;
                }
            }
            _ => {}
        }
        self.record_physical_input();
        false
    }

    pub fn set_driving(&self, driving: bool) {
        self.set_driving_at(driving, now_epoch_ms());
    }

    /// Deterministic timestamped variant of [`Self::set_driving`] for Drive orchestration and tests.
    pub fn set_driving_at(&self, driving: bool, _now_ms: u64) {
        self.agent_driving.store(driving, Ordering::SeqCst);
        self.motion_base_ms.store(0, Ordering::SeqCst);
        if let Ok(mut ring) = self.motion_ring.lock() {
            ring.reset();
        }
        if driving {
            if let Ok(mut pos) = self.last_physical_mouse_pos.lock() {
                *pos = current_cursor_pos();
            }
        } else if let Ok(mut pos) = self.last_physical_mouse_pos.lock() {
            *pos = None;
        }
    }

    /// Returns the active 250 ms rolling net physical mouse displacement from [`MotionRing`].
    pub fn motion_net_distance_px(&self) -> f64 {
        self.motion_ring
            .lock()
            .map(|r| r.net_distance_px())
            .unwrap_or(0.0)
    }

    /// Summarizes recorded takeover relinquishment latencies against the `<100 ms` budget.
    pub fn takeover_audit_summary(&self) -> TakeoverAuditSummary {
        self.timeline
            .lock()
            .map(|t| t.takeover_summary())
            .unwrap_or_default()
    }

    /// Number of synthetic modifiers/keys currently tracked in [`InputLedger`].
    pub fn held_input_count(&self) -> usize {
        self.input_ledger
            .lock()
            .map(|l| l.reverse_unwind_order().len())
            .unwrap_or(0)
    }

    fn now_timeline_ns(&self) -> u64 {
        self.timeline_origin.elapsed().as_nanos() as u64
    }

    pub fn record_physical_input(&self) -> bool {
        self.record_physical_input_at_with_source(now_epoch_ms(), TakeoverSource::PhysicalKeyboard)
    }

    pub fn record_physical_input_at(&self, now_ms: u64) -> bool {
        self.record_physical_input_at_with_source(now_ms, TakeoverSource::PhysicalKeyboard)
    }

    fn record_physical_input_at_with_source(&self, _now_ms: u64, source: TakeoverSource) -> bool {
        if !self.agent_driving.load(Ordering::SeqCst) {
            return false;
        }
        let at_ns = self.now_timeline_ns();
        self.last_takeover_ns.store(at_ns, Ordering::SeqCst);
        let held_before = self
            .input_ledger
            .lock()
            .ok()
            .map(|l| l.reverse_unwind_order().len());
        if let Ok(mut tl) = self.timeline.lock() {
            tl.push(ControlTimelineEvent::TakeoverDetected {
                input_at_ns: at_ns,
                source,
                held_before,
            });
        }
        self.takeover_generation.fetch_add(1, Ordering::SeqCst);
        self.user_takeover.store(true, Ordering::SeqCst);
        self.abort_gen.fetch_add(1, Ordering::SeqCst);
        true
    }

    /// Handles a keyboard/button event, triggering takeover only for physical non-injected input.
    pub fn handle_physical_input_origin(&self, origin: InputOrigin, now_ms: u64) -> bool {
        if origin != InputOrigin::Physical {
            return false;
        }
        self.record_physical_input_at(now_ms)
    }

    /// Processes a mouse-move hook event; triggers takeover only when `origin == InputOrigin::Physical`
    /// (`LLMHF_INJECTED == 0`), Drive mode is active, and displacement exceeds
    /// [`PHYSICAL_MOUSE_TAKEOVER_THRESHOLD_PX`].
    pub fn record_physical_mouse_move(&self, origin: InputOrigin, x: i32, y: i32) -> bool {
        self.record_physical_mouse_move_at(
            origin,
            x,
            y,
            PHYSICAL_MOUSE_TAKEOVER_THRESHOLD_PX,
            now_epoch_ms(),
        )
    }

    /// Deterministic testable variant of [`Self::record_physical_mouse_move`].
    /// Uses [`MotionRing`] (10 ms-binned 250 ms rolling displacement deadband) when `threshold_px > 0`.
    pub fn record_physical_mouse_move_at(
        &self,
        origin: InputOrigin,
        x: i32,
        y: i32,
        threshold_px: i32,
        now_ms: u64,
    ) -> bool {
        if origin != InputOrigin::Physical || !self.agent_driving.load(Ordering::SeqCst) {
            return false;
        }
        let mut base = self.motion_base_ms.load(Ordering::Acquire);
        if base == 0 {
            let anchor = now_ms.max(1);
            match self.motion_base_ms.compare_exchange(
                0,
                anchor,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => base = anchor,
                Err(existing) => base = existing,
            }
        }
        let rel_ms = now_ms.saturating_sub(base);
        let sample_at = self
            .timeline_origin
            .checked_add(std::time::Duration::from_millis(rel_ms))
            .unwrap_or_else(Instant::now);
        if threshold_px <= 0 {
            if let Ok(mut pos) = self.last_physical_mouse_pos.lock() {
                if let Some((ox, oy)) = *pos
                    && let Ok(mut ring) = self.motion_ring.lock()
                {
                    let _ = ring.record(
                        MotionSample {
                            at: sample_at,
                            dx: f64::from(x.saturating_sub(ox)),
                            dy: f64::from(y.saturating_sub(oy)),
                            origin: MotionOrigin::Physical,
                        },
                        0.0,
                    );
                }
                *pos = Some((x, y));
            }
            return self.record_physical_input_at_with_source(
                now_ms,
                TakeoverSource::PhysicalPointerMotion,
            );
        }
        let delta = if let Ok(mut pos) = self.last_physical_mouse_pos.lock() {
            match *pos {
                None => {
                    *pos = Some((x, y));
                    None
                }
                Some((ox, oy)) => {
                    *pos = Some((x, y));
                    Some((
                        f64::from(x.saturating_sub(ox)),
                        f64::from(y.saturating_sub(oy)),
                    ))
                }
            }
        } else {
            None
        };
        let Some((dx, dy)) = delta else {
            return false;
        };
        let exceeded = self
            .motion_ring
            .lock()
            .map(|mut ring| {
                ring.record(
                    MotionSample {
                        at: sample_at,
                        dx,
                        dy,
                        origin: MotionOrigin::Physical,
                    },
                    f64::from(threshold_px),
                )
            })
            .unwrap_or(false);
        if exceeded {
            self.record_physical_input_at_with_source(now_ms, TakeoverSource::PhysicalPointerMotion)
        } else {
            false
        }
    }

    pub fn record_modifier_down(&self, vk: u16) {
        if let Ok(mut g) = self.held_modifiers.lock() {
            g.insert(vk);
        }
        if let Ok(mut ledger) = self.input_ledger.lock() {
            let input = vk_to_held_input(vk);
            if let Ok(gen_id) = ledger.begin_press(input) {
                let _ = ledger.finish_press(gen_id, PressOutcome::Succeeded);
                if let Ok(mut gens) = self.modifier_gens.lock() {
                    gens.insert(vk, gen_id);
                }
            }
        }
    }

    pub fn record_modifier_up(&self, vk: u16) {
        if let Ok(mut g) = self.held_modifiers.lock() {
            g.remove(&vk);
        }
        let gen_id = self
            .modifier_gens
            .lock()
            .ok()
            .and_then(|mut m| m.remove(&vk));
        if let Some(gen_id) = gen_id
            && let Ok(mut ledger) = self.input_ledger.lock()
        {
            let plan = ledger.begin_release(ReleaseScope::Compensate(gen_id));
            let receipts: Vec<(u64, Result<(), String>)> =
                plan.entries.iter().map(|(g, _)| (*g, Ok(()))).collect();
            let _ = ledger.commit_release(&plan, &receipts);
        }
    }

    #[cfg(windows)]
    pub(crate) fn record_drag_origin(
        &self,
        button: u8,
        x: i32,
        y: i32,
        turn_generation: u64,
        clipped: bool,
    ) {
        *self.drag_origin.lock().unwrap_or_else(|e| e.into_inner()) = Some(DragOrigin {
            button,
            x,
            y,
            turn_generation,
            clipped,
            cancel_with_escape: true,
        });
    }

    /// Records a freehand canvas drag/stroke whose cleanup must release mouse buttons ONLY
    /// without injecting `VK_ESCAPE` (which cancels/deletes active shapes in Paint/canvas apps).
    #[cfg(windows)]
    pub(crate) fn record_freehand_drag_origin(
        &self,
        button: u8,
        x: i32,
        y: i32,
        turn_generation: u64,
        clipped: bool,
    ) {
        *self.drag_origin.lock().unwrap_or_else(|e| e.into_inner()) = Some(DragOrigin {
            button,
            x,
            y,
            turn_generation,
            clipped,
            cancel_with_escape: false,
        });
    }

    /// Records a synthetic held mouse button inside both the drag-origin emergency
    /// release slot (without Escape cancellation) and the 4-phase `InputLedger`.
    pub fn record_held_button_down(&self, button: skystrike_core::MouseButton, x: i32, y: i32) {
        let mask: u8 = match button {
            skystrike_core::MouseButton::Left => 1,
            skystrike_core::MouseButton::Right => 2,
            skystrike_core::MouseButton::Middle => 4,
        };
        let turn = self.turn_cancel_gen();
        {
            let mut slot = self.drag_origin.lock().unwrap_or_else(|e| e.into_inner());
            let prev_mask = slot.as_ref().map_or(0, |d| d.button);
            *slot = Some(DragOrigin {
                button: prev_mask | mask,
                x,
                y,
                turn_generation: turn,
                clipped: false,
                cancel_with_escape: false,
            });
        }
        if let Ok(mut ledger) = self.input_ledger.lock()
            && let Ok(gen_id) = ledger.begin_press(HeldInput::Button(button))
        {
            let _ = ledger.finish_press(gen_id, PressOutcome::Succeeded);
        }
    }

    // Only one of normal completion, task drop and emergency stop may own
    // the button release. Never hold this lock across SendInput (hook reentry).
    #[cfg(windows)]
    pub(crate) fn take_drag(&self, turn: u64) -> Option<DragOrigin> {
        self.drag_origin
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_if(|drag| drag.turn_generation == turn)
    }

    #[cfg(windows)]
    pub(crate) fn cancel_drag(&self, turn: u64) {
        if let Some(drag) = self.take_drag(turn) {
            Self::release_inputs(&[], Some(&drag), send_inputs, release_cursor);
        }
    }

    /// Emergency cleanup cannot verify a UIA identity. Never move to stored
    /// coordinates here, even if the physical takeover latch is clear.
    pub fn let_go_records(&self) -> (Vec<u16>, Option<(u8, i32, i32)>) {
        let mods: Vec<u16> = self
            .held_modifiers
            .lock()
            .map(|mut g| {
                let drained = g.iter().copied().collect::<Vec<_>>();
                g.clear();
                drained
            })
            .unwrap_or_default();
        let drag = self
            .drag_origin
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();

        #[cfg(windows)]
        let release_ok = Self::release_inputs(&mods, drag.as_ref(), send_inputs, release_cursor);
        #[cfg(not(windows))]
        let release_ok = true;

        if let Ok(mut gens) = self.modifier_gens.lock() {
            gens.clear();
        }
        if let Ok(mut ledger) = self.input_ledger.lock() {
            let plan = ledger.begin_release(ReleaseScope::All);
            let receipts: Vec<(u64, Result<(), String>)> = plan
                .entries
                .iter()
                .map(|(g, _)| {
                    (
                        *g,
                        if release_ok {
                            Ok(())
                        } else {
                            Err("Windows rejected emergency input release".into())
                        },
                    )
                })
                .collect();
            let _ = ledger.commit_release(&plan, &receipts);
            if release_ok {
                let _ = ledger.clear_latch_after_verified_recovery();
            }
        }
        let released_at_ns = self.now_timeline_ns();
        let input_at_ns = self.last_takeover_ns.load(Ordering::SeqCst);
        if input_at_ns != 0 && released_at_ns >= input_at_ns {
            let cleanup = if release_ok {
                CleanupStatus::Completed
            } else {
                CleanupStatus::Partial
            };
            if let Ok(mut tl) = self.timeline.lock() {
                tl.push(ControlTimelineEvent::TakeoverReleased {
                    input_at_ns,
                    released_at_ns,
                    held_after: Some(self.held_input_count()),
                    cleanup,
                });
            }
        }
        (mods, drag.map(|d| (d.button, d.x, d.y)))
    }

    #[cfg(windows)]
    pub(crate) fn release_inputs(
        mods: &[u16],
        drag: Option<&DragOrigin>,
        mut send: impl FnMut(&[windows::Win32::UI::Input::KeyboardAndMouse::INPUT]) -> usize,
        unclip: impl FnOnce() -> bool,
    ) -> bool {
        use crate::input::mouse_event;
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, MOUSEEVENTF_LEFTUP,
            MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_RIGHTUP, VIRTUAL_KEY, VK_ESCAPE,
        };
        let key = |w_vk, flags| INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: w_vk,
                    dwFlags: flags,
                    dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                    ..Default::default()
                },
            },
        };
        let mut inputs: Vec<_> = mods
            .iter()
            .map(|&vk| key(VIRTUAL_KEY(vk), KEYEVENTF_KEYUP))
            .collect();
        if let Some(origin) = drag {
            if origin.cancel_with_escape {
                // OLE QueryContinueDrag must see Escape before button-up. Both
                // edges carry our tag and never count as physical Esc presses.
                inputs.push(key(VK_ESCAPE, Default::default()));
                inputs.push(key(VK_ESCAPE, KEYEVENTF_KEYUP));
            }
            for (bit, up) in [
                (1, MOUSEEVENTF_LEFTUP),
                (2, MOUSEEVENTF_RIGHTUP),
                (4, MOUSEEVENTF_MIDDLEUP),
            ] {
                if origin.button & bit != 0 {
                    inputs.push(mouse_event(up, 0));
                }
            }
        }
        if inputs.is_empty() {
            return true;
        }
        // Retry only the missing suffix, in order, including both Escape
        // edges. Even if Windows refuses an event, attempt every release.
        let mut ok = true;
        let sent = send(&inputs);
        for event in inputs.iter().skip(sent) {
            let one = std::slice::from_ref(event);
            if send(one) != 1 && send(one) != 1 {
                ok = false;
                tracing::error!("Windows rejected emergency input release");
            }
        }
        if drag.is_some_and(|origin| origin.clipped) && !unclip() {
            tracing::error!("Windows rejected emergency cursor release");
            ok = false;
        }
        ok
    }

    /// Sends a single tagged synthetic virtual-key down/up edge for bounded `Hold`/`Release`.
    pub fn send_hold_vk_edge(vk: u16, down: bool) -> Result<(), String> {
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, VIRTUAL_KEY,
            };
            let flags = if down {
                Default::default()
            } else {
                KEYEVENTF_KEYUP
            };
            let input = INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VIRTUAL_KEY(vk),
                        dwFlags: flags,
                        dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                        ..Default::default()
                    },
                },
            };
            if send_inputs(std::slice::from_ref(&input)) == 1 {
                Ok(())
            } else {
                Err(format!("Windows SendInput rejected key edge vk=0x{vk:04X}"))
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (vk, down);
            Ok(())
        }
    }

    /// Sends a single tagged synthetic mouse-button down/up edge for bounded `Hold`/`Release`.
    pub fn send_hold_mouse_edge(
        button: skystrike_core::MouseButton,
        down: bool,
    ) -> Result<(), String> {
        #[cfg(windows)]
        {
            use crate::input::mouse_event;
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN,
                MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP,
            };
            let flag = match (button, down) {
                (skystrike_core::MouseButton::Left, true) => MOUSEEVENTF_LEFTDOWN,
                (skystrike_core::MouseButton::Left, false) => MOUSEEVENTF_LEFTUP,
                (skystrike_core::MouseButton::Right, true) => MOUSEEVENTF_RIGHTDOWN,
                (skystrike_core::MouseButton::Right, false) => MOUSEEVENTF_RIGHTUP,
                (skystrike_core::MouseButton::Middle, true) => MOUSEEVENTF_MIDDLEDOWN,
                (skystrike_core::MouseButton::Middle, false) => MOUSEEVENTF_MIDDLEUP,
            };
            let ev = mouse_event(flag, 0);
            if send_inputs(std::slice::from_ref(&ev)) == 1 {
                Ok(())
            } else {
                Err(format!(
                    "Windows SendInput rejected mouse edge button={button:?} down={down}"
                ))
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (button, down);
            Ok(())
        }
    }

    pub fn reset(&self) {
        self.abort_gen.fetch_add(1, Ordering::SeqCst);
        self.disarm_approval();
        // A turn reset is not a physical key-up. A held F8 must not be
        // interpreted as a fresh approval when the OS next auto-repeats it.
        self.aborted.store(false, Ordering::SeqCst);
        self.emergency_stop_latched.store(false, Ordering::SeqCst);
        self.abort_reason
            .store(AbortReason::None as u8, Ordering::SeqCst);
        self.user_takeover.store(false, Ordering::SeqCst);
        self.ptt_held.store(false, Ordering::SeqCst);
        self.esc_down.store(false, Ordering::SeqCst);
        self.last_esc_ms.store(0, Ordering::SeqCst);
        if let Ok(mut q) = self.ptt_events.lock() {
            q.clear();
        }
        if let Ok(mut pos) = self.last_physical_mouse_pos.lock() {
            *pos = None;
        }
    }
}

#[cfg(windows)]
pub(crate) fn send_inputs(inputs: &[windows::Win32::UI::Input::KeyboardAndMouse::INPUT]) -> usize {
    use windows::Win32::UI::Input::KeyboardAndMouse::{INPUT, SendInput};
    unsafe { SendInput(inputs, size_of::<INPUT>() as i32) as usize }
}

#[cfg(windows)]
pub(crate) fn release_cursor() -> bool {
    use windows::Win32::UI::WindowsAndMessaging::ClipCursor;
    unsafe { ClipCursor(None).or_else(|_| ClipCursor(None)).is_ok() }
}

pub fn current_cursor_pos() -> Option<(i32, i32)> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::POINT;
        use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;
        let mut pt = POINT::default();
        if unsafe { GetCursorPos(&mut pt) }.is_ok() {
            Some((pt.x, pt.y))
        } else {
            None
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(windows)]
mod win_hooks {
    use super::*;
    use std::cell::OnceCell;
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};
    use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::System::Threading::{
        GetCurrentThread, GetCurrentThreadId, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, DispatchMessageW, GetMessageW, KBDLLHOOKSTRUCT, LLKHF_INJECTED,
        LLMHF_INJECTED, MSG, MSLLHOOKSTRUCT, PM_NOREMOVE, PeekMessageW, PostThreadMessageW,
        SetWindowsHookExW, TranslateMessage, UnhookWindowsHookEx, WH_KEYBOARD_LL, WH_MOUSE_LL,
        WM_KEYDOWN, WM_KEYUP, WM_MOUSEMOVE, WM_QUIT, WM_SYSKEYDOWN, WM_SYSKEYUP,
    };

    const LLKHF_LOWER_IL_INJECTED_BIT: u32 = 0x0000_0002;
    const LLMHF_LOWER_IL_INJECTED_BIT: u32 = 0x0000_0002;

    // Low-level callbacks run on the installing thread. A restarted monitor
    // must not continue signalling the previous session's state.
    thread_local! {
        static HOOK_STATE: OnceCell<Arc<SafetyHookState>> = const { OnceCell::new() };
    }

    fn hook_state() -> Option<Arc<SafetyHookState>> {
        HOOK_STATE.with(|cell| cell.get().cloned())
    }

    unsafe extern "system" fn keyboard_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 {
            let kb = unsafe { &*(lparam.0 as *const KBDLLHOOKSTRUCT) };
            let injected = (kb.flags.0 & (LLKHF_INJECTED.0 | LLKHF_LOWER_IL_INJECTED_BIT)) != 0;
            let origin = classify_input_origin(injected, kb.dwExtraInfo);
            if origin == InputOrigin::Physical
                && let Some(state) = hook_state()
            {
                let msg = wparam.0 as u32;
                let down = matches!(msg, WM_KEYDOWN | WM_SYSKEYDOWN);
                let up = matches!(msg, WM_KEYUP | WM_SYSKEYUP);
                if (down || up) && state.physical_key(kb.vkCode, down) {
                    return LRESULT(1);
                }
            }
        }
        unsafe { CallNextHookEx(None, code, wparam, lparam) }
    }

    unsafe extern "system" fn mouse_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 {
            let ms = unsafe { &*(lparam.0 as *const MSLLHOOKSTRUCT) };
            let injected = (ms.flags & (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED_BIT)) != 0;
            let origin = classify_input_origin(injected, ms.dwExtraInfo);
            if origin == InputOrigin::Physical
                && let Some(state) = hook_state()
            {
                let msg = wparam.0 as u32;
                if msg == WM_MOUSEMOVE {
                    state.record_physical_mouse_move(origin, ms.pt.x, ms.pt.y);
                } else {
                    // Includes releases, wheels and X buttons. Overlay badge
                    // submission runs after this hook has seen the matching up.
                    state.record_physical_input();
                }
            }
        }
        unsafe { CallNextHookEx(None, code, wparam, lparam) }
    }

    /// Running `THREAD_PRIORITY_HIGHEST` low-level hook guardian.
    pub struct HookMonitor {
        thread_id: u32,
        finished: Arc<AtomicBool>,
        worker: Option<JoinHandle<()>>,
    }

    impl HookMonitor {
        pub fn start(state: Arc<SafetyHookState>) -> Result<Self, String> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<u32, String>>(1);
            let finished = Arc::new(AtomicBool::new(false));
            let finished_bg = Arc::clone(&finished);

            let worker = thread::Builder::new()
                .name("skystrike-ll-hooks".into())
                .spawn(move || unsafe {
                    HOOK_STATE.with(|cell| {
                        let _ = cell.set(state);
                    });
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
                    let mut msg = MSG::default();
                    let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);
                    let hmod = GetModuleHandleW(None).ok().map(Into::into);
                    let kh = match SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard_proc), hmod, 0) {
                        Ok(h) => h,
                        Err(e) => {
                            let _ = tx.send(Err(format!("WH_KEYBOARD_LL: {e}")));
                            finished_bg.store(true, Ordering::Release);
                            return;
                        }
                    };
                    let mh = match SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_proc), hmod, 0) {
                        Ok(h) => h,
                        Err(e) => {
                            let _ = UnhookWindowsHookEx(kh);
                            let _ = tx.send(Err(format!("WH_MOUSE_LL: {e}")));
                            finished_bg.store(true, Ordering::Release);
                            return;
                        }
                    };
                    let _ = tx.send(Ok(GetCurrentThreadId()));

                    while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
                        let _ = TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }

                    let _ = UnhookWindowsHookEx(kh);
                    let _ = UnhookWindowsHookEx(mh);
                    finished_bg.store(true, Ordering::Release);
                })
                .map_err(|e| format!("Hook thread spawn failed: {e}"))?;

            let thread_id = rx
                .recv()
                .map_err(|_| "Hook thread exited prematurely".to_string())??;
            Ok(Self {
                thread_id,
                finished,
                worker: Some(worker),
            })
        }
    }

    impl HookMonitor {
        pub fn signal_shutdown(&self) {
            if self.worker.is_some() {
                unsafe {
                    let _ = PostThreadMessageW(self.thread_id, WM_QUIT, WPARAM(0), LPARAM(0));
                }
            }
        }
        pub fn wait_until(&mut self, deadline: Instant) {
            if let Some(worker) = self.worker.take() {
                while !self.finished.load(Ordering::Acquire) || !worker.is_finished() {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return;
                    }
                    thread::sleep(remaining.min(Duration::from_millis(2)));
                }
                let _ = worker.join();
            }
        }
    }
    impl Drop for HookMonitor {
        fn drop(&mut self) {
            self.signal_shutdown();
            self.wait_until(Instant::now() + Duration::from_millis(250));
        }
    }
}

#[cfg(windows)]
pub use win_hooks::HookMonitor;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_esc_within_600ms_triggers_abort_latch_and_clear_recovers() {
        let state = SafetyHookState::new();

        // Auto-repeat while held does not trigger.
        assert!(!state.record_physical_esc(1000));
        assert!(!state.record_physical_esc(1050));
        state.record_physical_esc_up();

        // Second press >600 ms does not trip.
        assert!(!state.record_physical_esc(1700));
        state.record_physical_esc_up();
        assert_eq!(state.emergency_stop_seq(), 0);
        assert!(!state.emergency_stop_latched());

        // Third press within <=600 ms trips emergency kill + increments seq + latches.
        assert!(state.record_physical_esc(2250));
        assert!(state.is_aborted());
        assert_eq!(state.abort_reason(), AbortReason::DoubleEsc);
        assert_eq!(state.emergency_stop_seq(), 1);
        assert!(state.emergency_stop_latched());

        // Clearing latch recovers cleanly while keeping emergency_stop_seq monotonic.
        state.clear_emergency_stop_latch();
        assert!(!state.is_aborted());
        assert!(!state.emergency_stop_latched());
        assert_eq!(state.emergency_stop_seq(), 1);
    }

    #[test]
    fn ptt_right_ctrl_emits_deduplicated_edges_and_ignores_injected() {
        let state = SafetyHookState::new();
        assert!(!state.ptt_pressed());
        assert_eq!(state.ptt_edge_seq(), 0);

        // Injected Right Ctrl is ignored.
        assert!(!state.handle_physical_ptt_key(InputOrigin::OtherInjected, true));
        assert!(!state.handle_physical_ptt_key(InputOrigin::SkyStrike, true));
        assert!(!state.ptt_pressed());
        assert_eq!(state.ptt_edge_seq(), 0);

        // Physical press emits one Pressed edge; key auto-repeat is ignored.
        assert!(state.handle_physical_ptt_key(InputOrigin::Physical, true));
        assert!(!state.handle_physical_ptt_key(InputOrigin::Physical, true));
        assert!(state.ptt_pressed());
        assert_eq!(state.ptt_edge_seq(), 1);

        // Physical release emits one Released edge.
        assert!(state.handle_physical_ptt_key(InputOrigin::Physical, false));
        assert!(!state.handle_physical_ptt_key(InputOrigin::Physical, false));
        assert!(!state.ptt_pressed());
        assert_eq!(state.ptt_edge_seq(), 2);

        assert_eq!(
            state.take_ptt_events(),
            vec![PttEvent::Pressed, PttEvent::Released]
        );
        assert!(state.take_ptt_events().is_empty());
    }

    #[test]
    fn physical_only_f8_confirms_single_action_and_blocks_injected() {
        let state = SafetyHookState::new();
        state.await_approval_display(1);
        let seq0 = state.arm_approval(1).unwrap();
        let f8_0 = state.f8_approval_seq();

        // Synthetic F8 is ignored!
        assert!(!state.handle_physical_f8(InputOrigin::OtherInjected, true));
        assert!(!state.handle_physical_f8(InputOrigin::SkyStrike, true));
        assert_eq!(state.approval_sequence(), seq0);
        assert_eq!(state.f8_approval_seq(), f8_0);
        assert_eq!(state.try_consume_fresh_f8(f8_0), None);

        // Physical F8 increments both sequences & swallows keydown/keyup; repeat ignored.
        assert!(state.handle_physical_f8(InputOrigin::Physical, true));
        assert!(state.handle_physical_f8(InputOrigin::Physical, true));
        assert_eq!(state.approval_sequence(), seq0 + 1);
        assert_eq!(state.consumed_prompt_id(), 1);
        assert_eq!(state.f8_approval_seq(), f8_0 + 1);
        assert!(state.handle_physical_f8(InputOrigin::Physical, false));

        // Exactly one consumption succeeds; second attempt fails until next physical F8 press.
        assert_eq!(state.try_consume_fresh_f8(f8_0), Some(f8_0 + 1));
        assert_eq!(state.try_consume_fresh_f8(f8_0), None);

        // Unarmed physical F8 still increments dedicated f8_approval_seq for session polling.
        assert!(!state.handle_physical_f8(InputOrigin::Physical, true));
        assert_eq!(state.f8_approval_seq(), f8_0 + 2);
        assert_eq!(state.try_consume_fresh_f8(f8_0 + 1), Some(f8_0 + 2));
        assert!(!state.handle_physical_f8(InputOrigin::Physical, false));
    }

    #[cfg(windows)]
    #[test]
    fn partial_drag_cleanup_retries_releases_without_moving_after_takeover() {
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            INPUT_KEYBOARD, INPUT_MOUSE, KEYEVENTF_KEYUP, MOUSEEVENTF_LEFTUP, VK_ESCAPE,
        };
        let state = SafetyHookState::new();
        state.set_driving(true);
        let drag = DragOrigin {
            button: 1,
            x: 20,
            y: 30,
            turn_generation: state.turn_cancel_gen(),
            clipped: true,
            cancel_with_escape: true,
        };
        let mut calls = 0;
        let mut unclipped = false;
        assert!(SafetyHookState::release_inputs(
            &[0x10, 0x11],
            Some(&drag),
            |events| {
                calls += 1;
                match calls {
                    1 => {
                        assert_eq!(events.len(), 5);
                        assert!(state.record_physical_input());
                        assert!(state.take_physical_takeover());
                    }
                    2 => {
                        assert_eq!(events[0].r#type, INPUT_KEYBOARD);
                        assert_eq!(unsafe { events[0].Anonymous.ki.dwFlags }, KEYEVENTF_KEYUP);
                    }
                    3 | 4 => {
                        assert_eq!(events[0].r#type, INPUT_KEYBOARD);
                        let key = unsafe { events[0].Anonymous.ki };
                        assert_eq!(key.wVk, VK_ESCAPE);
                        assert_eq!(key.dwFlags.contains(KEYEVENTF_KEYUP), calls == 4);
                        let origin = classify_input_origin(true, key.dwExtraInfo);
                        assert_eq!(origin, InputOrigin::SkyStrike);
                        assert!(!state.handle_physical_input_origin(origin, 100));
                    }
                    5 => {
                        assert_eq!(events[0].r#type, INPUT_MOUSE);
                        assert_eq!(
                            unsafe { events[0].Anonymous.mi.dwFlags },
                            MOUSEEVENTF_LEFTUP
                        );
                    }
                    _ => panic!("Unexpected cleanup retry"),
                }
                1
            },
            || {
                unclipped = true;
                true
            }
        ));
        assert_eq!(calls, 5);
        assert!(unclipped);
        assert_eq!(state.esc_press_seq(), 0);
        assert!(!state.is_aborted());
    }

    #[test]
    fn physical_takeover_filters_injected_vs_physical_mouse_and_keyboard() {
        let state = SafetyHookState::new();
        state.set_driving_at(true, 1000);

        // Only callers opting into an explicit displacement threshold filter jitter.
        *state.last_physical_mouse_pos.lock().unwrap() = None;
        assert!(!state.record_physical_mouse_move_at(InputOrigin::Physical, 100, 100, 16, 1200));
        assert!(!state.physical_takeover_detected());

        // Injected / SkyStrike events are ignored.
        assert!(!state.record_physical_mouse_move_at(InputOrigin::SkyStrike, 400, 400, 16, 1600));
        assert!(!state.record_physical_mouse_move_at(
            InputOrigin::OtherInjected,
            400,
            400,
            16,
            1600
        ));
        assert!(!state.handle_physical_input_origin(InputOrigin::SkyStrike, 1600));
        assert!(!state.physical_takeover_detected());

        // Tiny physical jitter (<= 16 px) does not trip.
        assert!(!state.record_physical_mouse_move_at(InputOrigin::Physical, 110, 105, 16, 1650));
        assert!(!state.physical_takeover_detected());

        // Deliberate physical mouse movement (> 16 px) trips takeover!
        assert!(state.record_physical_mouse_move_at(InputOrigin::Physical, 140, 105, 16, 1700));
        assert!(state.physical_takeover_detected());
        assert!(state.take_physical_takeover());
        assert!(!state.physical_takeover_detected());

        // Physical keyboard input during Drive also trips takeover.
        assert!(state.handle_physical_input_origin(InputOrigin::Physical, 1800));
        assert!(state.take_physical_takeover());
    }

    #[test]
    fn held_f8_does_not_rearm_on_a_turn_reset() {
        let state = SafetyHookState::new();
        assert!(!state.handle_physical_f8(InputOrigin::Physical, true));
        let before = state.f8_approval_seq();
        state.reset();
        state.await_approval_display(1);
        state.arm_approval(1).unwrap();
        assert!(!state.handle_physical_f8(InputOrigin::Physical, true));
        assert_eq!(state.try_consume_fresh_f8(before), None);
        state.handle_physical_f8(InputOrigin::Physical, false);
        assert!(state.handle_physical_f8(InputOrigin::Physical, true));
        assert_eq!(state.try_consume_fresh_f8(before), Some(before + 1));
    }

    #[test]
    fn takeover_is_immediate_and_generation_survives_reset() {
        let state = SafetyHookState::new();
        state.set_driving_at(true, 1000);
        let initial = state.turn_cancel_gen();
        assert!(state.record_physical_input_at(1000));
        assert!(state.take_physical_takeover());
        assert!(state.turn_cancel_gen() > initial);
        assert!(state.record_physical_mouse_move(InputOrigin::Physical, 1, 1));
        let gen_before_stop = state.turn_cancel_gen();
        state.abort_with(AbortReason::StopRequested);
        state.reset();
        assert!(state.turn_cancel_gen() > gen_before_stop);
        assert_eq!(
            classify_input_origin(false, SKYSTRIKE_EXTRA_INFO),
            InputOrigin::Physical
        );
    }

    #[test]
    fn f8_before_display_is_neither_approval_nor_takeover_even_when_held() {
        let state = SafetyHookState::new();
        let start = state.begin_input_turn(false);
        state.await_approval_display(1);
        assert!(state.physical_key(0x77, true));
        assert_eq!(state.approval_sequence(), 0);
        let armed = state.arm_approval(1).unwrap();
        assert!(state.physical_key(0x77, true));
        assert!(state.physical_key(0x77, false));
        assert_eq!(state.approval_sequence(), armed);
        assert!(state.physical_key(0x77, true));
        assert!(state.physical_key(0x77, false));
        assert_eq!(state.approval_sequence(), armed + 1);
        assert_eq!(state.turn_cancel_gen(), start);
    }

    #[test]
    fn paused_f8_callback_cannot_consume_a_replacement_prompt() {
        use std::{sync::mpsc, time::Duration};
        let state = SafetyHookState::new();
        state.await_approval_display(1);
        state.arm_approval(1).unwrap();
        let (latched, paused) = mpsc::channel();
        let (resume, ready) = mpsc::channel();
        let timeout = Duration::from_secs(5);
        std::thread::scope(|scope| {
            let hook = &state;
            let callback = scope.spawn(move || {
                hook.physical_f8_edge(true, || {
                    latched.send(()).unwrap();
                    ready.recv_timeout(timeout).unwrap();
                })
            });
            paused.recv_timeout(timeout).unwrap();
            state.disarm_approval();
            state.await_approval_display(2);
            assert!(state.arm_approval(1).is_err());
            state.arm_approval(2).unwrap();
            resume.send(()).unwrap();
            assert!(callback.join().unwrap());
        });
        assert_eq!(state.consumed_prompt_id(), 0);
        assert_eq!(state.approval_sequence(), 0);
        assert_eq!(state.f8_approval_seq(), 0);
        assert!(state.physical_key(0x77, true)); // still held
        assert_eq!(state.armed_prompt_id.load(Ordering::Acquire), 2);
        assert!(state.physical_key(0x77, false));
        assert!(state.physical_key(0x77, true));
        assert_eq!(state.consumed_prompt_id(), 2);
        assert_eq!(state.approval_sequence(), 1);
    }

    #[test]
    fn only_submission_release_ptt_and_armed_f8_are_exempt() {
        let state = SafetyHookState::new();
        state.physical_key(0x0d, true);
        let start = state.begin_input_turn(true);
        state.physical_key(0x0d, false);
        state.physical_key(0xa3, true);
        state.physical_key(0xa3, false);
        state.await_approval_display(1);
        state.arm_approval(1).unwrap();
        assert!(state.physical_key(0x77, true));
        assert!(state.physical_key(0x77, false));
        assert_eq!(state.turn_cancel_gen(), start);
        state.physical_key(0x77, true);
        assert!(state.take_physical_takeover());
        state.physical_key(0x0d, true);
        assert!(state.take_physical_takeover());
        assert!(state.turn_cancel_gen() > start);
    }
}
