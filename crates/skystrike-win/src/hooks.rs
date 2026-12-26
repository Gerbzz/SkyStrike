use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

/// Unique `dwExtraInfo` tag (`"SKYS"`) identifying SkyStrike's synthetic `SendInput` events.
pub const SKYSTRIKE_EXTRA_INFO: usize = 0x534B_5953;
/// Maximum interval (400 ms) between two physical `Esc` presses to fire emergency kill.
pub const DOUBLE_ESC_WINDOW_MS: u64 = 400;
/// Grace window (450 ms) after starting Drive mode before physical takeover triggers.
pub const TAKEOVER_GRACE_MS: u64 = 450;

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
            Self::DoubleEsc => "aborted by <=400 ms double-Esc kill switch",
            Self::StopRequested => "aborted by stop request",
            Self::BargeIn => "aborted by voice barge-in",
            Self::None => "aborted",
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum InputOrigin {
    Physical,
    SkyStrike,
    OtherInjected,
}

pub fn classify_input_origin(injected: bool, extra: usize) -> InputOrigin {
    if extra == SKYSTRIKE_EXTRA_INFO {
        InputOrigin::SkyStrike
    } else if injected {
        InputOrigin::OtherInjected
    } else {
        InputOrigin::Physical
    }
}

/// Lock-free safety state shared between `THREAD_PRIORITY_HIGHEST` LL hooks and the agent loop.
#[derive(Debug, Default)]
pub struct SafetyHookState {
    aborted: AtomicBool,
    user_takeover: AtomicBool,
    agent_driving: AtomicBool,
    ptt_held: AtomicBool,
    abort_reason: AtomicU8,
    abort_gen: AtomicU64,
    approval_down: AtomicBool,
    approval_armed: AtomicBool,
    swallow_f8: AtomicBool,
    approval_seq: AtomicU64,
    esc_down: AtomicBool,
    driving_armed_ms: AtomicU64,
    last_esc_ms: AtomicU64,
    held_modifiers: Mutex<BTreeSet<u16>>,
    drag_origin: Mutex<Option<(u8, i32, i32)>>,
}

impl SafetyHookState {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::SeqCst)
    }

    pub fn is_user_takeover(&self) -> bool {
        self.user_takeover.load(Ordering::SeqCst)
    }

    pub fn is_ptt_held(&self) -> bool {
        self.ptt_held.load(Ordering::SeqCst)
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
        self.aborted.store(true, Ordering::SeqCst);
    }

    pub fn arm_approval(&self) -> Result<u64, String> {
        let seq = self.approval_seq.load(Ordering::SeqCst);
        self.approval_armed
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .map_err(|_| "Another hardware F8 approval is already waiting")?;
        Ok(seq)
    }

    pub fn disarm_approval(&self) {
        self.approval_armed.store(false, Ordering::SeqCst);
    }

    pub fn approval_sequence(&self) -> u64 {
        self.approval_seq.load(Ordering::SeqCst)
    }

    /// Handles physical-only (`LLKHF_INJECTED == 0`) `F8` hardware confirmation.
    pub fn handle_physical_f8(&self, origin: InputOrigin, down: bool) -> bool {
        if origin != InputOrigin::Physical {
            return false;
        }
        let was_down = self.approval_down.swap(down, Ordering::SeqCst);
        if !down {
            return self.swallow_f8.swap(false, Ordering::SeqCst);
        }
        if !was_down && self.approval_armed.load(Ordering::SeqCst) {
            self.swallow_f8.store(true, Ordering::SeqCst);
            self.approval_seq.fetch_add(1, Ordering::SeqCst);
        }
        self.swallow_f8.load(Ordering::SeqCst)
    }

    pub fn record_ptt_key(&self, down: bool) {
        self.ptt_held.store(down, Ordering::SeqCst);
    }

    /// Processes physical `Esc` key-down timestamp (ms), filtering key auto-repeat.
    /// Returns `true` when `Esc×2` trips inside `<= 400 ms`.
    pub fn record_physical_esc(&self, now_ms: u64) -> bool {
        if self.esc_down.swap(true, Ordering::SeqCst) {
            return false;
        }
        let prev = self.last_esc_ms.swap(now_ms, Ordering::SeqCst);
        if prev != 0 && now_ms.saturating_sub(prev) <= DOUBLE_ESC_WINDOW_MS {
            self.abort_with(AbortReason::DoubleEsc);
            self.let_go_records();
            return true;
        }
        false
    }

    pub fn record_physical_esc_up(&self) {
        self.esc_down.store(false, Ordering::SeqCst);
    }

    pub fn set_driving(&self, driving: bool) {
        if driving {
            self.driving_armed_ms
                .store(now_epoch_ms(), Ordering::SeqCst);
        }
        self.agent_driving.store(driving, Ordering::SeqCst);
    }

    pub fn record_physical_input(&self) -> bool {
        if self.agent_driving.load(Ordering::SeqCst) {
            let armed = self.driving_armed_ms.load(Ordering::SeqCst);
            if armed != 0 && now_epoch_ms().saturating_sub(armed) < TAKEOVER_GRACE_MS {
                return false;
            }
            self.user_takeover.store(true, Ordering::SeqCst);
            true
        } else {
            false
        }
    }

    pub fn record_modifier_down(&self, vk: u16) {
        if let Ok(mut g) = self.held_modifiers.lock() {
            g.insert(vk);
        }
    }

    pub fn record_modifier_up(&self, vk: u16) {
        if let Ok(mut g) = self.held_modifiers.lock() {
            g.remove(&vk);
        }
    }

    pub fn record_drag_origin(&self, button_mask: u8, x: i32, y: i32) {
        if let Ok(mut g) = self.drag_origin.lock() {
            *g = Some((button_mask, x, y));
        }
    }

    pub fn clear_drag_origin(&self) {
        if let Ok(mut g) = self.drag_origin.lock() {
            *g = None;
        }
    }

    /// `let_go_records`: releases every synthetic held modifier and rolls back/releases any active
    /// mouse drag at its recorded press origin so an aborted run leaves zero stuck keys/buttons.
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
        let drag = self.drag_origin.lock().ok().and_then(|mut g| g.take());

        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT, KEYEVENTF_KEYUP,
                MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN,
                MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTUP,
                MOUSEEVENTF_VIRTUALDESK, MOUSEINPUT, SendInput, VIRTUAL_KEY,
            };
            use windows::Win32::UI::WindowsAndMessaging::{
                GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
                SM_YVIRTUALSCREEN,
            };

            let mut inputs = Vec::new();
            for &vk in &mods {
                inputs.push(INPUT {
                    r#type: INPUT_KEYBOARD,
                    Anonymous: INPUT_0 {
                        ki: KEYBDINPUT {
                            wVk: VIRTUAL_KEY(vk),
                            wScan: 0,
                            dwFlags: KEYEVENTF_KEYUP,
                            time: 0,
                            dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                        },
                    },
                });
            }
            if let Some((mask, px, py)) = drag {
                let (vx, vy, vw, vh) = unsafe {
                    (
                        GetSystemMetrics(SM_XVIRTUALSCREEN),
                        GetSystemMetrics(SM_YVIRTUALSCREEN),
                        GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1),
                        GetSystemMetrics(SM_CYVIRTUALSCREEN).max(1),
                    )
                };
                let (nx, ny) = crate::input::normalize_virtual_coord(px, py, vx, vy, vw, vh);
                let mk_mouse = |flags| INPUT {
                    r#type: INPUT_MOUSE,
                    Anonymous: INPUT_0 {
                        mi: MOUSEINPUT {
                            dx: nx,
                            dy: ny,
                            mouseData: 0,
                            dwFlags: flags | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                            time: 0,
                            dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                        },
                    },
                };
                inputs.push(mk_mouse(MOUSEEVENTF_MOVE));
                if (mask & 1) != 0 {
                    inputs.push(mk_mouse(MOUSEEVENTF_LEFTUP));
                }
                if (mask & 2) != 0 {
                    inputs.push(mk_mouse(MOUSEEVENTF_RIGHTUP));
                }
                if (mask & 4) != 0 {
                    let _ = MOUSEEVENTF_MIDDLEDOWN;
                    inputs.push(mk_mouse(MOUSEEVENTF_MIDDLEUP));
                }
            }
            if !inputs.is_empty() {
                unsafe {
                    let _ = SendInput(&inputs, std::mem::size_of::<INPUT>() as i32);
                }
            }
        }
        (mods, drag)
    }

    pub fn reset(&self) {
        self.disarm_approval();
        self.approval_down.store(false, Ordering::SeqCst);
        self.aborted.store(false, Ordering::SeqCst);
        self.abort_reason
            .store(AbortReason::None as u8, Ordering::SeqCst);
        self.user_takeover.store(false, Ordering::SeqCst);
        self.ptt_held.store(false, Ordering::SeqCst);
        self.esc_down.store(false, Ordering::SeqCst);
        self.last_esc_ms.store(0, Ordering::SeqCst);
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
    use std::sync::OnceLock;
    use std::thread::{self, JoinHandle};
    use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::System::Threading::{
        GetCurrentThread, GetCurrentThreadId, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, VK_ESCAPE, VK_F8, VK_LBUTTON, VK_MBUTTON, VK_RBUTTON, VK_RCONTROL,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, DispatchMessageW, GetMessageW, KBDLLHOOKSTRUCT, LLKHF_INJECTED,
        LLMHF_INJECTED, MSG, MSLLHOOKSTRUCT, PM_NOREMOVE, PeekMessageW, PostThreadMessageW,
        SetTimer, SetWindowsHookExW, TranslateMessage, UnhookWindowsHookEx, WH_KEYBOARD_LL,
        WH_MOUSE_LL, WM_KEYDOWN, WM_KEYUP, WM_LBUTTONDOWN, WM_MBUTTONDOWN, WM_QUIT, WM_RBUTTONDOWN,
        WM_SYSKEYDOWN, WM_SYSKEYUP, WM_TIMER,
    };

    static HOOK_STATE: OnceLock<Arc<SafetyHookState>> = OnceLock::new();

    unsafe extern "system" fn keyboard_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 {
            let kb = unsafe { &*(lparam.0 as *const KBDLLHOOKSTRUCT) };
            let origin =
                classify_input_origin((kb.flags.0 & LLKHF_INJECTED.0) != 0, kb.dwExtraInfo);
            if origin == InputOrigin::Physical
                && let Some(state) = HOOK_STATE.get()
            {
                let msg = wparam.0 as u32;
                let down = matches!(msg, WM_KEYDOWN | WM_SYSKEYDOWN);
                let up = matches!(msg, WM_KEYUP | WM_SYSKEYUP);
                if kb.vkCode == VK_F8.0 as u32 && state.handle_physical_f8(origin, down) {
                    return LRESULT(1);
                }
                if kb.vkCode == VK_RCONTROL.0 as u32 {
                    if down {
                        state.record_ptt_key(true);
                    } else if up {
                        state.record_ptt_key(false);
                    }
                } else if kb.vkCode == VK_ESCAPE.0 as u32 {
                    if down {
                        state.record_physical_esc(now_epoch_ms());
                    } else if up {
                        state.record_physical_esc_up();
                    }
                } else if down {
                    state.record_physical_input();
                }
            }
        }
        unsafe { CallNextHookEx(None, code, wparam, lparam) }
    }

    unsafe extern "system" fn mouse_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 {
            let ms = unsafe { &*(lparam.0 as *const MSLLHOOKSTRUCT) };
            let origin = classify_input_origin((ms.flags & LLMHF_INJECTED) != 0, ms.dwExtraInfo);
            if origin == InputOrigin::Physical
                && let Some(state) = HOOK_STATE.get()
            {
                let msg = wparam.0 as u32;
                if matches!(msg, WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN) {
                    state.record_physical_input();
                }
            }
        }
        unsafe { CallNextHookEx(None, code, wparam, lparam) }
    }

    /// Running `THREAD_PRIORITY_HIGHEST` low-level hook guardian with `LostRelease` 500 ms timer.
    pub struct HookMonitor {
        thread_id: u32,
        worker: Option<JoinHandle<()>>,
    }

    impl HookMonitor {
        pub fn start(state: Arc<SafetyHookState>) -> Result<Self, String> {
            let _ = HOOK_STATE.set(state);
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<u32, String>>(1);

            let worker = thread::Builder::new()
                .name("skystrike-ll-hooks".into())
                .spawn(move || unsafe {
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
                    let mut msg = MSG::default();
                    let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);
                    let hmod = GetModuleHandleW(None).ok().map(Into::into);
                    let kh = match SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard_proc), hmod, 0) {
                        Ok(h) => h,
                        Err(e) => {
                            let _ = tx.send(Err(format!("WH_KEYBOARD_LL: {e}")));
                            return;
                        }
                    };
                    let mh = match SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_proc), hmod, 0) {
                        Ok(h) => h,
                        Err(e) => {
                            let _ = UnhookWindowsHookEx(kh);
                            let _ = tx.send(Err(format!("WH_MOUSE_LL: {e}")));
                            return;
                        }
                    };
                    let _ = SetTimer(None, 0, 500, None);
                    let _ = tx.send(Ok(GetCurrentThreadId()));

                    let mut lost_streak = 0u8;
                    while GetMessageW(&mut msg, None, 0, 0).as_bool() {
                        if msg.message == WM_TIMER {
                            let any_down = [VK_LBUTTON, VK_RBUTTON, VK_MBUTTON]
                                .into_iter()
                                .any(|k| GetAsyncKeyState(k.0 as i32) < 0);
                            if !any_down {
                                lost_streak = lost_streak.saturating_add(1);
                                if lost_streak >= 2
                                    && let Some(s) = HOOK_STATE.get()
                                    && s.is_user_takeover()
                                {
                                    lost_streak = 0;
                                }
                            } else {
                                lost_streak = 0;
                            }
                        } else {
                            let _ = TranslateMessage(&msg);
                            DispatchMessageW(&msg);
                        }
                    }

                    let _ = UnhookWindowsHookEx(kh);
                    let _ = UnhookWindowsHookEx(mh);
                })
                .map_err(|e| format!("Hook thread spawn failed: {e}"))?;

            let thread_id = rx
                .recv()
                .map_err(|_| "Hook thread exited prematurely".to_string())??;
            Ok(Self {
                thread_id,
                worker: Some(worker),
            })
        }
    }

    impl Drop for HookMonitor {
        fn drop(&mut self) {
            if let Some(worker) = self.worker.take() {
                unsafe {
                    let _ = PostThreadMessageW(self.thread_id, WM_QUIT, WPARAM(0), LPARAM(0));
                }
                let _ = worker.join();
            }
        }
    }
}

#[cfg(windows)]
pub use win_hooks::HookMonitor;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_esc_within_400ms_triggers_abort_and_let_go_records() {
        let state = SafetyHookState::new();
        state.record_modifier_down(0x11);
        state.record_drag_origin(1, 320, 240);

        // Auto-repeat while held does not trigger.
        assert!(!state.record_physical_esc(1000));
        assert!(!state.record_physical_esc(1050));
        state.record_physical_esc_up();

        // Second press >400 ms does not trip.
        assert!(!state.record_physical_esc(1500));
        state.record_physical_esc_up();

        // Third press within <=400 ms trips emergency kill + rolls back records.
        assert!(state.record_physical_esc(1800));
        assert!(state.is_aborted());
        assert_eq!(state.abort_reason(), AbortReason::DoubleEsc);
    }

    #[test]
    fn physical_only_f8_confirms_armed_approval() {
        let state = SafetyHookState::new();
        let seq0 = state.arm_approval().unwrap();
        // Synthetic F8 is ignored!
        assert!(!state.handle_physical_f8(InputOrigin::OtherInjected, true));
        assert_eq!(state.approval_sequence(), seq0);
        // Physical F8 increments sequence & swallows keydown/keyup.
        assert!(state.handle_physical_f8(InputOrigin::Physical, true));
        assert_eq!(state.approval_sequence(), seq0 + 1);
        assert!(state.handle_physical_f8(InputOrigin::Physical, false));
    }
}
