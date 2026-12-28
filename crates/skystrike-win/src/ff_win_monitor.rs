//! Windows low-level user-input monitor (`WH_KEYBOARD_LL` + `WH_MOUSE_LL`) and
//! live Win32 process/window probe (`OpenProcess`, `GetProcessTimes`,
//! `EnumWindows`, `DwmGetWindowAttribute`).
//!
//! Clean-room Rust 2024 port of Freefall's `clients/windows/src/win/monitor.rs`
//! and `clients/windows/src/win/probe.rs`, integrated with [`crate::ff_win_hooks`]
//! and [`crate::ff_win_winlist`].
//!
//! - **Monitor**: installs listen-only `WH_KEYBOARD_LL` and `WH_MOUSE_LL` hooks
//!   on a dedicated Win32 message-loop thread. Every event is passed along via
//!   `CallNextHookEx`, while a copy is forwarded over an `mpsc` channel. Losing
//!   the hook loop (`GetMessageW == -1`) never spins: it latches `lost`, makes
//!   [`user_input_count`] return `u64::MAX`, and synthesizes fail-safe `Esc×2`
//!   events on [`Monitor::drain`].
//! - **Probe**: reads live process creation timestamps (`FILETIME`), executable
//!   image paths, z-ordered top-level windows (with DWM cloak/frame bounds,
//!   display affinity, and Store/UWP `ApplicationFrameHost` re-attribution),
//!   and unoccluded password-manager rectangles.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::ff_win_hooks::{self, UserEvent};
use crate::ff_win_winlist::ProcessProbe;

/// Isolated state backing the process-wide input monitor (also directly
/// unit-testable without installing live OS hooks).
struct MonitorState {
    sink: OnceLock<Mutex<Option<Sender<UserEvent>>>>,
    lost: AtomicBool,
    clock: OnceLock<Instant>,
    user_input: AtomicU64,
}

impl MonitorState {
    const fn new() -> Self {
        Self {
            sink: OnceLock::new(),
            lost: AtomicBool::new(false),
            clock: OnceLock::new(),
            user_input: AtomicU64::new(0),
        }
    }

    fn now(&self) -> f64 {
        self.clock.get_or_init(Instant::now).elapsed().as_secs_f64()
    }

    fn user_input_count(&self) -> u64 {
        if self.lost.load(Ordering::SeqCst) {
            return u64::MAX;
        }
        self.user_input.load(Ordering::SeqCst)
    }

    fn attach_sender(&self, tx: Sender<UserEvent>) -> Result<(), String> {
        let sink = self.sink.get_or_init(|| Mutex::new(None));
        *sink.lock().map_err(|_| "monitor: poisoned".to_string())? = Some(tx);
        self.lost.store(false, Ordering::SeqCst);
        self.now();
        Ok(())
    }

    fn detach_sender(&self) {
        if let Some(sink) = self.sink.get()
            && let Ok(mut guard) = sink.lock()
        {
            *guard = None;
        }
    }

    fn mark_lost(&self) {
        self.lost.store(true, Ordering::SeqCst);
    }

    fn forward(&self, event: Option<UserEvent>) {
        if let Some(e) = &event
            && ff_win_hooks::counts_as_user_input(e)
        {
            self.user_input.fetch_add(1, Ordering::SeqCst);
        }
        if let (Some(e), Some(sink)) = (event, self.sink.get())
            && let Ok(guard) = sink.lock()
            && let Some(tx) = guard.as_ref()
        {
            let _ = tx.send(e);
        }
    }

    fn drain_from(&self, rx: &Receiver<UserEvent>) -> Vec<UserEvent> {
        let mut events: Vec<UserEvent> = rx.try_iter().collect();
        if self.lost.swap(false, Ordering::SeqCst) {
            events.extend(ff_win_hooks::hooks_lost(self.now()));
        }
        events
    }
}

static STATE: MonitorState = MonitorState::new();

/// Count of untagged user key/button presses and scrolls seen by [`Monitor`];
/// returns `u64::MAX` once the hooks are lost so typing loops abort immediately
/// because emergency `Esc×2` can no longer be observed.
pub fn user_input_count() -> u64 {
    STATE.user_input_count()
}

/// [`start_time`] memoized per PID for a single enumeration pass (a UIA tree or
/// window list references thousands of nodes from a handful of processes).
pub fn memo_start_time() -> impl Fn(u32) -> Option<u64> {
    let seen = RefCell::new(HashMap::new());
    move |pid| {
        *seen
            .borrow_mut()
            .entry(pid)
            .or_insert_with(|| start_time(pid))
    }
}

/// Live process probe implementing [`ProcessProbe`] for frame-guard checks.
#[derive(Debug, Default, Clone, Copy)]
pub struct WinProbe;

impl ProcessProbe for WinProbe {
    fn start_time(&self, pid: u32) -> Option<u64> {
        start_time(pid)
    }
}

#[cfg(windows)]
mod win_impl {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::sync::mpsc::{Receiver, channel};
    use std::time::Duration;

    use windows::Win32::Foundation::{
        CloseHandle, FILETIME, HANDLE, HWND, LPARAM, LRESULT, RECT, WAIT_TIMEOUT, WPARAM,
    };
    use windows::Win32::Graphics::Dwm::{
        DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::System::Threading::{
        GetCurrentThreadId, GetProcessTimes, OpenProcess, PROCESS_NAME_WIN32,
        PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE, QueryFullProcessImageNameW,
        WaitForSingleObject,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, DispatchMessageW, EnumChildWindows, EnumWindows, GWL_EXSTYLE,
        GetClassNameW, GetMessageW, GetWindowDisplayAffinity, GetWindowLongPtrW, GetWindowRect,
        GetWindowTextW, GetWindowThreadProcessId, HC_ACTION, IsIconic, IsWindowVisible,
        KBDLLHOOKSTRUCT, LLKHF_INJECTED, LLMHF_INJECTED, MSG, MSLLHOOKSTRUCT, PM_NOREMOVE,
        PeekMessageW, PostThreadMessageW, SetWindowsHookExW, TranslateMessage, UnhookWindowsHookEx,
        WH_KEYBOARD_LL, WH_MOUSE_LL, WM_QUIT, WS_EX_APPWINDOW, WS_EX_LAYERED, WS_EX_TOOLWINDOW,
        WS_EX_TRANSPARENT,
    };
    use windows::core::{BOOL, PWSTR};

    use super::{STATE, memo_start_time};
    use crate::ff_win_hooks::{self, Pumped, UserEvent};
    use crate::ff_win_winlist::{self, RawWindow, WindowInfo};

    const LLKHF_LOWER_IL_INJECTED_BIT: u32 = 0x0000_0002;
    const LLMHF_LOWER_IL_INJECTED_BIT: u32 = 0x0000_0002;
    const HOOK_START_TIMEOUT: Duration = Duration::from_secs(5);

    unsafe extern "system" fn keyboard(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code == HC_ACTION as i32 {
            // SAFETY: for HC_ACTION, lparam points to a valid KBDLLHOOKSTRUCT.
            let k = unsafe { &*(lparam.0 as *const KBDLLHOOKSTRUCT) };
            let injected = (k.flags.0 & (LLKHF_INJECTED.0 | LLKHF_LOWER_IL_INJECTED_BIT)) != 0;
            let extra = ff_win_hooks::sanitize_hook_extra(injected, k.dwExtraInfo);
            STATE.forward(ff_win_hooks::keyboard(
                wparam.0 as u32,
                k.vkCode,
                extra,
                STATE.now(),
            ));
        }
        // SAFETY: always pass the event on; the monitor never swallows input.
        unsafe { CallNextHookEx(None, code, wparam, lparam) }
    }

    unsafe extern "system" fn mouse(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code == HC_ACTION as i32 {
            // SAFETY: for HC_ACTION, lparam points to a valid MSLLHOOKSTRUCT.
            let m = unsafe { &*(lparam.0 as *const MSLLHOOKSTRUCT) };
            let injected = (m.flags & (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED_BIT)) != 0;
            let extra = ff_win_hooks::sanitize_hook_extra(injected, m.dwExtraInfo);
            STATE.forward(ff_win_hooks::mouse(wparam.0 as u32, extra, STATE.now()));
        }
        // SAFETY: always pass the event on; the monitor never swallows input.
        unsafe { CallNextHookEx(None, code, wparam, lparam) }
    }

    /// Running process-wide low-level input monitor (`WH_KEYBOARD_LL` +
    /// `WH_MOUSE_LL`). One active instance per process.
    pub struct Monitor {
        rx: Receiver<UserEvent>,
        thread: u32,
    }

    impl Monitor {
        /// Installs both low-level hooks on a dedicated message-loop thread.
        pub fn start() -> Result<Monitor, String> {
            let (tx, rx) = channel();
            STATE.attach_sender(tx)?;
            let (ready_tx, ready_rx) = channel::<Result<u32, String>>();

            std::thread::Builder::new()
                .name("skystrike-ff-input-monitor".into())
                .spawn(move || {
                    // SAFETY: hooks are installed, pumped, and unhooked on this thread.
                    unsafe {
                        let mut msg = MSG::default();
                        // Materialize the thread message queue before publishing thread_id
                        // so Drop::drop's PostThreadMessageW(WM_QUIT) cannot race startup.
                        let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);

                        let module = GetModuleHandleW(None).ok().map(Into::into);
                        let kb = SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard), module, 0);
                        let ms = SetWindowsHookExW(WH_MOUSE_LL, Some(mouse), module, 0);
                        let (kb, ms) = match (kb, ms) {
                            (Ok(kb), Ok(ms)) => (kb, ms),
                            (kb, ms) => {
                                if let Ok(h) = kb {
                                    let _ = UnhookWindowsHookEx(h);
                                }
                                if let Ok(h) = ms {
                                    let _ = UnhookWindowsHookEx(h);
                                }
                                let _ = ready_tx.send(Err(
                                    "monitor: cannot install the low-level hooks".into(),
                                ));
                                return;
                            }
                        };

                        let _ = ready_tx.send(Ok(GetCurrentThreadId()));

                        loop {
                            match ff_win_hooks::pumped(GetMessageW(&mut msg, None, 0, 0).0) {
                                Pumped::Message => {
                                    let _ = TranslateMessage(&msg);
                                    DispatchMessageW(&msg);
                                }
                                Pumped::Quit => break,
                                Pumped::Failed => {
                                    // Never spin on -1: end the loop and fail-safe the session.
                                    STATE.mark_lost();
                                    break;
                                }
                            }
                        }

                        let _ = UnhookWindowsHookEx(kb);
                        let _ = UnhookWindowsHookEx(ms);
                    }
                })
                .map_err(|e| format!("monitor: {e}"))?;

            let thread = ready_rx
                .recv_timeout(HOOK_START_TIMEOUT)
                .map_err(|_| "monitor: hook thread did not start".to_string())??;
            Ok(Monitor { rx, thread })
        }

        /// Win32 thread ID running the hook message loop.
        pub fn thread_id(&self) -> u32 {
            self.thread
        }

        /// Everything the user did since the last call. If the hook thread died,
        /// `Esc×2` can no longer be seen: synthesizes it fail-safely.
        pub fn drain(&self) -> Vec<UserEvent> {
            STATE.drain_from(&self.rx)
        }
    }

    impl Drop for Monitor {
        fn drop(&mut self) {
            STATE.detach_sender();
            // SAFETY: ends the hook thread's message loop; the thread unhooks itself.
            unsafe {
                let _ = PostThreadMessageW(self.thread, WM_QUIT, WPARAM(0), LPARAM(0));
            }
        }
    }

    struct Process(HANDLE);

    impl Drop for Process {
        fn drop(&mut self) {
            // SAFETY: the handle came from OpenProcess and is closed exactly once.
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }

    fn open(pid: u32) -> Option<Process> {
        if pid == 0 {
            return None;
        }
        // SAFETY: query access plus SYNCHRONIZE (to distinguish a live process from
        // an exited one whose handle is still open); ownership transfers to Process.
        unsafe {
            OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
                false,
                pid,
            )
        }
        .ok()
        .map(Process)
    }

    /// Creation time of a running process (`FILETIME` 100 ns ticks since 1601),
    /// or `None` when the PID is gone, has exited, or cannot be opened.
    pub fn start_time(pid: u32) -> Option<u64> {
        let p = open(pid)?;
        // A process kernel object outlives its process while any handle remains open.
        // Signaled means exited (GetProcessTimes' exit time is undefined while running).
        // SAFETY: zero-timeout wait on an owned process handle.
        if unsafe { WaitForSingleObject(p.0, 0) } != WAIT_TIMEOUT {
            return None;
        }
        let (mut created, mut exited, mut kernel, mut user) = (
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
        );
        // SAFETY: four valid out pointers for the duration of the call.
        unsafe { GetProcessTimes(p.0, &mut created, &mut exited, &mut kernel, &mut user) }.ok()?;
        let t = ff_win_winlist::filetime(created.dwLowDateTime, created.dwHighDateTime);
        (t != 0).then_some(t)
    }

    /// Full Win32 image path of a process (used for `--private NAME` matching).
    pub fn image_path(pid: u32) -> Option<String> {
        let p = open(pid)?;
        let mut buf = vec![0u16; 1024];
        let mut len = buf.len() as u32;
        // SAFETY: buf holds len u16 elements; len is updated with the written length.
        unsafe {
            QueryFullProcessImageNameW(p.0, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut len)
        }
        .ok()?;
        Some(String::from_utf16_lossy(&buf[..len as usize]))
    }

    /// Converts a raw `isize` handle into a Win32 [`HWND`].
    pub fn hwnd(raw: isize) -> HWND {
        HWND(raw as *mut c_void)
    }

    /// Reads the owning PID of a window handle (`0` if invalid).
    pub fn pid_of(h: HWND) -> u32 {
        let mut pid = 0u32;
        // SAFETY: valid out pointer; an invalid hwnd yields pid 0.
        unsafe { GetWindowThreadProcessId(h, Some(&mut pid)) };
        pid
    }

    unsafe extern "system" fn collect(h: HWND, lparam: LPARAM) -> BOOL {
        // SAFETY: lparam points to a &mut Vec<HWND> alive for EnumWindows/EnumChildWindows.
        let out = unsafe { &mut *(lparam.0 as *mut Vec<HWND>) };
        out.push(h);
        BOOL(1)
    }

    /// Enumerates every top-level window in z-order (topmost first).
    pub fn raw_windows() -> Vec<RawWindow> {
        let mut hwnds: Vec<HWND> = Vec::new();
        // SAFETY: callback only pushes into `hwnds`, which outlives EnumWindows.
        if unsafe { EnumWindows(Some(collect), LPARAM(&mut hwnds as *mut Vec<HWND> as isize)) }
            .is_err()
        {
            return Vec::new();
        }
        hwnds.into_iter().map(raw_window).collect()
    }

    /// Reads the Win32 class name of `h` via `GetClassNameW`.
    pub fn class_name(h: HWND) -> String {
        let mut buf = [0u16; 256];
        // SAFETY: valid stack out buffer; a stale handle returns 0.
        let n = unsafe { GetClassNameW(h, &mut buf) };
        String::from_utf16_lossy(&buf[..n.max(0) as usize])
    }

    /// Reads a window's title via `GetWindowTextW`.
    pub fn title(raw: isize) -> String {
        let mut buf = [0u16; 256];
        // SAFETY: valid stack out buffer; a stale handle returns 0.
        let n = unsafe { GetWindowTextW(hwnd(raw), &mut buf) };
        String::from_utf16_lossy(&buf[..n.max(0) as usize])
    }

    /// A Store app frame's child windows as `(class, pid, hwnd)`; empty for any
    /// other window (only `ApplicationFrameWindow` is re-attributed).
    fn hosted(h: HWND, class: &str) -> Vec<(String, u32, isize)> {
        if class != ff_win_winlist::FRAME_HOST_CLASS {
            return Vec::new();
        }
        let mut children: Vec<HWND> = Vec::new();
        // SAFETY: callback only pushes into `children`, which outlives EnumChildWindows.
        let _ = unsafe {
            EnumChildWindows(
                Some(h),
                Some(collect),
                LPARAM(&mut children as *mut Vec<HWND> as isize),
            )
        };
        children
            .into_iter()
            .map(|c| (class_name(c), pid_of(c), c.0 as isize))
            .collect()
    }

    /// True when `pid` is `ApplicationFrameHost.exe`; only queried for windows
    /// of the Store frame class.
    fn frame_host(pid: u32, class: &str) -> bool {
        class == ff_win_winlist::FRAME_HOST_CLASS
            && image_path(pid).is_some_and(|p| ff_win_winlist::is_frame_host_image(&p))
    }

    /// Resolves the app process a top-level window belongs to and the `hwnd`
    /// UI Automation starts from (a Store app's `CoreWindow`, else `h`).
    pub fn owner_of(h: HWND) -> (u32, isize) {
        let class = class_name(h);
        let pid = pid_of(h);
        let raw = RawWindow {
            hwnd: h.0 as isize,
            pid,
            hosted: hosted(h, &class),
            frame_host: frame_host(pid, &class),
            class,
            ..Default::default()
        };
        ff_win_winlist::owner(&raw)
    }

    fn raw_window(h: HWND) -> RawWindow {
        // SAFETY: read-only queries on a window handle; stale handles fail harmlessly.
        unsafe {
            let mut cloaked = 0u32;
            let cloaked = DwmGetWindowAttribute(
                h,
                DWMWA_CLOAKED,
                (&mut cloaked as *mut u32).cast(),
                size_of::<u32>() as u32,
            )
            .is_ok()
                && cloaked != 0;

            let mut r = RECT::default();
            if DwmGetWindowAttribute(
                h,
                DWMWA_EXTENDED_FRAME_BOUNDS,
                (&mut r as *mut RECT).cast(),
                size_of::<RECT>() as u32,
            )
            .is_err()
            {
                let _ = GetWindowRect(h, &mut r);
            }

            let ex = GetWindowLongPtrW(h, GWL_EXSTYLE) as u32;
            let class = class_name(h);
            let pid = pid_of(h);
            let mut affinity = 0u32;
            // Fail closed: an unreadable display affinity counts as excluded from
            // capture so it never claims to occlude a password manager behind it.
            let excluded_from_capture =
                GetWindowDisplayAffinity(h, &mut affinity).is_err() || affinity != 0;

            RawWindow {
                hwnd: h.0 as isize,
                pid,
                hosted: hosted(h, &class),
                frame_host: frame_host(pid, &class),
                class,
                visible: IsWindowVisible(h).as_bool(),
                cloaked,
                iconic: IsIconic(h).as_bool(),
                tool: (ex & WS_EX_TOOLWINDOW.0) != 0 && (ex & WS_EX_APPWINDOW.0) == 0,
                bounds: [r.left, r.top, r.right, r.bottom],
                see_through: (ex & (WS_EX_LAYERED.0 | WS_EX_TRANSPARENT.0)) != 0,
                excluded_from_capture,
            }
        }
    }

    /// Visible top-level windows with their owning app instance, topmost first.
    pub fn windows() -> Vec<(isize, WindowInfo)> {
        ff_win_winlist::window_infos(&raw_windows(), &memo_start_time())
    }

    /// Unoccluded on-screen password manager windows as `[x, y, w, h]`.
    pub fn password_manager_windows() -> Vec<[f64; 4]> {
        password_manager_windows_for(None)
    }

    /// Unoccluded on-screen password manager windows for `target_pid` (Private
    /// mode: only that process's own windows can cover its vaults; `None` for
    /// full screen).
    pub fn password_manager_windows_for(target_pid: Option<u32>) -> Vec<[f64; 4]> {
        let seen = RefCell::new(HashMap::new());
        let exe = |pid: u32| {
            seen.borrow_mut()
                .entry(pid)
                .or_insert_with(|| image_path(pid))
                .clone()
        };
        ff_win_winlist::password_manager_rects_for(&raw_windows(), target_pid, &exe, &title)
    }
}

#[cfg(windows)]
pub use win_impl::{
    Monitor, class_name, hwnd, image_path, owner_of, password_manager_windows,
    password_manager_windows_for, pid_of, raw_windows, start_time, title, windows,
};

#[cfg(not(windows))]
mod stub_impl {
    use crate::ff_win_hooks::UserEvent;
    use crate::ff_win_winlist::{RawWindow, WindowInfo};

    /// Stub monitor handle for non-Windows compilation targets.
    pub struct Monitor;

    impl Monitor {
        pub fn start() -> Result<Monitor, String> {
            Err("monitor: Windows low-level hooks are only supported on Windows".into())
        }

        pub fn thread_id(&self) -> u32 {
            0
        }

        pub fn drain(&self) -> Vec<UserEvent> {
            Vec::new()
        }
    }

    pub fn start_time(_pid: u32) -> Option<u64> {
        None
    }

    pub fn image_path(_pid: u32) -> Option<String> {
        None
    }

    pub fn raw_windows() -> Vec<RawWindow> {
        Vec::new()
    }

    pub fn title(_raw: isize) -> String {
        String::new()
    }

    pub fn windows() -> Vec<(isize, WindowInfo)> {
        Vec::new()
    }

    pub fn password_manager_windows() -> Vec<[f64; 4]> {
        Vec::new()
    }

    pub fn password_manager_windows_for(_target_pid: Option<u32>) -> Vec<[f64; 4]> {
        Vec::new()
    }
}

#[cfg(not(windows))]
pub use stub_impl::{
    Monitor, image_path, password_manager_windows, password_manager_windows_for, raw_windows,
    start_time, title, windows,
};

#[cfg(test)]
mod tests {
    use std::sync::mpsc::channel;

    use super::*;
    use crate::ff_win_hooks::{
        AGENT_EXTRA_INFO, FREEFALL_EVENT_TAG, UserEventKind, VK_ESCAPE, WM_KEYDOWN, WM_KEYUP,
        WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_MOUSEWHEEL,
    };

    #[test]
    fn monitor_state_counts_only_untagged_user_presses_and_scrolls() {
        let state = MonitorState::new();
        let (tx, rx) = channel();
        state.attach_sender(tx).expect("attach sender");

        // User key down, mouse click, and scroll increment user_input_count.
        state.forward(ff_win_hooks::keyboard(WM_KEYDOWN, VK_ESCAPE, 0, 0.1));
        state.forward(ff_win_hooks::mouse(WM_LBUTTONDOWN, 0, 0.2));
        state.forward(ff_win_hooks::mouse(WM_MOUSEWHEEL, 0, 0.3));
        assert_eq!(state.user_input_count(), 3);

        // Agent-tagged events, releases, and plain pointer moves do not increment.
        state.forward(ff_win_hooks::keyboard(
            WM_KEYDOWN,
            0x41,
            AGENT_EXTRA_INFO,
            0.4,
        ));
        state.forward(ff_win_hooks::mouse(
            WM_LBUTTONDOWN,
            FREEFALL_EVENT_TAG as usize,
            0.5,
        ));
        state.forward(ff_win_hooks::keyboard(WM_KEYUP, VK_ESCAPE, 0, 0.6));
        state.forward(ff_win_hooks::mouse(WM_LBUTTONUP, 0, 0.7));
        state.forward(ff_win_hooks::mouse(WM_MOUSEMOVE, 0, 0.8));
        state.forward(None);
        assert_eq!(state.user_input_count(), 3);

        let drained = state.drain_from(&rx);
        assert_eq!(drained.len(), 8);
    }

    #[test]
    fn monitor_state_fails_safe_when_hooks_are_lost_and_clears_on_drain() {
        let state = MonitorState::new();
        let (tx, rx) = channel();
        state.attach_sender(tx).expect("attach sender");
        state.forward(ff_win_hooks::keyboard(WM_KEYDOWN, 0x41, 0, 0.1));
        assert_eq!(state.user_input_count(), 1);

        state.mark_lost();
        assert_eq!(state.user_input_count(), u64::MAX);

        let drained = state.drain_from(&rx);
        assert_eq!(drained.len(), 3);
        assert_eq!(drained[1].kind, UserEventKind::KeyDown { escape: true });
        assert_eq!(drained[2].kind, UserEventKind::KeyDown { escape: true });
        assert!(drained[2].t > drained[1].t);

        // Subsequent drain does not duplicate the synthesized Esc×2 pair.
        assert!(state.drain_from(&rx).is_empty());

        // Detaching drops the sender cleanly without panicking on future forwards.
        state.detach_sender();
        state.forward(ff_win_hooks::keyboard(WM_KEYDOWN, 0x42, 0, 0.2));
        assert!(state.drain_from(&rx).is_empty());
    }

    #[cfg(windows)]
    #[test]
    fn a_live_process_has_a_stable_start_time_and_an_exited_one_has_none() {
        let me = std::process::id();
        let t = start_time(me).expect("own start time");
        assert_eq!(
            start_time(me),
            Some(t),
            "the same instance answers the same time"
        );
        assert_eq!(WinProbe.start_time(me), Some(t));
        let memo = memo_start_time();
        assert_eq!(memo(me), Some(t));
        assert_eq!(memo(me), Some(t));
        assert!(
            image_path(me)
                .unwrap()
                .to_ascii_lowercase()
                .ends_with(".exe")
        );

        let mut child = std::process::Command::new("cmd")
            .args(["/C", "exit 0"])
            .spawn()
            .unwrap();
        let pid = child.id();
        child.wait().unwrap();
        // `child` still holds its handle, so the PID cannot be reused yet:
        // the exited process must answer None anyway.
        assert_eq!(start_time(pid), None);
        assert_eq!(start_time(0), None);
    }

    #[cfg(windows)]
    #[test]
    fn an_ordinary_window_is_its_own_owner() {
        for w in raw_windows()
            .into_iter()
            .filter(|w| w.class != crate::ff_win_winlist::FRAME_HOST_CLASS)
            .take(20)
        {
            assert_eq!(owner_of(hwnd(w.hwnd)), (w.pid, w.hwnd));
        }
    }
}
