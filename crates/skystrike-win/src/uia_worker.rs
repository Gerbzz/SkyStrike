use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use skyproto::shm::{UiaShmArena, UiaSnapshot};
use skyproto::uia_codec::{UiaCompactNode, UiaRole, node_flags};
use skystrike_core::UiElement;

use crate::WinError;

/// Hard watchdog timeout (`1,100 ms`) for the Job-Object-supervised `--uia-worker`.
pub const UIA_WATCHDOG_TIMEOUT_MS: u64 = 1100;
/// Burst coalesce debounce (`18 ms`) for `SetWinEventHook` speculative UIA prefetching.
pub const WINEVENT_DEBOUNCE_MS: u64 = 18;
/// Default freshness window (`2,000 ms`) for hot in-RAM UIA snapshots.
pub const HOT_SNAPSHOT_MAX_AGE_MS: u64 = 2_000;
/// Maximum UIA nodes per prefetch snapshot.
pub const MAX_UIA_ELEMENTS: usize = 512;
/// Maximum tree traversal depth.
pub const MAX_UIA_DEPTH: usize = 24;
/// Hard upper bound (`250 ms`) for `UiaPrefetchSupervisor` teardown on `Drop` so Win32 never hits
/// `Not Responding` on app exit.
pub const MAX_TEARDOWN_WAIT_MS: u64 = 250;

/// Global lock-free counter bumped by the `WINEVENT_OUTOFCONTEXT` hook callback.
#[cfg(windows)]
static GLOBAL_WINEVENT_SEQ: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static WORKER_PIPE_SEQ: AtomicU64 = AtomicU64::new(1);

static REQUEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_request_id() -> u64 {
    REQUEST_SEQ.fetch_add(1, Ordering::Relaxed)
}

fn epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Known Windows shell chrome / overlay window classes ignored by foreground app tracking.
const IGNORED_SHELL_CLASSES: &[&str] = &[
    "shell_traywnd",
    "shell_secondarytraywnd",
    "progman",
    "workerw",
    "notifyiconoverflowwindow",
    "tasklistthumbnailwnd",
    "foregroundstaging",
    "dv2controlhost",
    "toplevelwindowforoverflowxamlisland",
    "xaml_windowedpopupclass",
    "multitaskingviewframe",
    "lockscreencontrollerproxywindow",
];

/// Metadata for the last real non-SkyStrike foreground user application window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForegroundTarget {
    pub creation_time_100ns: u64,
    pub hwnd: isize,
    pub pid: u32,
    pub title: String,
    pub process_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundPrivateWindow {
    pub hwnd: isize,
    pub pid: u32,
    pub creation_time_100ns: u64,
    pub process_name: String,
}

#[cfg(windows)]
pub(crate) fn window_identity(hwnd: isize) -> Option<BoundPrivateWindow> {
    use windows::Win32::Foundation::{CloseHandle, FILETIME, HWND};
    use windows::Win32::System::Threading::{
        GetProcessTimes, OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
        QueryFullProcessImageNameW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{GetWindowThreadProcessId, IsWindow};
    use windows::core::PWSTR;
    let h = HWND(hwnd as _);
    unsafe {
        let mut pid = 0;
        if !IsWindow(Some(h)).as_bool()
            || GetWindowThreadProcessId(h, Some(&mut pid)) == 0
            || pid == 0
        {
            return None;
        }
        let process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let mut created = FILETIME::default();
        let mut exited = FILETIME::default();
        let mut path = [0u16; 1024];
        let mut len = path.len() as u32;
        let valid = GetProcessTimes(
            process,
            &mut created,
            &mut exited,
            &mut FILETIME::default(),
            &mut FILETIME::default(),
        )
        .is_ok()
            && QueryFullProcessImageNameW(
                process,
                PROCESS_NAME_WIN32,
                PWSTR(path.as_mut_ptr()),
                &mut len,
            )
            .is_ok();
        let mut current = 0;
        let same_owner = IsWindow(Some(h)).as_bool()
            && GetWindowThreadProcessId(h, Some(&mut current)) != 0
            && pid == current;
        let _ = CloseHandle(process);
        let creation_time_100ns =
            (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime);
        if !valid
            || !same_owner
            || creation_time_100ns == 0
            || exited.dwLowDateTime != 0
            || exited.dwHighDateTime != 0
        {
            return None;
        }
        let slice = &path[..len as usize];
        let start = slice
            .iter()
            .rposition(|&c| c == u16::from(b'\\') || c == u16::from(b'/'))
            .map_or(0, |i| i + 1);
        let process_name = String::from_utf16(&slice[start..]).ok()?;
        if process_name.is_empty() {
            return None;
        }
        Some(BoundPrivateWindow {
            hwnd,
            pid,
            creation_time_100ns,
            process_name,
        })
    }
}

impl BoundPrivateWindow {
    pub fn identity(&self) -> skystrike_core::WindowIdentity {
        skystrike_core::WindowIdentity {
            hwnd: self.hwnd,
            pid: self.pid,
            creation_time_100ns: self.creation_time_100ns,
        }
    }
}

pub fn same_window(expected: skystrike_core::WindowIdentity) -> bool {
    #[cfg(windows)]
    {
        window_identity(expected.hwnd).is_some_and(|w| w.identity() == expected)
    }
    #[cfg(not(windows))]
    {
        let _ = expected;
        false
    }
}

pub fn is_bound_window_still_valid(binding: &BoundPrivateWindow) -> bool {
    #[cfg(windows)]
    {
        crate::wgc::validate_private_target_name(&binding.process_name).is_ok()
            && binding.pid != std::process::id()
            && window_identity(binding.hwnd).as_ref() == Some(binding)
    }
    #[cfg(not(windows))]
    {
        let _ = binding;
        false
    }
}

/// Refuse multiple visible windows rather than choosing by z-order.
pub fn bind_private_window(app_name: &str) -> Result<BoundPrivateWindow, WinError> {
    crate::wgc::validate_private_target_name(app_name).map_err(WinError::Os)?;
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::{HWND, LPARAM};
        use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute};
        use windows::Win32::UI::WindowsAndMessaging::{EnumWindows, IsWindowVisible};
        use windows::core::BOOL;
        unsafe extern "system" fn collect(h: HWND, param: LPARAM) -> BOOL {
            unsafe {
                let mut cloaked = 0u32;
                if IsWindowVisible(h).as_bool()
                    && DwmGetWindowAttribute(
                        h,
                        DWMWA_CLOAKED,
                        (&mut cloaked as *mut u32).cast(),
                        size_of::<u32>() as u32,
                    )
                    .is_ok()
                    && cloaked == 0
                {
                    (*(param.0 as *mut Vec<isize>)).push(h.0 as isize);
                }
            }
            BOOL(1)
        }
        let mut windows = Vec::<isize>::with_capacity(64);
        unsafe {
            EnumWindows(
                Some(collect),
                LPARAM(std::ptr::from_mut(&mut windows) as isize),
            )
        }
        .map_err(|e| WinError::Os(format!("EnumWindows: {e}")))?;
        let mut matches = windows.into_iter().filter_map(window_identity).filter(|b| {
            b.pid != std::process::id()
                && crate::wgc::matches_private_exe(&b.process_name, app_name)
        });
        let binding = matches.next().ok_or_else(|| {
            WinError::Os("No visible private window matched the application".into())
        })?;
        if matches.next().is_some() {
            return Err(WinError::Os(
                "Multiple windows match this private application".into(),
            ));
        }
        if !is_bound_window_still_valid(&binding) {
            return Err(WinError::Os("Private window changed during binding".into()));
        }
        Ok(binding)
    }
    #[cfg(not(windows))]
    {
        Err(WinError::Os(
            "Private window binding requires Windows".into(),
        ))
    }
}

/// Pure window filter used by [`capture_foreground_window`] to exclude SkyStrike's own PID,
/// invisible/cloaked windows, zero-size windows, and Windows shell chrome.
#[allow(clippy::too_many_arguments)]
pub fn is_valid_foreground_candidate(
    hwnd: isize,
    pid: u32,
    exclude_pid: u32,
    visible: bool,
    cloaked: bool,
    rect: [i32; 4],
    class_name: &str,
    title: &str,
    process_name: &str,
) -> bool {
    if hwnd == 0 || pid == 0 {
        return false;
    }
    if exclude_pid != 0 && pid == exclude_pid {
        return false;
    }
    if !visible || cloaked {
        return false;
    }
    if rect[2] <= rect[0] || rect[3] <= rect[1] {
        return false;
    }
    let class_trimmed = class_name.trim();
    if IGNORED_SHELL_CLASSES
        .iter()
        .any(|ignored| class_trimmed.eq_ignore_ascii_case(ignored))
    {
        return false;
    }
    let title_empty = title.trim().is_empty();
    !(title_empty
        && (class_trimmed.eq_ignore_ascii_case("windows.ui.core.corewindow")
            || process_name.trim().is_empty()))
}

/// Returns `true` if `hwnd` is non-zero and (on Windows) currently refers to a live window (`IsWindow`).
pub fn is_window_handle_valid(hwnd: isize) -> bool {
    if hwnd == 0 {
        return false;
    }
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::IsWindow;
        unsafe { IsWindow(Some(HWND(hwnd as *mut std::ffi::c_void))).as_bool() }
    }
    #[cfg(not(windows))]
    {
        true
    }
}

#[cfg(windows)]
unsafe fn read_window_text(h: windows::Win32::Foundation::HWND) -> String {
    use windows::Win32::UI::WindowsAndMessaging::{GetWindowTextLengthW, GetWindowTextW};
    let len = unsafe { GetWindowTextLengthW(h) };
    if len <= 0 {
        return String::new();
    }
    let need = (len as usize) + 1;
    if need <= 256 {
        let mut stack_buf = [0u16; 256];
        let copied = unsafe { GetWindowTextW(h, &mut stack_buf[..need]) };
        String::from_utf16_lossy(&stack_buf[..copied.max(0) as usize])
    } else {
        let mut buf = vec![0u16; need];
        let copied = unsafe { GetWindowTextW(h, &mut buf) };
        String::from_utf16_lossy(&buf[..copied.max(0) as usize])
    }
}

/// Reads the current Win32 window title for `hwnd`, if the window is valid.
pub fn window_title_for_hwnd(hwnd: isize) -> Option<String> {
    if hwnd == 0 {
        return None;
    }
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::IsWindow;
        let h = HWND(hwnd as *mut std::ffi::c_void);
        unsafe {
            if !IsWindow(Some(h)).as_bool() {
                return None;
            }
            Some(read_window_text(h))
        }
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd;
        None
    }
}

/// Reads the current foreground window title via `GetForegroundWindow` + `GetWindowTextW`.
pub fn foreground_window_title() -> Option<String> {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
        let fg = unsafe { GetForegroundWindow() };
        if fg.is_invalid() {
            return None;
        }
        window_title_for_hwnd(fg.0 as isize)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Queries the current foreground Win32 window (`GetForegroundWindow`, `GetWindowThreadProcessId`,
/// `GetWindowTextW`, `QueryFullProcessImageNameW`), ignoring `exclude_pid` (typically SkyStrike's
/// own PID), hidden/cloaked windows, zero-size windows, and Windows shell chrome.
pub fn capture_foreground_window(exclude_pid: u32) -> Option<ForegroundTarget> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Dwm::{
            DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute,
        };
        use windows::Win32::UI::WindowsAndMessaging::{
            GetClassNameW, GetForegroundWindow, GetWindowRect, GetWindowThreadProcessId, IsIconic,
            IsWindowVisible,
        };

        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_invalid() {
                return None;
            }
            let hwnd_raw = hwnd.0 as isize;
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            if pid == 0 || (exclude_pid != 0 && pid == exclude_pid) {
                return None;
            }

            let visible = IsWindowVisible(hwnd).as_bool() && !IsIconic(hwnd).as_bool();
            if !visible {
                return None;
            }
            let mut cloaked_val: u32 = 0;
            let _ = DwmGetWindowAttribute(
                hwnd,
                DWMWA_CLOAKED,
                (&mut cloaked_val as *mut u32).cast(),
                std::mem::size_of::<u32>() as u32,
            );
            let cloaked = cloaked_val != 0;
            if cloaked {
                return None;
            }

            let mut r = RECT::default();
            if DwmGetWindowAttribute(
                hwnd,
                DWMWA_EXTENDED_FRAME_BOUNDS,
                (&mut r as *mut RECT).cast(),
                std::mem::size_of::<RECT>() as u32,
            )
            .is_err()
                && GetWindowRect(hwnd, &mut r).is_err()
            {
                return None;
            }
            let rect = [r.left, r.top, r.right, r.bottom];
            if rect[2] <= rect[0] || rect[3] <= rect[1] {
                return None;
            }

            let mut cls_buf = [0u16; 128];
            let cls_len = GetClassNameW(hwnd, &mut cls_buf);
            let class_name = if cls_len > 0 {
                String::from_utf16_lossy(&cls_buf[..cls_len as usize])
            } else {
                String::new()
            };

            let title = read_window_text(hwnd);

            let identity = window_identity(hwnd_raw).filter(|w| w.pid == pid)?;
            let process_name = identity.process_name;

            if !is_valid_foreground_candidate(
                hwnd_raw,
                pid,
                exclude_pid,
                visible,
                cloaked,
                rect,
                &class_name,
                &title,
                &process_name,
            ) {
                return None;
            }

            Some(ForegroundTarget {
                creation_time_100ns: identity.creation_time_100ns,
                hwnd: hwnd_raw,
                pid,
                title,
                process_name,
            })
        }
    }
    #[cfg(not(windows))]
    {
        let _ = exclude_pid;
        None
    }
}

/// Identify a foreground SkyStrike window without reading the title or contents of any other app.
#[cfg(windows)]
pub fn foreground_hud() -> Option<isize> {
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
    unsafe {
        let h = GetForegroundWindow();
        let mut pid = 0;
        (!h.is_invalid()
            && GetWindowThreadProcessId(h, Some(&mut pid)) != 0
            && pid == std::process::id())
        .then_some(h.0 as isize)
    }
}

#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HandoffOwner {
    Hud,
    Target,
    Vacant,
    Other,
}

/// Windows can briefly report no foreground window while two input queues
/// change owners. Only tolerate this after our own successful activation.
/// A third owner or a cancelled turn is final. Never request focus twice.
#[cfg(any(windows, test))]
fn handoff(
    active: impl Fn() -> bool,
    mut owner: impl FnMut() -> HandoffOwner,
    activate: impl FnOnce() -> bool,
    verify: impl FnOnce() -> bool,
    mut pause: impl FnMut() -> bool,
) -> Result<(), &'static str> {
    use HandoffOwner::*;
    if !active() {
        return Err("Control was interrupted before the focus change.");
    }
    let requested = match owner() {
        Target => false,
        Hud => activate(),
        Other | Vacant => return Err("The original SkyStrike window no longer owns focus."),
    };
    loop {
        if !active() {
            return Err("Control was interrupted during the focus change.");
        }
        match owner() {
            Target => {
                return if verify() && active() && owner() == Target {
                    Ok(())
                } else {
                    Err("The original window, layout or permission changed.")
                };
            }
            Other => return Err("Another window took focus."),
            Hud | Vacant if !requested => return Err("Windows did not grant focus to the target."),
            Hud | Vacant if !pause() => {
                return Err("The original window did not regain focus in time.");
            }
            Hud | Vacant => {}
        }
    }
}

/// Yield only our own foreground to the specific still-visible window tracked at
/// submission. Never restore minimized apps or fight another foreground owner.
#[cfg(windows)]
pub fn yield_hud(
    hud: isize,
    target: skystrike_core::WindowIdentity,
    active: impl Fn() -> bool,
) -> bool {
    yield_hud_checked(hud, target, active).is_ok()
}

/// As above, with a non-sensitive diagnostic for the session inspector.
#[cfg(windows)]
pub fn yield_hud_checked(
    hud: isize,
    target: skystrike_core::WindowIdentity,
    active: impl Fn() -> bool,
) -> Result<(), &'static str> {
    use windows::Win32::{
        Foundation::HWND,
        Graphics::Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute},
        UI::WindowsAndMessaging::{
            GetForegroundWindow, GetWindowThreadProcessId, IsWindowVisible, SetForegroundWindow,
        },
    };
    let hwnd = HWND(target.hwnd as _);
    let Some(layout) = crate::input::placement(target.hwnd) else {
        return Err("The original window has no usable layout or is minimized.");
    };
    unsafe {
        let mut cloaked = 0u32;
        if hud == 0
            || target.hwnd == hud
            || target.pid == std::process::id()
            || target.creation_time_100ns == 0
            || !IsWindowVisible(hwnd).as_bool()
            || DwmGetWindowAttribute(
                hwnd,
                DWMWA_CLOAKED,
                (&mut cloaked as *mut u32).cast(),
                std::mem::size_of::<u32>() as u32,
            )
            .is_err()
            || cloaked != 0
            || !same_window(target)
        {
            return Err("The original target is no longer visible or its identity changed.");
        }
        let deadline = Instant::now() + Duration::from_millis(80);
        handoff(
            &active,
            || {
                let current = GetForegroundWindow();
                let mut pid = 0;
                if current.is_invalid() {
                    HandoffOwner::Vacant
                } else if current == hwnd {
                    HandoffOwner::Target
                } else if current.0 as isize == hud
                    && GetWindowThreadProcessId(current, Some(&mut pid)) != 0
                    && pid == std::process::id()
                {
                    HandoffOwner::Hud
                } else {
                    HandoffOwner::Other
                }
            },
            || active() && foreground_hud() == Some(hud) && SetForegroundWindow(hwnd).as_bool(),
            || {
                crate::input::placement(target.hwnd) == Some(layout)
                    && capture_foreground_window(std::process::id()).is_some_and(|t| {
                        (t.hwnd, t.pid, t.creation_time_100ns)
                            == (target.hwnd, target.pid, target.creation_time_100ns)
                            && !skystrike_core::region_guard::is_password_manager_app(
                                &t.process_name,
                            )
                            && !crate::capture::is_password_manager_window(
                                &t.process_name,
                                &t.title,
                            )
                    })
            },
            || {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return false;
                }
                std::thread::sleep(remaining.min(Duration::from_millis(4)));
                true
            },
        )
    }
}

/// Safely restores (if iconic) and refocuses a previously tracked user window (`hwnd`) before
/// injecting input so starter chips and voice turns never target SkyStrike itself.
/// Fails closed with [`WinError::Os`] if `hwnd` is null, invalid (`!IsWindow`), or vanished.
pub fn refocus_target_window(hwnd: isize) -> Result<(), WinError> {
    if hwnd == 0 {
        return Err(WinError::Os(
            "cannot refocus target window: handle is null".into(),
        ));
    }
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::{
            BringWindowToTop, GetForegroundWindow, IsIconic, IsWindow, SW_RESTORE,
            SetForegroundWindow, ShowWindow,
        };

        let h = HWND(hwnd as *mut std::ffi::c_void);
        unsafe {
            if !IsWindow(Some(h)).as_bool() {
                return Err(WinError::Os(format!(
                    "target window {hwnd:#x} no longer exists"
                )));
            }
            if IsIconic(h).as_bool() {
                let _ = ShowWindow(h, SW_RESTORE);
            }
            let mut ok = SetForegroundWindow(h).as_bool();
            if !ok && GetForegroundWindow() != h {
                let _ = BringWindowToTop(h);
                ok = SetForegroundWindow(h).as_bool();
            }

            // Brief bounded wait (<= 100 ms) for Windows focus activation to settle.
            let deadline = Instant::now() + Duration::from_millis(100);
            while GetForegroundWindow() != h {
                if !IsWindow(Some(h)).as_bool() {
                    return Err(WinError::Os(format!(
                        "target window {hwnd:#x} closed while refocusing"
                    )));
                }
                if Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }

            if !IsWindow(Some(h)).as_bool() {
                return Err(WinError::Os(format!(
                    "target window {hwnd:#x} closed while refocusing"
                )));
            }
            if !ok && GetForegroundWindow() != h {
                return Err(WinError::Os(format!(
                    "SetForegroundWindow denied for target window {hwnd:#x}"
                )));
            }
            Ok(())
        }
    }
    #[cfg(not(windows))]
    {
        Err(WinError::Os(
            "refocus_target_window requires Windows".into(),
        ))
    }
}

/// Tracks the last valid non-SkyStrike foreground user application window across focus shifts.
#[derive(Debug)]
pub struct ForegroundWindowTracker {
    exclude_pid: u32,
    last_target: Mutex<Option<ForegroundTarget>>,
}

impl ForegroundWindowTracker {
    pub fn new(exclude_pid: u32) -> Self {
        Self {
            exclude_pid,
            last_target: Mutex::new(None),
        }
    }

    pub fn for_current_process() -> Self {
        Self::new(std::process::id())
    }

    pub fn exclude_pid(&self) -> u32 {
        self.exclude_pid
    }

    /// Updates tracked state from an observed candidate (ignoring null/excluded-PID candidates)
    /// and returns the resulting active [`ForegroundTarget`].
    pub fn observe(&self, candidate: Option<ForegroundTarget>) -> Option<ForegroundTarget> {
        let mut guard = self.last_target.lock().ok()?;
        if let Some(target) = candidate
            && target.hwnd != 0
            && target.pid != 0
            && (self.exclude_pid == 0 || target.pid != self.exclude_pid)
        {
            *guard = Some(target);
        }
        guard.clone()
    }

    /// Polls Win32 `GetForegroundWindow` and retains the last real non-SkyStrike user window,
    /// pruning any cached window whose HWND has since closed (`!IsWindow`).
    pub fn poll(&self) -> Option<ForegroundTarget> {
        if let Some(fresh) = capture_foreground_window(self.exclude_pid) {
            return self.observe(Some(fresh));
        }
        let mut guard = self.last_target.lock().ok()?;
        if let Some(ref existing) = *guard
            && !same_window(skystrike_core::WindowIdentity {
                hwnd: existing.hwnd,
                pid: existing.pid,
                creation_time_100ns: existing.creation_time_100ns,
            })
        {
            *guard = None;
        }
        guard.clone()
    }

    /// Returns the last observed [`ForegroundTarget`] without polling Win32.
    pub fn last_target(&self) -> Option<ForegroundTarget> {
        self.last_target.lock().ok().and_then(|g| g.clone())
    }

    /// Returns the last observed [`ForegroundTarget`] only if its HWND is still alive (`IsWindow`).
    pub fn last_live_target(&self) -> Option<ForegroundTarget> {
        let mut guard = self.last_target.lock().ok()?;
        if let Some(ref existing) = *guard
            && !same_window(skystrike_core::WindowIdentity {
                hwnd: existing.hwnd,
                pid: existing.pid,
                creation_time_100ns: existing.creation_time_100ns,
            })
        {
            *guard = None;
        }
        guard.clone()
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.last_target.lock() {
            *guard = None;
        }
    }
}

/// Maps Windows UIA `CONTROLTYPEID` integers to clean role strings recognized by [`UiaRole`].
pub fn uia_control_type_name(control_type_id: i32) -> &'static str {
    match control_type_id {
        50000 => "Button",
        50002 => "CheckBox",
        50003 => "ComboBox",
        50004 => "Edit",
        50005 => "Hyperlink",
        50007 => "ListItem",
        50008 => "List",
        50011 => "MenuItem",
        50013 => "RadioButton",
        50019 => "TabItem",
        50020 => "Text",
        50023 => "Tree",
        50024 => "TreeItem",
        50030 => "Document",
        50031 => "SplitButton",
        50032 => "Window",
        _ => "Other",
    }
}

pub(crate) static SEMANTIC_SLOTS: skystrike_core::affine::SemanticCapacitySlots =
    skystrike_core::affine::SemanticCapacitySlots::new();

/// Sanitizes an individual UI element, redacting password names fail-closed.
pub fn sanitize_ui_element(mut el: UiElement) -> UiElement {
    if el.is_password {
        el.name = "[REDACTED]".to_string();
    }
    el
}

/// Converts a high-level `UiElement` slice into compact binary `UiaCompactNode` entries for SHM
/// double-buffered arena publishing (`~0.05 ms` post-speech RAM read).
pub fn to_compact_nodes(elements: &[UiElement]) -> Vec<UiaCompactNode> {
    elements
        .iter()
        .enumerate()
        .take(u16::MAX as usize)
        .map(|(idx, el)| {
            let mut flags = 0u16;
            // Never authorize a control from a truncated name or clamped
            // bounding box. These entries remain available for description.
            let truncated_end = if el.name.len() > 96 {
                el.name.char_indices().nth(96).map(|(byte_idx, _)| byte_idx)
            } else {
                None
            };
            if truncated_end.is_some() || el.bounds.iter().any(|v| i16::try_from(*v).is_err()) {
                flags |= node_flags::INCOMPLETE;
            } else if el.is_enabled {
                flags |= node_flags::ENABLED;
            }
            if el.is_password {
                flags |= node_flags::PASSWORD;
            }
            flags |= node_flags::encode_state(
                el.is_selected,
                node_flags::SELECTED_KNOWN,
                node_flags::SELECTED,
            );
            flags |= node_flags::encode_state(
                el.is_checked,
                node_flags::CHECKED_KNOWN,
                node_flags::CHECKED,
            );
            flags |= node_flags::encode_state(
                el.is_expanded,
                node_flags::EXPANDED_KNOWN,
                node_flags::EXPANDED,
            );
            UiaCompactNode {
                runtime_id: el.runtime_id.clone(),
                id: (idx + 1) as u16,
                role: UiaRole::from_role_str(&el.control_type),
                flags,
                bounds: UiaCompactNode::clamp_bounds(el.bounds),
                name: if el.is_password {
                    "[REDACTED]".into()
                } else if let Some(end) = truncated_end {
                    el.name[..end].to_owned()
                } else {
                    el.name.clone()
                },
            }
        })
        .collect()
}

fn from_compact_node(n: &UiaCompactNode) -> UiElement {
    let is_password = (n.flags & node_flags::PASSWORD) != 0;
    UiElement {
        runtime_id: n.runtime_id.clone(),
        name: if is_password {
            "[REDACTED]".into()
        } else {
            n.name.clone()
        },
        control_type: n.role.as_str().to_string(),
        bounds: [
            i32::from(n.bounds[0]),
            i32::from(n.bounds[1]),
            i32::from(n.bounds[2]),
            i32::from(n.bounds[3]),
        ],
        is_enabled: (n.flags & node_flags::ENABLED) != 0,
        is_password,
        is_selected: node_flags::decode_state(
            n.flags,
            node_flags::SELECTED_KNOWN,
            node_flags::SELECTED,
        ),
        is_checked: node_flags::decode_state(
            n.flags,
            node_flags::CHECKED_KNOWN,
            node_flags::CHECKED,
        ),
        is_expanded: node_flags::decode_state(
            n.flags,
            node_flags::EXPANDED_KNOWN,
            node_flags::EXPANDED,
        ),
    }
}

/// Converts compact SHM `UiaCompactNode` entries back into full `UiElement` models.
pub fn from_compact_nodes(nodes: &[UiaCompactNode]) -> Vec<UiElement> {
    nodes.iter().map(from_compact_node).collect()
}

/// Coalesces rapid WinEvent triggers inside an `18 ms` debounce window.
#[derive(Debug)]
pub struct WinEventDebouncer {
    window: Duration,
    pending_since: Option<Instant>,
}

impl WinEventDebouncer {
    pub fn new(window_ms: u64) -> Self {
        Self {
            window: Duration::from_millis(window_ms),
            pending_since: None,
        }
    }

    pub fn mark_dirty(&mut self, now: Instant) {
        if self.pending_since.is_none() {
            self.pending_since = Some(now);
        }
    }

    pub fn should_flush(&mut self, now: Instant) -> bool {
        if let Some(t) = self.pending_since
            && now.duration_since(t) >= self.window
        {
            self.pending_since = None;
            return true;
        }
        false
    }

    pub fn clear(&mut self) {
        self.pending_since = None;
    }

    pub fn remaining(&self, now: Instant) -> Option<Duration> {
        self.pending_since
            .map(|t| self.window.saturating_sub(now.duration_since(t)))
    }
}

struct BackgroundRefreshHandle {
    finished: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
    #[cfg(windows)]
    winevent_tid: Arc<AtomicU32>,
    #[cfg(windows)]
    winevent_finished: Arc<AtomicBool>,
    #[cfg(windows)]
    winevent_handle: Option<std::thread::JoinHandle<()>>,
}

#[derive(Clone, Default, PartialEq, Eq)]
enum CaptureScope {
    #[default]
    Foreground,
    Private(BoundPrivateWindow),
    Suspended,
}

#[derive(Default)]
enum HotCacheState {
    #[default]
    Empty,
    Invalidated,
    Warm(UiaSnapshot),
}

fn is_snapshot_fresh(snap: &UiaSnapshot, max_age_ms: u64) -> bool {
    snap.generation != 0
        && (snap.capture_epoch_ms == 0
            || epoch_ms()
                .checked_sub(snap.capture_epoch_ms)
                .is_some_and(|age| age <= max_age_ms))
}

fn clone_snapshot(snap: &UiaSnapshot) -> UiaSnapshot {
    UiaSnapshot {
        generation: snap.generation,
        hwnd: snap.hwnd,
        pid: snap.pid,
        creation_time_100ns: snap.creation_time_100ns,
        request_id: snap.request_id,
        capture_epoch_ms: snap.capture_epoch_ms,
        nodes: snap.nodes.clone(),
    }
}

/// Shared state for speculative WinEvent-driven UIA graph prefetching and non-blocking live
/// background UIA snapshots.
pub struct UiaPrefetchSupervisor {
    shm_name: String,
    arena: Arc<UiaShmArena>,
    hot_cache: Arc<RwLock<HotCacheState>>,
    dirty_events: Arc<AtomicU64>,
    running: Arc<AtomicBool>,
    private: Arc<Mutex<CaptureScope>>,
    // Coalesce requests as one pair. Never attach a new id to an older target.
    pending_request: Arc<Mutex<(u64, Option<isize>)>>,
    wake_lock: Arc<(Mutex<u64>, Condvar)>,
    last_target: Arc<Mutex<Option<ForegroundTarget>>>,
    last_refresh_error: Arc<Mutex<Option<String>>>,
    bg_refresh: Option<BackgroundRefreshHandle>,
    #[cfg(windows)]
    worker: Option<WinSupervisedWorker>,
}

/// Ergonomic alias for [`UiaPrefetchSupervisor`].
pub type UiaSupervisor = UiaPrefetchSupervisor;

impl UiaPrefetchSupervisor {
    /// Initializes a double-buffered SHM arena (`Local\SkyStrikeUia-<pid>`) for zero-copy UIA reads.
    pub fn new(shm_name: impl Into<String>) -> Result<Self, String> {
        let shm_name = shm_name.into();
        let arena = UiaShmArena::create_or_open(&shm_name).map_err(|e| e.to_string())?;
        Ok(Self {
            shm_name,
            arena: Arc::new(arena),
            hot_cache: Arc::new(RwLock::new(HotCacheState::Empty)),
            dirty_events: Arc::new(AtomicU64::new(0)),
            running: Arc::new(AtomicBool::new(true)),
            private: Arc::default(),
            pending_request: Arc::default(),
            wake_lock: Arc::new((Mutex::new(0), Condvar::new())),
            last_target: Arc::new(Mutex::new(None)),
            last_refresh_error: Arc::new(Mutex::new(None)),
            bg_refresh: None,
            #[cfg(windows)]
            worker: None,
        })
    }

    pub fn shm_name(&self) -> &str {
        &self.shm_name
    }

    /// Instantaneous `~0.05 ms` read from the active double-buffered SHM UIA arena.
    pub fn read_prefetched_snapshot(&self) -> Result<(u64, i64, Vec<UiElement>), String> {
        let (generation, hwnd, compact) = self.arena.read_active().map_err(|e| e.to_string())?;
        Ok((generation, hwnd, from_compact_nodes(&compact)))
    }

    /// Non-blocking production accessor for the freshest live UIA snapshot (`(generation, hwnd, elements)`).
    /// Returns `(0, 0, Vec::new())` when no real snapshot has been published yet — never fabricates
    /// placeholder or sample elements.
    pub fn latest_live_elements(&self) -> (u64, i64, Vec<UiElement>) {
        self.read_prefetched_snapshot()
            .unwrap_or_else(|_| (0, 0, Vec::new()))
    }

    /// Request id zero denotes an unsolicited capture. Compare the returned id,
    /// process identity and capture start with the request before approving input.
    pub fn latest_live_snapshot(&self) -> UiaSnapshot {
        self.arena.read_snapshot().unwrap_or_default()
    }

    /// Returns the latest already-warmed in-RAM snapshot in `<0.1 ms` via shared `RwLock`
    /// with zero postcard deserialization and without blocking on IPC or UIA tree crawls,
    /// provided it is fresh within [`HOT_SNAPSHOT_MAX_AGE_MS`].
    pub fn latest_hot_snapshot_fast(&self) -> Option<UiaSnapshot> {
        self.latest_hot_snapshot_within(HOT_SNAPSHOT_MAX_AGE_MS)
    }

    /// Same as [`Self::latest_hot_snapshot_fast`] with a caller-specified freshness ceiling.
    pub fn latest_hot_snapshot_within(&self, max_age_ms: u64) -> Option<UiaSnapshot> {
        if *self.private.lock().unwrap_or_else(|e| e.into_inner()) == CaptureScope::Suspended {
            return None;
        }
        {
            let guard = self.hot_cache.read().unwrap_or_else(|e| e.into_inner());
            match &*guard {
                HotCacheState::Warm(snap) => {
                    return is_snapshot_fresh(snap, max_age_ms).then(|| clone_snapshot(snap));
                }
                HotCacheState::Invalidated => return None,
                HotCacheState::Empty => {}
            }
        }
        let snap = self.arena.read_snapshot().ok()?;
        if snap.generation == 0 {
            return None;
        }
        let fresh = is_snapshot_fresh(&snap, max_age_ms);
        if let Ok(mut guard) = self.hot_cache.write()
            && matches!(*guard, HotCacheState::Empty)
        {
            *guard = HotCacheState::Warm(clone_snapshot(&snap));
        }
        fresh.then_some(snap)
    }

    /// Focus from the same UIA cache acquisition. Never substitute another generation.
    pub fn focused_element(s: &UiaSnapshot) -> Option<UiElement> {
        if s.generation == 0 {
            return None;
        }
        let mut focused = s
            .nodes
            .iter()
            .filter(|n| n.flags & node_flags::FOCUSED != 0);
        let node = focused.next()?;
        if focused.next().is_some() || node.flags & node_flags::INCOMPLETE != 0 {
            return None;
        }
        Some(from_compact_node(node))
    }

    /// Returns the most recent non-SkyStrike foreground window observed by the background tracker.
    pub fn last_foreground_target(&self) -> Option<ForegroundTarget> {
        self.last_target.lock().ok().and_then(|g| g.clone())
    }

    /// Returns the most recent background refresh error, if any.
    pub fn last_refresh_error(&self) -> Option<String> {
        self.last_refresh_error.lock().ok().and_then(|g| g.clone())
    }

    /// Publishes elements directly into the inactive SHM slot and flips active pointer.
    pub fn publish_snapshot(&self, hwnd: i64, elements: &[UiElement]) -> Result<u64, String> {
        let compact = to_compact_nodes(elements);
        let generation = self
            .arena
            .publish_nodes(hwnd, &compact)
            .map_err(|e| e.to_string())?;
        if let Ok(mut hot) = self.hot_cache.write() {
            *hot = HotCacheState::Warm(UiaSnapshot {
                generation,
                hwnd,
                pid: 0,
                creation_time_100ns: 0,
                request_id: 0,
                capture_epoch_ms: 0,
                nodes: compact,
            });
        }
        Ok(generation)
    }

    pub fn bump_dirty_event(&self) -> u64 {
        let next = self.dirty_events.fetch_add(1, Ordering::AcqRel) + 1;
        self.notify_background_worker();
        next
    }

    pub fn dirty_event_count(&self) -> u64 {
        self.dirty_events.load(Ordering::Acquire)
    }

    /// Schedules an immediate non-blocking UIA refresh for the currently tracked non-SkyStrike
    /// foreground window without blocking the calling GUI or session thread.
    pub fn request_fresh_snapshot_nonblocking(&self) {
        self.request_fresh_snapshot_for_nonblocking(None);
    }

    /// Schedules an immediate non-blocking UIA refresh for `target_hwnd` (or tracked foreground
    /// window when `None`) without blocking the calling thread.
    pub fn request_fresh_snapshot_for_nonblocking(&self, target_hwnd: Option<isize>) -> u64 {
        let mut pending = self
            .pending_request
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let id = next_request_id();
        *pending = (id, target_hwnd);
        drop(pending);
        self.notify_background_worker();
        id
    }

    /// Keep automatic refreshes on the same validated private window as
    /// explicit requests, even while another application owns the foreground.
    pub fn set_private_window(&self, binding: Option<BoundPrivateWindow>) {
        let target = binding.as_ref().map(|b| b.hwnd);
        *self.private.lock().unwrap_or_else(|e| e.into_inner()) =
            binding.map_or(CaptureScope::Foreground, CaptureScope::Private);
        if let Ok(mut hot) = self.hot_cache.write() {
            *hot = HotCacheState::Invalidated;
        }
        self.request_fresh_snapshot_for_nonblocking(target);
    }

    /// A private target without a live binding must never fall back to the foreground.
    pub fn suspend_capture(&self) {
        *self.private.lock().unwrap_or_else(|e| e.into_inner()) = CaptureScope::Suspended;
        if let Ok(mut hot) = self.hot_cache.write() {
            *hot = HotCacheState::Invalidated;
        }
        self.request_fresh_snapshot_for_nonblocking(None);
    }

    fn notify_background_worker(&self) {
        let (lock, cv) = &*self.wake_lock;
        if let Ok(mut seq) = lock.lock() {
            *seq = seq.wrapping_add(1);
            cv.notify_all();
        }
    }

    /// Starts the production background UIA refresh pump (WinEvent coalescing + non-SkyStrike
    /// foreground tracking + supervised `--uia-worker` snapshots). Idempotent if already running.
    pub fn start_background_refresh(&mut self, exclude_pid: u32) -> Result<(), String> {
        self.start_background_refresh_with_worker(
            exclude_pid,
            std::env::current_exe().map_err(|e| e.to_string())?,
        )
    }

    /// Hosts without a --uia-worker entry point (such as the operator test
    /// harness) can use the built SkyStrike application for supervised capture.
    pub fn start_background_refresh_with_worker(
        &mut self,
        exclude_pid: u32,
        worker_exe: std::path::PathBuf,
    ) -> Result<(), String> {
        if !worker_exe.is_absolute() {
            return Err("An absolute path to the UIA worker is required".into());
        }
        if self.bg_refresh.is_some() {
            return Ok(());
        }
        // A stopped thread may still be draining a timed-out pipe exchange.
        // Restarting this supervisor must never wake that old producer.
        if !self.running.load(Ordering::Acquire) {
            self.running = Arc::new(AtomicBool::new(true));
        }

        #[cfg(windows)]
        let (winevent_tid, winevent_finished, winevent_handle) = {
            let tid = Arc::new(AtomicU32::new(0));
            let done = Arc::new(AtomicBool::new(false));
            let handle = self.spawn_managed_winevent_pump(Arc::clone(&tid), Arc::clone(&done))?;
            (tid, done, Some(handle))
        };

        #[cfg(windows)]
        let bg_arena = Arc::clone(&self.arena);
        #[cfg(windows)]
        let bg_hot_cache = Arc::clone(&self.hot_cache);
        let running = Arc::clone(&self.running);
        let dirty_events = Arc::clone(&self.dirty_events);
        let private = Arc::clone(&self.private);
        let pending_request = Arc::clone(&self.pending_request);
        let wake_lock = Arc::clone(&self.wake_lock);
        let last_target = Arc::clone(&self.last_target);
        let last_refresh_error = Arc::clone(&self.last_refresh_error);
        let finished = Arc::new(AtomicBool::new(false));
        let finished_bg = Arc::clone(&finished);

        let handle = std::thread::Builder::new()
            .name("skystrike-uia-refresh".into())
            .spawn(move || {
                let tracker = ForegroundWindowTracker::new(exclude_pid);
                let mut debouncer = WinEventDebouncer::new(WINEVENT_DEBOUNCE_MS);
                let mut seen_dirty = dirty_events.load(Ordering::Acquire);
                #[cfg(windows)]
                let mut seen_global = GLOBAL_WINEVENT_SEQ.load(Ordering::Relaxed);
                let mut seen_req = 0u64;
                let mut last_snap_hwnd: isize = 0;
                let mut last_raw_fg_hwnd: isize = 0;
                let mut cached_polled: Option<ForegroundTarget> = None;
                #[cfg(windows)]
                let mut bg_worker: Option<WinSupervisedWorker> = None;

                while running.load(Ordering::Acquire) {
                    let seen_wake_seq = *wake_lock.0.lock().unwrap_or_else(|e| e.into_inner());
                    let now = Instant::now();
                    let mut winevent_fired = false;
                    let cur_dirty = dirty_events.load(Ordering::Acquire);
                    if cur_dirty != seen_dirty {
                        seen_dirty = cur_dirty;
                        debouncer.mark_dirty(now);
                        winevent_fired = true;
                    }
                    #[cfg(windows)]
                    {
                        let cur_global = GLOBAL_WINEVENT_SEQ.load(Ordering::Relaxed);
                        if cur_global != seen_global {
                            seen_global = cur_global;
                            debouncer.mark_dirty(now);
                            winevent_fired = true;
                        }
                    }

                    let (cur_req, requested_hwnd) =
                        *pending_request.lock().unwrap_or_else(|e| e.into_inner());
                    let explicit_req = cur_req != seen_req;

                    let binding = private.lock().unwrap_or_else(|e| e.into_inner()).clone();
                    let polled = if binding == CaptureScope::Foreground {
                        #[cfg(windows)]
                        let cur_raw_fg_hwnd = unsafe {
                            windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow().0
                                as isize
                        };
                        #[cfg(not(windows))]
                        let cur_raw_fg_hwnd = 0isize;

                        let cached_invalid = cached_polled
                            .as_ref()
                            .is_some_and(|fg| !is_window_handle_valid(fg.hwnd));
                        let need_poll = cur_raw_fg_hwnd != last_raw_fg_hwnd
                            || winevent_fired
                            || explicit_req
                            || cached_invalid
                            || (last_raw_fg_hwnd == 0 && cached_polled.is_none());

                        if need_poll {
                            last_raw_fg_hwnd = cur_raw_fg_hwnd;
                            let fresh = tracker.poll();
                            cached_polled = fresh.clone();
                            fresh
                        } else {
                            cached_polled.clone()
                        }
                    } else {
                        last_raw_fg_hwnd = 0;
                        cached_polled = None;
                        None
                    };
                    let polled_hwnd = polled.as_ref().map(|fg| fg.hwnd);
                    if let Some(fg) = polled
                        && let Ok(mut g) = last_target.lock()
                        && g.as_ref() != Some(&fg)
                    {
                        *g = Some(fg);
                    }

                    let fg_changed =
                        polled_hwnd.is_some_and(|hwnd| hwnd != 0 && hwnd != last_snap_hwnd);
                    let should_snap = explicit_req || fg_changed || debouncer.should_flush(now);

                    if should_snap {
                        seen_req = cur_req;
                        debouncer.clear();
                        let request_id = if explicit_req { cur_req } else { 0 };
                        let target_hwnd = if binding == CaptureScope::Suspended {
                            None
                        } else if let CaptureScope::Private(bound) = &binding {
                            is_bound_window_still_valid(bound).then_some(bound.hwnd)
                        } else if explicit_req && requested_hwnd.is_some() {
                            requested_hwnd
                        } else {
                            polled_hwnd.or_else(|| tracker.last_live_target().map(|fg| fg.hwnd))
                        };

                        if let Some(hwnd) = target_hwnd.filter(|&h| is_window_handle_valid(h)) {
                            last_snap_hwnd = hwnd;
                            #[cfg(windows)]
                            {
                                let snap_res = supervised_capture(
                                    &mut bg_worker,
                                    Some(hwnd),
                                    request_id,
                                    Some(&worker_exe),
                                )
                                .and_then(|mut s| {
                                    if !running.load(Ordering::Acquire) {
                                        return Err("UIA refresh stopped".into());
                                    }
                                    let scope = private.lock().unwrap_or_else(|e| e.into_inner());
                                    if *scope != binding {
                                        return Err("UIA capture scope changed".into());
                                    }
                                    let generation = publish_capture(&bg_arena, &s)?;
                                    s.generation = generation;
                                    if let Ok(mut hot) = bg_hot_cache.write() {
                                        *hot = HotCacheState::Warm(s);
                                    }
                                    Ok(generation)
                                });
                                if let Ok(mut err_g) = last_refresh_error.lock() {
                                    *err_g = snap_res.err();
                                }
                            }
                            #[cfg(not(windows))]
                            {
                                let _ = (&last_refresh_error, hwnd, request_id);
                            }
                        }
                    }

                    if !running.load(Ordering::Acquire) {
                        break;
                    }

                    let wait_dur = debouncer
                        .remaining(Instant::now())
                        .unwrap_or_else(|| Duration::from_millis(35));
                    if !wait_dur.is_zero() {
                        let (lock, cv) = &*wake_lock;
                        if let Ok(guard) = lock.lock()
                            && *guard == seen_wake_seq
                            && running.load(Ordering::Acquire)
                        {
                            let _ = cv.wait_timeout(guard, wait_dur);
                        }
                    }
                }

                #[cfg(windows)]
                drop(bg_worker);
                finished_bg.store(true, Ordering::Release);
            })
            .map_err(|e| format!("failed to spawn UIA background refresh thread: {e}"))?;

        self.bg_refresh = Some(BackgroundRefreshHandle {
            finished,
            handle: Some(handle),
            #[cfg(windows)]
            winevent_tid,
            #[cfg(windows)]
            winevent_finished,
            #[cfg(windows)]
            winevent_handle,
        });
        Ok(())
    }

    /// A cloneable stop signal for the UI thread, independent of the session queue.
    pub fn shutdown_signal(&self) -> Arc<dyn Fn() + Send + Sync> {
        let running = self.running.clone();
        let wake = self.wake_lock.clone();
        #[cfg(windows)]
        let tid = self.bg_refresh.as_ref().map(|bg| bg.winevent_tid.clone());
        Arc::new(move || {
            running.store(false, Ordering::Release);
            if let Ok(mut seq) = wake.0.lock() {
                *seq = seq.wrapping_add(1);
            }
            wake.1.notify_all();
            #[cfg(windows)]
            if let Some(tid) = tid
                .as_ref()
                .map(|id| id.load(Ordering::Acquire))
                .filter(|id| *id != 0)
            {
                use windows::Win32::{
                    Foundation::{LPARAM, WPARAM},
                    UI::WindowsAndMessaging::{PostThreadMessageW, WM_QUIT},
                };
                unsafe {
                    let _ = PostThreadMessageW(tid, WM_QUIT, WPARAM(0), LPARAM(0));
                }
            }
        })
    }

    /// Stops background refresh threads and any child worker within [`MAX_TEARDOWN_WAIT_MS`] (`<= 250 ms`).
    pub fn stop_background_refresh(&mut self) {
        self.stop_before(Instant::now() + Duration::from_millis(MAX_TEARDOWN_WAIT_MS));
    }

    pub fn stop_before(&mut self, deadline: Instant) {
        self.shutdown_signal()();
        if let Some(mut bg) = self.bg_refresh.take() {
            if let Some(handle) = bg.handle.take() {
                join_bounded(handle, &bg.finished, deadline);
            }
            #[cfg(windows)]
            if let Some(handle) = bg.winevent_handle.take() {
                join_bounded(handle, &bg.winevent_finished, deadline);
            }
        }

        #[cfg(windows)]
        {
            self.worker = None;
        }
    }

    /// Requests a live UIA snapshot from the Job-Object-supervised `--uia-worker` child over
    /// `OVERLAPPED` Named Pipe (`1,100 ms` watchdog; auto-restarts child on hang).
    pub fn request_supervised_snapshot(&mut self) -> Result<(u64, i64, Vec<UiElement>), String> {
        self.request_supervised_snapshot_for(None)
    }

    /// Requests a live UIA snapshot for a specific `target_hwnd` (or foreground window when `None`)
    /// from the Job-Object-supervised `--uia-worker` child.
    pub fn request_supervised_snapshot_for(
        &mut self,
        target_hwnd: Option<isize>,
    ) -> Result<(u64, i64, Vec<UiElement>), String> {
        #[cfg(windows)]
        {
            let s = self.supervised_snapshot(target_hwnd)?;
            Ok((s.generation, s.hwnd, from_compact_nodes(&s.nodes)))
        }
        #[cfg(not(windows))]
        {
            let _ = target_hwnd;
            Err("Supervised UIA capture requires Windows".into())
        }
    }

    #[cfg(windows)]
    pub(crate) fn supervised_snapshot(
        &mut self,
        target: Option<isize>,
    ) -> Result<skyproto::shm::UiaSnapshot, String> {
        let mut snap = supervised_capture(&mut self.worker, target, next_request_id(), None)?;
        snap.generation = publish_capture(&self.arena, &snap)?;
        if let Ok(mut hot) = self.hot_cache.write() {
            *hot = HotCacheState::Warm(clone_snapshot(&snap));
        }
        Ok(snap)
    }

    /// Starts the `SetWinEventHook(WINEVENT_OUTOFCONTEXT)` background pump watching foreground,
    /// focus, menu-popup, selection, location, and name changes with `18 ms` coalescing.
    #[cfg(windows)]
    pub fn start_winevent_hook_pump(&self) -> Result<std::thread::JoinHandle<()>, String> {
        let tid = Arc::new(AtomicU32::new(0));
        let finished = Arc::new(AtomicBool::new(false));
        self.spawn_managed_winevent_pump(tid, finished)
    }

    #[cfg(windows)]
    fn spawn_managed_winevent_pump(
        &self,
        thread_id_out: Arc<AtomicU32>,
        finished_out: Arc<AtomicBool>,
    ) -> Result<std::thread::JoinHandle<()>, String> {
        use windows::Win32::System::Threading::GetCurrentThreadId;
        use windows::Win32::UI::Accessibility::{SetWinEventHook, UnhookWinEvent};
        use windows::Win32::UI::WindowsAndMessaging::{
            DispatchMessageW, EVENT_OBJECT_FOCUS, EVENT_OBJECT_LOCATIONCHANGE,
            EVENT_OBJECT_NAMECHANGE, EVENT_OBJECT_SELECTION, EVENT_SYSTEM_FOREGROUND,
            EVENT_SYSTEM_MENUPOPUPSTART, GetMessageW, MSG, OBJID_CARET, OBJID_CURSOR, PM_NOREMOVE,
            PeekMessageW, TranslateMessage, WINEVENT_OUTOFCONTEXT, WINEVENT_SKIPOWNPROCESS,
        };

        let running = Arc::clone(&self.running);
        let dirty_events = Arc::clone(&self.dirty_events);
        let wake_lock = Arc::clone(&self.wake_lock);

        unsafe extern "system" fn win_event_cb(
            _hook: windows::Win32::UI::Accessibility::HWINEVENTHOOK,
            event: u32,
            _hwnd: windows::Win32::Foundation::HWND,
            id_object: i32,
            _id_child: i32,
            _thread: u32,
            _time: u32,
        ) {
            if event == EVENT_OBJECT_LOCATIONCHANGE
                && (id_object == OBJID_CURSOR.0 || id_object == OBJID_CARET.0)
            {
                return;
            }
            GLOBAL_WINEVENT_SEQ.fetch_add(1, Ordering::Relaxed);
        }

        std::thread::Builder::new()
            .name("skystrike-winevent".into())
            .spawn(move || unsafe {
                let mut msg = MSG::default();
                let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);
                thread_id_out.store(GetCurrentThreadId(), Ordering::Release);

                let h1 = SetWinEventHook(
                    EVENT_SYSTEM_FOREGROUND,
                    EVENT_SYSTEM_MENUPOPUPSTART,
                    None,
                    Some(win_event_cb),
                    0,
                    0,
                    WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
                );
                let h2 = SetWinEventHook(
                    EVENT_OBJECT_FOCUS,
                    EVENT_OBJECT_SELECTION,
                    None,
                    Some(win_event_cb),
                    0,
                    0,
                    WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
                );
                let h3 = SetWinEventHook(
                    EVENT_OBJECT_LOCATIONCHANGE,
                    EVENT_OBJECT_NAMECHANGE,
                    None,
                    Some(win_event_cb),
                    0,
                    0,
                    WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
                );
                let mut last_seen = GLOBAL_WINEVENT_SEQ.load(Ordering::Relaxed);
                while running.load(Ordering::Acquire) && GetMessageW(&mut msg, None, 0, 0).as_bool()
                {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                    let cur = GLOBAL_WINEVENT_SEQ.load(Ordering::Relaxed);
                    if cur != last_seen {
                        dirty_events.fetch_add(cur.wrapping_sub(last_seen), Ordering::AcqRel);
                        last_seen = cur;
                        let (lock, cv) = &*wake_lock;
                        if let Ok(mut seq) = lock.lock() {
                            *seq = seq.wrapping_add(1);
                            cv.notify_all();
                        }
                    }
                }
                if !h1.is_invalid() {
                    let _ = UnhookWinEvent(h1);
                }
                if !h2.is_invalid() {
                    let _ = UnhookWinEvent(h2);
                }
                if !h3.is_invalid() {
                    let _ = UnhookWinEvent(h3);
                }
                finished_out.store(true, Ordering::Release);
            })
            .map_err(|e| format!("failed to spawn WinEvent thread: {e}"))
    }
}

fn join_bounded(handle: std::thread::JoinHandle<()>, finished: &AtomicBool, deadline: Instant) {
    while !finished.load(Ordering::Acquire) || !handle.is_finished() {
        if Instant::now() >= deadline {
            // Detach cleanly rather than stalling Win32 shutdown beyond MAX_TEARDOWN_WAIT_MS.
            return;
        }
        std::thread::sleep(
            Duration::from_millis(5).min(deadline.saturating_duration_since(Instant::now())),
        );
    }
    let _ = handle.join();
}

impl Drop for UiaPrefetchSupervisor {
    fn drop(&mut self) {
        self.stop_background_refresh();
    }
}

#[cfg(windows)]
struct WinSupervisedWorker {
    child: std::process::Child,
    identity: Option<crate::contained_process::ProcessIdentity>,
    pipe: skyproto::pipe::OverlappedPipeClient,
    job_handle: isize,
    arena: UiaShmArena,
}

#[cfg(windows)]
impl Drop for WinSupervisedWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        if self.job_handle != 0 {
            unsafe {
                let _ = windows::Win32::Foundation::CloseHandle(
                    windows::Win32::Foundation::HANDLE(self.job_handle as *mut std::ffi::c_void),
                );
            }
            self.job_handle = 0;
        }
        // Windows releases the process handle on drop. Do not add another
        // wait to the shared shutdown deadline.
    }
}

#[cfg(windows)]
fn publish_capture(arena: &UiaShmArena, s: &skyproto::shm::UiaSnapshot) -> Result<u64, String> {
    arena
        .publish_snapshot(
            s.hwnd,
            s.pid,
            s.creation_time_100ns,
            s.request_id,
            s.capture_epoch_ms,
            &s.nodes,
        )
        .map_err(|e| e.to_string())
}

#[cfg(windows)]
fn validate_capture(
    s: &skyproto::shm::UiaSnapshot,
    target: Option<isize>,
    request_id: u64,
    started: u64,
    generation: u64,
    node_count: u32,
) -> Result<(), String> {
    if s.generation == 0
        || s.generation != generation
        || s.request_id != request_id
        || s.hwnd == 0
        || s.pid == 0
        || s.creation_time_100ns == 0
        || s.capture_epoch_ms == 0
        || s.capture_epoch_ms < started
        || target.is_some_and(|h| h as i64 != s.hwnd)
        || s.nodes.len() != node_count as usize
        || s.nodes.len() > MAX_UIA_ELEMENTS
        || s.nodes
            .iter()
            .enumerate()
            .any(|(idx, n)| usize::from(n.id) != idx + 1)
    {
        return Err("UIA snapshot does not match the requested capture".into());
    }
    Ok(())
}

// Each child writes to a private staging mapping. Killing it mid-publication
// cannot strand an odd sequence in the session's arena or expose a late result.
#[cfg(windows)]
fn supervised_capture(
    worker_slot: &mut Option<WinSupervisedWorker>,
    target: Option<isize>,
    request_id: u64,
    worker_exe: Option<&std::path::Path>,
) -> Result<skyproto::shm::UiaSnapshot, String> {
    use skyproto::pipe::{ControlRequest, ControlResponse};
    let identity = match target {
        Some(hwnd) => Some(window_identity(hwnd).ok_or("UIA target unavailable")?),
        None => None,
    };
    if worker_slot.as_mut().is_some_and(|worker| {
        !matches!(worker.child.try_wait(), Ok(None))
            || worker
                .identity
                .as_ref()
                .is_some_and(|id| !id.matches_live())
    }) {
        *worker_slot = None;
    }
    if worker_slot.is_none() {
        *worker_slot = Some(match worker_exe {
            Some(exe) => spawn_uia_worker_from(exe)?,
            None => spawn_uia_worker()?,
        });
    }
    let worker = worker_slot.as_mut().ok_or("UIA worker missing")?;
    let started = epoch_ms();
    let result = worker.pipe.exchange(
        &ControlRequest::SnapshotFor {
            hwnd: target.map(|h| h as i64),
            request_id,
        },
        UIA_WATCHDOG_TIMEOUT_MS as u32,
    );
    let (generation, node_count) = match result {
        Ok(ControlResponse::SnapshotReady {
            generation,
            node_count,
        }) => (generation, node_count),
        Ok(ControlResponse::Error(err)) => return Err(err),
        other => {
            *worker_slot = None;
            return Err(format!(
                "UIA worker failed or timed out ({other:?}), worker recycled"
            ));
        }
    };
    let snap = worker.arena.read_snapshot().map_err(|e| e.to_string())?;
    validate_capture(&snap, target, request_id, started, generation, node_count)?;
    let captured = skystrike_core::WindowIdentity {
        hwnd: snap.hwnd as isize,
        pid: snap.pid,
        creation_time_100ns: snap.creation_time_100ns,
    };
    if identity.is_some_and(|original| original.identity() != captured) || !same_window(captured) {
        return Err("UIA target changed during capture".into());
    }
    Ok(snap)
}

#[cfg(windows)]
fn create_kill_on_close_job() -> Option<isize> {
    use windows::Win32::System::JobObjects::{
        CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JobObjectExtendedLimitInformation, SetInformationJobObject,
    };

    unsafe {
        let job = CreateJobObjectW(None, None).ok()?;
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
        .is_err()
        {
            let _ = windows::Win32::Foundation::CloseHandle(job);
            return None;
        }
        Some(job.0 as isize)
    }
}

#[cfg(windows)]
fn spawn_uia_worker() -> Result<WinSupervisedWorker, String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    spawn_uia_worker_from(&exe)
}

#[cfg(windows)]
fn spawn_uia_worker_from(exe: &std::path::Path) -> Result<WinSupervisedWorker, String> {
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::AssignProcessToJobObject;

    let seq = WORKER_PIPE_SEQ.fetch_add(1, Ordering::Relaxed);
    let shm_name = format!("Local\\SkyStrikeCapture-{}-{seq}", std::process::id());
    let arena = UiaShmArena::create_or_open(&shm_name).map_err(|e| e.to_string())?;
    let temp_pipe = format!(
        "{}-{seq}",
        skyproto::pipe::control_pipe_name(std::process::id())
    );

    crate::contained_process::validate_program_path(exe.as_os_str())
        .map_err(|e| format!("refused --uia-worker executable: {e}"))?;

    let mut child = Command::new(exe)
        .args(["--uia-worker", "--pipe", &temp_pipe, "--shm", &shm_name])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
        .spawn()
        .map_err(|e| format!("failed to spawn --uia-worker: {e}"))?;
    let identity = crate::contained_process::ProcessIdentity::query_pid(child.id()).ok();

    let Some(job_handle) = create_kill_on_close_job() else {
        let _ = child.kill();
        return Err("Cannot supervise UIA worker".into());
    };
    if let Err(error) = unsafe {
        AssignProcessToJobObject(
            HANDLE(job_handle as *mut std::ffi::c_void),
            HANDLE(child.as_raw_handle()),
        )
    } {
        let _ = child.kill();
        let _ = unsafe { windows::Win32::Foundation::CloseHandle(HANDLE(job_handle as _)) };
        return Err(format!("Cannot supervise UIA worker: {error}"));
    }

    let mut last_err = String::new();
    for _ in 0..40 {
        if let Ok(Some(status)) = child.try_wait() {
            if job_handle != 0 {
                unsafe {
                    let _ = windows::Win32::Foundation::CloseHandle(HANDLE(
                        job_handle as *mut std::ffi::c_void,
                    ));
                }
            }
            return Err(format!("--uia-worker exited early with status {status}"));
        }
        match skyproto::pipe::OverlappedPipeClient::connect(&temp_pipe) {
            Ok(pipe) => {
                if let Some(ref id) = identity
                    && !id.matches_live()
                {
                    drop(pipe);
                    let _ = child.kill();
                    if job_handle != 0 {
                        unsafe {
                            let _ = windows::Win32::Foundation::CloseHandle(HANDLE(
                                job_handle as *mut std::ffi::c_void,
                            ));
                        }
                    }
                    return Err("--uia-worker PID identity changed before handshake".into());
                }
                return Ok(WinSupervisedWorker {
                    child,
                    identity,
                    pipe,
                    job_handle,
                    arena,
                });
            }
            Err(e) => {
                last_err = e.to_string();
                std::thread::sleep(Duration::from_millis(15));
            }
        }
    }

    let _ = child.kill();
    if job_handle != 0 {
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(HANDLE(
                job_handle as *mut std::ffi::c_void,
            ));
        }
    }
    Err(format!(
        "Timed out connecting to --uia-worker named pipe: {last_err}"
    ))
}

#[cfg(windows)]
fn cache_request(
    automation: &windows::Win32::UI::Accessibility::IUIAutomation,
) -> windows::core::Result<windows::Win32::UI::Accessibility::IUIAutomationCacheRequest> {
    use windows::Win32::UI::Accessibility::*;
    unsafe {
        // Never bulk-cache Value.Value. A failed cache setup cannot prove absence.
        let request = automation.CreateCacheRequest()?;
        for property in [
            UIA_NamePropertyId,
            UIA_HasKeyboardFocusPropertyId,
            UIA_ControlTypePropertyId,
            UIA_BoundingRectanglePropertyId,
            UIA_IsEnabledPropertyId,
            UIA_IsOffscreenPropertyId,
            UIA_IsPasswordPropertyId,
            UIA_RuntimeIdPropertyId,
        ] {
            request.AddProperty(property)?;
        }
        // Batch optional state with the existing supervised acquisition. Avoid
        // synchronous cross-process pattern queries for each node in the tree.
        for (pattern, property) in [
            (UIA_TogglePatternId, UIA_ToggleToggleStatePropertyId),
            (
                UIA_SelectionItemPatternId,
                UIA_SelectionItemIsSelectedPropertyId,
            ),
            (
                UIA_ExpandCollapsePatternId,
                UIA_ExpandCollapseExpandCollapseStatePropertyId,
            ),
        ] {
            let _ = request
                .AddPattern(pattern)
                .and_then(|_| request.AddProperty(property));
        }
        request.SetTreeScope(TreeScope_Subtree)?;
        Ok(request)
    }
}

/// Direct COM capture for dedicated callers. Live postconditions use a supervised process.
pub fn capture_uia_elements_for_hwnd(hwnd: isize) -> Result<Vec<UiElement>, WinError> {
    let _slot = SEMANTIC_SLOTS
        .try_acquire(skystrike_core::affine::SemanticSlotKind::Traversal)
        .ok_or_else(|| WinError::Os("UIA tree is busy".into()))?;
    if !is_window_handle_valid(hwnd) {
        return Err(WinError::Os(format!(
            "cannot inspect UIA elements: window {hwnd:#x} is invalid"
        )));
    }
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::System::Com::{
            CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
            CoUninitialize,
        };
        use windows::Win32::UI::Accessibility::{CUIAutomation, IUIAutomation};

        let com_init = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) }.is_ok();
        let res = (|| -> Result<Vec<UiElement>, WinError> {
            let automation: IUIAutomation =
                unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER) }
                    .map_err(|e| WinError::Os(format!("CoCreateInstance(CUIAutomation): {e}")))?;
            let cache_req = cache_request(&automation)
                .map_err(|e| WinError::Os(format!("CreateCacheRequest: {e}")))?;
            let h = HWND(hwnd as *mut std::ffi::c_void);
            let root = unsafe { automation.ElementFromHandleBuildCache(h, &cache_req) }
                .map_err(|e| WinError::Os(format!("ElementFromHandleBuildCache: {e}")))?;
            let mut wr = windows::Win32::Foundation::RECT::default();
            let clip_rect =
                if unsafe { windows::Win32::UI::WindowsAndMessaging::GetWindowRect(h, &mut wr) }
                    .is_ok()
                    && wr.right > wr.left
                    && wr.bottom > wr.top
                {
                    Some([
                        wr.left.saturating_sub(4),
                        wr.top.saturating_sub(4),
                        wr.right.saturating_add(4),
                        wr.bottom.saturating_add(4),
                    ])
                } else {
                    None
                };
            let mut elements = Vec::with_capacity(64);
            unsafe { walk_cached_uia_element(&root, 0, clip_rect, &mut elements, &mut Vec::new()) };
            Ok(elements)
        })();
        if com_init {
            unsafe {
                CoUninitialize();
            }
        }
        res
    }
    #[cfg(not(windows))]
    {
        Err(WinError::Os(
            "capture_uia_elements_for_hwnd requires Windows".into(),
        ))
    }
}

/// Reads a one-dimensional `SAFEARRAY` of signed 32-bit integers without taking ownership.
#[cfg(windows)]
unsafe fn read_i32_safearray(ptr: *mut windows::Win32::System::Com::SAFEARRAY) -> Option<Vec<i32>> {
    use windows::Win32::System::Ole::*;
    if ptr.is_null() {
        return None;
    }
    unsafe {
        if SafeArrayGetDim(ptr) != 1 || SafeArrayGetElemsize(ptr) != 4 {
            return None;
        }
        let lo = SafeArrayGetLBound(ptr, 1).ok()?;
        let hi = SafeArrayGetUBound(ptr, 1).ok()?;
        let span = hi.checked_sub(lo)?;
        if !(0..256).contains(&span) {
            return None;
        }
        let mut out = Vec::with_capacity((span as usize) + 1);
        for index in lo..=hi {
            let mut value = 0i32;
            SafeArrayGetElement(ptr, &index, (&raw mut value).cast()).ok()?;
            out.push(value);
        }
        Some(out)
    }
}

/// Reads `UIA_RuntimeIdPropertyId` from the element's cached property bag (eliminating a live
/// cross-process COM RPC per node), falling back to `GetRuntimeId()` only if cached retrieval
/// fails or is unavailable.
#[cfg(windows)]
pub(crate) fn cached_runtime_id(
    el: &windows::Win32::UI::Accessibility::IUIAutomationElement,
) -> Option<Vec<i32>> {
    use windows::Win32::System::Variant::{VT_ARRAY, VT_BYREF, VT_I4};
    use windows::Win32::UI::Accessibility::UIA_RuntimeIdPropertyId;

    if let Ok(var) = unsafe { el.GetCachedPropertyValue(UIA_RuntimeIdPropertyId) } {
        let vt = var.vt();
        let ptr = if vt == (VT_ARRAY | VT_I4) {
            unsafe { var.Anonymous.Anonymous.Anonymous.parray }
        } else if vt == (VT_ARRAY | VT_I4 | VT_BYREF) {
            let pp = unsafe { var.Anonymous.Anonymous.Anonymous.pparray };
            if pp.is_null() {
                std::ptr::null_mut()
            } else {
                unsafe { *pp }
            }
        } else {
            std::ptr::null_mut()
        };
        if let Some(ids) = unsafe { read_i32_safearray(ptr) } {
            return Some(ids);
        }
    }
    runtime_id(el)
}

/// GetRuntimeId transfers ownership of a one-dimensional SAFEARRAY of signed ints.
#[cfg(windows)]
pub(crate) fn runtime_id(
    el: &windows::Win32::UI::Accessibility::IUIAutomationElement,
) -> Option<Vec<i32>> {
    use windows::Win32::System::{Com::SAFEARRAY, Ole::SafeArrayDestroy};
    struct OwnedArray(*mut SAFEARRAY);
    impl Drop for OwnedArray {
        fn drop(&mut self) {
            unsafe {
                let _ = SafeArrayDestroy(self.0);
            }
        }
    }
    unsafe {
        let ptr = el.GetRuntimeId().ok()?;
        if ptr.is_null() {
            return None;
        }
        let array = OwnedArray(ptr);
        read_i32_safearray(array.0)
    }
}

#[cfg(windows)]
fn checked_state(state: windows::Win32::UI::Accessibility::ToggleState) -> Option<bool> {
    use windows::Win32::UI::Accessibility::{ToggleState_Off, ToggleState_On};
    (state == ToggleState_Off || state == ToggleState_On).then_some(state == ToggleState_On)
}

#[cfg(windows)]
fn expanded_state(state: windows::Win32::UI::Accessibility::ExpandCollapseState) -> Option<bool> {
    use windows::Win32::UI::Accessibility::{
        ExpandCollapseState_Collapsed, ExpandCollapseState_Expanded,
    };
    (state == ExpandCollapseState_Collapsed || state == ExpandCollapseState_Expanded)
        .then_some(state == ExpandCollapseState_Expanded)
}

/// Check only state observed at acquisition. Called on the cancellation-aware
/// dispatch thread, after resolving the exact approved element.
#[cfg(windows)]
pub(crate) fn matches_live_state(
    el: &windows::Win32::UI::Accessibility::IUIAutomationElement,
    approved: &UiElement,
) -> bool {
    use windows::Win32::UI::Accessibility::*;
    unsafe {
        approved.is_checked.is_none_or(|expected| {
            el.GetCurrentPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId)
                .and_then(|p| p.CurrentToggleState())
                .ok()
                .and_then(checked_state)
                == Some(expected)
        }) && approved.is_selected.is_none_or(|expected| {
            el.GetCurrentPatternAs::<IUIAutomationSelectionItemPattern>(UIA_SelectionItemPatternId)
                .and_then(|p| p.CurrentIsSelected())
                .is_ok_and(|v| v.as_bool() == expected)
        }) && approved.is_expanded.is_none_or(|expected| {
            el.GetCurrentPatternAs::<IUIAutomationExpandCollapsePattern>(
                UIA_ExpandCollapsePatternId,
            )
            .and_then(|p| p.CurrentExpandCollapseState())
            .ok()
            .and_then(expanded_state)
                == Some(expected)
        })
    }
}

/// Returns `true` when `bounds` (`[left, top, right, bottom]`) overlaps `clip`.
#[cfg(any(windows, test))]
pub(crate) fn bounds_intersect_rect(bounds: [i32; 4], clip: [i32; 4]) -> bool {
    bounds[2] > bounds[0]
        && bounds[3] > bounds[1]
        && bounds[2] > clip[0]
        && bounds[0] < clip[2]
        && bounds[3] > clip[1]
        && bounds[1] < clip[3]
}

/// Leaf/item UIA roles that can be pruned without recursing when their valid bounding box lies
/// completely outside the visible target window (eliminating thousands of scrolled-out Electron/
/// Chromium DOM nodes that otherwise starve `MAX_UIA_ELEMENTS`).
#[cfg(any(windows, test))]
fn is_prunable_offscreen_role(role: &str) -> bool {
    matches!(
        role,
        "ListItem" | "TreeItem" | "Button" | "Text" | "Link" | "Hyperlink" | "Image"
    )
}

#[cfg(windows)]
unsafe fn walk_cached_uia_element(
    el: &windows::Win32::UI::Accessibility::IUIAutomationElement,
    depth: usize,
    clip_rect: Option<[i32; 4]>,
    out: &mut Vec<UiElement>,
    focused: &mut Vec<usize>,
) -> bool {
    if depth > MAX_UIA_DEPTH || out.len() >= MAX_UIA_ELEMENTS {
        return false;
    }
    let mut complete = true;
    let is_password = unsafe { el.CachedIsPassword() }
        .map(|b| b.as_bool())
        .unwrap_or_else(|_| {
            complete = false;
            true
        });
    let is_offscreen = unsafe { el.CachedIsOffscreen() }
        .map(|b| b.as_bool())
        .unwrap_or_else(|_| {
            complete = false;
            true
        });
    let is_enabled = unsafe { el.CachedIsEnabled() }
        .map(|b| b.as_bool())
        .unwrap_or(false);
    let bounds = unsafe { el.CachedBoundingRectangle() }
        .map(|r| [r.left, r.top, r.right, r.bottom])
        .unwrap_or_else(|_| {
            complete = false;
            [0, 0, 0, 0]
        });
    let ct = unsafe { el.CachedControlType() }
        .map(|id| uia_control_type_name(id.0))
        .unwrap_or("Other");
    let has_focus = unsafe { el.CachedHasKeyboardFocus() }.is_ok_and(|b| b.as_bool());
    let has_valid_bounds = bounds[2] > bounds[0] && bounds[3] > bounds[1];
    let in_visible_window =
        has_valid_bounds && clip_rect.is_none_or(|clip| bounds_intersect_rect(bounds, clip));
    if !is_password
        && !has_focus
        && depth > 0
        && has_valid_bounds
        && !in_visible_window
        && is_prunable_offscreen_role(ct)
    {
        return complete;
    }
    let name = if is_password {
        "[REDACTED]".into()
    } else {
        unsafe { el.CachedName() }
            .map(|b| b.to_string())
            .unwrap_or_else(|_| {
                complete = false;
                String::new()
            })
    };
    // An empty document can be the editor about to receive focus. Include
    // visible editors before the click so the resulting focus can be bound
    // to the same runtime ID. This confers no input or password permission.
    if is_password
        || (!is_offscreen
            && has_valid_bounds
            && (in_visible_window || has_focus)
            && (!name.trim().is_empty() || matches!(ct, "Document" | "Edit")))
    {
        if has_focus {
            focused.push(out.len());
        }
        use windows::Win32::UI::Accessibility::*;
        let selected = unsafe {
            el.GetCachedPatternAs::<IUIAutomationSelectionItemPattern>(UIA_SelectionItemPatternId)
                .and_then(|p| p.CachedIsSelected())
                .ok()
                .map(|v| v.as_bool())
        };
        let checked = unsafe {
            el.GetCachedPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId)
                .and_then(|p| p.CachedToggleState())
                .ok()
                .and_then(checked_state)
        };
        let expanded = unsafe {
            el.GetCachedPatternAs::<IUIAutomationExpandCollapsePattern>(UIA_ExpandCollapsePatternId)
                .and_then(|p| p.CachedExpandCollapseState())
                .ok()
                .and_then(expanded_state)
        };
        out.push(UiElement {
            runtime_id: cached_runtime_id(el).unwrap_or_default(),
            name,
            control_type: ct.to_string(),
            bounds,
            is_enabled,
            is_password,
            is_selected: selected,
            is_checked: checked,
            is_expanded: expanded,
        });
    }
    let children = match unsafe { el.GetCachedChildren() } {
        Ok(children) => children,
        // A successful call returning a null array for a leaf becomes
        // Error::empty in windows-rs. A failing HRESULT is still an error.
        Err(e) if e.code().is_ok() => return complete,
        Err(_) => return false,
    };
    let Ok(len) = (unsafe { children.Length() }) else {
        return false;
    };
    for i in 0..len {
        if depth == MAX_UIA_DEPTH || out.len() >= MAX_UIA_ELEMENTS {
            return false;
        }
        if let Ok(child) = unsafe { children.GetElement(i) } {
            complete &=
                unsafe { walk_cached_uia_element(&child, depth + 1, clip_rect, out, focused) };
        } else {
            complete = false;
        }
    }
    complete
}

/// Stateful lifecycle machine backing `ControlRequest::{Pause, Resume, Stop, Status}` inside
/// [`run_uia_worker_loop`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WorkerControlState {
    paused: bool,
    stopped: bool,
}

impl WorkerControlState {
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    pub const fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub const fn state_label(&self) -> &'static str {
        if self.stopped {
            "stopped"
        } else if self.paused {
            "paused"
        } else {
            "running"
        }
    }

    /// Applies a control request and returns `(response, should_exit_loop)`.
    pub fn apply(
        &mut self,
        req: &skyproto::pipe::ControlRequest,
    ) -> (skyproto::pipe::ControlResponse, bool) {
        use skyproto::pipe::{ControlRequest, ControlResponse};
        match req {
            ControlRequest::Pause => {
                if !self.stopped {
                    self.paused = true;
                }
                (
                    ControlResponse::StatusReport {
                        state: self.state_label().into(),
                        paused: self.paused,
                    },
                    false,
                )
            }
            ControlRequest::Resume => {
                if !self.stopped {
                    self.paused = false;
                }
                (
                    ControlResponse::StatusReport {
                        state: self.state_label().into(),
                        paused: self.paused,
                    },
                    false,
                )
            }
            ControlRequest::Stop => {
                self.paused = true;
                self.stopped = true;
                (
                    ControlResponse::StatusReport {
                        state: "stopped".into(),
                        paused: true,
                    },
                    true,
                )
            }
            ControlRequest::Status => (
                ControlResponse::StatusReport {
                    state: self.state_label().into(),
                    paused: self.paused,
                },
                false,
            ),
            _ => (
                ControlResponse::StatusReport {
                    state: self.state_label().into(),
                    paused: self.paused,
                },
                false,
            ),
        }
    }
}

/// Entry point executed inside `skystrike.exe --uia-worker --pipe <NAME> --shm <NAME>`.
/// Initializes STA COM `IUIAutomation` (never bulk-caching `Value.Value`), listens on
/// `OVERLAPPED` Named Pipe, and publishes snapshots into double-buffered SHM Arena.
pub fn run_uia_worker_loop(pipe_name: &str, shm_name: &str) -> Result<(), String> {
    #[cfg(windows)]
    {
        use skyproto::pipe::{
            ControlRequest, ControlResponse, OverlappedPipeServer, decode_control_request,
            encode_control_response,
        };
        use windows::Win32::System::Com::{
            CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
            CoUninitialize,
        };
        use windows::Win32::UI::Accessibility::{CUIAutomation, IUIAutomation};
        use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;

        unsafe {
            CoInitializeEx(None, COINIT_APARTMENTTHREADED)
                .ok()
                .map_err(|e| format!("CoInitializeEx(STA): {e}"))?;
        }
        let result = (|| -> Result<(), String> {
            let arena = UiaShmArena::create_or_open(shm_name).map_err(|e| e.to_string())?;
            let automation: IUIAutomation =
                unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER) }
                    .map_err(|e| format!("CoCreateInstance(CUIAutomation): {e}"))?;
            let cache_req =
                cache_request(&automation).map_err(|e| format!("CreateCacheRequest: {e}"))?;

            let mut server = OverlappedPipeServer::create(pipe_name).map_err(|e| e.to_string())?;
            server.wait_for_client(5_000).map_err(|e| e.to_string())?;
            let mut elements = Vec::with_capacity(128);
            let mut focused = Vec::with_capacity(4);
            let mut control = WorkerControlState::default();

            loop {
                let raw = match server.read_message(60_000) {
                    Ok(m) if m.len() >= 4 => m,
                    Ok(_) => continue,
                    Err(_) => break,
                };
                let len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
                if raw.len() - 4 != len {
                    continue;
                }
                let req = match decode_control_request(&raw[4..]) {
                    Ok(r) => r,
                    Err(_) => continue,
                };
                match req {
                    ControlRequest::Ping => {
                        let msg = encode_control_response(&ControlResponse::Pong {
                            pid: std::process::id(),
                        })
                        .map_err(|e| e.to_string())?;
                        let _ = server.write_message(&msg, 1_100);
                    }
                    ControlRequest::Shutdown => {
                        let msg = encode_control_response(&ControlResponse::AckShutdown)
                            .map_err(|e| e.to_string())?;
                        let _ = server.write_message(&msg, 1_100);
                        break;
                    }
                    ControlRequest::Health
                    | ControlRequest::InterruptTask { .. }
                    | ControlRequest::ReviewDraft { .. }
                    | ControlRequest::RegisterMcp { .. }
                    | ControlRequest::Readiness
                    | ControlRequest::UnregisterMcp
                    | ControlRequest::McpStep { .. }
                    | ControlRequest::McpReceipt { .. }
                    | ControlRequest::Annotate { .. }
                    | ControlRequest::CheckAccess { .. } => {
                        break;
                    }
                    ControlRequest::Pause
                    | ControlRequest::Resume
                    | ControlRequest::Stop
                    | ControlRequest::Status => {
                        let (resp, should_exit) = control.apply(&req);
                        let msg = encode_control_response(&resp).map_err(|e| e.to_string())?;
                        let _ = server.write_message(&msg, 1_100);
                        if should_exit {
                            break;
                        }
                    }
                    ControlRequest::Snapshot { hwnd }
                    | ControlRequest::SnapshotFor { hwnd, .. } => {
                        if control.is_paused() {
                            let msg = encode_control_response(&ControlResponse::Error(
                                "UIA worker is paused".into(),
                            ))
                            .map_err(|e| e.to_string())?;
                            let _ = server.write_message(&msg, 1_100);
                            continue;
                        }
                        let request_id = match req {
                            ControlRequest::SnapshotFor { request_id, .. } => request_id,
                            _ => 0,
                        };
                        let capture_epoch_ms = epoch_ms();
                        let target_hwnd = hwnd
                            .unwrap_or_else(|| unsafe { GetForegroundWindow().0 as isize as i64 });
                        let resp = if let Some(owner) = window_identity(target_hwnd as isize) {
                            let h = windows::Win32::Foundation::HWND(
                                target_hwnd as isize as *mut std::ffi::c_void,
                            );
                            match unsafe { automation.ElementFromHandleBuildCache(h, &cache_req) } {
                                Ok(root) => {
                                    elements.clear();
                                    focused.clear();
                                    let mut wr = windows::Win32::Foundation::RECT::default();
                                    let clip_rect = if unsafe {
                                        windows::Win32::UI::WindowsAndMessaging::GetWindowRect(
                                            h, &mut wr,
                                        )
                                    }
                                    .is_ok()
                                        && wr.right > wr.left
                                        && wr.bottom > wr.top
                                    {
                                        Some([
                                            wr.left.saturating_sub(4),
                                            wr.top.saturating_sub(4),
                                            wr.right.saturating_add(4),
                                            wr.bottom.saturating_add(4),
                                        ])
                                    } else {
                                        None
                                    };
                                    let complete = unsafe {
                                        walk_cached_uia_element(
                                            &root,
                                            0,
                                            clip_rect,
                                            &mut elements,
                                            &mut focused,
                                        )
                                    };
                                    let mut compact = to_compact_nodes(&elements);
                                    if !complete && let Some(first) = compact.first_mut() {
                                        first.flags |= node_flags::INCOMPLETE;
                                    }
                                    for &idx in &focused {
                                        compact[idx].flags |= node_flags::FOCUSED;
                                    }
                                    let count = compact.len() as u32;
                                    if !same_window(owner.identity()) {
                                        ControlResponse::Error(
                                            "UIA window changed during capture".into(),
                                        )
                                    } else {
                                        match arena.publish_snapshot(
                                            target_hwnd,
                                            owner.pid,
                                            owner.creation_time_100ns,
                                            request_id,
                                            capture_epoch_ms,
                                            &compact,
                                        ) {
                                            Ok(generation) => ControlResponse::SnapshotReady {
                                                generation,
                                                node_count: count,
                                            },
                                            Err(e) => ControlResponse::Error(e.to_string()),
                                        }
                                    }
                                }
                                Err(e) => ControlResponse::Error(format!(
                                    "ElementFromHandleBuildCache: {e}"
                                )),
                            }
                        } else {
                            ControlResponse::Error("Cannot identify UIA window owner".into())
                        };
                        let encoded = encode_control_response(&resp).map_err(|e| e.to_string())?;
                        let _ = server.write_message(&encoded, 1_100);
                    }
                }
            }
            Ok(())
        })();
        unsafe {
            CoUninitialize();
        }
        result
    }
    #[cfg(not(windows))]
    {
        let _ = (pipe_name, shm_name);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hud_handoff_accepts_only_the_verified_original_without_reactivation() {
        use HandoffOwner::*;
        for (owners, accepted, valid, expected, requests) in [
            (vec![Target, Target, Target], false, true, true, 0),
            (vec![Target, Target, Target], false, false, false, 0),
            (vec![Target, Target, Other], false, true, false, 0),
            (vec![Hud, Target, Target], false, true, true, 1),
            (vec![Hud, Target, Target], true, false, false, 1),
            (
                vec![Hud, Hud, Vacant, Vacant, Target, Target],
                true,
                true,
                true,
                1,
            ),
            (vec![Hud, Vacant, Other, Target], true, true, false, 1),
            (vec![Hud, Hud, Target], false, true, false, 1),
            (vec![Other, Target], true, true, false, 0),
            (vec![Vacant, Target], true, true, false, 0),
        ] {
            let mut count = 0;
            let mut observed = owners.iter().copied();
            let result = handoff(
                || true,
                || observed.next().expect("bounded foreground samples"),
                || {
                    count += 1;
                    accepted
                },
                || valid,
                || true,
            );
            assert_eq!(result.is_ok(), expected, "{owners:?}");
            assert_eq!(count, requests, "{owners:?}");
        }
    }

    #[test]
    fn hud_handoff_stops_during_activation_or_at_deadline() {
        use std::cell::Cell;
        for interrupted in [false, true] {
            let mut calls = 0;
            let waits = Cell::new(0);
            let result = handoff(
                || !interrupted || waits.get() < 2,
                || HandoffOwner::Hud,
                || {
                    calls += 1;
                    true
                },
                || panic!("target never returned"),
                || {
                    waits.set(waits.get() + 1);
                    waits.get() < 4
                },
            );
            assert!(result.is_err());
            assert_eq!(calls, 1);
            assert_eq!(waits.get(), if interrupted { 2 } else { 4 });
        }
    }

    /// Exercise the real Job Object, named pipe, COM traversal and staging mapping.
    /// Only the test's own hidden HWND is passed to the worker.
    #[test]
    #[cfg(windows)]
    #[ignore = "requires cargo build --bin skystrike and a Windows desktop"]
    fn supervised_worker_captures_only_the_requested_test_window() {
        use windows::Win32::UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, DispatchMessageW, MSG, PM_REMOVE, PeekMessageW,
            WS_POPUP,
        };
        use windows::core::w;
        let exe = std::env::current_exe().unwrap();
        let profile = exe
            .ancestors()
            .find(|path| {
                matches!(
                    path.file_name().and_then(|s| s.to_str()),
                    Some("deps" | "build")
                )
            })
            .and_then(|dir| dir.parent())
            .unwrap();
        let gui = profile.join("skystrike.exe");
        let worker = spawn_uia_worker_from(&gui).unwrap();
        let window = unsafe {
            CreateWindowExW(
                Default::default(),
                w!("STATIC"),
                w!("SkyStrike UIA fixture"),
                WS_POPUP,
                0,
                0,
                320,
                160,
                None,
                None,
                None,
                None,
            )
        }
        .unwrap();
        let hwnd = window.0 as isize;
        assert!(
            crate::input::check_uipi_for_hwnd(Some(hwnd))
                .unwrap()
                .allowed
        );
        let capture = std::thread::spawn(move || {
            let owner = window_identity(hwnd).unwrap();
            let mut worker = Some(worker);
            let mut previous: Option<UiaSnapshot> = None;
            for _ in 0..3 {
                let request_id = next_request_id();
                let started = epoch_ms();
                let snap =
                    supervised_capture(&mut worker, Some(hwnd), request_id, Some(&gui)).unwrap();
                assert_eq!((snap.hwnd, snap.request_id), (hwnd as i64, request_id));
                assert_eq!(
                    (snap.pid, snap.creation_time_100ns),
                    (owner.pid, owner.creation_time_100ns)
                );
                assert!(snap.capture_epoch_ms >= started);
                if let Some(old) = previous {
                    assert_eq!(
                        snap.generation,
                        old.generation + u64::from(snap.nodes != old.nodes)
                    );
                }
                previous = Some(snap);
            }
        });
        // Windows may synchronously ask the owner for accessibility information.
        let mut msg = MSG::default();
        while !capture.is_finished() {
            unsafe {
                while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                    DispatchMessageW(&msg);
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        unsafe { DestroyWindow(window) }.unwrap();
        assert!(crate::input::check_uipi_for_hwnd(Some(hwnd)).is_none());
        capture.join().unwrap();
    }

    #[test]
    fn debouncer_coalesces_burst_inside_18ms_window() {
        assert_eq!(WINEVENT_DEBOUNCE_MS, 18);
        let mut d = WinEventDebouncer::new(WINEVENT_DEBOUNCE_MS);
        let t0 = Instant::now();
        assert!(d.remaining(t0).is_none());
        d.mark_dirty(t0);
        assert_eq!(
            d.remaining(t0 + Duration::from_millis(8)),
            Some(Duration::from_millis(10))
        );
        assert!(!d.should_flush(t0 + Duration::from_millis(10)));
        d.mark_dirty(t0 + Duration::from_millis(12));
        assert!(d.should_flush(t0 + Duration::from_millis(20)));
        assert!(!d.should_flush(t0 + Duration::from_millis(25)));
        d.mark_dirty(t0 + Duration::from_millis(30));
        d.clear();
        assert!(d.remaining(t0 + Duration::from_millis(30)).is_none());
        assert!(!d.should_flush(t0 + Duration::from_millis(100)));
    }

    #[test]
    fn hot_snapshot_fast_serves_in_ram_cache_and_enforces_freshness_and_suspension() {
        let sup = UiaPrefetchSupervisor::new(format!(
            "Local\\SkyStrikeHotFastTest-{}",
            std::process::id()
        ))
        .unwrap();
        assert!(sup.latest_hot_snapshot_fast().is_none());

        let elements = vec![UiElement {
            runtime_id: vec![42, 1],
            name: "Run".into(),
            control_type: "Button".into(),
            bounds: [10, 20, 100, 50],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        }];
        let generation = sup.publish_snapshot(0xCAFE, &elements).unwrap();
        let fast = sup.latest_hot_snapshot_fast().expect("warm cache hit");
        assert_eq!(fast.generation, generation);
        assert_eq!(fast.hwnd, 0xCAFE);
        assert_eq!(fast.nodes.len(), 1);
        assert_eq!(fast.nodes[0].name, "Run");

        // Fresh real-timestamp snapshot is returned; stale snapshot returns None.
        let fresh_ts = epoch_ms();
        *sup.hot_cache.write().unwrap() = HotCacheState::Warm(UiaSnapshot {
            generation: 2,
            hwnd: 0xCAFE,
            pid: 99,
            creation_time_100ns: 123,
            request_id: 7,
            capture_epoch_ms: fresh_ts,
            nodes: fast.nodes.clone(),
        });
        assert_eq!(
            sup.latest_hot_snapshot_fast().map(|s| s.generation),
            Some(2)
        );

        let stale_ts = fresh_ts.saturating_sub(HOT_SNAPSHOT_MAX_AGE_MS + 500);
        *sup.hot_cache.write().unwrap() = HotCacheState::Warm(UiaSnapshot {
            generation: 3,
            hwnd: 0xCAFE,
            pid: 99,
            creation_time_100ns: 123,
            request_id: 8,
            capture_epoch_ms: stale_ts,
            nodes: fast.nodes,
        });
        assert!(sup.latest_hot_snapshot_fast().is_none());
        assert_eq!(
            sup.latest_hot_snapshot_within(HOT_SNAPSHOT_MAX_AGE_MS + 10_000)
                .map(|s| s.generation),
            Some(3)
        );

        // Suspending capture fails closed and does not leak prior snapshots.
        sup.suspend_capture();
        assert!(sup.latest_hot_snapshot_fast().is_none());
    }

    #[test]
    fn bump_dirty_event_notifies_wake_sequence_immediately() {
        let sup =
            UiaPrefetchSupervisor::new(format!("Local\\SkyStrikeWakeTest-{}", std::process::id()))
                .unwrap();
        let before = *sup.wake_lock.0.lock().unwrap();
        let dirty = sup.bump_dirty_event();
        let after = *sup.wake_lock.0.lock().unwrap();
        assert_eq!(dirty, 1);
        assert_eq!(after, before.wrapping_add(1));
    }

    #[test]
    fn foreground_candidate_filtering_excludes_own_pid_hidden_zero_size_and_shell() {
        let own_pid = 4242;
        // Real Notepad window -> accepted.
        assert!(is_valid_foreground_candidate(
            0x1234,
            9001,
            own_pid,
            true,
            false,
            [100, 100, 900, 700],
            "Notepad",
            "notes.txt - Notepad",
            "notepad.exe"
        ));
        // Real File Explorer window -> accepted.
        assert!(is_valid_foreground_candidate(
            0x1235,
            3000,
            own_pid,
            true,
            false,
            [0, 0, 1200, 800],
            "CabinetWClass",
            "Downloads",
            "explorer.exe"
        ));
        // Own PID -> rejected.
        assert!(!is_valid_foreground_candidate(
            0x1236,
            own_pid,
            own_pid,
            true,
            false,
            [0, 0, 1280, 800],
            "eframe",
            "SkyStrike",
            "skystrike.exe"
        ));
        // Hidden or cloaked -> rejected.
        assert!(!is_valid_foreground_candidate(
            0x1237,
            9001,
            own_pid,
            false,
            false,
            [0, 0, 800, 600],
            "Notepad",
            "notes.txt",
            "notepad.exe"
        ));
        assert!(!is_valid_foreground_candidate(
            0x1238,
            9001,
            own_pid,
            true,
            true,
            [0, 0, 800, 600],
            "Notepad",
            "notes.txt",
            "notepad.exe"
        ));
        // Zero-size -> rejected.
        assert!(!is_valid_foreground_candidate(
            0x1239,
            9001,
            own_pid,
            true,
            false,
            [100, 100, 100, 500],
            "Notepad",
            "notes.txt",
            "notepad.exe"
        ));
        // Shell chrome -> rejected.
        assert!(!is_valid_foreground_candidate(
            0x123A,
            2000,
            own_pid,
            true,
            false,
            [0, 1040, 1920, 1080],
            "Shell_TrayWnd",
            "",
            "explorer.exe"
        ));
        assert!(!is_valid_foreground_candidate(
            0x123B,
            2000,
            own_pid,
            true,
            false,
            [0, 0, 1920, 1080],
            "Progman",
            "Program Manager",
            "explorer.exe"
        ));
    }

    #[test]
    fn foreground_tracker_retains_last_user_window_across_self_focus() {
        let tracker = ForegroundWindowTracker::new(4242);
        assert!(tracker.last_target().is_none());

        let notepad = ForegroundTarget {
            creation_time_100ns: 1,
            hwnd: 0x2222,
            pid: 9001,
            title: "notes.txt - Notepad".into(),
            process_name: "notepad.exe".into(),
        };
        assert_eq!(
            tracker.observe(Some(notepad.clone())),
            Some(notepad.clone())
        );

        // Focusing SkyStrike itself (excluded PID) must not overwrite last_target.
        let self_win = ForegroundTarget {
            creation_time_100ns: 1,
            hwnd: 0x9999,
            pid: 4242,
            title: "SkyStrike".into(),
            process_name: "skystrike.exe".into(),
        };
        assert_eq!(tracker.observe(Some(self_win)), Some(notepad.clone()));
        assert_eq!(tracker.observe(None), Some(notepad));
    }

    #[test]
    fn refocus_target_window_fails_closed_on_null_or_invalid_handle() {
        assert!(refocus_target_window(0).is_err());
        assert!(refocus_target_window(-1).is_err());
    }

    #[test]
    fn uia_control_type_mapping_matches_uia_role() {
        assert_eq!(
            UiaRole::from_role_str(uia_control_type_name(50000)),
            UiaRole::Button
        );
        assert_eq!(
            UiaRole::from_role_str(uia_control_type_name(50004)),
            UiaRole::Edit
        );
        assert_eq!(
            UiaRole::from_role_str(uia_control_type_name(50005)),
            UiaRole::Link
        );
    }

    #[test]
    fn shm_prefetch_publishes_and_reads_with_password_redaction() {
        let name = format!("Local\\SkyStrikeUiaPrefetchTest-{}", std::process::id());
        let sup = UiaPrefetchSupervisor::new(name).unwrap();
        let elements = vec![
            UiElement {
                runtime_id: vec![42, -7, 1],
                name: "Export".into(),
                control_type: "Button".into(),
                bounds: [10, 20, 120, 50],
                is_enabled: true,
                is_password: false,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            },
            UiElement {
                runtime_id: vec![42, -7, 1],
                name: "hunter2".into(),
                control_type: "Edit".into(),
                bounds: [10, 60, 220, 90],
                is_enabled: true,
                is_password: true,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            },
        ];

        let generation = sup.publish_snapshot(0xBEEF, &elements).unwrap();
        assert_eq!(generation, 1);
        let (read_gen, hwnd, out) = sup.read_prefetched_snapshot().unwrap();
        assert_eq!(read_gen, 1);
        assert_eq!(hwnd, 0xBEEF);
        assert_eq!(out[0].name, "Export");
        assert_eq!(out[1].name, "[REDACTED]");
        assert!(out[1].is_password);

        let (live_gen, live_hwnd, live_out) = sup.latest_live_elements();
        assert_eq!(live_gen, 1);
        assert_eq!(live_hwnd, 0xBEEF);
        assert_eq!(live_out.len(), 2);
    }

    #[test]
    fn requests_preserve_identity_across_late_publication() {
        let sup = UiaPrefetchSupervisor::new(format!("Local\\RequestTest-{}", std::process::id()))
            .unwrap();
        let first = sup.request_fresh_snapshot_for_nonblocking(Some(77));
        let second = sup.request_fresh_snapshot_for_nonblocking(Some(88));
        assert!(second > first);
        assert_eq!(*sup.pending_request.lock().unwrap(), (second, Some(88)));
        sup.arena
            .publish_snapshot(77, 41, 101, first, 1234, &[])
            .unwrap();
        let first_capture = sup.latest_live_snapshot();
        assert_eq!(
            (
                first_capture.generation,
                first_capture.hwnd,
                first_capture.pid,
                first_capture.creation_time_100ns,
                first_capture.request_id,
                first_capture.capture_epoch_ms
            ),
            (1, 77, 41, 101, first, 1234)
        );
        assert!(first_capture.nodes.is_empty());
        let node = UiaCompactNode {
            runtime_id: vec![42, -7, 1],
            id: 1,
            role: UiaRole::Button,
            flags: node_flags::FOCUSED,
            bounds: [10, 10, 20, 20],
            name: "Send".into(),
        };
        sup.arena
            .publish_snapshot(88, 42, 102, second, 1235, &[node])
            .unwrap();
        assert!(UiaPrefetchSupervisor::focused_element(&first_capture).is_none());
        assert_eq!(
            UiaPrefetchSupervisor::focused_element(&sup.latest_live_snapshot())
                .unwrap()
                .name,
            "Send"
        );
    }

    #[test]
    #[cfg(windows)]
    fn stale_wrong_or_truncated_worker_replies_are_rejected() {
        let snap = skyproto::shm::UiaSnapshot {
            generation: 3,
            hwnd: 77,
            pid: 47,
            creation_time_100ns: 123456789,
            request_id: 9,
            capture_epoch_ms: 100,
            nodes: Vec::new(),
        };
        assert!(validate_capture(&snap, Some(77), 9, 100, 3, 0).is_ok());
        for (pid, creation_time_100ns) in [(0, 1), (47, 0)] {
            let invalid = UiaSnapshot {
                pid,
                creation_time_100ns,
                nodes: Vec::new(),
                ..snap
            };
            assert!(validate_capture(&invalid, Some(77), 9, 100, 3, 0).is_err());
        }
        for (hwnd, id, start, generation, count) in [
            (78, 9, 100, 3, 0),
            (77, 10, 100, 3, 0),
            (77, 9, 101, 3, 0),
            (77, 9, 100, 4, 0),
            (77, 9, 100, 3, 1),
        ] {
            assert!(validate_capture(&snap, Some(hwnd), id, start, generation, count).is_err());
        }
    }

    #[test]
    fn private_binding_rejects_hosts_and_dead_windows() {
        for name in ["", "WindowsTerminal.exe", "ApplicationFrameHost"] {
            assert!(bind_private_window(name).is_err());
        }
        assert!(!is_bound_window_still_valid(&BoundPrivateWindow {
            hwnd: 0,
            pid: 123,
            creation_time_100ns: 1,
            process_name: "unknown.exe".into()
        }));
    }

    #[test]
    fn lossy_compact_identity_cannot_authorize_a_control() {
        let mut el = UiElement {
            runtime_id: vec![42, -7, 1],
            name: "a".repeat(97),
            control_type: "Button".into(),
            bounds: [10, 10, 20, 20],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        };
        assert_eq!(
            to_compact_nodes(&[el.clone()])[0].flags & node_flags::ENABLED,
            0
        );
        el.name = "Save".into();
        el.bounds = [-33000, 10, -32000, 20];
        assert_eq!(to_compact_nodes(&[el])[0].flags & node_flags::ENABLED, 0);
    }

    #[test]
    fn worker_control_state_tracks_pause_resume_stop_and_status() {
        use skyproto::pipe::{ControlRequest, ControlResponse};
        let mut ctl = WorkerControlState::default();
        assert_eq!(
            ctl.apply(&ControlRequest::Status),
            (
                ControlResponse::StatusReport {
                    state: "running".into(),
                    paused: false,
                },
                false
            )
        );
        assert_eq!(
            ctl.apply(&ControlRequest::Pause),
            (
                ControlResponse::StatusReport {
                    state: "paused".into(),
                    paused: true,
                },
                false
            )
        );
        assert_eq!(
            ctl.apply(&ControlRequest::Status),
            (
                ControlResponse::StatusReport {
                    state: "paused".into(),
                    paused: true,
                },
                false
            )
        );
        assert_eq!(
            ctl.apply(&ControlRequest::Resume),
            (
                ControlResponse::StatusReport {
                    state: "running".into(),
                    paused: false,
                },
                false
            )
        );
        assert_eq!(
            ctl.apply(&ControlRequest::Stop),
            (
                ControlResponse::StatusReport {
                    state: "stopped".into(),
                    paused: true,
                },
                true
            )
        );
        assert!(ctl.is_stopped());
        assert!(ctl.is_paused());
    }
}
