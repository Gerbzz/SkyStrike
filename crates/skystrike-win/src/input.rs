use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::{Duration, Instant};

use skystrike_core::{
    ActionCommand, MediaAction, MouseButton, SnapDirection, UiElement, WindowIdentity, safety,
};

use crate::WinError;
#[cfg(windows)]
use crate::capture::{PatchDigest, capture_click_drift_patch, capture_target_patch};
use crate::hooks::{SKYSTRIKE_EXTRA_INFO, SafetyHookState};
use crate::uia_worker::{
    BoundPrivateWindow, is_bound_window_still_valid, is_window_handle_valid, window_title_for_hwnd,
};
#[cfg(windows)]
use windows::Win32::UI::Accessibility::{IUIAutomation, IUIAutomationElement, UIA_CONTROLTYPE_ID};

/// Maximum wait duration (ms) enforced on `Expect*` verification polls inside `WinInputInjector`.
pub const MAX_EXPECT_TIMEOUT_MS: u64 = 5_000;
/// Polling cadence (ms) for `Expect*` verification loops.
const EXPECT_POLL_INTERVAL_MS: u64 = 50;

/// Validates that a private/background target HWND is present, non-zero, and alive (`IsWindow`).
/// Fails closed with [`WinError::PrivacyBlocked`] so private-mode input NEVER falls through to
/// arbitrary foreground desktop windows.
pub fn validate_private_target_hwnd(target_hwnd: Option<isize>) -> Result<isize, WinError> {
    validate_private_target_hwnd_with(target_hwnd, is_window_handle_valid)
}

/// Pure testable helper backing [`validate_private_target_hwnd`].
pub fn validate_private_target_hwnd_with(
    target_hwnd: Option<isize>,
    is_valid_fn: impl FnOnce(isize) -> bool,
) -> Result<isize, WinError> {
    let Some(hwnd) = target_hwnd.filter(|&h| h != 0) else {
        return Err(WinError::PrivacyBlocked(
            "private/background target window handle is missing".into(),
        ));
    };
    if !is_valid_fn(hwnd) {
        return Err(WinError::PrivacyBlocked(format!(
            "private/background target window {hwnd:#x} is invalid or closed"
        )));
    }
    Ok(hwnd)
}

/// Verifies `ExpectWindow` against an observed window title (case-insensitive substring match).
pub fn check_window_title_matches(
    actual_title: &str,
    expected_title: &str,
) -> Result<(), WinError> {
    let needle = expected_title.trim();
    if needle.is_empty() {
        return Err(WinError::Os(
            "ExpectWindow requires a non-empty window title".into(),
        ));
    }
    if actual_title
        .to_ascii_lowercase()
        .contains(&needle.to_ascii_lowercase())
    {
        Ok(())
    } else {
        Err(WinError::Os(format!(
            "ExpectWindow('{needle}') failed: observed title is '{actual_title}'"
        )))
    }
}

/// Verifies `ExpectText` against a live [`UiElement`] snapshot (ignoring redacted password fields).
pub fn check_ui_text_present(
    ui_elements: &[UiElement],
    expected_text: &str,
) -> Result<(), WinError> {
    let needle = expected_text.trim();
    if needle.is_empty() {
        return Err(WinError::Os(
            "ExpectText requires non-empty text to check".into(),
        ));
    }
    if ui_elements.is_empty() {
        return Err(WinError::Os(format!(
            "ExpectText('{needle}') failed: no live UIA elements available to verify"
        )));
    }
    let lower = needle.to_ascii_lowercase();
    if ui_elements
        .iter()
        .any(|el| !el.is_password && el.name.to_ascii_lowercase().contains(&lower))
    {
        Ok(())
    } else {
        Err(WinError::Os(format!(
            "ExpectText('{needle}') failed: text not found in {} live UIA elements",
            ui_elements.len()
        )))
    }
}

/// Verifies `ExpectGone` against a live [`UiElement`] snapshot. Fails closed when the snapshot is
/// empty so SkyStrike never claims text disappeared without seeing the window.
pub fn check_ui_text_gone(ui_elements: &[UiElement], forbidden_text: &str) -> Result<(), WinError> {
    let needle = forbidden_text.trim();
    if needle.is_empty() {
        return Err(WinError::Os(
            "ExpectGone requires non-empty text to check".into(),
        ));
    }
    if !ui_elements
        .iter()
        .any(|el| !el.is_password && !el.name.trim().is_empty())
    {
        return Err(WinError::Os(format!(
            "ExpectGone('{needle}') failed: no live UIA elements available to verify absence"
        )));
    }
    let lower = needle.to_ascii_lowercase();
    if ui_elements
        .iter()
        .any(|el| !el.is_password && el.name.to_ascii_lowercase().contains(&lower))
    {
        Err(WinError::Os(format!(
            "ExpectGone('{needle}') failed: text is still visible in live UIA snapshot"
        )))
    } else {
        Ok(())
    }
}

/// Batch size (32 UTF-16 units per `SendInput` call) delivering ~16,000 chars/s.
pub const TYPE_BATCH_UNITS: usize = 32;
/// Yield between full 32-char batches (2 ms).
pub const TYPE_BATCH_YIELD_MS: u64 = 2;
/// Fallback per-character pacing (15 ms) reserved strictly for `RichEditD2DPT` / legacy Notepad.
pub const RICHEDIT_CHAR_DELAY_MS: u64 = 15;
/// Standard Windows wheel notch delta (`120`).
pub const WHEEL_DELTA: i32 = 120;
/// Hover settle duration (ms) after moving the pointer before clicking so frame-polled
/// DirectX/Vulkan games update hover/hit-test state across frame boundaries.
pub const CLICK_HOVER_SETTLE_MS: u64 = 12;
/// Mouse button hold duration (ms) between button-down and button-up so frame-polled
/// DirectX/Vulkan games observe the pressed state across frame boundaries (`>= 16.7 ms` @ 60fps).
pub const CLICK_HOLD_MS: u64 = 20;
/// Inter-batch pacing (ms) for foreground canvas Unicode typing when UIA does not expose a
/// discrete `Edit` control (e.g., Chrome webpage `<input>`/`<textarea>` or game search bar).
#[cfg(any(windows, test))]
const CANVAS_TYPE_BATCH_DELAY_MS: u64 = 4;
/// Pre-move animation probe interval (ms) used to detect continuously rendering 3D/game surfaces.
#[cfg(windows)]
const LIVELY_SURFACE_PROBE_MS: u64 = 12;
/// Number of interpolated pointer steps for a smooth freehand canvas/viewport drag stroke.
#[cfg(any(windows, test))]
const FREEHAND_DRAG_STEPS: usize = 12;
/// Only for freehand moves, which explicitly disable WM_MOUSEMOVE coalescing.
#[cfg(any(windows, test))]
const FREEHAND_DRAG_STEP_MS: u64 = 2;
/// Target pace. Short segments share a timeline instead of stacking timer delays.
#[cfg(any(windows, test))]
const FREEHAND_STROKE_PX_PER_MS: u64 = 8;
/// Pre-press hover settle (ms) before `LEFTDOWN` on a freehand canvas.
#[cfg(windows)]
const FREEHAND_HOVER_SETTLE_MS: u64 = 8;
/// Hold settle (ms) after `LEFTDOWN` before first drag step so canvas apps register pen-down.
#[cfg(windows)]
const FREEHAND_PRESS_HOLD_MS: u64 = 16;
/// Final-point settle (ms) before `LEFTUP` so canvas apps capture the closing coordinate.
#[cfg(windows)]
const FREEHAND_RELEASE_SETTLE_MS: u64 = 16;
/// Post-`LEFTUP` commit settle (ms) so consecutive Paint/canvas strokes never collide in one frame.
#[cfg(windows)]
const FREEHAND_COMMIT_SETTLE_MS: u64 = 28;
/// Settle duration (ms) after activating an unfocused target window before clicking a button.
#[cfg(windows)]
const CLICK_ACTIVATE_SETTLE_MS: u64 = 35;

/// Returns `true` when a Win32 control class (`RichEditD2DPT`, `RichEdit*`, legacy `Edit`)
/// requires single-codepoint `15 ms/char` `VK_PACKET` pacing instead of 32-unit bursts.
pub fn is_slow_packet_target_class(class_name: &str) -> bool {
    let lower = class_name.trim().to_ascii_lowercase();
    lower == "richeditd2dpt" || lower.starts_with("richedit") || lower == "edit"
}

/// UIPI mandatory integrity level summary for an inspected target window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UipiCheckResult {
    pub caller_rid: u32,
    pub target_rid: u32,
    pub allowed: bool,
}

/// Normalizes virtual desktop coordinates `(x, y)` into `[0, 65535]` for `MOUSEEVENTF_VIRTUALDESK`.
pub fn normalize_virtual_coord(x: i32, y: i32, vx: i32, vy: i32, vw: i32, vh: i32) -> (i32, i32) {
    let denom_x = (i64::from(vw) - 1).max(1);
    let denom_y = (i64::from(vh) - 1).max(1);
    let nx = (((i64::from(x) - i64::from(vx)) * 65_535) / denom_x).clamp(0, 65_535) as i32;
    let ny = (((i64::from(y) - i64::from(vy)) * 65_535) / denom_y).clamp(0, 65_535) as i32;
    (nx, ny)
}

/// Parses a `+`-separated key combo into Windows Virtual-Key (`VK_*`) codes.
pub fn parse_key_combo(combo: &str) -> Result<Vec<u16>, String> {
    let normalized = skystrike_core::parser::normalize_combo(combo).map_err(|e| e.to_string())?;
    let mut vks = Vec::new();
    for token in normalized.split('+') {
        let vk = match token {
            "ctrl" | "control" => 0x11,
            "shift" => 0x10,
            "alt" | "menu" => 0x12,
            "win" | "super" | "cmd" => 0x5B,
            "enter" | "return" => 0x0D,
            "tab" => 0x09,
            "esc" | "escape" => 0x1B,
            "space" => 0x20,
            "backspace" => 0x08,
            "del" | "delete" => 0x2E,
            "up" => 0x26,
            "down" => 0x28,
            "left" => 0x25,
            "right" => 0x27,
            "home" => 0x24,
            "end" => 0x23,
            "pageup" | "page_up" | "pgup" => 0x21,
            "pagedown" | "page_down" | "pgdn" => 0x22,
            "equal" | "equals" | "=" | "plus" => 0xBB,
            "minus" | "hyphen" | "-" => 0xBD,
            "period" | "dot" | "." => 0xBE,
            "slash" | "/" => 0xBF,
            "comma" | "," => 0xBC,
            "semicolon" | ";" => 0xBA,
            "bracketleft" | "[" => 0xDB,
            "bracketright" | "]" => 0xDD,
            "grave" | "backtick" | "~" | "`" => 0xC0,
            "backslash" | "\\" => 0xDC,
            "quote" | "'" => 0xDE,
            "printscreen" | "print_screen" | "prtsc" | "prtscr" | "snapshot" => 0x2C,
            "numpad0" => 0x60,
            "numpad1" => 0x61,
            "numpad2" => 0x62,
            "numpad3" => 0x63,
            "numpad4" => 0x64,
            "numpad5" => 0x65,
            "numpad6" => 0x66,
            "numpad7" => 0x67,
            "numpad8" => 0x68,
            "numpad9" => 0x69,
            "numpad_decimal" => 0x6E,
            "volume_up" => 0xAF,
            "volume_down" => 0xAE,
            "volume_mute" | "mute" => 0xAD,
            "media_play_pause" => 0xB3,
            "media_stop" => 0xB2,
            "media_next" => 0xB0,
            "media_prev" => 0xB1,
            _ if token.len() == 1 => {
                let b = token.as_bytes()[0];
                if b.is_ascii_lowercase() {
                    b.to_ascii_uppercase() as u16
                } else if b.is_ascii_digit() {
                    b as u16
                } else {
                    return Err(format!("unknown key: {token}"));
                }
            }
            _ if token.starts_with('f') => {
                let num: u16 = token[1..]
                    .parse()
                    .map_err(|_| format!("unknown key: {token}"))?;
                if (1..=12).contains(&num) {
                    0x70 + (num - 1)
                } else {
                    return Err(format!("unknown function key: {token}"));
                }
            }
            _ => return Err(format!("unknown key: {token}")),
        };
        vks.push(vk);
    }
    Ok(vks)
}

/// No target means no diagnostic result. Never self-compare for this probe.
pub fn check_uipi_for_hwnd(target_hwnd: Option<isize>) -> Option<UipiCheckResult> {
    #[cfg(windows)]
    {
        let hwnd = target_hwnd.filter(|&h| is_window_handle_valid(h))?;
        let identity = crate::uia_worker::window_identity(hwnd)?;
        let result = check_uipi_integrity(hwnd).ok()?;
        (crate::uia_worker::window_identity(hwnd).as_ref() == Some(&identity)).then_some(result)
    }
    #[cfg(not(windows))]
    {
        let _ = target_hwnd;
        None
    }
}

/// Process token status for the local diagnostic command.
#[cfg(windows)]
pub fn current_app_container() -> Option<bool> {
    use windows::Win32::{
        Foundation::{CloseHandle, HANDLE},
        Security::{GetTokenInformation, TOKEN_QUERY, TokenIsAppContainer},
        System::Threading::{GetCurrentProcess, OpenProcessToken},
    };
    let mut token = HANDLE::default();
    let mut flag = 0u32;
    let mut size = 0;
    unsafe {
        OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token).ok()?;
        let result = GetTokenInformation(
            token,
            TokenIsAppContainer,
            Some((&raw mut flag).cast()),
            4,
            &mut size,
        );
        let _ = CloseHandle(token);
        result.ok()?;
    }
    (size == 4).then_some(flag != 0)
}
/// Checks `TokenIntegrityLevel` on the current process vs `hwnd` so elevated/admin windows
/// report UIPI blocks cleanly before `SendInput` silently drops input.
pub fn check_uipi_integrity(hwnd_raw: isize) -> Result<UipiCheckResult, String> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND};
        use windows::Win32::Security::{
            GetSidSubAuthority, GetSidSubAuthorityCount, GetTokenInformation,
            TOKEN_MANDATORY_LABEL, TOKEN_QUERY, TokenIntegrityLevel,
        };
        use windows::Win32::System::Threading::{
            GetCurrentProcess, OpenProcess, OpenProcessToken, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        use windows::Win32::UI::WindowsAndMessaging::GetWindowThreadProcessId;

        unsafe fn token_integrity_rid(proc_handle: HANDLE) -> Result<u32, String> {
            let mut token = HANDLE::default();
            unsafe { OpenProcessToken(proc_handle, TOKEN_QUERY, &mut token) }
                .map_err(|e| format!("OpenProcessToken: {e}"))?;
            let mut needed = 0u32;
            let _ =
                unsafe { GetTokenInformation(token, TokenIntegrityLevel, None, 0, &mut needed) };
            let mut buf = vec![0u8; needed.max(64) as usize];
            let res = unsafe {
                GetTokenInformation(
                    token,
                    TokenIntegrityLevel,
                    Some(buf.as_mut_ptr().cast()),
                    buf.len() as u32,
                    &mut needed,
                )
            };
            unsafe {
                let _ = CloseHandle(token);
            }
            res.map_err(|e| format!("GetTokenInformation(TokenIntegrityLevel): {e}"))?;
            let label = unsafe {
                buf.as_ptr()
                    .cast::<TOKEN_MANDATORY_LABEL>()
                    .read_unaligned()
            };
            let count_ptr = unsafe { GetSidSubAuthorityCount(label.Label.Sid) };
            if count_ptr.is_null() {
                return Err("GetSidSubAuthorityCount returned null".into());
            }
            let count = unsafe { *count_ptr } as u32;
            if count == 0 {
                return Err("SID subauthority count is zero".into());
            }
            let rid_ptr = unsafe { GetSidSubAuthority(label.Label.Sid, count - 1) };
            if rid_ptr.is_null() {
                return Err("GetSidSubAuthority returned null".into());
            }
            Ok(unsafe { *rid_ptr })
        }

        let caller_rid = unsafe { token_integrity_rid(GetCurrentProcess()) }?;
        if hwnd_raw == 0 {
            return Ok(UipiCheckResult {
                caller_rid,
                target_rid: caller_rid,
                allowed: true,
            });
        }
        let mut pid = 0u32;
        unsafe {
            GetWindowThreadProcessId(HWND(hwnd_raw as *mut std::ffi::c_void), Some(&mut pid));
        }
        if pid == 0 {
            return Err("Could not resolve target HWND process id".into());
        }
        let proc_handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }
            .map_err(|e| format!("OpenProcess({pid}) failed (likely elevated/PPL): {e}"))?;
        let target_res = unsafe { token_integrity_rid(proc_handle) };
        unsafe {
            let _ = CloseHandle(proc_handle);
        }
        let target_rid = target_res?;
        Ok(UipiCheckResult {
            caller_rid,
            target_rid,
            allowed: caller_rid >= target_rid,
        })
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd_raw;
        Ok(UipiCheckResult {
            caller_rid: 0x2000,
            target_rid: 0x2000,
            allowed: true,
        })
    }
}

/// Returns the foreground focused control's Win32 window class name (used to detect `RichEditD2DPT`).
#[cfg(windows)]
fn foreground_focus_class_name() -> String {
    use windows::Win32::UI::WindowsAndMessaging::{
        GUITHREADINFO, GetClassNameW, GetForegroundWindow, GetGUIThreadInfo,
        GetWindowThreadProcessId,
    };
    unsafe {
        let fg = GetForegroundWindow();
        if fg.is_invalid() {
            return String::new();
        }
        let tid = GetWindowThreadProcessId(fg, None);
        let mut gti = GUITHREADINFO {
            cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
            ..Default::default()
        };
        let target = if GetGUIThreadInfo(tid, &mut gti).is_ok() && !gti.hwndFocus.is_invalid() {
            gti.hwndFocus
        } else {
            fg
        };
        let mut buf = [0u16; 128];
        let n = GetClassNameW(target, &mut buf);
        if n > 0 {
            String::from_utf16_lossy(&buf[..n as usize])
        } else {
            String::new()
        }
    }
}

#[derive(Clone)]
enum ControlOperation {
    Invoke,
    SetValue(String),
    VerifyPoint(i32, i32),
    VerifyFocus,
}

/// Adaptive Win32 dispatcher. Capture the cancellation generation before queuing work.
#[derive(Clone)]
pub struct WinInputInjector {
    safety: Arc<SafetyHookState>,
    clicks_sent: Arc<AtomicU8>,
    generation: u64,
    window: Option<WindowIdentity>,
    private_window: Option<BoundPrivateWindow>,
    approved_points: Option<safety::ActionTargets>,
    #[cfg(windows)]
    baselines: [Option<Arc<PatchDigest>>; 2],
    named_window: Option<BoundPrivateWindow>,
    focused_element: Option<UiElement>,
    interactive_canvas_input: bool,
}

impl WinInputInjector {
    pub fn new(safety: Arc<SafetyHookState>) -> Self {
        let generation = safety.turn_cancel_gen();
        Self::for_turn(safety, generation)
    }

    pub fn for_turn(safety: Arc<SafetyHookState>, generation: u64) -> Self {
        Self {
            safety,
            clicks_sent: Arc::default(),
            generation,
            window: None,
            approved_points: None,
            #[cfg(windows)]
            baselines: [None, None],
            private_window: None,
            named_window: None,
            focused_element: None,
            interactive_canvas_input: false,
        }
    }

    pub fn with_window(mut self, window: WindowIdentity) -> Self {
        self.window = Some(window);
        self
    }

    /// The session can still account for accepted clicks if cancellation
    /// drops the dispatch future before its result reaches the actor.
    pub fn click_progress(&self) -> Arc<AtomicU8> {
        self.clicks_sent.clone()
    }

    pub fn with_approved_points(mut self, targets: safety::ActionTargets) -> Self {
        self.approved_points = Some(targets);
        self
    }

    #[cfg(windows)]
    pub fn with_click_baselines(mut self, patches: [Option<PatchDigest>; 2]) -> Self {
        self.baselines = patches.map(|patch| patch.map(Arc::new));
        self
    }

    pub fn with_private_window(mut self, window: BoundPrivateWindow) -> Self {
        self.window = Some(window.identity());
        self.private_window = Some(window);
        self
    }

    /// The title is a selector. Keep the selected window identity across F8.
    pub fn with_named_window(mut self, window: BoundPrivateWindow) -> Self {
        self.named_window = Some(window);
        self
    }

    #[cfg(windows)]
    fn check_named_window(&self, hwnd: isize) -> Result<(), String> {
        if let Some(approved) = &self.named_window
            && crate::uia_worker::window_identity(hwnd).as_ref() != Some(approved)
        {
            return Err("The window selected by title changed".into());
        }
        self.ensure_safe()
    }

    /// Carry the same control that was evaluated (and, if necessary, approved)
    /// by the safety gate to the last UIA check before keyboard dispatch.
    pub fn with_focused_element(mut self, element: &UiElement) -> Self {
        self.focused_element = Some(element.clone());
        self
    }

    /// Allows foreground `Type`, `Press`, and `Scroll` on interactive web/game surfaces (such as
    /// Chrome webpage `<input>`/`<textarea>` elements or DirectX/Vulkan game search bars) when UIA
    /// does not expose a matching `Edit` control, while still enforcing foreground HWND identity,
    /// UIPI, takeover/abort safety, typing validation, and password/disabled fail-closed checks.
    pub fn with_interactive_canvas_input(mut self, allow: bool) -> Self {
        self.interactive_canvas_input = allow;
        self
    }

    fn ensure_canvas_input_safe(&self, ui_elements: &[UiElement]) -> Result<(), String> {
        if let Some(el) = &self.focused_element {
            if el.is_password || !el.is_enabled {
                return Err("Typing requires an enabled, non-password text control".into());
            }
            if let Some(live) = safety::verified_focus(el, ui_elements)
                && (live.is_password || !live.is_enabled)
            {
                return Err("Typing requires an enabled, non-password text control".into());
            }
        }
        Ok(())
    }

    /// Exact integer center-of-pixel coordinate mapping into Win32 16-bit
    /// `MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK` space via `skystrike_core::hold`.
    pub fn map_sendinput_point(
        x: i32,
        y: i32,
        vx: i32,
        vy: i32,
        vw: u32,
        vh: u32,
    ) -> Result<(i32, i32), skystrike_core::hold::CoordinateError> {
        skystrike_core::hold::map_point_to_sendinput(x, y, vx, vy, vw, vh)
    }

    /// Runs fail-closed under-DPI-guard visual preflight on `target_hwnd` at optional `point`.
    pub fn preflight_target_window(
        target_hwnd: isize,
        point: Option<(i32, i32)>,
        policy: &crate::preflight::PreflightPolicy,
    ) -> Result<crate::preflight::VisualPreflightFacts, WinError> {
        let _pixels = crate::preflight::PhysicalPixels::enter()?;
        let pts: Vec<(i32, i32)> = point.into_iter().collect();
        let facts = crate::preflight::probe_visual_preflight(target_hwnd, &pts)?;
        facts
            .evaluate(*policy)
            .map_err(|failure| WinError::PrivacyBlocked(failure.to_string()))?;
        Ok(facts)
    }

    #[cfg(windows)]
    pub(crate) fn check_tab_window(&self, window: WindowIdentity) -> bool {
        self.window == Some(window)
            && check_uipi_integrity(window.hwnd).is_ok_and(|r| r.allowed)
            && self.foreground(window.hwnd).is_ok()
    }

    fn ensure_safe(&self) -> Result<(), String> {
        if self.safety.is_aborted() {
            return Err(self.safety.abort_message().into());
        }
        if self.safety.is_user_takeover() || self.generation != self.safety.turn_cancel_gen() {
            return Err("Turn cancelled or physical user takeover".into());
        }
        #[cfg(windows)]
        {
            let desktop = crate::preflight::probe_input_desktop();
            if desktop.secure_desktop_suspected {
                return Err("Secure desktop (UAC/Winlogon) is active".into());
            }
        }
        if self
            .window
            .is_some_and(|w| !crate::uia_worker::same_window(w))
        {
            return Err("Window identity changed or disappeared".into());
        }
        if let Some(target) = &self.private_window
            && !is_bound_window_still_valid(target)
        {
            return Err("Private window changed or disappeared".into());
        }
        Ok(())
    }

    fn foreground(&self, hwnd: isize) -> Result<(), String> {
        if self.private_window.is_some() || current_foreground_hwnd() != Some(hwnd) {
            return Err("Foreground target changed".into());
        }
        self.ensure_safe()
    }

    #[cfg(windows)]
    fn check_point(&self, hwnd: isize, x: i32, y: i32) -> Result<(), String> {
        let root = root_window_at_point(x, y);
        if root.is_invalid() || root.0 as isize != hwnd {
            return Err("Pointer destination is outside the target or occluded".into());
        }
        self.foreground(hwnd)
    }

    pub async fn execute(&self, cmd: &ActionCommand) -> Result<(), String> {
        let target = self
            .private_window
            .as_ref()
            .map(|b| b.hwnd)
            .or_else(current_foreground_hwnd);
        self.execute_with_ui(cmd, &[], target, self.private_window.is_some())
            .await
    }

    pub async fn execute_checked(
        &self,
        cmd: &ActionCommand,
        ui_elements: &[UiElement],
        target_hwnd: Option<isize>,
        background_mode: bool,
    ) -> Result<(), WinError> {
        self.ensure_safe().map_err(WinError::Aborted)?;
        match cmd {
            ActionCommand::Say { .. }
            | ActionCommand::Done { .. }
            | ActionCommand::AskUser { .. } => return Ok(()),
            ActionCommand::Wait { ms } => {
                let deadline = Instant::now()
                    + Duration::from_millis((*ms).min(skystrike_core::parser::MAX_WAIT_MS));
                while Instant::now() < deadline {
                    tokio::time::sleep(
                        Duration::from_millis(15)
                            .min(deadline.saturating_duration_since(Instant::now())),
                    )
                    .await;
                    self.ensure_safe().map_err(WinError::Aborted)?;
                }
                return self.ensure_safe().map_err(WinError::Aborted);
            }
            ActionCommand::Look { .. } | ActionCommand::Zoom { .. } => {
                return Err(WinError::Os(
                    "Look/Zoom requires session vision capture".into(),
                ));
            }
            _ => {}
        }

        if background_mode || self.private_window.is_some() {
            if safety::is_coordinate_gesture(cmd) {
                return Err(WinError::PrivacyBlocked(
                    safety::BACKGROUND_POINTER_HELP.into(),
                ));
            }
            let hwnd = validate_private_target_hwnd(target_hwnd)?;
            if !background_mode
                || self
                    .private_window
                    .as_ref()
                    .is_none_or(|b| b.hwnd != hwnd || !is_bound_window_still_valid(b))
            {
                return Err(WinError::PrivacyBlocked(
                    "A validated private window binding is required".into(),
                ));
            }
        }

        if let ActionCommand::ExpectWindow { timeout_ms, .. }
        | ActionCommand::ExpectText { timeout_ms, .. }
        | ActionCommand::ExpectGone { timeout_ms, .. }
        | ActionCommand::ExpectChange { timeout_ms } = cmd
        {
            let hwnd = validate_private_target_hwnd(target_hwnd)?;
            return self.verify(cmd, hwnd, *timeout_ms).await;
        }

        if !background_mode {
            match cmd {
                ActionCommand::LaunchApp { target } => {
                    return self.launch(target).map(|_| ()).map_err(WinError::Os);
                }
                ActionCommand::OpenUrl { url } => return open_safe_url(url).map_err(WinError::Os),
                ActionCommand::FocusWindow { title } => {
                    return focus_window_by_title(self, title).map_err(WinError::Os);
                }
                ActionCommand::CloseWindow { title } => {
                    return self
                        .close_window(title, target_hwnd)
                        .await
                        .map_err(WinError::Os);
                }
                ActionCommand::MediaKey { action } => {
                    let vk = match action {
                        MediaAction::PlayPause => 0xB3,
                        MediaAction::Stop => 0xB2,
                        MediaAction::Next => 0xB0,
                        MediaAction::Prev => 0xB1,
                        MediaAction::Mute | MediaAction::Unmute => {
                            return Err(WinError::Os(
                                "Explicit mute requires the audio endpoint".into(),
                            ));
                        }
                    };
                    return self.send_vk_combo(&[vk], None).map_err(WinError::Os);
                }
                ActionCommand::ToggleMute => {
                    return self.send_vk_combo(&[0xAD], None).map_err(WinError::Os);
                }
                ActionCommand::Press { combo }
                    if skystrike_core::parser::is_global_os_press_combo(combo) =>
                {
                    let keys = parse_key_combo(combo).map_err(WinError::Os)?;
                    return self.send_vk_combo(&keys, None).map_err(WinError::Os);
                }
                ActionCommand::Move { x, y } if self.interactive_canvas_input => {
                    return self.move_pointer_desktop(*x, *y, ui_elements);
                }
                _ => {}
            }
        }

        let hwnd = validate_private_target_hwnd(target_hwnd)?;
        if let ActionCommand::Type { text } | ActionCommand::TypeElement { text, .. } = cmd {
            // Do this before any click can focus (or accidentally activate) a control.
            validate_typing(text).map_err(WinError::Os)?;
        }
        let allow_canvas_input = self.interactive_canvas_input && !background_mode;
        if matches!(
            cmd,
            ActionCommand::Type { .. } | ActionCommand::Press { .. } | ActionCommand::Scroll { .. }
        ) && ui_elements.is_empty()
            && !allow_canvas_input
        {
            return Err(WinError::Os(
                "A live target snapshot is required for keyboard or wheel input".into(),
            ));
        }
        if !background_mode {
            self.foreground(hwnd).map_err(WinError::Aborted)?;
            if !check_uipi_integrity(hwnd)
                .map_err(WinError::UipiBlocked)?
                .allowed
            {
                return Err(WinError::UipiBlocked(
                    "Target integrity exceeds caller".into(),
                ));
            }
        }
        if self.window.is_none_or(|w| w.hwnd != hwnd) {
            return Err(WinError::Aborted(
                "Missing or mismatched window identity".into(),
            ));
        }
        let focus = || {
            self.focused_element
                .as_ref()
                .and_then(|el| safety::verified_focus(el, ui_elements))
                .ok_or_else(|| {
                    WinError::Os("A uniquely verified keyboard focus is required".into())
                })
        };
        let targets = if safety::is_coordinate_gesture(cmd) {
            let live =
                safety::action_targets(cmd, ui_elements).map_err(WinError::PrivacyBlocked)?;
            let review = if matches!(cmd, ActionCommand::Drag { .. }) {
                if live.primary.is_none() && live.destination.is_none() {
                    false
                } else {
                    live.needs_drag_review()
                }
            } else if matches!(cmd, ActionCommand::Stroke { .. }) {
                live.primary.is_some() || live.destination.is_some()
            } else {
                live.primary.is_some()
            };
            if self
                .approved_points
                .as_ref()
                .map_or(review, |approved| *approved != live)
            {
                return Err(WinError::PrivacyBlocked(
                    "Missing or changed pointer approval".into(),
                ));
            }
            live
        } else {
            safety::ActionTargets::default()
        };
        let result = match cmd {
            ActionCommand::InvokeElement { name } => {
                let el = resolve_element_by_name(ui_elements, name).map_err(WinError::Os)?;
                self.dispatch_uia(hwnd, el, ControlOperation::Invoke).await
            }
            ActionCommand::ClickElement { id } => {
                let el = resolve_element_by_id(ui_elements, *id).map_err(WinError::Os)?;
                if background_mode {
                    self.dispatch_uia(hwnd, el, ControlOperation::Invoke).await
                } else {
                    let (x, y) = el.center();
                    self.borrow_and_click(hwnd, x, y, MouseButton::Left, 1, Some(el))
                        .await?;
                    Ok(())
                }
            }
            ActionCommand::TypeElement { id, text } => {
                let el = resolve_element_by_id(ui_elements, *id).map_err(WinError::Os)?;
                if el.is_password || !el.is_enabled {
                    return Err(WinError::Os(
                        "Typing requires an enabled, non-password text control".into(),
                    ));
                }
                let standard_text_target = validate_text_target(el).is_ok();
                if !standard_text_target && (background_mode || !allow_canvas_input) {
                    return Err(WinError::Os(
                        "Typing requires an enabled, non-password text control".into(),
                    ));
                }
                if background_mode {
                    self.dispatch_uia(hwnd, el, ControlOperation::SetValue(text.clone()))
                        .await
                } else {
                    let (x, y) = el.center();
                    self.borrow_and_click(hwnd, x, y, MouseButton::Left, 1, Some(el))
                        .await?;
                    if standard_text_target {
                        self.type_adaptive(hwnd, text, el).await
                    } else {
                        tokio::time::sleep(Duration::from_millis(CLICK_HOVER_SETTLE_MS)).await;
                        self.ensure_canvas_input_safe(ui_elements)
                            .map_err(WinError::Os)?;
                        self.type_foreground_canvas(hwnd, text).await
                    }
                }
            }
            ActionCommand::Type { text } if background_mode => {
                let el = focus()?;
                validate_text_target(el).map_err(WinError::Os)?;
                self.dispatch_uia(hwnd, el, ControlOperation::SetValue(text.clone()))
                    .await
            }
            _ if background_mode => {
                return Err(WinError::PrivacyBlocked(
                    "Unsupported private command".into(),
                ));
            }
            ActionCommand::Click {
                x,
                y,
                button,
                count,
            } => {
                self.borrow_and_click(hwnd, *x, *y, *button, *count, targets.primary.as_ref())
                    .await?;
                Ok(())
            }
            ActionCommand::DoubleClick { x, y } => {
                self.borrow_and_click(hwnd, *x, *y, MouseButton::Left, 2, targets.primary.as_ref())
                    .await?;
                Ok(())
            }
            ActionCommand::RightClick { x, y } => {
                self.borrow_and_click(
                    hwnd,
                    *x,
                    *y,
                    MouseButton::Right,
                    1,
                    targets.primary.as_ref(),
                )
                .await?;
                Ok(())
            }
            ActionCommand::Type { text } => match select_type_dispatch(
                self.focused_element.as_ref(),
                ui_elements,
                allow_canvas_input,
            )
            .map_err(WinError::Os)?
            {
                TypeDispatch::AdaptiveUia(el) => self.type_adaptive(hwnd, text, el).await,
                TypeDispatch::ForegroundCanvas => {
                    self.ensure_canvas_input_safe(ui_elements)
                        .map_err(WinError::Os)?;
                    self.type_foreground_canvas(hwnd, text).await
                }
            },
            ActionCommand::Press { combo } => {
                let keys = parse_key_combo(combo).map_err(WinError::Os)?;
                match select_press_dispatch(
                    self.focused_element.as_ref(),
                    ui_elements,
                    allow_canvas_input,
                )
                .map_err(WinError::Os)?
                {
                    PressDispatch::VerifiedUia(el) => {
                        self.dispatch_uia(hwnd, el, ControlOperation::VerifyFocus)
                            .await
                            .map_err(WinError::Os)?;
                        self.send_vk_combo(&keys, Some(hwnd))
                    }
                    PressDispatch::ForegroundCanvas => {
                        self.ensure_canvas_input_safe(ui_elements)
                            .map_err(WinError::Os)?;
                        self.foreground(hwnd).map_err(WinError::Aborted)?;
                        self.send_vk_combo(&keys, None)
                    }
                }
            }
            ActionCommand::WindowSnap { direction } => {
                self.dispatch_uia(hwnd, focus()?, ControlOperation::VerifyFocus)
                    .await
                    .map_err(WinError::Os)?;
                let vk = match direction {
                    SnapDirection::Left => 0x25,
                    SnapDirection::Right => 0x27,
                    SnapDirection::Maximize => 0x26,
                    SnapDirection::Minimize => 0x28,
                };
                self.send_vk_combo(&[0x5B, vk], Some(hwnd))
            }
            ActionCommand::Move { x, y } => {
                #[cfg(windows)]
                let mut guard = PointerGuard::save(self).map_err(WinError::Os)?;
                self.move_pointer(hwnd, *x, *y).map_err(WinError::Os)?;
                #[cfg(windows)]
                {
                    guard.restore = false;
                }
                Ok(())
            }
            ActionCommand::Drag { x1, y1, x2, y2 } => {
                self.drag_pointer(hwnd, *x1, *y1, *x2, *y2, &targets).await
            }
            ActionCommand::Stroke { points } => self.stroke_pointer(hwnd, points).await,
            ActionCommand::Scroll { x, y, dx, dy } => self.send_scroll(hwnd, *x, *y, *dx, *dy),
            _ => Err("Command requires coordinator handling".into()),
        };
        result.map_err(WinError::Os)?;
        self.ensure_safe().map_err(WinError::Aborted)
    }

    pub async fn execute_with_ui(
        &self,
        cmd: &ActionCommand,
        ui_elements: &[UiElement],
        target_hwnd: Option<isize>,
        background_mode: bool,
    ) -> Result<(), String> {
        self.execute_checked(cmd, ui_elements, target_hwnd, background_mode)
            .await
            .map_err(|e| e.to_string())
    }

    async fn verify(
        &self,
        cmd: &ActionCommand,
        hwnd: isize,
        timeout_ms: u64,
    ) -> Result<(), WinError> {
        // Neither hung COM providers nor process startup may occupy a Tokio worker.
        // Dropping the receiver stops polling, even if the caller cancels the future.
        let timeout_ms = timeout_ms.min(MAX_EXPECT_TIMEOUT_MS);
        if timeout_ms == 0 {
            return Err(WinError::UiaTimeout(0));
        }
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        let (tx, rx) = tokio::sync::oneshot::channel();
        let worker = self.clone();
        let cmd = cmd.clone();
        std::thread::Builder::new()
            .name("skystrike-expect".into())
            .spawn(move || {
                let result = worker.poll_expect(&cmd, hwnd, deadline, || tx.is_closed());
                let _ = tx.send(result);
            })
            .map_err(|e| WinError::Os(e.to_string()))?;
        let mut rx = rx;
        let result = loop {
            tokio::select! {
                result = &mut rx => break result.map_err(|_| WinError::Os("Verification worker exited".into()))?,
                _ = tokio::time::sleep_until(deadline.into()) => return Err(WinError::UiaTimeout(timeout_ms)),
                _ = tokio::time::sleep(Duration::from_millis(15)) => self.ensure_safe().map_err(WinError::Aborted)?,
            }
        };
        self.ensure_safe().map_err(WinError::Aborted)?;
        if Instant::now() > deadline {
            return Err(WinError::UiaTimeout(timeout_ms));
        }
        result
    }

    fn poll_expect(
        &self,
        cmd: &ActionCommand,
        hwnd: isize,
        deadline: Instant,
        cancelled: impl Fn() -> bool,
    ) -> Result<(), WinError> {
        #[cfg(windows)]
        let identity = crate::uia_worker::window_identity(hwnd)
            .ok_or_else(|| WinError::Os("Verification target disappeared".into()))?;
        let check = || -> Result<(), WinError> {
            if cancelled() || Instant::now() >= deadline {
                return Err(WinError::Os("Verification timeout".into()));
            }
            self.ensure_safe().map_err(WinError::Aborted)?;
            #[cfg(windows)]
            if crate::uia_worker::window_identity(hwnd).as_ref() != Some(&identity) {
                return Err(WinError::Os("Verification target changed".into()));
            }
            Ok(())
        };
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let mut supervisor = None;
        let mut baseline = None;
        #[cfg(windows)]
        let mut visual_baseline: Option<crate::capture::PatchDigest> = None;
        loop {
            check()?;
            #[cfg(windows)]
            if matches!(cmd, ActionCommand::ExpectChange { .. }) && self.private_window.is_none() {
                let current = self.target_patch(hwnd)?;
                check()?;
                if current.redacted {
                    return Err(WinError::PrivacyBlocked(
                        "Cannot verify change in a masked region".into(),
                    ));
                }
                if let Some(previous) = &visual_baseline {
                    if current.rect != previous.rect {
                        return Err(WinError::Os("Window moved during change check".into()));
                    }
                    if !previous.matches_patch(&current) {
                        return Ok(());
                    }
                } else {
                    visual_baseline = Some(current);
                }
                std::thread::sleep(
                    Duration::from_millis(EXPECT_POLL_INTERVAL_MS)
                        .min(deadline.saturating_duration_since(Instant::now())),
                );
                continue;
            }
            let passed = if let ActionCommand::ExpectWindow { title, .. } = cmd {
                let actual = window_title_for_hwnd(hwnd)
                    .ok_or_else(|| WinError::Os("Cannot read target title".into()))?;
                check_window_title_matches(&actual, title).is_ok()
            } else {
                if supervisor.is_none() {
                    let name = format!(
                        "Local\\SkyStrikeExpect-{}-{}",
                        std::process::id(),
                        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    );
                    supervisor = Some(
                        crate::uia_worker::UiaPrefetchSupervisor::new(name)
                            .map_err(WinError::Os)?,
                    );
                }
                let (els, complete) = verification_snapshot(supervisor.as_mut().unwrap(), hwnd)?;
                match cmd {
                    ActionCommand::ExpectText { text, .. } => {
                        check_ui_text_present(&els, text).is_ok()
                    }
                    ActionCommand::ExpectGone { text, .. } => {
                        complete && check_ui_text_gone(&els, text).is_ok()
                    }
                    // Compare two fresh snapshots of this HWND. An overlapping
                    // foreground application's pixels cannot prove a private change.
                    ActionCommand::ExpectChange { .. } => {
                        complete
                            && !els.is_empty()
                            && *baseline.get_or_insert_with(|| els.clone()) != els
                    }
                    _ => unreachable!(),
                }
            };
            check()?;
            if passed {
                return Ok(());
            }
            std::thread::sleep(
                Duration::from_millis(EXPECT_POLL_INTERVAL_MS)
                    .min(deadline.saturating_duration_since(Instant::now())),
            );
        }
    }

    /// Collect visual evidence only from a stationary, visible foreground target.
    #[cfg(windows)]
    fn target_patch(&self, hwnd: isize) -> Result<crate::capture::PatchDigest, WinError> {
        use windows::Win32::Foundation::{HWND, RECT};
        use windows::Win32::UI::WindowsAndMessaging::GetWindowRect;
        let mut bounds = RECT::default();
        unsafe { GetWindowRect(HWND(hwnd as _), &mut bounds) }
            .map_err(|e| WinError::Os(e.to_string()))?;
        if bounds.right <= bounds.left || bounds.bottom <= bounds.top {
            return Err(WinError::Os("Target has no visible area".into()));
        }
        let cx = bounds.left.midpoint(bounds.right);
        let cy = bounds.top.midpoint(bounds.bottom);
        let rect = crate::capture::CaptureRect::centered_around(
            cx,
            cy,
            bounds
                .right
                .abs_diff(bounds.left)
                .min(skystrike_core::patch::PATCH_WIDTH),
            bounds
                .bottom
                .abs_diff(bounds.top)
                .min(skystrike_core::patch::PATCH_HEIGHT),
        );
        let visible = || {
            for x in [rect.x, cx, rect.x.saturating_add(rect.width as i32 - 1)] {
                for y in [rect.y, cy, rect.y.saturating_add(rect.height as i32 - 1)] {
                    self.check_point(hwnd, x, y).map_err(WinError::Os)?;
                }
            }
            Ok::<_, WinError>(())
        };
        visible()?;
        let patch = crate::capture::capture_target_patch(rect)?;
        visible()?;
        Ok(patch)
    }

    async fn close_window(&self, title: &str, tracked: Option<isize>) -> Result<(), String> {
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::{LPARAM, WPARAM};
            use windows::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_CLOSE};
            let raw = {
                let window = find_visible_hwnd_by_title(title)?;
                let raw = window.0 as isize;
                if tracked.is_some_and(|h| h != raw) {
                    return Err("Matching window is not the tracked target".into());
                }
                let identity =
                    crate::uia_worker::window_identity(raw).ok_or("Close target unavailable")?;
                if identity.pid == std::process::id()
                    || !window_title_for_hwnd(raw)
                        .is_some_and(|t| check_window_title_matches(&t, title).is_ok())
                    || crate::uia_worker::window_identity(raw).as_ref() != Some(&identity)
                {
                    return Err("Close target changed".into());
                }
                self.check_named_window(raw)?;
                unsafe { PostMessageW(Some(window), WM_CLOSE, WPARAM(0), LPARAM(0)) }
                    .map_err(|e| format!("PostMessageW(WM_CLOSE) failed: {e}"))?;
                raw
            };
            let deadline = Instant::now() + Duration::from_millis(500);
            while is_window_handle_valid(raw) {
                self.ensure_safe()?;
                if Instant::now() >= deadline {
                    return Err("Close requested; window still open".into());
                }
                tokio::time::sleep(
                    Duration::from_millis(15)
                        .min(deadline.saturating_duration_since(Instant::now())),
                )
                .await;
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = (title, tracked);
            Err("CloseWindow requires Windows".into())
        }
    }
    fn move_pointer(&self, hwnd: isize, x: i32, y: i32) -> Result<(), String> {
        self.move_pointer_sample(hwnd, x, y, false)
    }
    fn move_pointer_sample(
        &self,
        hwnd: isize,
        x: i32,
        y: i32,
        drawing: bool,
    ) -> Result<(), String> {
        #[cfg(windows)]
        {
            self.check_point(hwnd, x, y)?;
            let mut sample = absolute_move(x, y);
            if drawing {
                use windows::Win32::UI::Input::KeyboardAndMouse::MOUSEEVENTF_MOVE_NOCOALESCE;
                unsafe {
                    sample.Anonymous.mi.dwFlags |= MOUSEEVENTF_MOVE_NOCOALESCE;
                }
            }
            send_exact(&[sample])?;
            // Wait up to 6 ms for the Windows Raw Input Thread to apply `SendInput`
            // before failing with a false cursor-drift error during rapid canvas strokes.
            for attempt in 0..=6 {
                match self.check_cursor(hwnd, Some((x, y))) {
                    Ok(()) => return Ok(()),
                    Err(e) if attempt < 6 && e == "Cursor moved off the requested point" => {
                        self.ensure_safe()?;
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(e) => return Err(e),
                }
            }
            self.check_cursor(hwnd, Some((x, y)))
        }
        #[cfg(not(windows))]
        {
            let _ = (hwnd, x, y, drawing);
            Err("Input requires Windows".into())
        }
    }

    fn move_pointer_desktop(
        &self,
        x: i32,
        y: i32,
        ui_elements: &[UiElement],
    ) -> Result<(), WinError> {
        self.ensure_safe().map_err(WinError::Aborted)?;
        if ui_elements.iter().any(|el| {
            el.is_password
                && point_in_padded_rects(
                    x,
                    y,
                    std::slice::from_ref(&el.bounds),
                    crate::capture::PASSWORD_REDACT_PADDING_PX,
                )
        }) {
            return Err(WinError::PrivacyBlocked(
                "Pointer input on a password field is blocked".into(),
            ));
        }
        #[cfg(windows)]
        {
            if !point_on_virtual_desktop(x, y) {
                return Err(WinError::Os(
                    "Pointer destination is outside connected displays".into(),
                ));
            }
            if point_hits_own_process(x, y) {
                return Err(WinError::Os(
                    "Pointer destination is on SkyStrike's own window".into(),
                ));
            }
            let masks = crate::capture::visible_password_manager_rects_win()
                .map_err(WinError::PrivacyBlocked)?;
            if point_in_padded_rects(x, y, &masks, crate::capture::PASSWORD_REDACT_PADDING_PX) {
                return Err(WinError::PrivacyBlocked(
                    "Pointer destination is inside a masked window".into(),
                ));
            }
            let mut guard = PointerGuard::save(self).map_err(WinError::Os)?;
            send_exact(&[absolute_move(x, y)]).map_err(WinError::Os)?;
            let actual = crate::hooks::current_cursor_pos()
                .ok_or_else(|| WinError::Os("Cannot read cursor position".into()))?;
            if !cursor_within_tolerance(actual, (x, y)) {
                return Err(WinError::Os("Cursor moved off the requested point".into()));
            }
            if point_hits_own_process(actual.0, actual.1) {
                return Err(WinError::Os(
                    "Pointer destination is on SkyStrike's own window".into(),
                ));
            }
            self.ensure_safe().map_err(WinError::Aborted)?;
            guard.restore = false;
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = (x, y);
            Err(WinError::Os("Input requires Windows".into()))
        }
    }

    #[cfg(windows)]
    fn check_cursor(&self, hwnd: isize, expected: Option<(i32, i32)>) -> Result<(), String> {
        let (x, y) = crate::hooks::current_cursor_pos().ok_or("Cannot read cursor position")?;
        if expected.is_some_and(|p| !cursor_within_tolerance((x, y), p)) {
            return Err("Cursor moved off the requested point".into());
        }
        self.check_point(hwnd, x, y)
    }

    #[cfg(windows)]
    async fn coordinate_hit(
        &self,
        hwnd: isize,
        x: i32,
        y: i32,
    ) -> Result<Vec<PointControl>, String> {
        self.uia_task(
            hwnd,
            skystrike_core::affine::SemanticSlotKind::Entry,
            move |guard| {
                guard()?;
                with_uia_root(hwnd, |uia, root| {
                    coordinate_hit_path(uia, root, x, y, guard)
                })
            },
        )
        .await
    }

    #[cfg(windows)]
    async fn bind_before_move<'a>(
        &self,
        hwnd: isize,
        x: i32,
        y: i32,
        approved: Option<&'a UiElement>,
        baseline: Option<&PatchDigest>,
    ) -> Result<PointerTarget<'a>, String> {
        self.check_point(hwnd, x, y)?;
        if baseline.is_some_and(|patch| patch.redacted) {
            return Err("Masked approval baseline".into());
        }
        if let Some(el) = approved {
            self.dispatch_uia(hwnd, el, ControlOperation::VerifyPoint(x, y))
                .await?;
        }
        let hit = self.coordinate_hit(hwnd, x, y).await?;
        let (baseline, surface_policy) = if needs_patch(&hit, approved)? {
            let patch = capture_click_drift_patch(x, y).map_err(|e| e.to_string())?;
            let fullscreen_game = approved.is_none()
                && is_opaque_game_hit_path(&hit)
                && is_fullscreen_opaque_game_window(hwnd);
            let (bound_patch, policy) = bind_surface_patch_with(
                &hit,
                approved,
                baseline,
                patch,
                fullscreen_game,
                |rect| async move {
                    let mut left = LIVELY_SURFACE_PROBE_MS;
                    while left > 0 {
                        self.check_point(hwnd, x, y)?;
                        let step = left.min(5);
                        tokio::time::sleep(Duration::from_millis(step)).await;
                        left = left.saturating_sub(step);
                    }
                    self.check_point(hwnd, x, y)?;
                    capture_target_patch(rect).map_err(|e| e.to_string())
                },
            )
            .await?;
            (Some(bound_patch), policy)
        } else {
            (None, SurfacePixelPolicy::StrictExact)
        };
        Ok(PointerTarget {
            approved,
            hit,
            baseline,
            surface_policy,
        })
    }

    #[cfg(windows)]
    async fn verify_after_move(
        &self,
        hwnd: isize,
        x: i32,
        y: i32,
        target: &PointerTarget<'_>,
    ) -> Result<(), String> {
        self.check_cursor(hwnd, Some((x, y)))?;
        self.verify_point_identity(hwnd, x, y, target).await?;
        self.check_cursor(hwnd, Some((x, y)))
    }

    #[cfg(windows)]
    async fn verify_point_identity(
        &self,
        hwnd: isize,
        x: i32,
        y: i32,
        target: &PointerTarget<'_>,
    ) -> Result<(), String> {
        self.check_point(hwnd, x, y)?;
        if let Some(el) = target.approved {
            self.dispatch_uia(hwnd, el, ControlOperation::VerifyPoint(x, y))
                .await?;
        }
        let live = self.coordinate_hit(hwnd, x, y).await?;
        verify_coordinate_hit(target, &live, |base| {
            capture_target_patch(base.rect).map_err(|e| e.to_string())
        })
    }

    async fn drag_pointer(
        &self,
        hwnd: isize,
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
        targets: &safety::ActionTargets,
    ) -> Result<(), String> {
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::MOUSEEVENTF_LEFTDOWN;
            match (&targets.primary, &targets.destination) {
                (Some(source), Some(drop_target)) => {
                    self.check_point(hwnd, x1, y1)?;
                    self.check_point(hwnd, x2, y2)?;
                    let target = self
                        .bind_before_move(hwnd, x1, y1, Some(source), self.baselines[0].as_deref())
                        .await?;
                    let destination = self
                        .bind_before_move(
                            hwnd,
                            x2,
                            y2,
                            Some(drop_target),
                            self.baselines[1].as_deref(),
                        )
                        .await?;
                    let mut guard = PointerGuard::save(self)?;
                    move_then_press(
                        || self.move_pointer(hwnd, x1, y1),
                        self.verify_after_move(hwnd, x1, y1, &target),
                        || {
                            self.check_point(hwnd, x2, y2)?;
                            self.check_cursor(hwnd, Some((x1, y1)))?;
                            send_exact(&[mouse_event(MOUSEEVENTF_LEFTDOWN, 0)])
                        },
                    )
                    .await?;
                    guard.begin_drag(self.generation, x1, y1);
                    guard
                        .finish_drag(
                            self.verify_after_move(hwnd, x1, y1, &target),
                            async {
                                for step in 1..=8 {
                                    let interpolate = |a: i32, b: i32| {
                                        (i64::from(a) + (i64::from(b) - i64::from(a)) * step / 8)
                                            as i32
                                    };
                                    self.move_pointer(
                                        hwnd,
                                        interpolate(x1, x2),
                                        interpolate(y1, y2),
                                    )?;
                                    tokio::time::sleep(Duration::from_millis(8)).await;
                                }
                                self.verify_after_move(hwnd, x2, y2, &destination).await
                            },
                            self.verify_point_identity(hwnd, x1, y1, &target),
                            || self.move_pointer(hwnd, x1, y1),
                            crate::hooks::send_inputs,
                            crate::hooks::release_cursor,
                        )
                        .await
                }
                (None, None) => {
                    // Freehand canvas/viewport drag (Paint, Blender, Figma, sliders, games).
                    if self.window.is_some_and(|w| w.pid == std::process::id())
                        || point_hits_own_process(x1, y1)
                        || point_hits_own_process(x2, y2)
                    {
                        return Err("Cannot drag on SkyStrike's own window".into());
                    }
                    if self.baselines.iter().flatten().any(|patch| patch.redacted) {
                        return Err("Masked drag baseline".into());
                    }
                    let masks = crate::capture::visible_password_manager_rects_win()?;
                    let check_freehand_point = |px: i32, py: i32| -> Result<(), String> {
                        self.ensure_safe()?;
                        if point_hits_own_process(px, py) {
                            return Err("Cannot drag on SkyStrike's own window".into());
                        }
                        if point_in_padded_rects(
                            px,
                            py,
                            &masks,
                            crate::capture::PASSWORD_REDACT_PADDING_PX,
                        ) {
                            return Err("Pointer destination is inside a masked window".into());
                        }
                        self.check_point(hwnd, px, py)
                    };
                    check_freehand_point(x1, y1)?;
                    check_freehand_point(x2, y2)?;

                    let mut guard = PointerGuard::save(self)?;
                    self.move_pointer(hwnd, x1, y1)?;
                    tokio::time::sleep(Duration::from_millis(FREEHAND_HOVER_SETTLE_MS)).await;
                    check_freehand_point(x1, y1)?;
                    check_freehand_point(x2, y2)?;
                    self.check_cursor(hwnd, Some((x1, y1)))?;
                    send_exact(&[mouse_event(MOUSEEVENTF_LEFTDOWN, 0)])?;
                    guard.begin_freehand_drag(self.generation, x1, y1);
                    let res = guard
                        .finish_drag(
                            async {
                                tokio::time::sleep(Duration::from_millis(FREEHAND_PRESS_HOLD_MS))
                                    .await;
                                check_freehand_point(x1, y1)
                            },
                            async {
                                run_freehand_drag_steps_with(
                                    x1,
                                    y1,
                                    x2,
                                    y2,
                                    FREEHAND_DRAG_STEPS,
                                    FREEHAND_DRAG_STEP_MS,
                                    check_freehand_point,
                                    |ix, iy| self.move_pointer_sample(hwnd, ix, iy, true),
                                    |ms| tokio::time::sleep(Duration::from_millis(ms)),
                                )
                                .await?;
                                tokio::time::sleep(Duration::from_millis(
                                    FREEHAND_RELEASE_SETTLE_MS,
                                ))
                                .await;
                                check_freehand_point(x2, y2)
                            },
                            async { Err("No cursor rollback on freehand canvas drag".into()) },
                            || Ok(()),
                            crate::hooks::send_inputs,
                            crate::hooks::release_cursor,
                        )
                        .await;
                    if res.is_ok() {
                        tokio::time::sleep(Duration::from_millis(FREEHAND_COMMIT_SETTLE_MS)).await;
                    }
                    res
                }
                _ => Err("Cannot drag without two verified controls".into()),
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (hwnd, x1, y1, x2, y2, targets);
            Err("Input requires Windows".into())
        }
    }

    async fn stroke_pointer(&self, hwnd: isize, points: &[(i32, i32)]) -> Result<(), String> {
        if points.len() < 2 {
            return Err("Stroke requires at least two points".into());
        }
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::MOUSEEVENTF_LEFTDOWN;
            if self.window.is_some_and(|w| w.pid == std::process::id())
                || points
                    .iter()
                    .any(|&(px, py)| point_hits_own_process(px, py))
            {
                return Err("Cannot stroke on SkyStrike's own window".into());
            }
            if self.baselines.iter().flatten().any(|patch| patch.redacted) {
                return Err("Masked stroke baseline".into());
            }
            let masks = crate::capture::visible_password_manager_rects_win()?;
            let check_freehand_point = |px: i32, py: i32| -> Result<(), String> {
                self.ensure_safe()?;
                if point_hits_own_process(px, py) {
                    return Err("Cannot stroke on SkyStrike's own window".into());
                }
                if point_in_padded_rects(px, py, &masks, crate::capture::PASSWORD_REDACT_PADDING_PX)
                {
                    return Err("Pointer destination is inside a masked window".into());
                }
                self.check_point(hwnd, px, py)
            };
            for &(px, py) in points {
                check_freehand_point(px, py)?;
            }
            let (x0, y0) = points[0];
            let (x_end, y_end) = *points.last().expect("points.len() >= 2");
            let mut guard = PointerGuard::save(self)?;
            self.move_pointer(hwnd, x0, y0)?;
            tokio::time::sleep(Duration::from_millis(FREEHAND_HOVER_SETTLE_MS)).await;
            check_freehand_point(x0, y0)?;
            self.check_cursor(hwnd, Some((x0, y0)))?;
            send_exact(&[mouse_event(MOUSEEVENTF_LEFTDOWN, 0)])?;
            guard.begin_freehand_drag(self.generation, x0, y0);
            let res = guard
                .finish_drag(
                    async {
                        tokio::time::sleep(Duration::from_millis(FREEHAND_PRESS_HOLD_MS)).await;
                        check_freehand_point(x0, y0)
                    },
                    async {
                        run_freehand_stroke_points_with(
                            points,
                            FREEHAND_STROKE_PX_PER_MS,
                            check_freehand_point,
                            |ix, iy| self.move_pointer_sample(hwnd, ix, iy, true),
                            |ms| tokio::time::sleep(Duration::from_millis(ms)),
                        )
                        .await?;
                        tokio::time::sleep(Duration::from_millis(FREEHAND_RELEASE_SETTLE_MS)).await;
                        check_freehand_point(x_end, y_end)
                    },
                    async { Err("No cursor rollback on freehand canvas stroke".into()) },
                    || Ok(()),
                    crate::hooks::send_inputs,
                    crate::hooks::release_cursor,
                )
                .await;
            if res.is_ok() {
                tokio::time::sleep(Duration::from_millis(FREEHAND_COMMIT_SETTLE_MS)).await;
            }
            res
        }
        #[cfg(not(windows))]
        {
            let _ = (hwnd, points);
            Err("Input requires Windows".into())
        }
    }

    #[cfg(windows)]
    async fn sleep_hover_settle(
        &self,
        hwnd: isize,
        x: i32,
        y: i32,
        total_ms: u64,
    ) -> Result<(), String> {
        let mut left = total_ms;
        while left > 0 {
            self.check_cursor(hwnd, Some((x, y)))?;
            let step = left.min(5);
            tokio::time::sleep(Duration::from_millis(step)).await;
            left = left.saturating_sub(step);
        }
        self.check_cursor(hwnd, Some((x, y)))
    }

    #[cfg(windows)]
    fn sleep_hold_sync(&self, total_ms: u64) -> Result<(), String> {
        let mut left = total_ms;
        while left > 0 {
            self.ensure_safe()?;
            let step = left.min(5);
            std::thread::sleep(Duration::from_millis(step));
            left = left.saturating_sub(step);
        }
        self.ensure_safe()
    }

    async fn borrow_and_click(
        &self,
        hwnd: isize,
        x: i32,
        y: i32,
        button: MouseButton,
        count: u8,
        approved: Option<&UiElement>,
    ) -> Result<(), WinError> {
        #[cfg(windows)]
        {
            let target = self
                .bind_before_move(hwnd, x, y, approved, self.baselines[0].as_deref())
                .await
                .map_err(WinError::Os)?;
            let surface_policy = target.surface_policy;
            let mut guard = PointerGuard::save(self).map_err(WinError::Os)?;
            self.move_pointer(hwnd, x, y).map_err(WinError::Os)?;
            self.sleep_hover_settle(hwnd, x, y, surface_policy.hover_settle_ms())
                .await
                .map_err(WinError::Os)?;
            verified_presses(
                count,
                &self.clicks_sent,
                || self.verify_after_move(hwnd, x, y, &target),
                |receipt| {
                    // Never confine the user's pointer while waiting on a provider.
                    guard.clip(x, y)?;
                    self.check_cursor(hwnd, Some((x, y)))?;
                    dispatch_click_for_policy_with(
                        surface_policy,
                        button,
                        receipt,
                        crate::hooks::send_inputs,
                        |ms| self.sleep_hold_sync(ms),
                    )?;
                    guard.unclip()
                },
            )
            .await
        }
        #[cfg(not(windows))]
        {
            let _ = (hwnd, x, y, button, count, approved);
            Err(WinError::Os("Input requires Windows".into()))
        }
    }

    async fn type_adaptive(
        &self,
        hwnd: isize,
        text: &str,
        approved: &UiElement,
    ) -> Result<(), String> {
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE,
            };
            self.foreground(hwnd)?;
            let focus = focused_hwnd(hwnd)?;
            let slow = is_slow_packet_target_class(&foreground_focus_class_name());
            let batch_size = if slow { 1 } else { TYPE_BATCH_UNITS };
            let delay = if slow {
                RICHEDIT_CHAR_DELAY_MS
            } else {
                TYPE_BATCH_YIELD_MS
            };
            let mut batch = Vec::with_capacity(batch_size * 2);
            let chunks = typing_batches(text, batch_size)?;
            for (index, chunk) in chunks.iter().enumerate() {
                batch.clear();
                for unit in chunk.encode_utf16() {
                    for flags in [KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP] {
                        batch.push(INPUT {
                            r#type: INPUT_KEYBOARD,
                            Anonymous: INPUT_0 {
                                ki: KEYBDINPUT {
                                    wScan: unit,
                                    dwFlags: flags,
                                    dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                                    ..Default::default()
                                },
                            },
                        });
                    }
                }
                // A reused child HWND does not prove the focused UIA element is unchanged.
                self.dispatch_uia(hwnd, approved, ControlOperation::VerifyFocus)
                    .await?;
                if focused_hwnd(hwnd)? != focus {
                    return Err("Focused control changed during typing".into());
                }
                self.foreground(hwnd)?;
                send_exact(&batch)?;
                if index + 1 < chunks.len() {
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                }
            }
            self.ensure_safe()
        }
        #[cfg(not(windows))]
        {
            let _ = (hwnd, text, approved);
            Err("Input requires Windows".into())
        }
    }

    async fn type_foreground_canvas(&self, hwnd: isize, text: &str) -> Result<(), String> {
        #[cfg(windows)]
        {
            type_foreground_canvas_with(
                text,
                || self.foreground(hwnd),
                send_exact,
                |ms| tokio::time::sleep(Duration::from_millis(ms)),
            )
            .await
        }
        #[cfg(not(windows))]
        {
            let _ = (hwnd, text);
            Err("Input requires Windows".into())
        }
    }

    fn send_vk_combo(&self, vks: &[u16], hwnd: Option<isize>) -> Result<(), String> {
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, VIRTUAL_KEY,
            };
            let make = |vk: u16, up: bool| INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VIRTUAL_KEY(vk),
                        dwFlags: if up {
                            KEYEVENTF_KEYUP
                        } else {
                            Default::default()
                        },
                        dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                        ..Default::default()
                    },
                },
            };
            let events: Vec<_> = vks
                .iter()
                .map(|&k| make(k, false))
                .chain(vks.iter().rev().map(|&k| make(k, true)))
                .collect();
            if let Some(h) = hwnd {
                focused_hwnd(h)?;
                self.foreground(h)?;
            }
            self.ensure_safe()?;
            send_exact(&events)
        }
        #[cfg(not(windows))]
        {
            let _ = (vks, hwnd);
            Err("Input requires Windows".into())
        }
    }

    fn send_scroll(
        &self,
        hwnd: isize,
        x: Option<i32>,
        y: Option<i32>,
        dx: i32,
        dy: i32,
    ) -> Result<(), String> {
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                MOUSEEVENTF_HWHEEL, MOUSEEVENTF_WHEEL,
            };
            if dx == 0 && dy == 0 {
                return Err("Scroll requires a nonzero delta".into());
            }
            if x.is_some() != y.is_some() {
                return Err("Incomplete scroll point".into());
            }
            let mut destination = x.zip(y);
            // If no explicit coordinates were given and the cursor is currently over SkyStrike
            // or another monitor instead of `hwnd`, automatically borrow the cursor to the center
            // of `hwnd` so "scroll down" always scrolls the active target app cleanly!
            if destination.is_none() {
                let cursor_in_target = crate::hooks::current_cursor_pos()
                    .is_some_and(|(cx, cy)| self.check_point(hwnd, cx, cy).is_ok());
                if !cursor_in_target
                    && let Some((cx, cy)) = window_center_point(hwnd)
                    && self.check_point(hwnd, cx, cy).is_ok()
                {
                    destination = Some((cx, cy));
                }
            }
            let _guard = if let Some((x, y)) = destination {
                let guard = PointerGuard::save(self)?;
                self.move_pointer(hwnd, x, y)?;
                Some(guard)
            } else {
                None
            };
            let mut events = Vec::new();
            if dy != 0 {
                events.push(mouse_event(MOUSEEVENTF_WHEEL, dy as u32));
            }
            if dx != 0 {
                events.push(mouse_event(MOUSEEVENTF_HWHEEL, dx as u32));
            }
            self.check_cursor(hwnd, destination)?;
            send_exact(&events)
        }
        #[cfg(not(windows))]
        {
            let _ = (hwnd, x, y, dx, dy);
            Err("Input requires Windows".into())
        }
    }

    async fn dispatch_uia(
        &self,
        hwnd: isize,
        approved: &UiElement,
        operation: ControlOperation,
    ) -> Result<(), String> {
        #[cfg(windows)]
        {
            let approved = approved.clone();
            use skystrike_core::affine::SemanticSlotKind::{Action, Entry};
            let lane = if matches!(
                operation,
                ControlOperation::SetValue(_) | ControlOperation::Invoke
            ) {
                Action
            } else {
                Entry
            };
            let fence = press_fence::PressFence::new()?;
            let permit = fence.permit();
            let result = self
                .uia_task(hwnd, lane, move |guard| {
                    dispatch_fenced(hwnd, &approved, operation, guard, &permit)
                })
                .await;
            drop(fence);
            result
        }
        #[cfg(not(windows))]
        {
            let _ = (hwnd, approved, operation);
            Err("UIA requires Windows".into())
        }
    }

    /// Run COM on a dedicated thread. A cancelled or timed-out lookup must not
    /// dispatch a late action after the session has already moved on.
    #[cfg(windows)]
    async fn uia_task<T: Send + 'static>(
        &self,
        hwnd: isize,
        lane: skystrike_core::affine::SemanticSlotKind,
        task: impl FnOnce(&dyn Fn() -> Result<(), String>) -> Result<T, String> + Send + 'static,
    ) -> Result<T, String> {
        let injector = self.clone();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let timeout = Duration::from_millis(crate::uia_worker::UIA_WATCHDOG_TIMEOUT_MS);
        let deadline = Instant::now() + timeout;
        std::thread::Builder::new()
            .name("skystrike-uia-dispatch".into())
            .spawn(move || {
                let Some(_permit) = crate::uia_worker::SEMANTIC_SLOTS.try_acquire(lane) else {
                    let _ = tx.send(Err("UIA lane busy".into()));
                    return;
                };
                let guard = || {
                    if tx.is_closed() || Instant::now() >= deadline {
                        return Err("UIA dispatch expired".into());
                    }
                    if injector.private_window.is_some() {
                        injector.ensure_safe()
                    } else {
                        injector.foreground(hwnd)
                    }
                };
                let result = task(&guard);
                let _ = tx.send(result);
            })
            .map_err(|e| e.to_string())?;
        self.await_uia(rx, deadline).await
    }

    #[cfg(windows)]
    async fn await_uia<T>(
        &self,
        mut rx: tokio::sync::oneshot::Receiver<Result<T, String>>,
        deadline: Instant,
    ) -> Result<T, String> {
        loop {
            tokio::select! {
                result = &mut rx => {
                    let value = result.map_err(|_| "UIA dispatch worker exited")??;
                    self.ensure_safe()?;
                    return Ok(value);
                }
                _ = tokio::time::sleep_until(deadline.into()) => return Err("UIA timed out, outcome unknown".into()),
                _ = tokio::time::sleep(Duration::from_millis(2)) => self.ensure_safe()?,
            }
        }
    }
}

fn verification_snapshot(
    supervisor: &mut crate::uia_worker::UiaPrefetchSupervisor,
    hwnd: isize,
) -> Result<(Vec<UiElement>, bool), WinError> {
    #[cfg(windows)]
    {
        let s = supervisor
            .supervised_snapshot(Some(hwnd))
            .map_err(WinError::Os)?;
        let complete = s
            .nodes
            .iter()
            .all(|node| node.flags & skyproto::uia_codec::node_flags::INCOMPLETE == 0);
        Ok((crate::uia_worker::from_compact_nodes(&s.nodes), complete))
    }
    #[cfg(not(windows))]
    {
        let _ = (supervisor, hwnd);
        Err(WinError::Os("Verification requires Windows UIA".into()))
    }
}

fn validate_text_target(el: &UiElement) -> Result<(), String> {
    use skyproto::uia_codec::UiaRole;
    if !el.is_enabled
        || el.is_password
        || !matches!(
            UiaRole::from_role_str(&el.control_type),
            UiaRole::Edit | UiaRole::Document | UiaRole::ComboBox
        )
    {
        return Err("Typing requires an enabled, non-password text control".into());
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
enum TypeDispatch<'a> {
    AdaptiveUia(&'a UiElement),
    ForegroundCanvas,
}

#[derive(Debug, PartialEq, Eq)]
enum PressDispatch<'a> {
    VerifiedUia(&'a UiElement),
    ForegroundCanvas,
}

fn select_type_dispatch<'a>(
    focused_element: Option<&'a UiElement>,
    ui_elements: &'a [UiElement],
    allow_canvas_input: bool,
) -> Result<TypeDispatch<'a>, String> {
    if let Some(el) = focused_element
        && (el.is_password || !el.is_enabled)
    {
        return Err("Typing requires an enabled, non-password text control".into());
    }
    match focused_element.and_then(|el| safety::verified_focus(el, ui_elements)) {
        Some(el) if validate_text_target(el).is_ok() => Ok(TypeDispatch::AdaptiveUia(el)),
        Some(el) if !allow_canvas_input || el.is_password || !el.is_enabled => {
            Err("Typing requires an enabled, non-password text control".into())
        }
        None if !allow_canvas_input => Err("A uniquely verified keyboard focus is required".into()),
        Some(_) | None => Ok(TypeDispatch::ForegroundCanvas),
    }
}

fn select_press_dispatch<'a>(
    focused_element: Option<&'a UiElement>,
    ui_elements: &'a [UiElement],
    allow_canvas_input: bool,
) -> Result<PressDispatch<'a>, String> {
    if let Some(el) = focused_element
        && (el.is_password || !el.is_enabled)
    {
        return Err("Typing requires an enabled, non-password text control".into());
    }
    match focused_element.and_then(|el| safety::verified_focus(el, ui_elements)) {
        Some(el)
            if allow_canvas_input
                && matches!(
                    el.control_type.as_str(),
                    "Window" | "Pane" | "Custom" | "Group"
                ) =>
        {
            // OpenGL/Vulkan/DirectX/canvas apps (Blender, Paint, games, browser viewports)
            // focus the top-level Window/Pane container whose title may update dynamically
            // (e.g. "Blender" -> "Blender*" after the first edit). Route to ForegroundCanvas
            // while still verifying foreground HWND ownership and password/privacy guards.
            Ok(PressDispatch::ForegroundCanvas)
        }
        Some(el) => Ok(PressDispatch::VerifiedUia(el)),
        None if !allow_canvas_input => Err("A uniquely verified keyboard focus is required".into()),
        None => Ok(PressDispatch::ForegroundCanvas),
    }
}

#[cfg(windows)]
async fn type_foreground_canvas_with<F: std::future::Future<Output = ()>>(
    text: &str,
    mut check_foreground: impl FnMut() -> Result<(), String>,
    mut send: impl FnMut(&[INPUT]) -> Result<(), String>,
    mut sleep_ms: impl FnMut(u64) -> F,
) -> Result<(), String> {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE,
    };
    check_foreground()?;
    let chunks = typing_batches(text, TYPE_BATCH_UNITS)?;
    let mut batch = Vec::with_capacity(TYPE_BATCH_UNITS * 2);
    for (index, chunk) in chunks.iter().enumerate() {
        batch.clear();
        for unit in chunk.encode_utf16() {
            for flags in [KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP] {
                batch.push(INPUT {
                    r#type: INPUT_KEYBOARD,
                    Anonymous: INPUT_0 {
                        ki: KEYBDINPUT {
                            wScan: unit,
                            dwFlags: flags,
                            dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                            ..Default::default()
                        },
                    },
                });
            }
        }
        check_foreground()?;
        send(&batch)?;
        if index + 1 < chunks.len() {
            sleep_ms(CANVAS_TYPE_BATCH_DELAY_MS).await;
        }
    }
    check_foreground()
}

fn validate_typing(text: &str) -> Result<(), String> {
    if text.is_empty()
        || text.contains('\0')
        || text.chars().count() > skystrike_core::parser::MAX_TYPE_CHARS
    {
        return Err("Invalid or oversized typing payload".into());
    }
    Ok(())
}

/// Keep each surrogate pair in one submission, including single-character pacing.
#[cfg(any(windows, test))]
pub fn typing_batches(text: &str, max_units: usize) -> Result<Vec<&str>, String> {
    validate_typing(text)?;
    let mut chunks = Vec::new();
    let (mut start, mut units) = (0, 0);
    for (index, c) in text.char_indices() {
        if units != 0 && units + c.len_utf16() > max_units {
            chunks.push(&text[start..index]);
            start = index;
            units = 0;
        }
        units += c.len_utf16();
    }
    chunks.push(&text[start..]);
    Ok(chunks)
}

/// Returns `true` when `actual` is within `<= 1 px` on each axis of `expected`, absorbing
/// 1px virtual-desktop DPI quantization on multi-monitor setups without masking cursor drift.
#[cfg(any(windows, test))]
fn cursor_within_tolerance(actual: (i32, i32), expected: (i32, i32)) -> bool {
    actual.0.abs_diff(expected.0) <= 1 && actual.1.abs_diff(expected.1) <= 1
}

/// Linearly interpolates step `step` in `1..=steps` between `(x1, y1)` and `(x2, y2)`.
#[cfg(any(windows, test))]
fn interpolate_drag_point(
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
    step: usize,
    steps: usize,
) -> (i32, i32) {
    let total = steps.max(1) as i64;
    let s = step.min(steps.max(1)) as i64;
    let ix = (i64::from(x1) + (i64::from(x2) - i64::from(x1)) * s / total) as i32;
    let iy = (i64::from(y1) + (i64::from(y2) - i64::from(y1)) * s / total) as i32;
    (ix, iy)
}

/// Returns `true` when `(x, y)` lies inside any `[left, top, right, bottom]` rectangle
/// inflated by `pad` pixels on all sides.
fn point_in_padded_rects(x: i32, y: i32, rects: &[[i32; 4]], pad: i64) -> bool {
    let px = i64::from(x);
    let py = i64::from(y);
    rects.iter().any(|r| {
        r[0] < r[2]
            && r[1] < r[3]
            && px >= i64::from(r[0]) - pad
            && px < i64::from(r[2]) + pad
            && py >= i64::from(r[1]) - pad
            && py < i64::from(r[3]) + pad
    })
}

/// Returns the root top-level window handle directly beneath `(x, y)`, transparently passing
/// through click-through (`WM_NCHITTEST == HTTRANSPARENT`) pixels of SkyStrike's own layered
/// overlay (`SkyStrikeInkOverlayClass`: companion buddy cursor, stroke arrows, reply drawer).
/// Clickable overlay buttons (`HTCLIENT`: TALK/PAUSE, STOP, number badges) and SkyStrike's own
/// main application window ALWAYS return SkyStrike's own HWND so input never hits SkyStrike UI.
#[cfg(windows)]
fn root_window_at_point(x: i32, y: i32) -> windows::Win32::Foundation::HWND {
    use windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT, WPARAM};
    use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute};
    use windows::Win32::UI::WindowsAndMessaging::{
        GA_ROOT, GW_HWNDNEXT, GWL_EXSTYLE, GetAncestor, GetClassNameW, GetWindow, GetWindowLongW,
        GetWindowRect, GetWindowThreadProcessId, HTTRANSPARENT, IsIconic, IsWindowVisible,
        SMTO_ABORTIFHUNG, SendMessageTimeoutW, WM_NCHITTEST, WS_EX_TRANSPARENT, WindowFromPoint,
    };

    let own_pid = std::process::id();
    let is_clickthrough_own_overlay = |h: HWND| -> bool {
        if h.is_invalid() {
            return false;
        }
        let mut pid = 0u32;
        unsafe {
            GetWindowThreadProcessId(h, Some(&mut pid));
        }
        if pid != own_pid {
            return false;
        }
        let mut cls = [0u16; 64];
        let n = unsafe { GetClassNameW(h, &mut cls) };
        if n <= 0 || String::from_utf16_lossy(&cls[..n as usize]) != "SkyStrikeInkOverlayClass" {
            return false;
        }
        let packed = (((y as i16 as u16) as u32) << 16) | ((x as i16 as u16) as u32);
        let lparam = LPARAM(packed as isize);
        let mut hit_res: usize = 0;
        let ok = unsafe {
            SendMessageTimeoutW(
                h,
                WM_NCHITTEST,
                WPARAM(0),
                lparam,
                SMTO_ABORTIFHUNG,
                30,
                Some(&mut hit_res),
            )
        };
        ok.0 != 0 && (hit_res as isize) == (HTTRANSPARENT as isize)
    };

    let hit = unsafe { WindowFromPoint(POINT { x, y }) };
    if hit.is_invalid() {
        return HWND::default();
    }
    let root = unsafe {
        let r = GetAncestor(hit, GA_ROOT);
        if r.is_invalid() { hit } else { r }
    };
    if !is_clickthrough_own_overlay(root) {
        return root;
    }

    let mut cur = root;
    for _ in 0..256 {
        let Ok(next) = (unsafe { GetWindow(cur, GW_HWNDNEXT) }) else {
            break;
        };
        if next.is_invalid() {
            break;
        }
        cur = next;
        if !unsafe { IsWindowVisible(cur) }.as_bool() || unsafe { IsIconic(cur) }.as_bool() {
            continue;
        }
        let ex = unsafe { GetWindowLongW(cur, GWL_EXSTYLE) } as u32;
        if (ex & WS_EX_TRANSPARENT.0) != 0 {
            continue;
        }
        let mut rect = RECT::default();
        if unsafe { GetWindowRect(cur, &mut rect) }.is_err() {
            continue;
        }
        if x < rect.left || x >= rect.right || y < rect.top || y >= rect.bottom {
            continue;
        }
        let mut cloaked: u32 = 0;
        let cloak_ok = unsafe {
            DwmGetWindowAttribute(
                cur,
                DWMWA_CLOAKED,
                std::ptr::from_mut(&mut cloaked).cast(),
                std::mem::size_of::<u32>() as u32,
            )
        };
        if cloak_ok.is_ok() && cloaked != 0 {
            continue;
        }
        if is_clickthrough_own_overlay(cur) {
            continue;
        }
        return cur;
    }
    HWND::default()
}

/// Returns the root top-level HWND at `(x, y)` ignoring SkyStrike's own `HTTRANSPARENT`
/// click-through overlay pixels while still catching clickable overlay buttons and main windows.
pub fn root_window_at_point_raw(x: i32, y: i32) -> Option<isize> {
    #[cfg(windows)]
    {
        let h = root_window_at_point(x, y);
        (!h.is_invalid()).then_some(h.0 as isize)
    }
    #[cfg(not(windows))]
    {
        let _ = (x, y);
        None
    }
}

/// Returns `true` when `(x, y)` hits SkyStrike's own interactive window or clickable overlay
/// button (`HTCLIENT`), ignoring non-interactive click-through overlay visuals (`HTTRANSPARENT`).
pub fn point_hits_own_window(x: i32, y: i32) -> bool {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::GetWindowThreadProcessId;
        let root = root_window_at_point(x, y);
        if root.is_invalid() {
            return false;
        }
        let mut pid = 0u32;
        unsafe {
            GetWindowThreadProcessId(root, Some(&mut pid));
        }
        pid == std::process::id()
    }
    #[cfg(not(windows))]
    {
        let _ = (x, y);
        false
    }
}

/// Returns `true` when `(x, y)` hits any non-click-through window belonging to SkyStrike.
#[cfg(windows)]
fn point_hits_own_process(x: i32, y: i32) -> bool {
    point_hits_own_window(x, y)
}

/// Returns `true` when `(x, y)` lies on any connected monitor in the virtual desktop.
#[cfg(windows)]
fn point_on_virtual_desktop(x: i32, y: i32) -> bool {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONULL, MonitorFromPoint};
    unsafe { !MonitorFromPoint(POINT { x, y }, MONITOR_DEFAULTTONULL).is_invalid() }
}

/// Executes smooth interpolated freehand drag steps, invoking `check_step` on every step so
/// `Esc×2`, physical mouse takeover, occlusion, or masked-window entry aborts immediately.
#[cfg(any(windows, test))]
#[allow(clippy::too_many_arguments)]
async fn run_freehand_drag_steps_with<F: std::future::Future<Output = ()>>(
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
    steps: usize,
    step_ms: u64,
    mut check_step: impl FnMut(i32, i32) -> Result<(), String>,
    mut move_to: impl FnMut(i32, i32) -> Result<(), String>,
    mut sleep_ms: impl FnMut(u64) -> F,
) -> Result<(), String> {
    let total = steps.max(1);
    for step in 1..=total {
        let (ix, iy) = interpolate_drag_point(x1, y1, x2, y2, step, total);
        check_step(ix, iy)?;
        move_to(ix, iy)?;
        sleep_ms(step_ms).await;
    }
    check_step(x2, y2)
}

#[cfg(any(windows, test))]
async fn run_freehand_stroke_points_with<F: std::future::Future<Output = ()>>(
    points: &[(i32, i32)],
    px_per_ms: u64,
    mut check_step: impl FnMut(i32, i32) -> Result<(), String>,
    mut move_to: impl FnMut(i32, i32) -> Result<(), String>,
    mut sleep_ms: impl FnMut(u64) -> F,
) -> Result<(), String> {
    if points.len() < 2 {
        return Err("Stroke requires at least two points".into());
    }
    let mut deadline = Instant::now();
    for segment in points.windows(2) {
        let (x1, y1) = segment[0];
        let (x2, y2) = segment[1];
        let dist =
            ((i64::from(x2) - i64::from(x1)) as f64).hypot((i64::from(y2) - i64::from(y1)) as f64);
        let steps = ((dist / 8.0).ceil() as usize).clamp(4, 24);
        let interval = Duration::from_secs_f64(
            (dist / px_per_ms.max(1) as f64).min(48.) / (1000. * steps as f64),
        );
        // Short curves already contain closely spaced samples. Guard the
        // same intermediate positions, but deliver only distinct points up
        // to eight pixels apart. Never drop a segment's final waypoint.
        let stride = if dist <= 8.0 {
            steps
        } else if dist <= 16.0 {
            2
        } else {
            1
        };
        let mut sent = (x1, y1);
        for step in 1..=steps {
            let (ix, iy) = interpolate_drag_point(x1, y1, x2, y2, step, steps);
            check_step(ix, iy)?;
            deadline += interval;
            if step < steps && !step.is_multiple_of(stride) {
                continue;
            }
            if (ix, iy) != sent {
                move_to(ix, iy)?;
                sent = (ix, iy);
            }
            // Charge actual guard and delivery time against pacing. A stalled
            // receiver must never trigger a large burst of catch-up moves.
            let now = Instant::now();
            let delay = deadline.saturating_duration_since(now).as_millis() as u64;
            if delay > 0 {
                sleep_ms(delay).await;
            } else if now.saturating_duration_since(deadline) > Duration::from_millis(24) {
                deadline = now;
            }
        }
    }
    let &(last_x, last_y) = points.last().expect("points.len() >= 2");
    check_step(last_x, last_y)
}

#[cfg(windows)]
async fn move_then_press(
    move_pointer: impl FnOnce() -> Result<(), String>,
    verify_hit: impl std::future::Future<Output = Result<(), String>>,
    press: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    move_pointer()?;
    // Hover can replace a control without changing the HWND or cursor position.
    verify_hit.await?;
    press()
}

#[cfg(windows)]
async fn verified_presses<F: std::future::Future<Output = Result<(), String>>>(
    count: u8,
    progress: &AtomicU8,
    mut verify: impl FnMut() -> F,
    mut press: impl FnMut(&AtomicU8) -> Result<(), String>,
) -> Result<(), WinError> {
    let total = count.max(1);
    progress.store(0, Ordering::Release);
    for _ in 0..total {
        if let Err(reason) = verify().await.and_then(|()| press(progress)) {
            let sent = progress.load(Ordering::Acquire);
            return Err(if sent == 0 {
                WinError::Os(reason)
            } else {
                WinError::PartialGesture {
                    sent,
                    total,
                    reason,
                }
            });
        }
    }
    Ok(())
}

#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum SurfacePixelPolicy {
    /// Strict exact pixel match after movement (default for all static surfaces and containers).
    #[default]
    StrictExact,
    /// Verified lively/animated 3D game canvas (unapproved opaque surface with no discrete UIA
    /// controls): still enforces unoccluded HWND, unchanged UIA hit, and non-redacted live capture,
    /// while tolerating 3D animation and hover-glow/tooltip pixel deltas.
    LivelyGameCanvas,
}

#[cfg(windows)]
impl SurfacePixelPolicy {
    /// Hover settle delay (ms) after pointer movement before clicking.
    /// Strictly gated to `LivelyGameCanvas` (DirectX/Vulkan games like Path of Exile 2) so
    /// standard desktop/Chrome/Electron/Win32 UIA clicks execute with 0 ms hover settle.
    const fn hover_settle_ms(self) -> u64 {
        match self {
            Self::LivelyGameCanvas => CLICK_HOVER_SETTLE_MS,
            Self::StrictExact => 0,
        }
    }

    /// Synthetic button hold delay (ms) between mouse-down and mouse-up.
    /// Strictly gated to `LivelyGameCanvas` (DirectX/Vulkan games) so standard desktop/UIA
    /// clicks dispatch an atomic down+up pair with 0 ms synthetic hold.
    const fn hold_ms(self) -> u64 {
        match self {
            Self::LivelyGameCanvas => CLICK_HOLD_MS,
            Self::StrictExact => 0,
        }
    }
}

#[cfg(windows)]
struct PointerTarget<'a> {
    approved: Option<&'a UiElement>,
    hit: Vec<PointControl>,
    baseline: Option<PatchDigest>,
    surface_policy: SurfacePixelPolicy,
}

#[cfg(windows)]
#[derive(Debug, PartialEq, Eq, Clone)]
struct PointControl {
    runtime_id: Vec<i32>,
    role: UIA_CONTROLTYPE_ID,
    name: String,
    bounds: [i32; 4],
    focusable: bool,
    action_patterns: u8,
    container_patterns: u8,
}

#[cfg(windows)]
impl PointControl {
    fn read(
        uia: &windows::Win32::UI::Accessibility::IUIAutomation,
        el: &IUIAutomationElement,
    ) -> Result<Self, String> {
        use windows::Win32::UI::Accessibility::*;
        unsafe {
            if strict_ui_bool(uia, el, UIA_IsPasswordPropertyId)?
                || strict_ui_bool(uia, el, UIA_IsOffscreenPropertyId)?
                || !strict_ui_bool(uia, el, UIA_IsEnabledPropertyId)?
            {
                return Err("The pointer hit a protected, hidden or disabled control".into());
            }
            let role = el.CurrentControlType().map_err(uia_error)?;
            let rect = el.CurrentBoundingRectangle().map_err(uia_error)?;
            // A provider may expose a clickable image, group or text node.
            // Unknown pattern availability is not proof of passive content.
            // Some Win32 providers return NotSupported for availability flags
            // (e.g. Toggle on a push button). Ask for the actual pattern. Only
            // a successful null result proves absence. A provider error, stale
            // control or timeout is never evidence that a child is passive.
            let patterns = |ids: &[UIA_PATTERN_ID]| -> Result<u8, String> {
                let mut bits = 0;
                for (index, &pattern) in ids.iter().enumerate() {
                    match el.GetCurrentPattern(pattern) {
                        Ok(_) => bits |= 1 << index,
                        Err(e) if e.code().is_ok() => {}
                        Err(e) => return Err(uia_error(e)),
                    }
                }
                Ok(bits)
            };
            let action_patterns = patterns(&[
                UIA_InvokePatternId,
                UIA_TogglePatternId,
                UIA_SelectionItemPatternId,
                UIA_ValuePatternId,
                UIA_ExpandCollapsePatternId,
                UIA_RangeValuePatternId,
            ])?;
            let container_patterns = patterns(&[
                UIA_ScrollPatternId,
                UIA_DragPatternId,
                UIA_SelectionPatternId,
            ])?;
            Ok(Self {
                runtime_id: crate::uia_worker::runtime_id(el).unwrap_or_default(),
                role,
                name: el.CurrentName().map_err(uia_error)?.to_string(),
                bounds: [rect.left, rect.top, rect.right, rect.bottom],
                focusable: el
                    .CurrentIsKeyboardFocusable()
                    .map_err(uia_error)?
                    .as_bool(),
                action_patterns,
                container_patterns,
            })
        }
    }

    fn presentation(&self) -> bool {
        use windows::Win32::UI::Accessibility::*;
        !self.focusable
            && self.container_patterns == 0
            && self.action_patterns == 0
            && [
                UIA_TextControlTypeId,
                UIA_ImageControlTypeId,
                UIA_PaneControlTypeId,
                UIA_GroupControlTypeId,
            ]
            .contains(&self.role)
    }

    fn check_descendant(&self, approved: &UiElement) -> Result<(), String> {
        // The exact approved element was already checked with CompareElements.
        // Never walk past a nested action, even under a passive text leaf.
        if !self.presentation()
            || (self.name != approved.name && safety::is_irreversible_control(&self.name))
        {
            return Err("Another control is under the pointer.".into());
        }
        Ok(())
    }

    fn surface(&self) -> bool {
        use windows::Win32::UI::Accessibility::*;
        // Patterns on the container cannot identify an owner-drawn row.
        // Discrete children already terminate coordinate_hit_path.
        if [
            UIA_DocumentControlTypeId,
            UIA_ListControlTypeId,
            UIA_TreeControlTypeId,
            UIA_DataGridControlTypeId,
            UIA_TableControlTypeId,
        ]
        .contains(&self.role)
        {
            return true;
        }
        if self.role == UIA_ImageControlTypeId || self.role == UIA_TextControlTypeId {
            // A focusable image can be a canvas. Continue to its document
            // unless the leaf itself exposes a discrete action.
            return self.action_patterns == 0 && !self.presentation();
        }
        // A ValuePattern on a scrollable canvas still identifies the canvas.
        [
            UIA_CustomControlTypeId,
            UIA_WindowControlTypeId,
            UIA_PaneControlTypeId,
            UIA_GroupControlTypeId,
        ]
        .contains(&self.role)
            && (self.container_patterns != 0 || self.action_patterns == 0)
    }
}

/// Retain the actual leaf and its enclosing action. Walking to the window
/// root also prevents a different UIA tree from supplying a matching label.
#[cfg(windows)]
fn coordinate_hit_path(
    uia: &IUIAutomation,
    root: &IUIAutomationElement,
    x: i32,
    y: i32,
    guard: &dyn Fn() -> Result<(), String>,
) -> Result<Vec<PointControl>, String> {
    unsafe {
        let mut hit = match uia.ElementFromPoint(windows::Win32::Foundation::POINT { x, y }) {
            Ok(hit) => hit,
            // A successful null result is a surface without a UIA hit.
            // Provider failures and stale-element errors must stop the click.
            Err(e) if e.code().is_ok() => return Ok(Vec::new()),
            Err(e) => return Err(uia_error(e)),
        };
        let walker = uia.RawViewWalker().map_err(uia_error)?;
        let mut path = Vec::new();
        let mut found_action = false;
        for _ in 0..=crate::uia_worker::MAX_UIA_DEPTH {
            guard()?;
            if !found_action {
                let control = PointControl::read(uia, &hit)?;
                found_action = !control.presentation() && !control.surface();
                path.push(control);
            }
            if uia
                .CompareElements(root, &hit)
                .map_err(uia_error)?
                .as_bool()
            {
                guard()?;
                return Ok(path);
            }
            hit = walker.GetParentElement(&hit).map_err(uia_error)?;
        }
    }
    Err("Cannot bind the pointer to the target window".into())
}

#[cfg(windows)]
fn needs_patch(hit: &[PointControl], approved: Option<&UiElement>) -> Result<bool, String> {
    if let Some(el) = approved
        && !hit.iter().any(|c| {
            exact_control(
                el,
                &c.runtime_id,
                &c.name,
                crate::uia_worker::uia_control_type_name(c.role.0),
                c.bounds,
            )
        })
    {
        return Err("Approved control changed under the pointer".into());
    }
    let mut identified_action = false;
    for control in hit {
        if safety::is_irreversible_control(&control.name)
            && approved.is_none_or(|el| el.name != control.name)
        {
            return Err("Sensitive control under the pointer. Select it for approval.".into());
        }
        if !control.presentation() && !control.surface() {
            if control.runtime_id.is_empty() {
                return Err("Cannot identify the control under the pointer".into());
            }
            identified_action = true;
        }
    }
    // Once a discrete action control with a valid `runtime_id` is identified at the pointer,
    // `target.hit == after` verifies that exact control survived movement — avoid forcing
    // strict pixel equality just because an ancestor in Chrome/Electron is a Document/Pane
    // surface (otherwise CSS `:hover` highlights abort legitimate button clicks).
    Ok(!identified_action)
}

/// Returns `true` when `hit` represents a raw, opaque full-window canvas with no discrete UIA
/// controls, no document/list/table/tree/custom/group containers, and no action or container
/// patterns — typical of DirectX/Vulkan 3D game windows such as Path of Exile 2.
#[cfg(windows)]
fn is_opaque_game_hit_path(hit: &[PointControl]) -> bool {
    use windows::Win32::UI::Accessibility::{UIA_PaneControlTypeId, UIA_WindowControlTypeId};
    hit.len() <= 2
        && hit.iter().all(|control| {
            control.action_patterns == 0
                && control.container_patterns == 0
                && [UIA_WindowControlTypeId, UIA_PaneControlTypeId].contains(&control.role)
        })
}

#[cfg(windows)]
fn is_non_game_window_class(class_name: &str) -> bool {
    let lower = class_name.trim().to_ascii_lowercase();
    lower.is_empty()
        || lower.starts_with("chrome_widgetwin")
        || lower.starts_with("mozillawindowclass")
        || lower == "applicationframewindow"
        || lower == "cabinetwclass"
        || lower == "progman"
        || lower == "workerw"
        || lower == "shell_traywnd"
        || lower == "shell_secondarytraywnd"
        || lower == "static"
        || lower == "#32770"
}

#[cfg(windows)]
fn window_is_interactive_canvas(window: [i32; 4], monitor: [i32; 4]) -> bool {
    let mw = i64::from(monitor[2]) - i64::from(monitor[0]);
    let mh = i64::from(monitor[3]) - i64::from(monitor[1]);
    let ww = i64::from(window[2]) - i64::from(window[0]);
    let wh = i64::from(window[3]) - i64::from(window[1]);
    mw > 0 && mh > 0 && ww >= 320 && wh >= 240
}

#[cfg(windows)]
fn is_fullscreen_opaque_game_window(hwnd: isize) -> bool {
    use windows::Win32::Foundation::{HWND, RECT};
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
    };
    use windows::Win32::UI::WindowsAndMessaging::{GetClassNameW, GetWindowRect};

    let h = HWND(hwnd as _);
    unsafe {
        let mut class_buf = [0u16; 128];
        let class_len = GetClassNameW(h, &mut class_buf);
        if class_len <= 0 {
            return false;
        }
        let class_name = String::from_utf16_lossy(&class_buf[..class_len as usize]);
        if is_non_game_window_class(&class_name) {
            return false;
        }
        let mut wrect = RECT::default();
        if GetWindowRect(h, &mut wrect).is_err() {
            return false;
        }
        let hmon = MonitorFromWindow(h, MONITOR_DEFAULTTONEAREST);
        if hmon.is_invalid() {
            return false;
        }
        let mut info = MONITORINFO {
            cbSize: std::mem::size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        if !GetMonitorInfoW(hmon, &mut info).as_bool() {
            return false;
        }
        let mrect = info.rcMonitor;
        window_is_interactive_canvas(
            [wrect.left, wrect.top, wrect.right, wrect.bottom],
            [mrect.left, mrect.top, mrect.right, mrect.bottom],
        )
    }
}

#[cfg(windows)]
async fn bind_surface_patch_with<F: std::future::Future<Output = Result<PatchDigest, String>>>(
    hit: &[PointControl],
    approved: Option<&UiElement>,
    approval_baseline: Option<&PatchDigest>,
    first_patch: PatchDigest,
    is_fullscreen_game_window: bool,
    capture_probe: impl FnOnce(crate::capture::CaptureRect) -> F,
) -> Result<(PatchDigest, SurfacePixelPolicy), String> {
    if approval_baseline.is_some_and(|patch| patch.redacted) || first_patch.redacted {
        return Err("Screen changed or was masked before pointer movement".into());
    }
    if approved.is_some() || !is_opaque_game_hit_path(hit) {
        if approval_baseline.is_some_and(|base| base != &first_patch) {
            return Err("Screen changed or was masked before pointer movement".into());
        }
        return Ok((first_patch, SurfacePixelPolicy::StrictExact));
    }
    let probe = capture_probe(first_patch.rect).await?;
    if probe.redacted {
        return Err("Screen changed or was masked before pointer movement".into());
    }
    if probe != first_patch {
        // Confirmed continuously animating opaque surface (e.g., 3D DirectX/Vulkan game canvas)
        // on an unoccluded, unmasked HWND before pointer movement.
        return Ok((probe, SurfacePixelPolicy::LivelyGameCanvas));
    }
    if approval_baseline.is_some_and(|base| base != &first_patch) {
        // One-time pre-move screen change that stopped animating (e.g., popup or transition).
        return Err("Screen changed or was masked before pointer movement".into());
    }
    let policy = if is_fullscreen_game_window {
        SurfacePixelPolicy::LivelyGameCanvas
    } else {
        SurfacePixelPolicy::StrictExact
    };
    Ok((probe, policy))
}

#[cfg(windows)]
fn verify_coordinate_hit(
    target: &PointerTarget<'_>,
    after: &[PointControl],
    capture: impl FnOnce(&PatchDigest) -> Result<PatchDigest, String>,
) -> Result<(), String> {
    let check_pixels = needs_patch(after, target.approved)?;
    if target.hit != after {
        return Err("Control under the pointer changed after movement".into());
    }
    if check_pixels || target.baseline.is_some() {
        let base = target.baseline.as_ref().ok_or("Missing screen baseline")?;
        if base.redacted {
            return Err("Masked screen baseline".into());
        }
        let current = capture(base)?;
        if current.redacted {
            return Err("Screen changed or was masked after movement".into());
        }
        match target.surface_policy {
            SurfacePixelPolicy::StrictExact => {
                if current != *base {
                    return Err("Screen changed or was masked after movement".into());
                }
            }
            SurfacePixelPolicy::LivelyGameCanvas => {
                // Only valid for unapproved opaque game canvases without discrete/sensitive UIA
                // controls. Still requires a live, unmasked capture (`!current.redacted`),
                // matching capture bounds, unchanged UIA hit, and unoccluded HWND.
                if target.approved.is_some()
                    || !is_opaque_game_hit_path(after)
                    || current.rect != base.rect
                {
                    return Err("Screen changed or was masked after movement".into());
                }
            }
        }
    }
    Ok(())
}

#[cfg(windows)]
fn exact_control(
    approved: &UiElement,
    runtime_id: &[i32],
    name: &str,
    role: &str,
    bounds: [i32; 4],
) -> bool {
    let role = skyproto::uia_codec::UiaRole::from_role_str(role);
    !runtime_id.is_empty()
        && runtime_id == approved.runtime_id
        && approved.is_enabled
        && !approved.is_password
        && (!approved.name.trim().is_empty()
            || matches!(approved.control_type.as_str(), "Edit" | "Document"))
        && approved.name == name
        && approved.bounds[2] > approved.bounds[0]
        && approved.bounds[3] > approved.bounds[1]
        && role != skyproto::uia_codec::UiaRole::Other
        && skyproto::uia_codec::UiaRole::from_role_str(&approved.control_type) == role
        && bounds[2] > bounds[0]
        && bounds[3] > bounds[1]
        && approved
            .bounds
            .iter()
            .zip(bounds)
            .all(|(a, b)| a.abs_diff(b) <= 2)
}

#[cfg(windows)]
fn uia_error(e: windows::core::Error) -> String {
    format!("UIA control verification or dispatch failed: {e}")
}

#[cfg(windows)]
fn with_uia_root<T>(
    hwnd: isize,
    task: impl FnOnce(&IUIAutomation, &IUIAutomationElement) -> Result<T, String>,
) -> Result<T, String> {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
        CoUninitialize,
    };
    use windows::Win32::UI::Accessibility::CUIAutomation;
    struct Uninitialize;
    impl Drop for Uninitialize {
        fn drop(&mut self) {
            unsafe { CoUninitialize() }
        }
    }
    unsafe {
        CoInitializeEx(None, COINIT_MULTITHREADED)
            .ok()
            .map_err(uia_error)?;
        let _com = Uninitialize;
        let uia: IUIAutomation =
            CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).map_err(uia_error)?;
        let root = uia.ElementFromHandle(HWND(hwnd as _)).map_err(uia_error)?;
        task(&uia, &root)
    }
}

#[cfg(windows)]
#[path = "press_fence.rs"]
mod press_fence;
// A missing IsOffscreen property is common on document editors. A missing
// value is distinct from a provider error or an affirmative hidden result.
#[cfg(windows)]
fn editor_visibility(
    offscreen: Option<bool>,
    focus_only: bool,
    direct_hit: impl FnOnce() -> bool,
) -> bool {
    match offscreen {
        Some(hidden) => !hidden,
        None => focus_only && direct_hit(),
    }
}
#[cfg(windows)]
fn optional_ui_bool(
    uia: &windows::Win32::UI::Accessibility::IUIAutomation,
    el: &IUIAutomationElement,
    property: windows::Win32::UI::Accessibility::UIA_PROPERTY_ID,
) -> Result<Option<bool>, String> {
    let value = unsafe { el.GetCurrentPropertyValueEx(property, true) }.map_err(uia_error)?;
    if unsafe { uia.CheckNotSupported(&value) }
        .map_err(uia_error)?
        .as_bool()
    {
        return Ok(None);
    }
    if value.vt() != windows::Win32::System::Variant::VT_BOOL {
        return Err(format!("Invalid accessibility property {}", property.0));
    }
    bool::try_from(&value).map(Some).map_err(uia_error)
}

#[cfg(windows)]
fn focused_editor_at_point(
    hwnd: isize,
    uia: &windows::Win32::UI::Accessibility::IUIAutomation,
    el: &IUIAutomationElement,
    approved: &UiElement,
) -> bool {
    use windows::Win32::{Foundation::POINT, UI::WindowsAndMessaging::GetForegroundWindow};
    if validate_text_target(approved).is_err()
        || !matches!(approved.control_type.as_str(), "Edit" | "Document")
    {
        return false;
    }
    let (x, y) = approved.center();
    unsafe {
        if GetForegroundWindow().0 as isize != hwnd || root_window_at_point_raw(x, y) != Some(hwnd)
        {
            return false;
        }
        let Ok(hit) = uia.ElementFromPoint(POINT { x, y }) else {
            return false;
        };
        uia.CompareElements(el, &hit).is_ok_and(|v| v.as_bool())
            && crate::uia_worker::runtime_id(&hit).as_ref() == Some(&approved.runtime_id)
            && el.CurrentHasKeyboardFocus().is_ok_and(|v| v.as_bool())
    }
}

#[cfg(windows)]
fn strict_ui_bool(
    uia: &windows::Win32::UI::Accessibility::IUIAutomation,
    el: &IUIAutomationElement,
    property: windows::Win32::UI::Accessibility::UIA_PROPERTY_ID,
) -> Result<bool, String> {
    optional_ui_bool(uia, el, property)?
        .ok_or_else(|| format!("UIA property {} unavailable", property.0))
}
#[cfg(all(windows, test))]
fn dispatch_exact_control(
    hwnd: isize,
    approved: &UiElement,
    operation: ControlOperation,
    guard: impl Fn() -> Result<(), String>,
) -> Result<(), String> {
    let fence = press_fence::PressFence::new()?;
    dispatch_fenced(hwnd, approved, operation, guard, &fence.permit())
}
#[cfg(windows)]
fn dispatch_fenced(
    hwnd: isize,
    approved: &UiElement,
    operation: ControlOperation,
    guard: impl Fn() -> Result<(), String>,
    permit: &press_fence::InvokePermit,
) -> Result<(), String> {
    use windows::Win32::System::Variant::VARIANT;
    use windows::Win32::UI::Accessibility::{
        IUIAutomationInvokePattern, IUIAutomationValuePattern, TreeScope_Subtree,
        UIA_InvokePatternId, UIA_NamePropertyId, UIA_ValuePatternId,
    };
    use windows::Win32::UI::Accessibility::{
        UIA_IsEnabledPropertyId, UIA_IsOffscreenPropertyId, UIA_IsPasswordPropertyId,
    };
    use windows::core::BSTR;
    let error = uia_error;
    guard()?;
    with_uia_root(hwnd, |uia, root| unsafe {
        let condition = uia
            .CreatePropertyCondition(
                UIA_NamePropertyId,
                &VARIANT::from(BSTR::from(&approved.name)),
            )
            .map_err(error)?;
        let matches = root.FindAll(TreeScope_Subtree, &condition).map_err(error)?;
        let focus_only = matches!(&operation, ControlOperation::VerifyFocus);
        let verify = |el: &IUIAutomationElement| -> Result<bool, String> {
            let name = el.CurrentName().map_err(error)?.to_string();
            let role =
                crate::uia_worker::uia_control_type_name(el.CurrentControlType().map_err(error)?.0);
            let rect = el.CurrentBoundingRectangle().map_err(error)?;
            Ok(exact_control(
                approved,
                &crate::uia_worker::runtime_id(el).unwrap_or_default(),
                &name,
                role,
                [rect.left, rect.top, rect.right, rect.bottom],
            ) && strict_ui_bool(uia, el, UIA_IsEnabledPropertyId)?
                && !strict_ui_bool(uia, el, UIA_IsPasswordPropertyId)?
                && editor_visibility(
                    optional_ui_bool(uia, el, UIA_IsOffscreenPropertyId)?,
                    focus_only,
                    || focused_editor_at_point(hwnd, uia, el, approved),
                )
                && crate::uia_worker::matches_live_state(el, approved))
        };
        let mut selected = None;
        for index in 0..matches.Length().map_err(error)? {
            guard()?;
            let candidate = matches.GetElement(index).map_err(error)?;
            if verify(&candidate)? && selected.replace(candidate).is_some() {
                return Err("Ambiguous approved control".into());
            }
        }
        let el = selected.ok_or("Approved control disappeared or changed")?;
        let recheck = || {
            if !verify(&el)? {
                return Err("Approved control changed before dispatch".into());
            }
            guard()
        };
        match operation {
            ControlOperation::SetValue(value) => {
                let pattern: IUIAutomationValuePattern =
                    el.GetCurrentPatternAs(UIA_ValuePatternId).map_err(error)?;
                let value = BSTR::from(value.as_str());
                recheck()?;
                permit.claim()?;
                pattern.SetValue(&value).map_err(error)
            }
            ControlOperation::Invoke => {
                let pattern: IUIAutomationInvokePattern =
                    el.GetCurrentPatternAs(UIA_InvokePatternId).map_err(error)?;
                recheck()?;
                permit.claim()?;
                pattern.Invoke().map_err(error)
            }
            ControlOperation::VerifyFocus => {
                let focus = uia.GetFocusedElement().map_err(error)?;
                if !uia.CompareElements(&el, &focus).map_err(error)?.as_bool()
                    || !el.CurrentHasKeyboardFocus().map_err(error)?.as_bool()
                {
                    return Err("Approved control did not receive focus".into());
                }
                recheck()
            }
            ControlOperation::VerifyPoint(x, y) => {
                let mut hit = uia
                    .ElementFromPoint(windows::Win32::Foundation::POINT { x, y })
                    .map_err(error)?;
                let walker = uia.RawViewWalker().map_err(error)?;
                // UIA may return the text child of the button. The approved
                // control must be that hit or one of its actual ancestors.
                for _ in 0..=crate::uia_worker::MAX_UIA_DEPTH {
                    if uia.CompareElements(&el, &hit).map_err(error)?.as_bool() {
                        if crate::uia_worker::runtime_id(&hit).as_ref()
                            != Some(&approved.runtime_id)
                        {
                            return Err(
                                "Approved control identity changed under the pointer".into()
                            );
                        }
                        return recheck();
                    }
                    if uia.CompareElements(root, &hit).map_err(error)?.as_bool() {
                        break;
                    }
                    guard()?;
                    PointControl::read(uia, &hit)?.check_descendant(approved)?;
                    hit = walker.GetParentElement(&hit).map_err(error)?;
                }
                Err("Approved control is obscured or changed".into())
            }
        }
    })
}

#[cfg(windows)]
use windows::Win32::UI::Input::KeyboardAndMouse::{INPUT, MOUSE_EVENT_FLAGS};

#[cfg(windows)]
pub(crate) fn mouse_event(flags: MOUSE_EVENT_FLAGS, data: u32) -> INPUT {
    use windows::Win32::UI::Input::KeyboardAndMouse::{INPUT_0, INPUT_MOUSE, MOUSEINPUT};
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dwFlags: flags,
                mouseData: data,
                dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                ..Default::default()
            },
        },
    }
}

#[cfg(windows)]
pub(crate) fn absolute_move(x: i32, y: i32) -> INPUT {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_MOVE, MOUSEEVENTF_VIRTUALDESK,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
        SM_YVIRTUALSCREEN,
    };
    // Win32 maps 65536 bins to the desktop. Aim at the centre of each pixel.
    let bin = |v: i32, start: i32, size: i32| {
        (((i64::from(v) - i64::from(start)) * 65536 + 32768) / i64::from(size.max(1)))
            .clamp(0, 65535) as i32
    };
    let mut input = mouse_event(
        MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        0,
    );
    unsafe {
        input.Anonymous.mi.dx = bin(
            x,
            GetSystemMetrics(SM_XVIRTUALSCREEN),
            GetSystemMetrics(SM_CXVIRTUALSCREEN),
        );
        input.Anonymous.mi.dy = bin(
            y,
            GetSystemMetrics(SM_YVIRTUALSCREEN),
            GetSystemMetrics(SM_CYVIRTUALSCREEN),
        );
    }
    input
}

#[cfg(windows)]
fn send_exact(inputs: &[INPUT]) -> Result<(), String> {
    send_with_cleanup(inputs, crate::hooks::send_inputs)
}

#[cfg(windows)]
fn mouse_button_flags(button: MouseButton) -> (MOUSE_EVENT_FLAGS, MOUSE_EVENT_FLAGS) {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP,
        MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP,
    };
    match button {
        MouseButton::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        MouseButton::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
        MouseButton::Middle => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
    }
}

/// Account for a tagged click at the synchronous sender boundary. A short
/// write followed by successful emergency mouse-up also completes a pair.
#[cfg(windows)]
pub fn send_click_with(
    button: MouseButton,
    receipt: &AtomicU8,
    mut send: impl FnMut(&[INPUT]) -> usize,
) -> Result<(), String> {
    let (down, up) = mouse_button_flags(button);
    let click = [mouse_event(down, 0), mouse_event(up, 0)];
    let mut inserted = 0;
    send_with_cleanup(&click, |events| {
        let n = send(events);
        inserted += n;
        if inserted == click.len() {
            // Publish before unclip, cancellation checks or another await.
            receipt.fetch_add(1, Ordering::Release);
        }
        n
    })
}

/// Dispatches a mouse click as separate button-down and button-up events separated by `hold`
/// so DirectX/Vulkan games that poll mouse state per frame reliably register the click.
///
/// Guarantees button-up cleanup (with retry and panic-drop safety) whenever button-down was
/// accepted, even if `hold` aborts early. Publishes `receipt` once both edges succeed.
#[cfg(windows)]
pub fn send_held_click_with(
    button: MouseButton,
    receipt: &AtomicU8,
    mut send: impl FnMut(&[INPUT]) -> usize,
    hold: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    struct ReleaseOnDrop<'a, F: FnMut(&[INPUT]) -> usize> {
        send: &'a mut F,
        up: INPUT,
        receipt: &'a AtomicU8,
        armed: bool,
    }
    impl<F: FnMut(&[INPUT]) -> usize> Drop for ReleaseOnDrop<'_, F> {
        fn drop(&mut self) {
            if self.armed {
                let one = std::slice::from_ref(&self.up);
                if (self.send)(one) == 1 || (self.send)(one) == 1 {
                    self.receipt.fetch_add(1, Ordering::Release);
                }
            }
        }
    }

    let (down, up) = mouse_button_flags(button);
    let down_event = [mouse_event(down, 0)];
    let sent_down = send(&down_event);
    if sent_down != 1 {
        return Err(format!(
            "SendInput inserted {sent_down}/1 mouse-down events"
        ));
    }
    let mut release_guard = ReleaseOnDrop {
        send: &mut send,
        up: mouse_event(up, 0),
        receipt,
        armed: true,
    };
    let hold_result = hold();
    release_guard.armed = false;
    let up_event = [release_guard.up];
    let released = (release_guard.send)(&up_event) == 1 || (release_guard.send)(&up_event) == 1;
    if released {
        receipt.fetch_add(1, Ordering::Release);
        hold_result
    } else {
        match hold_result {
            Ok(()) => {
                Err("SendInput inserted 0/1 mouse-up events; emergency release also blocked".into())
            }
            Err(reason) => Err(format!("{reason}; emergency release also blocked")),
        }
    }
}

/// Dispatches a click using the timing policy required by `policy`:
/// - `LivelyGameCanvas`: separate down/up edges held for `CLICK_HOLD_MS` (20 ms) so frame-polled
///   DirectX/Vulkan games reliably observe the pressed state.
/// - `StrictExact`: immediate atomic down+up click with 0 ms synthetic hold for desktop/UIA targets.
#[cfg(windows)]
fn dispatch_click_for_policy_with(
    policy: SurfacePixelPolicy,
    button: MouseButton,
    receipt: &AtomicU8,
    send: impl FnMut(&[INPUT]) -> usize,
    sleep_hold: impl FnOnce(u64) -> Result<(), String>,
) -> Result<(), String> {
    let hold_ms = policy.hold_ms();
    if hold_ms > 0 {
        send_held_click_with(button, receipt, send, || sleep_hold(hold_ms))
    } else {
        send_click_with(button, receipt, send)
    }
}

/// All synchronous sequences here are paired in stack order (chords, Unicode
/// packets and clicks). Derive releases from the accepted prefix only. A held
/// drag spanning multiple calls has its own drop guard.
#[cfg(windows)]
fn send_with_cleanup(
    inputs: &[INPUT],
    mut send: impl FnMut(&[INPUT]) -> usize,
) -> Result<(), String> {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        INPUT_KEYBOARD, INPUT_MOUSE, KEYEVENTF_KEYUP, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
        MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP,
    };
    if inputs.is_empty() {
        return Err("No input events to send".into());
    }
    let sent = send(inputs);
    if sent == inputs.len() {
        return Ok(());
    }
    let mut held = Vec::new();
    for event in inputs.iter().take(sent) {
        // SAFETY: generated input variants always agree with their type tag.
        unsafe {
            if event.r#type == INPUT_KEYBOARD {
                if event.Anonymous.ki.dwFlags.contains(KEYEVENTF_KEYUP) {
                    held.pop();
                } else {
                    let mut release = *event;
                    release.Anonymous.ki.dwFlags |= KEYEVENTF_KEYUP;
                    held.push(release);
                }
            } else if event.r#type == INPUT_MOUSE {
                let flags = event.Anonymous.mi.dwFlags;
                for (down, up) in [
                    (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
                    (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
                    (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
                ] {
                    if flags.contains(down) {
                        held.push(mouse_event(up, 0));
                    }
                    if flags.contains(up) {
                        held.pop();
                    }
                }
            }
        }
    }
    let mut failed = false;
    for release in held.iter().rev() {
        let one = std::slice::from_ref(release);
        if send(one) != 1 && send(one) != 1 {
            failed = true;
        }
    }
    let suffix = if failed {
        "; emergency release also blocked"
    } else {
        ""
    };
    Err(format!(
        "SendInput inserted {sent}/{} events{suffix}",
        inputs.len()
    ))
}

#[cfg(windows)]
struct PointerGuard<'a> {
    safety: &'a SafetyHookState,
    takeover_generation: u64,
    saved: (i32, i32),
    clip: Option<windows::Win32::Foundation::RECT>,
    drag_turn: Option<u64>,
    restore: bool,
}

#[cfg(windows)]
impl<'a> PointerGuard<'a> {
    fn save(injector: &'a WinInputInjector) -> Result<Self, String> {
        let safety = &injector.safety;
        let takeover_generation = safety.takeover_generation();
        injector.ensure_safe()?;
        Ok(Self {
            safety,
            takeover_generation,
            saved: crate::hooks::current_cursor_pos().ok_or("Cannot save cursor position")?,
            clip: None,
            drag_turn: None,
            restore: true,
        })
    }
    fn begin_drag(&mut self, turn: u64, x: i32, y: i32) {
        // An unverified saved cursor position must never become a fallback
        // drop target, including when Tokio drops this task at an await.
        self.restore = false;
        self.drag_turn = Some(turn);
        // Transfer any acquired clip to the same single owner as button-up.
        // An ordinary drag never clips, so it must leave ClipCursor alone.
        let clipped = self.clip.take().is_some();
        self.safety.record_drag_origin(1, x, y, turn, clipped);
    }

    fn begin_freehand_drag(&mut self, turn: u64, x: i32, y: i32) {
        self.restore = false;
        self.drag_turn = Some(turn);
        let clipped = self.clip.take().is_some();
        self.safety
            .record_freehand_drag_origin(1, x, y, turn, clipped);
    }

    async fn finish_drag(
        &mut self,
        verify_source: impl Future<Output = Result<(), String>>,
        move_and_verify_drop: impl Future<Output = Result<(), String>>,
        verify_rollback: impl Future<Output = Result<(), String>>,
        rollback: impl FnOnce() -> Result<(), String>,
        mut send: impl FnMut(&[INPUT]) -> usize,
        unclip: impl FnOnce() -> bool,
    ) -> Result<(), String> {
        use windows::Win32::UI::Input::KeyboardAndMouse::MOUSEEVENTF_LEFTUP;
        let turn = self.drag_turn.ok_or("No active drag")?;
        let owned = || {
            self.safety.may_restore_pointer(self.takeover_generation)
                && self.safety.turn_cancel_gen() == turn
                && !self.safety.is_aborted()
        };
        let verified = async {
            // Mouse-down can change selection or replace the source.
            verify_source.await?;
            if !owned() {
                return Err("Drag cancelled".into());
            }
            move_and_verify_drop.await
        }
        .await;
        // No await between claiming the release and dispatching it. An
        // emergency stop that already took the record owns all cleanup.
        let drag = self
            .safety
            .take_drag(turn)
            .ok_or("Drag already cancelled")?;
        self.drag_turn = None;
        let reason = match verified {
            Err(e) => e,
            Ok(()) if !owned() => "Drag cancelled".into(),
            Ok(()) if send(&[mouse_event(MOUSEEVENTF_LEFTUP, 0)]) == 1 => {
                if drag.clipped && !unclip() {
                    return Err("Cannot release cursor clip after drop".into());
                }
                return Ok(());
            }
            Ok(()) => "Windows refused the drop".into(),
        };
        // Cancel first, even when UIA is hung. Rollback is cursor-only and
        // requires a fresh source hit and ownership on both sides of the wait.
        if !SafetyHookState::release_inputs(&[], Some(&drag), send, unclip) {
            return Err(format!(
                "{reason}. Windows blocked drag cleanup. Check the pointer."
            ));
        }
        if owned() && verify_rollback.await.is_ok() && owned() {
            rollback()?;
        }
        Err(reason)
    }

    fn clip(&mut self, x: i32, y: i32) -> Result<(), String> {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::UI::WindowsAndMessaging::{ClipCursor, GetClipCursor};
        let mut old = RECT::default();
        let clip = RECT {
            left: x,
            top: y,
            right: x.saturating_add(1),
            bottom: y.saturating_add(1),
        };
        unsafe { GetClipCursor(&mut old) }.map_err(|e| e.to_string())?;
        if !self.safety.may_restore_pointer(self.takeover_generation) {
            return Err("Physical user takeover".into());
        }
        unsafe { ClipCursor(Some(&clip)) }.map_err(|e| e.to_string())?;
        self.clip = Some(old);
        Ok(())
    }

    fn release_clip(clip: Option<windows::Win32::Foundation::RECT>) -> Result<(), String> {
        use windows::Win32::UI::WindowsAndMessaging::ClipCursor;
        unsafe { ClipCursor(clip.as_ref().map(std::ptr::from_ref)).or_else(|_| ClipCursor(None)) }
            .map_err(|e| format!("Cannot release cursor clip: {e}"))
    }

    fn unclip(&mut self) -> Result<(), String> {
        if let Some(clip) = self.clip {
            Self::release_clip(
                self.safety
                    .may_restore_pointer(self.takeover_generation)
                    .then_some(clip),
            )?;
            self.clip = None;
        }
        Ok(())
    }

    fn cleanup(
        &mut self,
        release: impl FnOnce(u64),
        unclip: impl FnOnce(Option<windows::Win32::Foundation::RECT>),
        restore: impl FnOnce((i32, i32)),
    ) {
        if let Some(turn) = self.drag_turn.take() {
            release(turn);
        }
        if let Some(clip) = self.clip.take() {
            unclip(
                self.safety
                    .may_restore_pointer(self.takeover_generation)
                    .then_some(clip),
            );
        }
        if std::mem::take(&mut self.restore)
            && self.safety.may_restore_pointer(self.takeover_generation)
        {
            restore(self.saved);
        }
    }
}

#[cfg(windows)]
impl Drop for PointerGuard<'_> {
    fn drop(&mut self) {
        use windows::Win32::UI::WindowsAndMessaging::SetCursorPos;
        let safety = self.safety;
        let generation = self.takeover_generation;
        self.cleanup(
            |turn| safety.cancel_drag(turn),
            |clip| {
                if let Err(e) = Self::release_clip(clip) {
                    tracing::error!("{e}");
                }
            },
            |(x, y)| {
                if send_exact(&[absolute_move(x, y)]).is_err()
                    && safety.may_restore_pointer(generation)
                {
                    let _ = unsafe { SetCursorPos(x, y) };
                }
            },
        );
    }
}

#[cfg(windows)]
fn focused_hwnd(hwnd: isize) -> Result<isize, String> {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::{
        GA_ROOT, GUITHREADINFO, GetAncestor, GetGUIThreadInfo, GetWindowThreadProcessId,
    };
    let mut info = GUITHREADINFO {
        cbSize: size_of::<GUITHREADINFO>() as u32,
        ..Default::default()
    };
    let target = HWND(hwnd as _);
    unsafe {
        let tid = GetWindowThreadProcessId(target, None);
        if tid == 0
            || GetGUIThreadInfo(tid, &mut info).is_err()
            || info.hwndFocus.is_invalid()
            || GetAncestor(info.hwndFocus, GA_ROOT) != target
        {
            return Err("Cannot verify focused control in target window".into());
        }
    }
    Ok(info.hwndFocus.0 as isize)
}

/// Resolves a `1`-based UI element ID against an active [`UiElement`] slice.
pub fn resolve_element_by_id(ui_elements: &[UiElement], id: usize) -> Result<&UiElement, String> {
    skystrike_core::numbers::resolve_numbered_target(id, ui_elements)
        .ok_or_else(|| format!("UI element #{id} unavailable or unsafe"))
}

/// Resolves a UI element by exact or case-insensitive substring match.
pub fn resolve_element_by_name<'a>(
    ui_elements: &'a [UiElement],
    name: &str,
) -> Result<&'a UiElement, String> {
    let needle = name.trim();
    if needle.is_empty() {
        return Err("InvokeElement target name is empty".to_string());
    }
    let lower = needle.to_ascii_lowercase();
    let candidates = ui_elements
        .iter()
        .filter(|el| el.is_enabled && !el.is_password);
    let exact = candidates
        .clone()
        .any(|el| el.name.eq_ignore_ascii_case(needle));
    let mut matches = candidates.filter(|el| {
        if exact {
            el.name.eq_ignore_ascii_case(needle)
        } else {
            el.name.to_ascii_lowercase().contains(&lower)
        }
    });
    let el = matches
        .next()
        .ok_or_else(|| format!("UI element matching '{needle}' not found"))?;
    if matches.next().is_some() || el.bounds[2] <= el.bounds[0] || el.bounds[3] <= el.bounds[1] {
        return Err("Ambiguous or invalid UI element".into());
    }
    Ok(el)
}

/// Validates and rejects dangerous shell metacharacters in `LaunchApp` targets.
pub fn validate_launch_target(target: &str) -> Result<String, String> {
    let trimmed = target.trim().trim_matches('"');
    if trimmed.is_empty() {
        return Err("LaunchApp target is empty".to_string());
    }
    const FORBIDDEN: &[char] = &['&', '|', ';', '<', '>', '`', '$', '\r', '\n'];
    if trimmed.chars().any(|c| FORBIDDEN.contains(&c)) {
        return Err(format!(
            "LaunchApp rejected target containing shell metacharacters: {trimmed}"
        ));
    }
    Ok(trimmed.to_string())
}

fn open_safe_url(url: &str) -> Result<(), String> {
    safety::validate_open_url(url)?;
    #[cfg(windows)]
    {
        use windows::Win32::UI::Shell::ShellExecuteW;
        use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
        use windows::core::{HSTRING, w};

        let hurl = HSTRING::from(url);
        let hinst = unsafe { ShellExecuteW(None, w!("open"), &hurl, None, None, SW_SHOWNORMAL) };
        if (hinst.0 as isize) <= 32 {
            return Err(format!("ShellExecuteW open URL failed ({:?})", hinst.0));
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        Err("OpenUrl requires Windows".into())
    }
}

/// Evidence collected at the shell boundary. An existing process can redirect a
/// shell activation to another window, so a title change alone never suffices.
#[derive(Debug)]
pub struct LaunchReceipt {
    before: Vec<(isize, u32)>,
    started_100ns: u64,
    spawned_pid: Option<u32>,
    #[cfg_attr(not(windows), allow(dead_code))]
    resolved_exe_stem: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum LaunchResolution {
    Pending,
    Verified(WindowIdentity),
    UnprovenHandleless,
    Ambiguous(String),
}

impl LaunchReceipt {
    /// Trusted executable selected by the launch index for this receipt.
    pub fn resolved_exe_stem(&self) -> Option<&str> {
        self.resolved_exe_stem.as_deref()
    }

    fn is_new(&self, target: WindowIdentity) -> bool {
        target.hwnd != 0
            && target.pid != 0
            && target.creation_time_100ns >= self.started_100ns
            && self.spawned_pid.is_none_or(|pid| pid == target.pid)
            && !self
                .before
                .iter()
                .any(|&(h, p)| h == target.hwnd || p == target.pid)
    }

    fn resolve_candidates(
        &self,
        windows: impl IntoIterator<Item = WindowIdentity>,
    ) -> LaunchResolution {
        let mut eligible = windows.into_iter().filter(|&w| self.is_new(w));
        match (eligible.next(), eligible.next()) {
            (None, _) => LaunchResolution::Pending,
            // A new matching executable alone cannot prove shell provenance.
            (Some(window), None) if self.spawned_pid == Some(window.pid) => {
                LaunchResolution::Verified(window)
            }
            (Some(_), None) => LaunchResolution::UnprovenHandleless,
            (Some(_), Some(_)) => LaunchResolution::Ambiguous(
                "Multiple windows matched the launch. Remaining commands cancelled.".into(),
            ),
        }
    }

    #[cfg(any(windows, test))]
    fn process_matches_target(&self, process_name: &str, app: &str) -> bool {
        use std::path::Path;
        let Some(proc_stem) = Path::new(process_name).file_stem() else {
            return false;
        };
        let app_stem = Path::new(app.trim().trim_matches('"').trim_end_matches(':')).file_stem();
        app_stem.is_some_and(|stem| proc_stem.eq_ignore_ascii_case(stem))
            || self
                .resolved_exe_stem
                .as_deref()
                .is_some_and(|stem| proc_stem.eq_ignore_ascii_case(stem))
    }

    // Count candidates even while an unrelated window still has focus.
    pub fn resolve(&self, app: &str) -> LaunchResolution {
        // No amount of polling can recover provenance for a handleless launch.
        if self.spawned_pid.is_none() {
            return LaunchResolution::UnprovenHandleless;
        }
        #[cfg(windows)]
        {
            use std::path::Path;
            let app_stem = Path::new(app.trim().trim_matches('"')).file_stem();
            if app_stem.is_none() && self.resolved_exe_stem.is_none() {
                return LaunchResolution::Pending;
            }
            let Ok(windows) = top_level_windows() else {
                return LaunchResolution::Pending;
            };
            self.resolve_candidates(windows.into_iter().filter_map(|(hwnd, pid)| {
                use windows::Win32::{Foundation::HWND, UI::WindowsAndMessaging::IsWindowVisible};
                if self.spawned_pid.is_some_and(|expected| pid != expected)
                    || !unsafe { IsWindowVisible(HWND(hwnd as _)) }.as_bool()
                {
                    return None;
                }
                let w = crate::uia_worker::window_identity(hwnd)?;
                (w.pid == pid && self.process_matches_target(&w.process_name, app))
                    .then_some(w.identity())
            }))
        }
        #[cfg(not(windows))]
        {
            let _ = app;
            self.resolve_candidates([])
        }
    }
}

#[cfg(windows)]
pub(crate) fn top_level_windows() -> Result<Vec<(isize, u32)>, String> {
    use windows::{
        Win32::{
            Foundation::{HWND, LPARAM},
            UI::WindowsAndMessaging::{EnumWindows, GetWindowThreadProcessId},
        },
        core::BOOL,
    };
    unsafe extern "system" fn collect(hwnd: HWND, data: LPARAM) -> BOOL {
        unsafe {
            let mut pid = 0;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            (*(data.0 as *mut Vec<(isize, u32)>)).push((hwnd.0 as isize, pid));
        }
        BOOL(1)
    }
    let mut windows = Vec::new();
    unsafe { EnumWindows(Some(collect), LPARAM((&raw mut windows) as isize)) }
        .map_err(|e| e.to_string())?;
    Ok(windows)
}

// The search index may suggest approximate matches for launching. Only a
// matching catalog name can supply an alternate executable for later input.
#[cfg(any(windows, test))]
fn verified_launch_stem(query: &str, app: &crate::app_index::ResolvedLaunch) -> Option<String> {
    let name = query.trim().trim_end_matches(':');
    let stem = app.exe_stem.as_deref()?.trim();
    (!stem.is_empty()
        && !name.is_empty()
        && (app.display_name.trim().eq_ignore_ascii_case(name) || stem.eq_ignore_ascii_case(name)))
    .then(|| stem.to_owned())
}

// Prefer an exact installed-app match for common protocol shortcuts. A fuzzy
// near-match must never redirect a protocol to another application.
#[cfg(any(windows, test))]
fn installed_alias(
    clean: &str,
    lookup: impl FnOnce(&str) -> Option<crate::app_index::ResolvedLaunch>,
) -> Option<crate::app_index::ResolvedLaunch> {
    let name = match clean {
        "discord:" => "discord",
        "spotify:" => "spotify",
        "steam:" => "steam",
        _ => return None,
    };
    lookup(name).filter(|r| {
        r.display_name.eq_ignore_ascii_case(name)
            || r.exe_stem
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case(name))
    })
}
impl WinInputInjector {
    pub fn launch(&self, target: &str) -> Result<LaunchReceipt, String> {
        let clean = validate_launch_target(target)?;
        if self.private_window.is_some() {
            return Err("Launch unavailable for private targets".into());
        }
        #[cfg(windows)]
        {
            use std::path::Path;
            use windows::Win32::{
                Foundation::CloseHandle,
                System::Threading::GetProcessId,
                UI::{
                    Shell::{
                        SEE_MASK_FLAG_NO_UI, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW,
                        ShellExecuteExW,
                    },
                    WindowsAndMessaging::SW_SHOWNORMAL,
                },
            };
            use windows::core::{HSTRING, PCWSTR, w};

            let resolved = if !Path::new(&clean).is_file() && !clean.contains(':') {
                crate::app_index::resolve_launch_target(&clean)
            } else {
                installed_alias(&clean, crate::app_index::resolve_launch_target)
            };
            let effective_target = resolved
                .as_ref()
                .map(|r| r.launch_target.as_str())
                .unwrap_or(clean.as_str());
            let resolved_exe_stem = resolved
                .as_ref()
                .and_then(|r| verified_launch_stem(&clean, r));

            let file = HSTRING::from(effective_target);
            let mut info = SHELLEXECUTEINFOW {
                cbSize: std::mem::size_of::<SHELLEXECUTEINFOW>() as u32,
                fMask: SEE_MASK_NOCLOSEPROCESS | SEE_MASK_FLAG_NO_UI,
                lpVerb: w!("open"),
                lpFile: PCWSTR(file.as_ptr()),
                nShow: SW_SHOWNORMAL.0,
                ..Default::default()
            };
            let before = top_level_windows()?;
            self.ensure_safe()?;
            // FILETIME is in 100 ns units from 1601-01-01 UTC.
            let started_100ns = 116_444_736_000_000_000
                + (std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_err(|e| e.to_string())?
                    .as_nanos()
                    / 100) as u64;
            unsafe { ShellExecuteExW(&mut info) }.map_err(|e| {
                if let Some(ref res) = resolved {
                    format!(
                        "Could not launch '{}' (resolved to '{}'): {e}",
                        clean, res.display_name
                    )
                } else {
                    format!("Could not find or launch application '{clean}': {e}")
                }
            })?;
            let spawned_pid = if info.hProcess.is_invalid() {
                None
            } else {
                let pid = unsafe { GetProcessId(info.hProcess) };
                unsafe {
                    let _ = CloseHandle(info.hProcess);
                }
                if pid == 0 {
                    return Err("Cannot identify the launched process".into());
                }
                Some(pid)
            };
            self.ensure_safe()?;
            Ok(LaunchReceipt {
                before,
                started_100ns,
                spawned_pid,
                resolved_exe_stem,
            })
        }
        #[cfg(not(windows))]
        {
            Err(format!("LaunchApp('{clean}') requires Windows"))
        }
    }
}

#[cfg(windows)]
fn is_window_cloaked(hwnd: windows::Win32::Foundation::HWND) -> bool {
    use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute};
    let mut cloaked: u32 = 0;
    let hr = unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_CLOAKED,
            std::ptr::from_mut(&mut cloaked).cast(),
            std::mem::size_of::<u32>() as u32,
        )
    };
    hr.is_ok() && cloaked != 0
}

/// Return only real application windows, including minimized ones. Resolve process
/// identity before using any caption. A page can include "Chrome" in its title.
#[cfg(windows)]
pub fn browser_windows() -> Result<Vec<(BoundPrivateWindow, String)>, String> {
    use windows::Win32::UI::WindowsAndMessaging::GetClassNameW;
    let mut result = Vec::new();
    for (hwnd, title, _) in visible_candidates(None)? {
        let mut buf = [0u16; 128];
        let n = unsafe { GetClassNameW(hwnd, &mut buf) };
        if n <= 0
            || !matches!(
                String::from_utf16_lossy(&buf[..n as usize]).as_str(),
                "Chrome_WidgetWin_1" | "MozillaWindowClass"
            )
        {
            continue;
        }
        if let Some(w) = crate::uia_worker::window_identity(hwnd.0 as isize)
            && skystrike_core::instant::is_browser_app(&w.process_name)
            && !title.trim().is_empty()
        {
            result.push((w, title));
        }
    }
    Ok(result)
}

/// Return just the registered browser name. Never execute a registry command line.
#[cfg(windows)]
pub fn default_browser_name() -> Option<String> {
    use windows::{
        Win32::UI::Shell::{ASSOCF_IS_PROTOCOL, ASSOCSTR_EXECUTABLE, AssocQueryStringW},
        core::{PWSTR, w},
    };
    let mut buf = [0u16; 2048];
    let mut len = buf.len() as u32;
    unsafe {
        AssocQueryStringW(
            ASSOCF_IS_PROTOCOL,
            ASSOCSTR_EXECUTABLE,
            w!("https"),
            None,
            Some(PWSTR(buf.as_mut_ptr())),
            &mut len,
        )
    }
    .ok()
    .ok()?;
    let path = String::from_utf16(buf.get(..len.checked_sub(1)? as usize)?).ok()?;
    let stem = std::path::Path::new(&path).file_stem()?.to_str()?;
    skystrike_core::instant::is_browser_app(stem).then(|| stem.to_ascii_lowercase())
}

#[cfg(windows)]
type VisibleCandidates = Vec<(windows::Win32::Foundation::HWND, String, bool)>;

#[cfg(windows)]
fn find_visible_hwnds_by_title(title_needle: &str) -> Result<VisibleCandidates, String> {
    if title_needle.trim().is_empty() {
        return Err("Empty window title".into());
    }
    visible_candidates(Some(title_needle.trim()))
}

#[cfg(windows)]
fn visible_candidates(title: Option<&str>) -> Result<VisibleCandidates, String> {
    use windows::Win32::Foundation::{HWND, LPARAM, RECT};
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GWL_EXSTYLE, GetWindowLongPtrW, GetWindowRect, GetWindowThreadProcessId,
        IsIconic, IsWindowVisible, WS_EX_TOOLWINDOW,
    };
    use windows::core::BOOL;

    struct Search {
        needle_lower: String,
        own_pid: u32,
        found: Vec<(HWND, String, bool)>,
    }

    unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let st = unsafe { &mut *(lparam.0 as *mut Search) };
        unsafe {
            if !IsWindowVisible(hwnd).as_bool() || is_window_cloaked(hwnd) {
                return BOOL(1);
            }
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            if pid == 0 || pid == st.own_pid {
                return BOOL(1);
            }
            let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE) as u32;
            if (ex_style & WS_EX_TOOLWINDOW.0) != 0 {
                return BOOL(1);
            }
            let iconic = IsIconic(hwnd).as_bool();
            if !iconic {
                let mut rect = RECT::default();
                if GetWindowRect(hwnd, &mut rect).is_err()
                    || rect.right <= rect.left
                    || rect.bottom <= rect.top
                {
                    return BOOL(1);
                }
            }
            if let Some(title) = window_title_for_hwnd(hwnd.0 as isize)
                && title.to_ascii_lowercase().contains(&st.needle_lower)
            {
                st.found.push((hwnd, title, iconic));
            }
        }
        BOOL(1)
    }

    let mut state = Search {
        needle_lower: title.unwrap_or_default().to_ascii_lowercase(),
        own_pid: std::process::id(),
        found: Vec::new(),
    };
    unsafe {
        EnumWindows(
            Some(enum_proc),
            LPARAM(std::ptr::from_mut(&mut state) as isize),
        )
    }
    .map_err(|e| e.to_string())?;
    Ok(state.found)
}

#[cfg(windows)]
fn find_visible_hwnd_by_title(
    title_needle: &str,
) -> Result<windows::Win32::Foundation::HWND, String> {
    let clean = title_needle.trim();
    let matches: Vec<_> = find_visible_hwnds_by_title(clean)?
        .into_iter()
        .map(|(hwnd, _, _)| hwnd)
        .collect();
    unique_visible_window(clean, &matches)
}

#[cfg(windows)]
fn pick_focus_window(
    clean: &str,
    foreground: Option<windows::Win32::Foundation::HWND>,
    windows: &[(windows::Win32::Foundation::HWND, String, bool)],
) -> Result<windows::Win32::Foundation::HWND, String> {
    if windows.is_empty() {
        return Err(format!("Window matching '{clean}' not found"));
    }
    let exact: Vec<_> = windows
        .iter()
        .filter(|(_, title, _)| title.eq_ignore_ascii_case(clean))
        .collect();
    let pool: Vec<_> = if exact.is_empty() {
        windows.iter().collect()
    } else {
        exact
    };
    if let Some(fg) = foreground
        && let Some((hwnd, _, _)) = pool.iter().find(|(h, _, _)| *h == fg)
    {
        return Ok(*hwnd);
    }
    if let Some((hwnd, _, _)) = pool.iter().find(|(_, _, iconic)| !*iconic) {
        return Ok(*hwnd);
    }
    Ok(pool[0].0)
}

#[cfg(windows)]
fn find_focusable_hwnd_by_title(
    title_needle: &str,
) -> Result<windows::Win32::Foundation::HWND, String> {
    use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
    let clean = title_needle.trim();
    let matches = find_visible_hwnds_by_title(clean)?;
    let fg = unsafe { GetForegroundWindow() };
    let fg_opt = (!fg.is_invalid()).then_some(fg);
    pick_focus_window(clean, fg_opt, &matches)
}

#[cfg(windows)]
fn unique_visible_window(
    clean: &str,
    windows: &[windows::Win32::Foundation::HWND],
) -> Result<windows::Win32::Foundation::HWND, String> {
    match windows {
        [only] => Ok(*only),
        [] => Err(format!("Window matching '{clean}' not found")),
        _ => Err(format!("Multiple visible windows match '{clean}'")),
    }
}

pub fn resolve_named_window(title: &str) -> Result<BoundPrivateWindow, String> {
    #[cfg(windows)]
    {
        let hwnd = find_visible_hwnd_by_title(title)?;
        crate::uia_worker::window_identity(hwnd.0 as isize)
            .filter(|w| w.pid != std::process::id())
            .ok_or_else(|| "Cannot verify the requested application window".into())
    }
    #[cfg(not(windows))]
    {
        let _ = title;
        Err("Window selection requires Windows".into())
    }
}

/// Resolves the best visible, non-cloaked target window for `FocusWindow` (preferring exact title
/// match, current foreground window, then topmost non-minimized Z-order window so Windows 11
/// WinUI apps like MS Paint or multi-window apps focus cleanly without ambiguous-window aborts).
pub fn resolve_focus_window(title: &str) -> Result<BoundPrivateWindow, String> {
    #[cfg(windows)]
    {
        let hwnd = find_focusable_hwnd_by_title(title)?;
        crate::uia_worker::window_identity(hwnd.0 as isize)
            .filter(|w| w.pid != std::process::id())
            .ok_or_else(|| "Cannot verify the requested application window".into())
    }
    #[cfg(not(windows))]
    {
        let _ = title;
        Err("Window selection requires Windows".into())
    }
}

fn focus_window_by_title(injector: &WinInputInjector, title: &str) -> Result<(), String> {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::{
            BringWindowToTop, GetForegroundWindow, IsIconic, SW_RESTORE, SetForegroundWindow,
            ShowWindow,
        };
        let hwnd = if let Some(bound) = &injector.named_window
            && skystrike_core::instant::is_browser_app(&bound.process_name)
            && window_title_for_hwnd(bound.hwnd).as_deref() == Some(title)
        {
            windows::Win32::Foundation::HWND(bound.hwnd as _)
        } else {
            find_focusable_hwnd_by_title(title)?
        };
        injector.check_named_window(hwnd.0 as isize)?;
        unsafe {
            if IsIconic(hwnd).as_bool() {
                let _ = ShowWindow(hwnd, SW_RESTORE);
            }
            injector.check_named_window(hwnd.0 as isize)?;
            if GetForegroundWindow() != hwnd
                && !SetForegroundWindow(hwnd).as_bool()
                && GetForegroundWindow() != hwnd
            {
                if injector
                    .named_window
                    .as_ref()
                    .is_some_and(|w| skystrike_core::instant::is_browser_app(&w.process_name))
                {
                    injector.check_named_window(hwnd.0 as isize)?;
                    let _ = BringWindowToTop(hwnd);
                    injector.check_named_window(hwnd.0 as isize)?;
                    if GetForegroundWindow() != hwnd
                        && !SetForegroundWindow(hwnd).as_bool()
                        && GetForegroundWindow() != hwnd
                    {
                        return Err("Windows could not activate that browser. Select its taskbar button and try again.".into());
                    }
                } else {
                    return Err(format!("SetForegroundWindow denied for '{title}'"));
                }
            }
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = (injector, title);
        Err("FocusWindow requires Windows".into())
    }
}

/// Maximum time (ms) [`click_with_mouse_borrow`] waits for a user-held mouse button/drag to release.
pub const MOUSE_BORROW_FREE_TIMEOUT_MS: u64 = 400;
/// Polling interval (ms) while waiting for user-held mouse buttons to release.
const MOUSE_BORROW_FREE_POLL_MS: u64 = 15;
/// Hover rest pause (ms) after moving to `(x, y)` before dispatching the click(s).
pub const MOUSE_BORROW_HOVER_MS: u64 = CLICK_HOVER_SETTLE_MS;
/// Post-click pause (ms) before returning the cursor to the user's hand position.
pub const MOUSE_BORROW_POST_CLICK_MS: u64 = 25;
/// Maximum plausible physical hand displacement (px) during a short mouse borrow (OpenSky `Pointer.borrow`).
pub const MOUSE_BORROW_MAX_HAND_DELTA_PX: i64 = 200;

/// Returns `[left, top, right, bottom]` in physical Win32 virtual-screen pixels for the monitor
/// currently containing the mouse cursor, falling back to the primary monitor.
/// Physical display descriptor returned by [`enumerate_monitors_and_windows`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonitorDescriptor {
    /// 1-based user-facing display index (primary monitor first, then left-to-right).
    pub index: u8,
    pub rect: [i32; 4],
    pub is_primary: bool,
    pub summary: String,
}

/// Visible desktop window annotated with its 1-based monitor index and physical monitor bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DesktopWindowEntry {
    pub hwnd: isize,
    pub title: String,
    pub process_name: String,
    pub monitor_index: u8,
    pub monitor_rect: [i32; 4],
    pub is_active: bool,
}

/// Enumerates all connected physical displays and visible top-level windows across every monitor,
/// mapping each window to its 1-based display index so planners never argue about apps on another monitor.
pub fn enumerate_monitors_and_windows(
    exclude_pid: u32,
    active_hwnd: Option<isize>,
) -> (Vec<MonitorDescriptor>, Vec<DesktopWindowEntry>) {
    let displays = crate::ff_win_displays::list_displays().unwrap_or_default();
    let monitors: Vec<MonitorDescriptor> = if displays.is_empty() {
        let r = primary_or_cursor_monitor_rect();
        let w = (i64::from(r[2]) - i64::from(r[0])).max(1);
        let h = (i64::from(r[3]) - i64::from(r[1])).max(1);
        vec![MonitorDescriptor {
            index: 1,
            rect: r,
            is_primary: true,
            summary: format!("{w}x{h} (main)"),
        }]
    } else {
        displays
            .iter()
            .enumerate()
            .map(|(i, d)| MonitorDescriptor {
                index: (i + 1).min(u8::MAX as usize) as u8,
                rect: d.bounds_px,
                is_primary: d.is_main,
                summary: d.summary(),
            })
            .collect()
    };

    let monitor_for_bounds = |bounds: [i32; 4]| -> (u8, [i32; 4]) {
        let cx = ((i64::from(bounds[0]) + i64::from(bounds[2])) / 2) as i32;
        let cy = ((i64::from(bounds[1]) + i64::from(bounds[3])) / 2) as i32;
        if let Some(m) = monitors
            .iter()
            .find(|m| cx >= m.rect[0] && cx < m.rect[2] && cy >= m.rect[1] && cy < m.rect[3])
        {
            return (m.index, m.rect);
        }
        let first = &monitors[0];
        (first.index, first.rect)
    };

    let mut windows = Vec::new();
    #[cfg(windows)]
    {
        for (hwnd, info) in crate::ff_win_monitor::windows() {
            if info.owner.pid == exclude_pid || windows.len() >= 18 {
                continue;
            }
            let title = crate::ff_win_monitor::title(hwnd);
            let title = title.trim();
            if title.is_empty() {
                continue;
            }
            let proc_path = crate::ff_win_monitor::image_path(info.owner.pid).unwrap_or_default();
            let process_name = std::path::Path::new(&proc_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_owned();
            let bounds = [
                info.rect[0].round() as i32,
                info.rect[1].round() as i32,
                (info.rect[0] + info.rect[2]).round() as i32,
                (info.rect[1] + info.rect[3]).round() as i32,
            ];
            let (monitor_index, monitor_rect) = monitor_for_bounds(bounds);
            windows.push(DesktopWindowEntry {
                hwnd,
                title: title.to_owned(),
                process_name,
                monitor_index,
                monitor_rect,
                is_active: active_hwnd == Some(hwnd),
            });
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (exclude_pid, active_hwnd, monitor_for_bounds);
    }

    (monitors, windows)
}

/// Resolves which display `(monitor_index, monitor_rect, matched_window_title)` best matches
/// a user's spoken/typed request across multi-monitor setups so SkyStrike inspects Monitor 2
/// automatically even when the user's cursor sits on Monitor 1.
pub fn resolve_monitor_rect_for_request(
    request: &str,
    monitors: &[MonitorDescriptor],
    windows: &[DesktopWindowEntry],
    active_hwnd: Option<isize>,
) -> Option<(u8, [i32; 4], Option<String>)> {
    if monitors.is_empty() {
        return None;
    }
    let lower = request.to_ascii_lowercase();

    // 1. Explicit monitor reference ("monitor 2", "display 1", "second monitor", "other monitor",
    //    "left monitor", "right monitor", "primary monitor").
    for idx in 1..=monitors.len().min(8) {
        let n = idx as u8;
        let ordinal = match n {
            1 => "first",
            2 => "second",
            3 => "third",
            4 => "fourth",
            _ => "",
        };
        let explicit = lower.contains(&format!("monitor {n}"))
            || lower.contains(&format!("display {n}"))
            || lower.contains(&format!("screen {n}"))
            || (!ordinal.is_empty()
                && (lower.contains(&format!("{ordinal} monitor"))
                    || lower.contains(&format!("{ordinal} display"))
                    || lower.contains(&format!("{ordinal} screen"))));
        if explicit && let Some(m) = monitors.iter().find(|m| m.index == n) {
            return Some((m.index, m.rect, None));
        }
    }
    if monitors.len() >= 2 {
        if lower.contains("other monitor")
            || lower.contains("other screen")
            || lower.contains("other display")
        {
            let active_mon = active_hwnd
                .and_then(|h| windows.iter().find(|w| w.hwnd == h))
                .map(|w| w.monitor_index)
                .unwrap_or(1);
            if let Some(other) = monitors.iter().find(|m| m.index != active_mon) {
                return Some((other.index, other.rect, None));
            }
        }
        if (lower.contains("left monitor") || lower.contains("left screen"))
            && let Some(leftmost) = monitors.iter().min_by_key(|m| m.rect[0])
        {
            return Some((leftmost.index, leftmost.rect, None));
        }
        if (lower.contains("right monitor") || lower.contains("right screen"))
            && let Some(rightmost) = monitors.iter().max_by_key(|m| m.rect[0])
        {
            return Some((rightmost.index, rightmost.rect, None));
        }
    }
    if (lower.contains("primary monitor") || lower.contains("main monitor"))
        && let Some(primary) = monitors.iter().find(|m| m.is_primary)
    {
        return Some((primary.index, primary.rect, None));
    }

    // 2. Mention of an open visible window/app on ANY monitor (e.g. "blender", "paint", "discord",
    //    "chrome", "path of exile", "spotify") automatically switches vision to that app's monitor.
    //    Prioritize apps explicitly targeted via "in <app>" / "on <app>" / "using <app>" so
    //    "make a discord profile picture in paint" selects Paint over Discord!
    let req_tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| s.len() >= 3)
        .collect();
    let prep_targets: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .windows(2)
        .filter_map(|w| {
            matches!(w[0], "in" | "on" | "using" | "inside")
                .then_some(w[1])
                .filter(|t| t.len() >= 3 && !matches!(*t, "the" | "my" | "this" | "that"))
        })
        .collect();
    if !req_tokens.is_empty() {
        let mut best: Option<(usize, &DesktopWindowEntry)> = None;
        for w in windows {
            let stem = w
                .process_name
                .trim()
                .to_ascii_lowercase()
                .strip_suffix(".exe")
                .unwrap_or("")
                .to_owned();
            let title_low = w.title.to_ascii_lowercase();
            let mut score = 0usize;
            if (stem.len() >= 3 && req_tokens.iter().any(|&tok| tok == stem))
                || (stem == "mspaint" && req_tokens.contains(&"paint"))
            {
                score += 10;
            } else if stem == "chrome"
                && (req_tokens.contains(&"chrome") || req_tokens.contains(&"google"))
            {
                score += 8;
            }
            if (stem.len() >= 3 && prep_targets.iter().any(|&tok| tok == stem))
                || (stem == "mspaint" && prep_targets.contains(&"paint"))
                || (stem == "chrome"
                    && (prep_targets.contains(&"chrome") || prep_targets.contains(&"google")))
            {
                score += 20;
            }
            for &tok in &req_tokens {
                if matches!(
                    tok,
                    "the"
                        | "and"
                        | "for"
                        | "with"
                        | "this"
                        | "that"
                        | "make"
                        | "draw"
                        | "open"
                        | "click"
                        | "highlight"
                        | "show"
                        | "monitor"
                        | "screen"
                        | "window"
                        | "app"
                ) {
                    continue;
                }
                if title_low
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .any(|wt| wt == tok)
                {
                    score += 4;
                }
            }
            if score > 0 && best.is_none_or(|(best_score, _)| score > best_score) {
                best = Some((score, w));
            }
        }
        if let Some((_, win)) = best {
            return Some((win.monitor_index, win.monitor_rect, Some(win.title.clone())));
        }
    }

    // 3. Fall back to active target window's monitor, else primary monitor.
    if let Some(h) = active_hwnd
        && let Some(win) = windows.iter().find(|w| w.hwnd == h)
    {
        return Some((win.monitor_index, win.monitor_rect, Some(win.title.clone())));
    }
    let primary = monitors
        .iter()
        .find(|m| m.is_primary)
        .unwrap_or(&monitors[0]);
    Some((primary.index, primary.rect, None))
}

pub fn monitor_rect_for_window(hwnd: Option<isize>) -> [i32; 4] {
    #[cfg(windows)]
    {
        use windows::Win32::{
            Foundation::HWND,
            Graphics::Gdi::{
                GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
            },
        };
        if let Some(raw_hwnd) = hwnd.filter(|&h| h != 0) {
            unsafe {
                let hmon = MonitorFromWindow(
                    HWND(raw_hwnd as *mut core::ffi::c_void),
                    MONITOR_DEFAULTTONEAREST,
                );
                if !hmon.is_invalid() {
                    let mut info = MONITORINFO {
                        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                        ..Default::default()
                    };
                    if GetMonitorInfoW(hmon, &mut info).as_bool() {
                        let r = info.rcMonitor;
                        if r.right > r.left && r.bottom > r.top {
                            return [r.left, r.top, r.right, r.bottom];
                        }
                    }
                }
            }
        }
        primary_or_cursor_monitor_rect()
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd;
        primary_or_cursor_monitor_rect()
    }
}

pub fn primary_or_cursor_monitor_rect() -> [i32; 4] {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::POINT;
        use windows::Win32::Graphics::Gdi::{
            GetMonitorInfoW, MONITOR_DEFAULTTOPRIMARY, MONITORINFO, MonitorFromPoint,
        };
        use windows::Win32::UI::WindowsAndMessaging::{
            GetCursorPos, GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN,
        };

        unsafe {
            let mut pt = POINT::default();
            let _ = GetCursorPos(&mut pt);
            let hmon = MonitorFromPoint(pt, MONITOR_DEFAULTTOPRIMARY);
            if !hmon.is_invalid() {
                let mut info = MONITORINFO {
                    cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                    ..Default::default()
                };
                if GetMonitorInfoW(hmon, &mut info).as_bool() {
                    let r = info.rcMonitor;
                    if r.right > r.left && r.bottom > r.top {
                        return [r.left, r.top, r.right, r.bottom];
                    }
                }
            }
            let w = GetSystemMetrics(SM_CXSCREEN).max(1);
            let h = GetSystemMetrics(SM_CYSCREEN).max(1);
            [0, 0, w, h]
        }
    }
    #[cfg(not(windows))]
    {
        [0, 0, 1920, 1080]
    }
}

/// Measures physical hand movement observed while the pointer was borrowed at `target`.
/// Mirrors OpenSky `Pointer.borrow`: rejects implausible (`> 200 px`) jumps or stale readouts
/// equal to `home` so the cursor never teleports on stale OS state.
fn measure_hand_delta(home: (i32, i32), target: (i32, i32), observed: (i32, i32)) -> (i32, i32) {
    if observed == home {
        return (0, 0);
    }
    let dx = i64::from(observed.0) - i64::from(target.0);
    let dy = i64::from(observed.1) - i64::from(target.1);
    if dx * dx + dy * dy > MOUSE_BORROW_MAX_HAND_DELTA_PX * MOUSE_BORROW_MAX_HAND_DELTA_PX {
        (0, 0)
    } else {
        (dx as i32, dy as i32)
    }
}

/// Computes the cursor return position `(home_x + hand_dx, home_y + hand_dy)` after borrowing
/// the mouse at `target`, preserving user hand motion while filtering stale/teleport readouts.
pub fn compute_mouse_borrow_return_pos(
    home: (i32, i32),
    target: (i32, i32),
    after_pos: (i32, i32),
) -> (i32, i32) {
    let (dx, dy) = measure_hand_delta(home, target, after_pos);
    (home.0.saturating_add(dx), home.1.saturating_add(dy))
}

#[cfg(windows)]
fn any_mouse_button_held_win() -> bool {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, VK_LBUTTON, VK_MBUTTON, VK_RBUTTON,
    };
    unsafe {
        for vk in [VK_LBUTTON.0, VK_RBUTTON.0, VK_MBUTTON.0] {
            if (GetAsyncKeyState(i32::from(vk)) as u16 & 0x8000) != 0 {
                return true;
            }
        }
    }
    false
}

fn sleep_abortable_with(total_ms: u64, abort: &AtomicBool, mut sleep_fn: impl FnMut(u64)) -> bool {
    let mut left = total_ms;
    while left > 0 {
        if abort.load(Ordering::Acquire) {
            return false;
        }
        let step = left.min(5);
        sleep_fn(step);
        left = left.saturating_sub(step);
    }
    !abort.load(Ordering::Acquire)
}

#[allow(clippy::too_many_arguments)]
fn click_with_mouse_borrow_with(
    x: i32,
    y: i32,
    button: MouseButton,
    clicks: u8,
    abort: &AtomicBool,
    mut is_button_down: impl FnMut() -> bool,
    mut get_cursor: impl FnMut() -> Option<(i32, i32)>,
    mut move_cursor: impl FnMut(i32, i32) -> Result<(), String>,
    mut restore_cursor: impl FnMut(i32, i32),
    mut dispatch_click: impl FnMut(MouseButton) -> Result<(), String>,
    mut sleep_ms: impl FnMut(u64),
) -> Result<(), WinError> {
    if abort.load(Ordering::Acquire) {
        return Err(WinError::Aborted("aborted before mouse borrow".into()));
    }

    // 1. Never click while the user is holding a mouse button / dragging (wait up to 400 ms).
    let mut waited_free = 0u64;
    while is_button_down() {
        if abort.load(Ordering::Acquire) {
            return Err(WinError::Aborted(
                "aborted while waiting for mouse release".into(),
            ));
        }
        if waited_free >= MOUSE_BORROW_FREE_TIMEOUT_MS {
            return Err(WinError::Aborted(
                "Paused · User is actively holding a mouse button or dragging".into(),
            ));
        }
        let step = MOUSE_BORROW_FREE_POLL_MS.min(MOUSE_BORROW_FREE_TIMEOUT_MS - waited_free);
        sleep_ms(step);
        waited_free += step;
    }

    if abort.load(Ordering::Acquire) {
        return Err(WinError::Aborted("aborted before mouse borrow".into()));
    }

    // 2. Record user's current cursor `(home_x, home_y)`.
    let home = get_cursor().ok_or_else(|| WinError::Os("Cannot read cursor position".into()))?;
    let target = (x, y);

    // 3. Move to `(x, y)` and track any physical hand motion during the loan.
    move_cursor(x, y).map_err(WinError::Os)?;

    let mut hand_dx = 0i64;
    let mut hand_dy = 0i64;
    let total_clicks = clicks.max(1);
    let mut clicks_sent = 0u8;

    let action_res: Result<(), WinError> = (|| {
        // 4. Pause 15 ms for hover hit-testing, aborting cleanly if Esc/Stop or a user drag starts.
        if !sleep_abortable_with(MOUSE_BORROW_HOVER_MS, abort, &mut sleep_ms) {
            return Err(WinError::Aborted("aborted during hover pause".into()));
        }
        if is_button_down() {
            return Err(WinError::Aborted(
                "Paused · User pressed a mouse button during borrow".into(),
            ));
        }

        // If the user's hand bumped the pointer during hover, record the delta and re-aim.
        if let Some(mid) = get_cursor()
            && mid != target
        {
            let (dx, dy) = measure_hand_delta(home, target, mid);
            hand_dx += i64::from(dx);
            hand_dy += i64::from(dy);
            move_cursor(x, y).map_err(WinError::Os)?;
            if abort.load(Ordering::Acquire) {
                return Err(WinError::Aborted("aborted before click dispatch".into()));
            }
            if is_button_down() {
                return Err(WinError::Aborted(
                    "Paused · User pressed a mouse button before click".into(),
                ));
            }
        }

        // Verify the correction, including between the halves of a double-click.
        // A missing pointer sample cannot be treated as a successful move.
        for idx in 0..total_clicks {
            if get_cursor().is_none_or(|pos| !cursor_within_tolerance(pos, target))
                || is_button_down()
            {
                let reason = "Pointer missed the target or was taken over".to_owned();
                return if clicks_sent == 0 {
                    Err(WinError::Aborted(reason))
                } else {
                    Err(WinError::PartialGesture {
                        sent: clicks_sent,
                        total: total_clicks,
                        reason,
                    })
                };
            }
            if abort.load(Ordering::Acquire) {
                return if clicks_sent == 0 {
                    Err(WinError::Aborted("aborted before click dispatch".into()))
                } else {
                    Err(WinError::PartialGesture {
                        sent: clicks_sent,
                        total: total_clicks,
                        reason: "aborted during multi-click".into(),
                    })
                };
            }
            if let Err(reason) = dispatch_click(button) {
                return if clicks_sent == 0 {
                    Err(WinError::Os(reason))
                } else {
                    Err(WinError::PartialGesture {
                        sent: clicks_sent,
                        total: total_clicks,
                        reason,
                    })
                };
            }
            clicks_sent = clicks_sent.saturating_add(1);
            if idx + 1 < total_clicks && !sleep_abortable_with(10, abort, &mut sleep_ms) {
                return Err(WinError::PartialGesture {
                    sent: clicks_sent,
                    total: total_clicks,
                    reason: "aborted between clicks".into(),
                });
            }
        }

        // 6. Pause 25 ms so the target app finishes processing the click before cursor return.
        let _ = sleep_abortable_with(MOUSE_BORROW_POST_CLICK_MS, abort, &mut sleep_ms);
        Ok(())
    })();

    // 7. Always return cursor to `(home_x + hand_dx, home_y + hand_dy)` so SkyStrike never
    //    hijacks or fights the user's real mouse (mirroring OpenSky `Pointer.borrow` finally).
    if let Some(after) = get_cursor() {
        let (dx, dy) = measure_hand_delta(home, target, after);
        hand_dx += i64::from(dx);
        hand_dy += i64::from(dy);
    }
    if hand_dx * hand_dx + hand_dy * hand_dy
        > MOUSE_BORROW_MAX_HAND_DELTA_PX * MOUSE_BORROW_MAX_HAND_DELTA_PX
    {
        hand_dx = 0;
        hand_dy = 0;
    }
    let return_x = home.0.saturating_add(hand_dx as i32);
    let return_y = home.1.saturating_add(hand_dy as i32);
    restore_cursor(return_x, return_y);

    action_res
}

/// Activates an unfocused application window at `(x, y)` before clicking so Electron, Chromium,
/// VS Code, Antigravity, and WinUI 3 buttons fire `onClick` on the first click instead of only
/// activating the window. Skips SkyStrike's own windows and desktop/taskbar shell chrome.
#[cfg(windows)]
fn activate_unfocused_window_at_point(x: i32, y: i32, abort: &AtomicBool) {
    use windows::Win32::UI::WindowsAndMessaging::{
        GetClassNameW, GetForegroundWindow, GetWindowThreadProcessId,
    };
    if abort.load(Ordering::Acquire) {
        return;
    }
    let root = root_window_at_point(x, y);
    if root.is_invalid() {
        return;
    }
    if root == unsafe { GetForegroundWindow() } {
        return;
    }
    let mut pid = 0u32;
    unsafe {
        GetWindowThreadProcessId(root, Some(&mut pid));
    }
    if pid == 0 || pid == std::process::id() {
        return;
    }
    let mut class_buf = [0u16; 96];
    let n = unsafe { GetClassNameW(root, &mut class_buf) };
    if n > 0 {
        let cls = String::from_utf16_lossy(&class_buf[..n as usize]).to_ascii_lowercase();
        if matches!(
            cls.as_str(),
            "shell_traywnd"
                | "shell_secondarytraywnd"
                | "progman"
                | "workerw"
                | "notifyiconoverflowwindow"
        ) {
            return;
        }
    }
    if crate::uia_worker::refocus_target_window(root.0 as isize).is_ok() {
        let _ = sleep_abortable_with(CLICK_ACTIVATE_SETTLE_MS, abort, |ms| {
            std::thread::sleep(Duration::from_millis(ms))
        });
    }
}

/// Snapshot of the desktop coordinate space used to interpret a visual plan.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Placement {
    pub bounds: [i32; 4],
    pub desktop: [i32; 4],
    pub dpi: u32,
}

pub fn placement(hwnd: isize) -> Option<Placement> {
    #[cfg(windows)]
    {
        use windows::Win32::{
            Foundation::{HWND, RECT},
            UI::{
                HiDpi::GetDpiForWindow,
                WindowsAndMessaging::{
                    GetSystemMetrics, GetWindowRect, IsIconic, SM_CXVIRTUALSCREEN,
                    SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
                },
            },
        };
        let h = HWND(hwnd as _);
        let mut r = RECT::default();
        unsafe {
            GetWindowRect(h, &mut r).ok()?;
            let dpi = GetDpiForWindow(h);
            if dpi == 0 || IsIconic(h).as_bool() || r.right <= r.left || r.bottom <= r.top {
                return None;
            }
            Some(Placement {
                bounds: [r.left, r.top, r.right, r.bottom],
                desktop: [
                    GetSystemMetrics(SM_XVIRTUALSCREEN),
                    GetSystemMetrics(SM_YVIRTUALSCREEN),
                    GetSystemMetrics(SM_CXVIRTUALSCREEN),
                    GetSystemMetrics(SM_CYVIRTUALSCREEN),
                ],
                dpi,
            })
        }
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd;
        None
    }
}

/// OpenSky-style non-fighting mouse borrow-and-return click:
/// 1. Waits up to 400 ms if the user is holding a mouse button, yielding cleanly if still dragging.
/// 2. Activates the target app window if unfocused so Electron/Chromium/WinUI buttons click on the first hit.
/// 3. Records the user's cursor `(home_x, home_y)`.
/// 4. Moves to `(x, y)`, pauses 15 ms for hover hit-testing, checks `abort`, dispatches `clicks`
///    click(s) of `button`, pauses 25 ms, and returns the cursor to `(home_x + hand_dx, home_y + hand_dy)`.
pub fn click_with_mouse_borrow(
    x: i32,
    y: i32,
    button: MouseButton,
    clicks: u8,
    abort: &AtomicBool,
) -> Result<(), WinError> {
    #[cfg(windows)]
    {
        activate_unfocused_window_at_point(x, y, abort);
        click_bound(x, y, button, clicks, abort, || true)
    }
    #[cfg(not(windows))]
    {
        let _ = (x, y, button, clicks, abort);
        Err(WinError::Os("requires Windows".into()))
    }
}

/// Never activate a window under a stale point. Recheck the caller's target
/// after the cursor moves and directly before each button-down.
pub fn click_bound(
    x: i32,
    y: i32,
    button: MouseButton,
    clicks: u8,
    abort: &AtomicBool,
    valid: impl Fn() -> bool,
) -> Result<(), WinError> {
    if !valid() {
        return Err(WinError::Aborted("Click target moved".into()));
    }
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::SetCursorPos;
        let receipt = AtomicU8::new(0);
        click_with_mouse_borrow_with(
            x,
            y,
            button,
            clicks,
            abort,
            any_mouse_button_held_win,
            crate::hooks::current_cursor_pos,
            |mx, my| send_exact(&[absolute_move(mx, my)]),
            |rx, ry| {
                if send_exact(&[absolute_move(rx, ry)]).is_err() {
                    let _ = unsafe { SetCursorPos(rx, ry) };
                }
            },
            |btn| {
                if abort.load(Ordering::Acquire) || !valid() {
                    return Err("Target moved during hover".to_owned());
                }
                send_held_click_with(btn, &receipt, crate::hooks::send_inputs, || {
                    if sleep_abortable_with(CLICK_HOLD_MS, abort, |ms| {
                        std::thread::sleep(Duration::from_millis(ms))
                    }) {
                        Ok(())
                    } else {
                        Err("aborted during click hold".into())
                    }
                })
            },
            |ms| std::thread::sleep(Duration::from_millis(ms)),
        )
    }
    #[cfg(not(windows))]
    {
        let _ = (x, y, button, clicks, abort);
        Err(WinError::Os(
            "click_with_mouse_borrow requires Windows".into(),
        ))
    }
}

fn current_foreground_hwnd() -> Option<isize> {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
        let fg = unsafe { GetForegroundWindow() };
        if fg.is_invalid() {
            None
        } else {
            Some(fg.0 as isize)
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

#[cfg(windows)]
pub fn window_center_point(hwnd: isize) -> Option<(i32, i32)> {
    use windows::Win32::Foundation::{HWND, RECT};
    use windows::Win32::UI::WindowsAndMessaging::GetWindowRect;
    let mut rect = RECT::default();
    if unsafe { GetWindowRect(HWND(hwnd as *mut _), &mut rect) }.is_err() {
        return None;
    }
    let w = rect.right - rect.left;
    let h = rect.bottom - rect.top;
    if w < 16 || h < 16 {
        return None;
    }
    Some((rect.left + w / 2, rect.top + h / 2))
}

/// Dispatches a single smooth micro-wheel tick (`MOUSEEVENTF_WHEEL`) to foreground window `hwnd`.
/// On the first tick (`move_cursor_if_outside == true`), if the cursor is outside `hwnd` or over
/// SkyStrike's own window, moves the cursor once onto `hwnd`'s center so wheel events land cleanly.
pub fn send_smooth_scroll_tick(
    hwnd: isize,
    dy: i32,
    move_cursor_if_outside: bool,
) -> Result<(), String> {
    if dy == 0 {
        return Ok(());
    }
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::{HWND, RECT};
        use windows::Win32::UI::Input::KeyboardAndMouse::MOUSEEVENTF_WHEEL;
        use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowRect};
        if unsafe { GetForegroundWindow() } != HWND(hwnd as *mut _) {
            return Err("Foreground window changed".into());
        }
        if move_cursor_if_outside {
            let mut rect = RECT::default();
            if unsafe { GetWindowRect(HWND(hwnd as *mut _), &mut rect) }.is_ok() {
                let inside = crate::hooks::current_cursor_pos().is_some_and(|(cx, cy)| {
                    cx >= rect.left
                        && cx < rect.right
                        && cy >= rect.top
                        && cy < rect.bottom
                        && !point_hits_own_process(cx, cy)
                });
                if !inside && let Some((cx, cy)) = window_center_point(hwnd) {
                    send_exact(&[absolute_move(cx, cy)])?;
                }
            }
        }
        send_exact(&[mouse_event(MOUSEEVENTF_WHEEL, dy as u32)])
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd, dy, move_cursor_if_outside);
        Err("Input requires Windows".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typing_batches_never_split_a_surrogate_or_drop_a_final_character() {
        for limit in [1, TYPE_BATCH_UNITS] {
            let text = format!("{}🌐a🌈", "a".repeat(31));
            let chunks = typing_batches(&text, limit).unwrap();
            assert_eq!(chunks.concat(), text);
            for chunk in chunks {
                assert!(chunk.encode_utf16().count() <= limit || chunk.chars().count() == 1);
            }
        }
        assert!(typing_batches("", 32).is_err());
        assert!(typing_batches("a\0b", 32).is_err());
    }

    #[tokio::test]
    async fn wait_stops_when_a_takeover_was_already_consumed() {
        let safety = SafetyHookState::new();
        safety.set_driving(true);
        let injector = WinInputInjector::new(safety.clone());
        let cancel = async {
            tokio::task::yield_now().await;
            safety.record_physical_input();
            safety.take_physical_takeover();
        };
        let wait = ActionCommand::Wait { ms: 30_000 };
        let (result, _) = tokio::join!(
            tokio::time::timeout(
                Duration::from_millis(200),
                injector.execute_checked(&wait, &[], None, false)
            ),
            cancel,
        );
        assert!(matches!(result, Ok(Err(WinError::Aborted(_)))));
    }

    #[test]
    fn detects_richedit_and_normalizes_virtual_coords() {
        assert!(is_slow_packet_target_class("RichEditD2DPT"));
        assert!(is_slow_packet_target_class("Edit"));
        assert!(!is_slow_packet_target_class("Chrome_WidgetWin_1"));

        assert_eq!(normalize_virtual_coord(0, 0, 0, 0, 2560, 1440), (0, 0));
        assert_eq!(
            normalize_virtual_coord(2559, 1439, 0, 0, 2560, 1440),
            (65535, 65535)
        );
        assert_eq!(
            parse_key_combo("ctrl+shift+t").unwrap(),
            vec![0x11, 0x10, 0x54]
        );
        assert_eq!(parse_key_combo("menu+F04").unwrap(), vec![0x12, 0x73]);
        assert_eq!(parse_key_combo("ctrl++").unwrap(), vec![0x11, 0xbb]);
        assert!(parse_key_combo("ctrl++enter").is_err());

        let elems = vec![
            UiElement {
                runtime_id: vec![42, -7, 1],
                name: "Submit Order".into(),
                control_type: "Button".into(),
                bounds: [10, 20, 110, 60],
                is_enabled: true,
                is_password: false,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            },
            UiElement {
                runtime_id: vec![42, -7, 1],
                name: "Cancel".into(),
                control_type: "Button".into(),
                bounds: [120, 20, 200, 60],
                is_enabled: true,
                is_password: false,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            },
        ];
        assert_eq!(
            resolve_element_by_id(&elems, 1).unwrap().name,
            "Submit Order"
        );
        assert_eq!(
            resolve_element_by_name(&elems, "submit").unwrap().center(),
            (60, 40)
        );
        assert!(resolve_element_by_id(&elems, 0).is_err());
        assert!(validate_launch_target("notepad.exe").is_ok());
        assert!(validate_launch_target("notepad & calc").is_err());
    }

    #[test]
    fn private_target_hwnd_fails_closed_when_missing_zero_or_closed() {
        assert!(matches!(
            validate_private_target_hwnd_with(None, |_| true),
            Err(WinError::PrivacyBlocked(_))
        ));
        assert!(matches!(
            validate_private_target_hwnd_with(Some(0), |_| true),
            Err(WinError::PrivacyBlocked(_))
        ));
        assert!(matches!(
            validate_private_target_hwnd_with(Some(0x1234), |_| false),
            Err(WinError::PrivacyBlocked(_))
        ));
        assert_eq!(
            validate_private_target_hwnd_with(Some(0x1234), |_| true).unwrap(),
            0x1234
        );
    }

    #[tokio::test]
    async fn raw_background_coordinates_are_refused_before_dispatch() {
        let injector = WinInputInjector::new(SafetyHookState::new());
        for cmd in [
            ActionCommand::Click {
                x: 1,
                y: 2,
                button: MouseButton::Left,
                count: 2,
            },
            ActionCommand::DoubleClick { x: 1, y: 2 },
            ActionCommand::RightClick { x: 1, y: 2 },
            ActionCommand::Drag {
                x1: 1,
                y1: 2,
                x2: 3,
                y2: 4,
            },
        ] {
            assert!(
                matches!(injector.execute_checked(&cmd, &[], None, true).await,
                Err(WinError::PrivacyBlocked(message)) if message == safety::BACKGROUND_POINTER_HELP)
            );
        }
    }

    #[tokio::test]
    async fn private_mode_never_falls_through_to_foreground_on_missing_or_invalid_hwnd() {
        let safety = SafetyHookState::new();
        let injector = WinInputInjector::new(safety);
        let click = ActionCommand::Click {
            x: 100,
            y: 100,
            button: MouseButton::Left,
            count: 1,
        };
        let err_none = injector
            .execute_checked(&click, &[], None, true)
            .await
            .unwrap_err();
        assert!(matches!(err_none, WinError::PrivacyBlocked(_)));

        let err_zero = injector
            .execute_checked(&click, &[], Some(0), true)
            .await
            .unwrap_err();
        assert!(matches!(err_zero, WinError::PrivacyBlocked(_)));

        let err_invalid = injector
            .execute_checked(&click, &[], Some(-1), true)
            .await
            .unwrap_err();
        assert!(matches!(err_invalid, WinError::PrivacyBlocked(_)));
    }

    #[tokio::test]
    async fn look_zoom_and_expect_never_return_fake_ok() {
        let safety = SafetyHookState::new();
        let injector = WinInputInjector::new(safety);

        assert!(
            injector
                .execute(&ActionCommand::Look {
                    reason: "inspect dialog".into()
                })
                .await
                .is_err()
        );
        assert!(
            injector
                .execute(&ActionCommand::Zoom {
                    x: 100,
                    y: 100,
                    w: 200,
                    h: 200
                })
                .await
                .is_err()
        );

        // Honest ExpectWindow title check.
        assert!(check_window_title_matches("Untitled - Notepad", "notepad").is_ok());
        assert!(check_window_title_matches("Calculator", "notepad").is_err());

        // Honest ExpectText / ExpectGone checks against UIA elements.
        let elems = vec![
            UiElement {
                runtime_id: vec![42, -7, 1],
                name: "Save Changes".into(),
                control_type: "Button".into(),
                bounds: [0, 0, 100, 30],
                is_enabled: true,
                is_password: false,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            },
            UiElement {
                runtime_id: vec![42, -7, 1],
                name: "super-secret".into(),
                control_type: "Edit".into(),
                bounds: [0, 40, 100, 70],
                is_enabled: true,
                is_password: true,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            },
        ];

        assert!(check_ui_text_present(&elems, "save").is_ok());
        assert!(check_ui_text_present(&elems, "super-secret").is_err());
        assert!(check_ui_text_present(&elems, "missing").is_err());
        assert!(check_ui_text_present(&[], "save").is_err());

        assert!(check_ui_text_gone(&elems, "loading").is_ok());
        assert!(check_ui_text_gone(&elems, "save").is_err());
        assert!(check_ui_text_gone(&[], "loading").is_err());

        // Neither positive nor negative pre-action evidence is accepted as a postcondition.
        assert!(
            injector
                .execute_checked(
                    &ActionCommand::ExpectText {
                        text: "Save".into(),
                        timeout_ms: 0
                    },
                    &elems,
                    None,
                    false
                )
                .await
                .is_err()
        );
        assert!(
            injector
                .execute_checked(
                    &ActionCommand::ExpectText {
                        text: "NotThere".into(),
                        timeout_ms: 0
                    },
                    &elems,
                    None,
                    false
                )
                .await
                .is_err()
        );
        assert!(
            injector
                .execute_checked(
                    &ActionCommand::ExpectGone {
                        text: "Loading".into(),
                        timeout_ms: 0
                    },
                    &elems,
                    None,
                    false
                )
                .await
                .is_err()
        );
        assert!(
            injector
                .execute_checked(
                    &ActionCommand::ExpectGone {
                        text: "Save".into(),
                        timeout_ms: 0
                    },
                    &elems,
                    None,
                    false
                )
                .await
                .is_err()
        );
    }

    #[cfg(windows)]
    fn point_control(role: UIA_CONTROLTYPE_ID, id: i32, name: &str) -> PointControl {
        PointControl {
            runtime_id: vec![42, id],
            role,
            name: name.into(),
            bounds: [0, 0, 100, 30],
            focusable: false,
            action_patterns: 0,
            container_patterns: 0,
        }
    }

    #[cfg(windows)]
    #[test]
    fn pointer_guard_always_releases_clip_and_held_input_but_yields_to_takeover() {
        use std::cell::Cell;
        for (takeover, consume) in [(false, false), (true, false), (true, true)] {
            let safety = SafetyHookState::new();
            safety.set_driving(true);
            let mut guard = PointerGuard {
                safety: &safety,
                takeover_generation: safety.takeover_generation(),
                saved: (12, 34),
                clip: Some(Default::default()),
                drag_turn: Some(safety.turn_cancel_gen()),
                restore: true,
            };
            if takeover {
                assert!(safety.record_physical_input());
                if consume {
                    assert!(safety.take_physical_takeover());
                }
            }
            let released = Cell::new(false);
            let unclipped = Cell::new(false);
            let restored = Cell::new(None);
            guard.cleanup(
                |_| released.set(true),
                |clip| {
                    assert_eq!(clip.is_none(), takeover);
                    unclipped.set(true);
                },
                |xy| restored.set(Some(xy)),
            );
            assert!(released.get() && unclipped.get());
            assert_eq!(restored.get(), (!takeover).then_some((12, 34)));
        }
    }

    #[cfg(windows)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum DragChange {
        None,
        AfterDown,
        Destination,
        Takeover,
        Abort,
        ClippedTakeover,
        ReplacedSource,
        TakeoverDuringRollback,
    }

    #[cfg(windows)]
    async fn drag_trace(change: DragChange) -> Vec<&'static str> {
        use std::cell::RefCell;
        use windows::Win32::UI::Accessibility::UIA_ListItemControlTypeId;
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            INPUT_KEYBOARD, INPUT_MOUSE, KEYEVENTF_KEYUP, MOUSEEVENTF_LEFTUP, VK_ESCAPE,
        };
        let safety = SafetyHookState::new();
        safety.set_driving(true);
        let turn = safety.turn_cancel_gen();
        let mut guard = PointerGuard {
            safety: &safety,
            takeover_generation: safety.takeover_generation(),
            saved: (20, 30),
            clip: (change == DragChange::ClippedTakeover).then(Default::default),
            drag_turn: None,
            restore: true,
        };
        let target = |id, name| PointerTarget {
            approved: None,
            hit: vec![point_control(UIA_ListItemControlTypeId, id, name)],
            baseline: None,
            surface_policy: SurfacePixelPolicy::StrictExact,
        };
        let source = target(1, "File");
        let destination = target(2, "Folder");
        let check = |bound: &PointerTarget<'_>, replaced: bool| {
            let mut live = bound.hit.clone();
            if replaced {
                live[0].runtime_id.push(3);
            }
            verify_coordinate_hit(bound, &live, |_| panic!("discrete control"))
        };
        let trace = RefCell::new(Vec::new());
        let log = |event| trace.borrow_mut().push(event);
        guard.begin_drag(turn, 20, 30);
        let result = guard
            .finish_drag(
                async {
                    log("source");
                    check(&source, change == DragChange::AfterDown)
                },
                async {
                    log("move");
                    let replaced = matches!(
                        change,
                        DragChange::Destination
                            | DragChange::ReplacedSource
                            | DragChange::TakeoverDuringRollback
                    );
                    log("destination");
                    if matches!(change, DragChange::Takeover | DragChange::ClippedTakeover) {
                        safety.record_physical_input();
                        safety.take_physical_takeover();
                    } else if change == DragChange::Abort {
                        safety.abort_with(crate::hooks::AbortReason::StopRequested);
                    }
                    check(&destination, replaced)
                },
                async {
                    log("recheck");
                    if change == DragChange::TakeoverDuringRollback {
                        safety.record_physical_input();
                    }
                    check(
                        &source,
                        matches!(change, DragChange::ReplacedSource | DragChange::AfterDown),
                    )
                },
                || {
                    log("rollback");
                    Ok(())
                },
                |events| {
                    for event in events {
                        if event.r#type == INPUT_KEYBOARD {
                            let key = unsafe { event.Anonymous.ki };
                            assert_eq!(key.wVk, VK_ESCAPE);
                            assert_eq!(key.dwExtraInfo, SKYSTRIKE_EXTRA_INFO);
                            log(if key.dwFlags.contains(KEYEVENTF_KEYUP) {
                                "escape-up"
                            } else {
                                "escape-down"
                            });
                        } else {
                            assert_eq!(event.r#type, INPUT_MOUSE);
                            assert_eq!(unsafe { event.Anonymous.mi.dwFlags }, MOUSEEVENTF_LEFTUP);
                            assert_eq!(
                                unsafe { event.Anonymous.mi.dwExtraInfo },
                                SKYSTRIKE_EXTRA_INFO
                            );
                            log("left-up");
                        }
                    }
                    events.len()
                },
                || {
                    log("unclip");
                    true
                },
            )
            .await;
        assert_eq!(result.is_ok(), change == DragChange::None);
        assert!(safety.take_drag(turn).is_none());
        guard.cleanup(
            |_| panic!("duplicate release"),
            |_| panic!("duplicate unclip"),
            |_| panic!("must not restore via SendInput or SetCursorPos"),
        );
        trace.into_inner()
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn changed_drop_endpoint_cancels_before_release_and_rechecks_before_rollback() {
        assert_eq!(
            drag_trace(DragChange::Destination).await,
            [
                "source",
                "move",
                "destination",
                "escape-down",
                "escape-up",
                "left-up",
                "recheck",
                "rollback",
            ]
        );
        assert_eq!(
            drag_trace(DragChange::None).await,
            ["source", "move", "destination", "left-up"]
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn takeover_during_drop_verification_cancels_without_restoring_pointer() {
        for change in [DragChange::Takeover, DragChange::Abort] {
            assert_eq!(
                drag_trace(change).await,
                [
                    "source",
                    "move",
                    "destination",
                    "escape-down",
                    "escape-up",
                    "left-up"
                ]
            );
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn cancelled_drag_releases_an_acquired_clip_exactly_once() {
        assert_eq!(
            drag_trace(DragChange::ClippedTakeover).await,
            [
                "source",
                "move",
                "destination",
                "escape-down",
                "escape-up",
                "left-up",
                "unclip",
            ]
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn replaced_drag_source_or_late_takeover_forbids_rollback() {
        for change in [
            DragChange::ReplacedSource,
            DragChange::TakeoverDuringRollback,
        ] {
            assert_eq!(
                drag_trace(change).await,
                [
                    "source",
                    "move",
                    "destination",
                    "escape-down",
                    "escape-up",
                    "left-up",
                    "recheck",
                ]
            );
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn replaced_source_immediately_after_mouse_down_prevents_drag_movement() {
        assert_eq!(
            drag_trace(DragChange::AfterDown).await,
            ["source", "escape-down", "escape-up", "left-up", "recheck",]
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn short_click_counts_only_a_successfully_released_pair() {
        for (responses, expected) in [([0, 0, 0], 0), ([1, 0, 0], 0), ([1, 0, 1], 1)] {
            let mut replies = responses.into_iter();
            let progress = AtomicU8::default();
            let result = verified_presses(
                3,
                &progress,
                || async { Ok(()) },
                |receipt| send_click_with(MouseButton::Right, receipt, |_| replies.next().unwrap()),
            )
            .await;
            assert!(result.is_err());
            assert_eq!(progress.load(Ordering::Acquire), expected);
            assert_eq!(
                matches!(
                    result,
                    Err(WinError::PartialGesture {
                        sent: 1,
                        total: 3,
                        ..
                    })
                ),
                expected == 1
            );
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn repeated_clicks_stop_on_replacement_or_consumed_takeover() {
        use std::cell::Cell;
        use windows::Win32::UI::Accessibility::UIA_ButtonControlTypeId;
        for (replace, takeover) in [(false, false), (true, false), (false, true)] {
            let safety = SafetyHookState::new();
            safety.set_driving(true);
            let injector = WinInputInjector::new(safety.clone());
            let hit = point_control(UIA_ButtonControlTypeId, 1, "Open");
            let target = PointerTarget {
                approved: None,
                hit: vec![hit],
                baseline: None,
                surface_policy: SurfacePixelPolicy::StrictExact,
            };
            let presses = Cell::new(0);
            let result = verified_presses(
                3,
                &AtomicU8::default(),
                || async {
                    injector.ensure_safe()?;
                    let mut live = target.hit.clone();
                    if replace && presses.get() > 0 {
                        live[0].runtime_id.push(2);
                    }
                    verify_coordinate_hit(&target, &live, |_| panic!("unexpected capture"))
                },
                |receipt| {
                    presses.set(presses.get() + 1);
                    receipt.fetch_add(1, Ordering::Release);
                    if takeover {
                        safety.record_physical_input();
                        safety.take_physical_takeover();
                    }
                    Ok(())
                },
            )
            .await;
            assert_eq!(result.is_err(), replace || takeover);
            if replace || takeover {
                assert!(matches!(
                    result,
                    Err(WinError::PartialGesture {
                        sent: 1,
                        total: 3,
                        ..
                    })
                ));
            }
            assert_eq!(presses.get(), if replace || takeover { 1 } else { 3 });
        }
    }

    #[cfg(windows)]
    async fn assert_surface_blocks_press(
        hit: Vec<PointControl>,
        masked_before: bool,
        masked_after: bool,
    ) {
        use std::cell::Cell;
        assert!(needs_patch(&hit, None).unwrap());
        let rect = crate::capture::CaptureRect::centered_around(50, 15, 2, 2);
        let mut base = PatchDigest::from_bgra(rect, vec![0; 16]).unwrap();
        base.redacted = masked_before;
        let mut after =
            PatchDigest::from_bgra(rect, vec![u8::from(!masked_before && !masked_after); 16])
                .unwrap();
        after.redacted = masked_after;
        let target = PointerTarget {
            approved: None,
            hit,
            baseline: Some(base),
            surface_policy: SurfacePixelPolicy::StrictExact,
        };
        let pressed = Cell::new(false);
        let result = verified_presses(
            1,
            &AtomicU8::default(),
            || async { verify_coordinate_hit(&target, &target.hit, |_| Ok(after.clone())) },
            |receipt| {
                pressed.set(true);
                receipt.fetch_add(1, Ordering::Release);
                Ok(())
            },
        )
        .await;
        assert!(result.is_err() && !pressed.get());
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn scrolling_canvas_with_stable_runtime_id_requires_unchanged_pixels() {
        use windows::Win32::UI::Accessibility::*;
        for role in [UIA_CustomControlTypeId, UIA_PaneControlTypeId] {
            let mut canvas = point_control(role, 1, "Canvas");
            canvas.container_patterns = 1; // ScrollPattern only
            canvas.focusable = true;
            assert_surface_blocks_press(vec![canvas], false, false).await;
        }
    }

    #[cfg(windows)]
    async fn assert_only_unchanged_pixels_allow_press(control: PointControl) {
        use std::cell::Cell;
        let rect = crate::capture::CaptureRect::centered_around(50, 15, 2, 2);
        let base = PatchDigest::from_bgra(rect, vec![0; 16]).unwrap();
        let changed = PatchDigest::from_bgra(rect, vec![1; 16]).unwrap();
        let mut masked = base.clone();
        masked.redacted = true;
        let hit = vec![control];
        assert!(needs_patch(&hit, None).unwrap());
        let target = PointerTarget {
            hit,
            approved: None,
            baseline: Some(base.clone()),
            surface_policy: SurfacePixelPolicy::StrictExact,
        };
        for after in [
            Ok(changed),
            Err("capture unavailable".into()),
            Ok(masked),
            Ok(base.clone()),
        ] {
            let allowed = after.as_ref() == Ok(&base);
            let pressed = Cell::new(false);
            let result = move_then_press(
                || Ok(()),
                async { verify_coordinate_hit(&target, &target.hit, |_| after) },
                || {
                    pressed.set(true);
                    Ok(())
                },
            )
            .await;
            assert_eq!(result.is_ok(), allowed);
            assert_eq!(pressed.get(), allowed);
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn mixed_scroll_and_value_surfaces_block_changed_unavailable_or_masked_pixels() {
        use windows::Win32::UI::Accessibility::*;
        for role in [
            UIA_CustomControlTypeId,
            UIA_PaneControlTypeId,
            UIA_GroupControlTypeId,
            UIA_WindowControlTypeId,
            UIA_DocumentControlTypeId,
        ] {
            let mut canvas = point_control(role, 1, "Canvas");
            canvas.container_patterns = 1; // ScrollPattern
            canvas.action_patterns = 1 << 3; // ValuePattern
            assert_only_unchanged_pixels_allow_press(canvas).await;
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn direct_scroll_and_value_list_requires_post_move_pixels() {
        use windows::Win32::UI::Accessibility::UIA_ListControlTypeId;
        let mut list = point_control(UIA_ListControlTypeId, 1, "Rows");
        list.container_patterns = 1; // ScrollPattern
        list.action_patterns = 8; // ValuePattern
        assert_only_unchanged_pixels_allow_press(list).await;
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn direct_patternless_table_requires_post_move_pixels() {
        use windows::Win32::UI::Accessibility::UIA_TableControlTypeId;
        let table = point_control(UIA_TableControlTypeId, 1, "Rows");
        assert_only_unchanged_pixels_allow_press(table).await;
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn direct_owner_drawn_container_hits_need_pixels_but_discrete_children_do_not() {
        use windows::Win32::UI::Accessibility::*;
        for role in [
            UIA_ListControlTypeId,
            UIA_TreeControlTypeId,
            UIA_DataGridControlTypeId,
            UIA_TableControlTypeId,
        ] {
            let mut container = point_control(role, 1, "Rows");
            container.container_patterns = 1;
            assert_surface_blocks_press(vec![container], false, false).await;
        }
        for role in [
            UIA_ListItemControlTypeId,
            UIA_TreeItemControlTypeId,
            UIA_ButtonControlTypeId,
            UIA_CheckBoxControlTypeId,
            UIA_MenuItemControlTypeId,
            UIA_EditControlTypeId,
            UIA_ComboBoxControlTypeId,
        ] {
            let mut child = point_control(role, 2, "Child");
            child.container_patterns = 1;
            child.action_patterns = 1 << 3;
            assert!(!needs_patch(&[child], None).unwrap());
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn document_hosted_image_and_text_require_unchanged_pixels() {
        use windows::Win32::UI::Accessibility::*;
        for role in [UIA_ImageControlTypeId, UIA_TextControlTypeId] {
            let mut leaf = point_control(role, 2, "Chart");
            leaf.focusable = true;
            assert!(leaf.surface());
            assert_surface_blocks_press(
                vec![
                    point_control(role, 2, "Chart"),
                    point_control(UIA_DocumentControlTypeId, 1, "Document"),
                ],
                false,
                false,
            )
            .await;
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn masked_surfaces_never_accept_matching_pixels() {
        use windows::Win32::UI::Accessibility::UIA_PaneControlTypeId;
        for (before, after) in [(true, true), (true, false), (false, true)] {
            assert_surface_blocks_press(
                vec![point_control(UIA_PaneControlTypeId, 1, "")],
                before,
                after,
            )
            .await;
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn hover_delete_button_inside_approved_list_item_blocks_mouse_down() {
        use std::cell::Cell;
        use windows::Win32::UI::Accessibility::*;
        let row = UiElement {
            runtime_id: vec![42, 1],
            name: "Report".into(),
            control_type: "ListItem".into(),
            bounds: [0, 0, 100, 30],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        };
        let label = point_control(UIA_TextControlTypeId, 2, "Report");
        let mut clickable_image = point_control(UIA_ImageControlTypeId, 3, "Icon");
        clickable_image.action_patterns = 1;
        for (child, allowed) in [
            (label.clone(), true),
            (point_control(UIA_ImageControlTypeId, 3, "Icon"), true),
            (point_control(UIA_GroupControlTypeId, 4, ""), true),
            (point_control(UIA_PaneControlTypeId, 5, ""), true),
            (point_control(UIA_ButtonControlTypeId, 6, "Delete"), false),
            (point_control(UIA_ButtonControlTypeId, 7, "Report"), false),
            (point_control(UIA_HyperlinkControlTypeId, 8, "More"), false),
            (clickable_image, false),
        ] {
            let moved = Cell::new(false);
            let pressed = Cell::new(false);
            label.check_descendant(&row).unwrap();
            let result = move_then_press(
                || {
                    moved.set(true);
                    Ok(())
                },
                async {
                    assert!(moved.get());
                    // A passive label may be nested inside the newly revealed action.
                    label.check_descendant(&row)?;
                    child.check_descendant(&row)?;
                    assert!(exact_control(
                        &row,
                        &[42, 1],
                        "Report",
                        "ListItem",
                        row.bounds
                    ));
                    Ok(())
                },
                || {
                    pressed.set(true);
                    Ok(())
                },
            )
            .await;
            assert_eq!(result.is_ok(), allowed, "{child:?}");
            assert_eq!(pressed.get(), allowed);
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn coordinate_click_rechecks_identity_sensitive_controls_and_canvas_before_mouse_down() {
        use std::cell::Cell;
        use windows::Win32::UI::Accessibility::*;
        let rect = crate::capture::CaptureRect::centered_around(50, 15, 2, 2);
        let patch = PatchDigest::from_bgra(rect, vec![0; 16]).unwrap();
        let mut canvas = point_control(UIA_CustomControlTypeId, 1, "");
        canvas.focusable = true;
        assert!(needs_patch(std::slice::from_ref(&canvas), None).unwrap());
        canvas.runtime_id.clear();
        let action = point_control(UIA_ButtonControlTypeId, 2, "More");
        let replacement = point_control(UIA_ButtonControlTypeId, 3, "More");
        let sensitive = point_control(UIA_ButtonControlTypeId, 2, "Delete");
        assert!(needs_patch(std::slice::from_ref(&sensitive), None).is_err());
        for (before, after, changed_pixels, allowed) in [
            (vec![action.clone()], vec![action.clone()], false, true),
            (vec![action.clone()], vec![replacement], false, false),
            (vec![action.clone()], vec![sensitive], false, false),
            (vec![canvas.clone()], vec![action.clone()], false, false),
            (vec![], vec![action], false, false),
            (vec![canvas.clone()], vec![canvas], true, false),
            (vec![], vec![], false, true),
            (vec![], vec![], true, false),
        ] {
            let moved = Cell::new(false);
            let pressed = Cell::new(false);
            let target = PointerTarget {
                approved: None,
                baseline: needs_patch(&before, None).unwrap().then_some(patch.clone()),
                hit: before.clone(),
                surface_policy: SurfacePixelPolicy::StrictExact,
            };
            let result = move_then_press(
                || {
                    moved.set(true);
                    Ok(())
                },
                async {
                    assert!(moved.get());
                    verify_coordinate_hit(&target, &after, |_| {
                        PatchDigest::from_bgra(rect, vec![u8::from(changed_pixels); 16])
                            .map_err(|e| e.to_string())
                    })
                },
                || {
                    pressed.set(true);
                    Ok(())
                },
            )
            .await;
            assert_eq!(result.is_ok(), allowed, "{before:?} => {after:?}");
            assert_eq!(pressed.get(), allowed);
        }
        let mut target = PointerTarget {
            approved: None,
            hit: vec![],
            baseline: None,
            surface_policy: SurfacePixelPolicy::StrictExact,
        };
        assert!(verify_coordinate_hit(&target, &[], |_| Ok(patch.clone())).is_err());
        target.baseline = Some(patch);
        assert!(verify_coordinate_hit(&target, &[], |_| Err("capture failed".into())).is_err());
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn hover_replacement_blocks_mouse_down_even_with_identical_bounds_and_name() {
        use std::cell::Cell;
        let approved = UiElement {
            runtime_id: vec![42, 1],
            name: "Save".into(),
            control_type: "Button".into(),
            bounds: [10, 20, 40, 50],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        };
        for replacement in [false, true] {
            let hit = Cell::new([42, 1]);
            let pressed = Cell::new(false);
            let matches =
                || exact_control(&approved, &hit.get(), "Save", "Button", approved.bounds);
            assert!(matches());
            let result = move_then_press(
                || {
                    if replacement {
                        hit.set([42, 2]);
                    }
                    Ok(())
                },
                async {
                    matches()
                        .then_some(())
                        .ok_or_else(|| "different control".into())
                },
                || {
                    pressed.set(true);
                    Ok(())
                },
            )
            .await;
            assert_eq!(result.is_ok(), !replacement);
            assert_eq!(pressed.get(), !replacement);
        }
    }

    #[cfg(windows)]
    #[test]
    fn same_label_cannot_redirect_approved_control() {
        let el = UiElement {
            runtime_id: vec![42, -7, 1],
            name: "Delete".into(),
            control_type: "Button".into(),
            bounds: [10, 20, 40, 50],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        };
        assert!(exact_control(
            &el,
            &el.runtime_id,
            "Delete",
            "Button",
            [11, 20, 40, 50]
        ));
        assert!(!exact_control(
            &el,
            &el.runtime_id,
            "Delete",
            "Button",
            [10, 40, 40, 70]
        ));
        assert!(!exact_control(
            &el,
            &el.runtime_id,
            "Delete",
            "SplitButton",
            el.bounds
        ));
        assert!(!exact_control(
            &el,
            &el.runtime_id,
            "Remove",
            "Button",
            el.bounds
        ));
        assert!(!exact_control(
            &el,
            &[42, -7, 2],
            "Delete",
            "Button",
            el.bounds
        ));
        assert!(!exact_control(&el, &[], "Delete", "Button", el.bounds));
        assert!(validate_text_target(&el).is_err());
        let mut field = el.clone();
        field.control_type = "Edit".into();
        assert!(validate_text_target(&field).is_ok());
        field.is_password = true;
        assert!(validate_text_target(&field).is_err());
        assert!(resolve_element_by_name(&[el.clone(), el], "Delete").is_err());
    }

    #[cfg(windows)]
    #[test]
    fn short_sends_release_only_the_inserted_prefix_without_real_input() {
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, MOUSEEVENTF_LEFTDOWN,
            MOUSEEVENTF_LEFTUP, VIRTUAL_KEY,
        };
        let key = |vk, up| INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: VIRTUAL_KEY(vk),
                    dwFlags: if up {
                        KEYEVENTF_KEYUP
                    } else {
                        Default::default()
                    },
                    ..Default::default()
                },
            },
        };
        let chord = [key(17, false), key(65, false), key(65, true), key(17, true)];
        for (accepted, expected) in [
            (0, vec![]),
            (1, vec![17]),
            (2, vec![65, 17]),
            (3, vec![17]),
            (4, vec![]),
        ] {
            let mut released = vec![];
            let result = send_with_cleanup(&chord, |events| {
                if events.len() == 4 {
                    return accepted;
                }
                let ki = unsafe { events[0].Anonymous.ki };
                assert!(ki.dwFlags.contains(KEYEVENTF_KEYUP));
                released.push(ki.wVk.0);
                1
            });
            assert_eq!(result.is_ok(), accepted == 4);
            assert_eq!(released, expected);
        }
        let mut released = false;
        assert!(
            send_with_cleanup(
                &[
                    mouse_event(MOUSEEVENTF_LEFTDOWN, 0),
                    mouse_event(MOUSEEVENTF_LEFTUP, 0)
                ],
                |events| {
                    if events.len() == 1 {
                        released = unsafe { events[0].Anonymous.mi.dwFlags == MOUSEEVENTF_LEFTUP };
                    }
                    1
                }
            )
            .is_err()
        );
        assert!(released);
    }

    #[cfg(windows)]
    #[test]
    fn partial_unicode_retries_release_and_reports_a_blocked_cleanup() {
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE,
        };
        let pair = [KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP].map(|flags| INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wScan: 0xd83c,
                    dwFlags: flags,
                    ..Default::default()
                },
            },
        });
        for blocked in [false, true] {
            let mut retries = 0;
            let error = send_with_cleanup(&pair, |events| {
                if events.len() == 2 {
                    return 1;
                }
                let ki = unsafe { events[0].Anonymous.ki };
                assert_eq!(ki.wScan, 0xd83c);
                assert!(ki.dwFlags.contains(KEYEVENTF_UNICODE | KEYEVENTF_KEYUP));
                retries += 1;
                usize::from(!blocked && retries == 2)
            })
            .unwrap_err();
            assert_eq!(retries, 2);
            assert_eq!(error.contains("emergency release also blocked"), blocked);
        }
    }

    #[tokio::test]
    async fn invalid_private_expectations_and_cancelled_turns_fail_closed() {
        let safety = SafetyHookState::new();
        let injector = WinInputInjector::new(safety.clone());
        for cmd in [
            ActionCommand::ExpectWindow {
                title: "Editor".into(),
                timeout_ms: 100,
            },
            ActionCommand::ExpectText {
                text: "File".into(),
                timeout_ms: 100,
            },
            ActionCommand::ExpectGone {
                text: "File".into(),
                timeout_ms: 100,
            },
            ActionCommand::ExpectChange { timeout_ms: 100 },
        ] {
            assert!(matches!(
                injector.execute_checked(&cmd, &[], Some(-1), true).await,
                Err(WinError::PrivacyBlocked(_))
            ));
        }
        safety.set_driving(true);
        safety.record_physical_input();
        safety.take_physical_takeover();
        assert!(injector.ensure_safe().is_err());
        assert!(WinInputInjector::new(safety).ensure_safe().is_ok());
        assert!(check_uipi_for_hwnd(None).is_none());
        assert!(check_uipi_for_hwnd(Some(0)).is_none());
    }

    #[cfg(windows)]
    #[test]
    fn named_window_approval_rejects_replacement_and_stale_process_identity() {
        use windows::Win32::UI::WindowsAndMessaging::{CreateWindowExW, DestroyWindow, WS_POPUP};
        use windows::core::w;
        // These two windows share an owner and title. Neither is ever shown or focused.
        let create = || unsafe {
            CreateWindowExW(
                Default::default(),
                w!("STATIC"),
                w!("SkyStrike confirmation fixture"),
                WS_POPUP,
                0,
                0,
                100,
                100,
                None,
                None,
                None,
                None,
            )
            .unwrap()
        };
        let a = create();
        let b = create();
        let hwnd = a.0 as isize;
        let mut approved = crate::uia_worker::window_identity(hwnd).unwrap();
        let hooks = SafetyHookState::new();
        let injector = WinInputInjector::new(hooks.clone()).with_named_window(approved.clone());
        assert!(injector.check_named_window(hwnd).is_ok());
        assert!(injector.check_named_window(b.0 as isize).is_err());
        approved.creation_time_100ns += 1;
        assert!(
            WinInputInjector::new(hooks)
                .with_named_window(approved)
                .check_named_window(hwnd)
                .is_err()
        );
        unsafe {
            DestroyWindow(a).unwrap();
            DestroyWindow(b).unwrap();
        }
        assert!(injector.check_named_window(hwnd).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn duplicate_visible_titles_are_not_resolved_by_z_order() {
        use windows::Win32::Foundation::HWND;
        let a = HWND(1 as _);
        let b = HWND(2 as _);
        assert_eq!(unique_visible_window("Notes", &[a]).unwrap(), a);
        assert!(unique_visible_window("Notes", &[a, b]).is_err());
        assert!(unique_visible_window("Notes", &[]).is_err());
    }

    #[test]
    fn launch_alias_requires_the_actual_catalog_name_before_follow_up() {
        let app = crate::app_index::ResolvedLaunch {
            launch_target: "mspaint.exe".into(),
            display_name: "Paint".into(),
            exe_stem: Some("mspaint".into()),
        };
        assert_eq!(
            verified_launch_stem("PAINT", &app).as_deref(),
            Some("mspaint")
        );
        assert_eq!(verified_launch_stem("pant", &app), None);
        assert_eq!(
            verified_launch_stem(
                "paint",
                &crate::app_index::ResolvedLaunch {
                    display_name: "Paint Studio".into(),
                    ..app
                }
            ),
            None
        );
    }
    #[test]
    fn installed_protocol_alias_is_exact_and_retains_shell_fallback() {
        let fixture = |name: &str| {
            Some(crate::app_index::ResolvedLaunch {
                launch_target: "fixture.lnk".into(),
                display_name: name.into(),
                exe_stem: None,
            })
        };
        assert!(installed_alias("discord:", |_| fixture("Discord")).is_some());
        assert!(installed_alias("discord:", |_| fixture("Discord Canary")).is_none());
        assert!(installed_alias("discord:", |_| None).is_none());
        assert!(installed_alias("ms-settings:", |_| panic!("not an app")).is_none());
    }
    #[test]
    fn multiple_new_launch_windows_are_terminal_with_or_without_a_process_handle() {
        let first = WindowIdentity {
            hwnd: 40,
            pid: 12,
            creation_time_100ns: 501,
        };
        for spawned_pid in [Some(first.pid), None] {
            let receipt = LaunchReceipt {
                before: vec![],
                started_100ns: 500,
                spawned_pid,
                resolved_exe_stem: None,
            };
            let second = WindowIdentity {
                hwnd: 41,
                pid: spawned_pid.unwrap_or(13),
                ..first
            };
            assert_eq!(receipt.resolve_candidates([]), LaunchResolution::Pending);
            assert_eq!(
                receipt.resolve_candidates([first]),
                if spawned_pid.is_some() {
                    LaunchResolution::Verified(first)
                } else {
                    LaunchResolution::UnprovenHandleless
                }
            );
            assert!(matches!(
                receipt.resolve_candidates([first, second]),
                LaunchResolution::Ambiguous(_)
            ));
        }
    }

    #[test]
    fn launch_rejects_preexisting_reused_and_unrelated_instances() {
        let receipt = LaunchReceipt {
            before: vec![(40, 12), (41, 21)],
            started_100ns: 500,
            spawned_pid: Some(22),
            resolved_exe_stem: None,
        };
        let new = WindowIdentity {
            hwnd: 42,
            pid: 22,
            creation_time_100ns: 510,
        };
        assert!(receipt.is_new(new));
        for wrong in [
            WindowIdentity { hwnd: 40, ..new },
            WindowIdentity { pid: 21, ..new },
            WindowIdentity { pid: 99, ..new },
            WindowIdentity {
                creation_time_100ns: 499,
                ..new
            },
        ] {
            assert!(!receipt.is_new(wrong));
        }
        let delegated = LaunchReceipt {
            spawned_pid: None,
            ..receipt
        };
        assert!(!delegated.is_new(WindowIdentity { pid: 12, ..new }));
        assert!(!delegated.is_new(WindowIdentity {
            creation_time_100ns: 1,
            ..new
        }));
    }

    #[test]
    fn launch_receipt_matches_both_spoken_and_resolved_exe_stem() {
        let receipt = LaunchReceipt {
            before: vec![],
            started_100ns: 500,
            spawned_pid: Some(22),
            resolved_exe_stem: Some("chrome".to_string()),
        };
        assert_eq!(receipt.resolved_exe_stem(), Some("chrome"));
        let window = WindowIdentity {
            hwnd: 5,
            pid: 22,
            creation_time_100ns: 501,
        };
        assert_eq!(
            receipt.resolve_candidates([window]),
            LaunchResolution::Verified(window)
        );
        for unrelated in [
            WindowIdentity { pid: 23, ..window },
            WindowIdentity {
                creation_time_100ns: 499,
                ..window
            },
        ] {
            assert_eq!(
                receipt.resolve_candidates([unrelated]),
                LaunchResolution::Pending
            );
        }
        assert!(receipt.process_matches_target("chrome.exe", "google"));
        assert!(receipt.process_matches_target("CHROME.EXE", "google"));
        assert!(!receipt.process_matches_target("notepad.exe", "google"));

        let direct = LaunchReceipt {
            resolved_exe_stem: None,
            ..receipt
        };
        assert!(direct.process_matches_target("blender.exe", "blender"));
        assert!(!direct.process_matches_target("chrome.exe", "blender"));
    }

    #[cfg(windows)]
    #[test]
    fn launch_missing_app_returns_clean_error_without_modal_dialog() {
        let safety = SafetyHookState::new();
        let injector = WinInputInjector::new(safety);
        let err = injector
            .launch("skystrike_nonexistent_app_zzzzqxj_999")
            .expect_err("nonexistent app should fail cleanly without OS dialog");
        assert!(
            err.contains("skystrike_nonexistent_app_zzzzqxj_999"),
            "unexpected error: {err}"
        );
    }

    /// Only use UIA on children of this nonactivating fixture. Never send system input.
    #[cfg(windows)]
    #[test]
    #[ignore = "requires a Windows desktop with UI Automation"]
    fn active_uia_dispatch_honors_physical_takeover_in_under_200ms() {
        use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
        use windows::Win32::UI::Shell::{DefSubclassProc, SetWindowSubclass};
        use windows::Win32::UI::WindowsAndMessaging::{
            BM_SETCHECK, BS_AUTOCHECKBOX, CreateWindowExW, DestroyWindow, DispatchMessageW, MSG,
            PM_REMOVE, PeekMessageW, SendMessageW, WINDOW_STYLE, WS_CHILD, WS_EX_NOACTIVATE,
            WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP, WS_VISIBLE,
        };
        use windows::core::w;
        let window = unsafe {
            CreateWindowExW(
                WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST,
                w!("STATIC"),
                w!("SkyStrike dispatch fixture"),
                WS_POPUP | WS_VISIBLE,
                10,
                10,
                180,
                140,
                None,
                None,
                None,
                None,
            )
        }
        .unwrap();
        unsafe {
            CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Fixture action"),
                WS_CHILD | WS_VISIBLE,
                4,
                4,
                160,
                40,
                Some(window),
                None,
                None,
                None,
            )
        }
        .unwrap();
        let checkbox = unsafe {
            CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Fixture checkbox"),
                WS_CHILD | WS_VISIBLE | WINDOW_STYLE(BS_AUTOCHECKBOX as u32),
                4,
                104,
                160,
                28,
                Some(window),
                None,
                None,
                None,
            )
        }
        .unwrap()
        .0 as isize;
        let field = unsafe {
            CreateWindowExW(
                Default::default(),
                w!("STATIC"),
                w!("Fixture label"),
                WS_CHILD | WS_VISIBLE,
                4,
                48,
                160,
                20,
                Some(window),
                None,
                None,
                None,
            )
            .unwrap();
            CreateWindowExW(
                Default::default(),
                w!("EDIT"),
                w!(""),
                WS_CHILD | WS_VISIBLE | windows::Win32::UI::WindowsAndMessaging::WS_TABSTOP,
                4,
                70,
                160,
                28,
                Some(window),
                None,
                None,
                None,
            )
            .unwrap()
        };
        // Stall the actual edit provider *inside* SetValue. A takeover must
        // stop waiting and prevent subsequent input without relying on the
        // provider to return or claiming that a delivered edit was undone.
        thread_local! {
            static ON_SET: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
        }
        unsafe extern "system" fn edit_proc(
            hwnd: HWND,
            msg: u32,
            w: WPARAM,
            l: LPARAM,
            _: usize,
            _: usize,
        ) -> LRESULT {
            if msg == windows::Win32::UI::WindowsAndMessaging::WM_SETTEXT
                && let Some(block) = ON_SET.take()
            {
                block();
            }
            unsafe { DefSubclassProc(hwnd, msg, w, l) }
        }
        assert!(unsafe { SetWindowSubclass(field, Some(edit_proc), 1, 0) }.as_bool());
        let active = SafetyHookState::new();
        active.set_driving(true);
        let takeover = active.clone();
        let (started, entered) = std::sync::mpsc::channel();
        let (release, blocked) = std::sync::mpsc::channel();
        ON_SET.set(Some(Box::new(move || {
            let _ = started.send(Instant::now());
            takeover.record_physical_input();
            let _ = blocked.recv_timeout(Duration::from_secs(2));
        })));
        let hwnd = window.0 as isize;
        let dispatch = std::thread::spawn(move || {
            let identity = crate::uia_worker::window_identity(hwnd).unwrap().identity();
            let hooks = SafetyHookState::new();
            hooks.set_driving(true);
            let injector = WinInputInjector::new(hooks.clone()).with_window(identity);
            let elements = crate::uia_worker::capture_uia_elements_for_hwnd(hwnd).unwrap();
            let edit = elements
                .iter()
                .find(|el| el.control_type == "Edit")
                .expect("fixture Edit");
            let guard = || injector.ensure_safe();
            let button = elements
                .iter()
                .find(|el| el.name == "Fixture action")
                .expect("fixture button");
            let (x, y) = button.center();
            dispatch_exact_control(hwnd, button, ControlOperation::VerifyPoint(x, y), guard)
                .unwrap();
            assert!(
                dispatch_exact_control(hwnd, edit, ControlOperation::VerifyPoint(x, y), guard)
                    .is_err()
            );
            let hit = with_uia_root(hwnd, |uia, root| {
                coordinate_hit_path(uia, root, x, y, &guard)
            })
            .unwrap();
            assert!(!needs_patch(&hit, Some(button)).unwrap());
            assert_eq!(hit.last().unwrap().runtime_id, button.runtime_id);
            eprintln!("Verified real Win32 button hit path and rejected mismatched Edit");
            let check = elements
                .iter()
                .find(|el| el.name == "Fixture checkbox")
                .expect("fixture checkbox");
            assert_eq!(check.is_checked, Some(false));
            unsafe {
                SendMessageW(HWND(checkbox as _), BM_SETCHECK, Some(WPARAM(1)), None);
            }
            let changed = crate::uia_worker::capture_uia_elements_for_hwnd(hwnd).unwrap();
            assert_eq!(
                changed
                    .iter()
                    .find(|el| el.runtime_id == check.runtime_id)
                    .unwrap()
                    .is_checked,
                Some(true)
            );
            let (cx, cy) = check.center();
            assert!(
                dispatch_exact_control(hwnd, check, ControlOperation::VerifyPoint(cx, cy), guard)
                    .is_err()
            );
            eprintln!("Live checkbox change invalidated the old approval");
            assert!(
                dispatch_exact_control(hwnd, edit, ControlOperation::VerifyFocus, guard).is_err()
            );
            let waiting = WinInputInjector::new(active).with_window(identity);
            let (tx, rx) = tokio::sync::oneshot::channel();
            let field = edit.clone();
            let worker = waiting.clone();
            let provider = std::thread::spawn(move || {
                let result = dispatch_exact_control(
                    hwnd,
                    &field,
                    ControlOperation::SetValue("verified".into()),
                    || worker.ensure_safe(),
                );
                let _ = tx.send(result);
            });
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .unwrap();
            let error = rt
                .block_on(waiting.await_uia(rx, Instant::now() + Duration::from_secs(2)))
                .unwrap_err();
            let elapsed = entered.try_recv().expect("entered SetValue").elapsed();
            assert!(error.contains("takeover"), "{error}");
            assert!(!provider.is_finished());
            release.send(()).unwrap();
            provider.join().unwrap();
            eprintln!("Blocked SetValue wait cancelled in {elapsed:?}");
            assert!(elapsed < Duration::from_millis(200));
            assert!(waiting.ensure_safe().is_err());
            let mut stale = edit.clone();
            stale.runtime_id[0] ^= 1;
            assert!(
                dispatch_exact_control(
                    hwnd,
                    &stale,
                    ControlOperation::SetValue("wrong".into()),
                    guard
                )
                .is_err()
            );
            let el = elements
                .into_iter()
                .find(|el| el.name == "Fixture action")
                .expect("fixture button");
            assert!(!el.runtime_id.is_empty());
            dispatch_exact_control(hwnd, &el, ControlOperation::Invoke, || {
                injector.ensure_safe()
            })
            .unwrap();
            let started = std::cell::Cell::new(None);
            let entered = std::cell::Cell::new(false);
            let error = dispatch_exact_control(hwnd, &el, ControlOperation::Invoke, || {
                // After the provider has fetched its matches, just before delivery.
                if entered.replace(true) {
                    started.set(Some(Instant::now()));
                    hooks.record_physical_input();
                }
                injector.ensure_safe()
            })
            .unwrap_err();
            let elapsed = started.get().unwrap().elapsed();
            assert!(error.contains("takeover"), "{error}");
            eprintln!("Active UIA dispatch cancelled in {elapsed:?}");
            assert!(elapsed < Duration::from_millis(200));
        });
        let mut msg = MSG::default();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !dispatch.is_finished() && Instant::now() < deadline {
            unsafe {
                while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                    DispatchMessageW(&msg);
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut text = [0u16; 32];
        let length = unsafe {
            let length = windows::Win32::UI::WindowsAndMessaging::GetWindowTextW(field, &mut text);
            DestroyWindow(window).unwrap();
            length as usize
        };
        assert!(dispatch.is_finished(), "UIA fixture timed out");
        dispatch.join().unwrap();
        assert_eq!(String::from_utf16_lossy(&text[..length]), "verified");
    }

    #[test]
    fn mouse_borrow_return_pos_preserves_hand_delta_and_filters_stale_or_huge_jumps() {
        // Stationary hand -> restores exact home.
        assert_eq!(
            compute_mouse_borrow_return_pos((100, 200), (800, 600), (800, 600)),
            (100, 200)
        );
        // Hand moved (+18, -12) during loan -> restores home + (+18, -12).
        assert_eq!(
            compute_mouse_borrow_return_pos((100, 200), (800, 600), (818, 588)),
            (118, 188)
        );
        // Stale cursor readout still reporting home -> delta ignored, restores home.
        assert_eq!(
            compute_mouse_borrow_return_pos((100, 200), (800, 600), (100, 200)),
            (100, 200)
        );
        // Implausible >200px jump -> delta ignored, restores home.
        assert_eq!(
            compute_mouse_borrow_return_pos((100, 200), (800, 600), (1050, 600)),
            (100, 200)
        );
        // Edge case: home == target and hand moved +10px -> preserves +10px.
        assert_eq!(
            compute_mouse_borrow_return_pos((500, 500), (500, 500), (510, 500)),
            (510, 500)
        );
    }

    #[test]
    fn mouse_borrow_waits_for_drag_release_preserves_delta_and_restores_on_abort() {
        use std::cell::{Cell, RefCell};

        // 1. User is actively dragging past 400ms -> yields cleanly without moving or clicking.
        let abort = AtomicBool::new(false);
        let mut waited = 0u64;
        let moved = Cell::new(false);
        let mut clicked = 0u8;
        let drag_err = click_with_mouse_borrow_with(
            500,
            400,
            MouseButton::Left,
            1,
            &abort,
            || true,
            || Some((100, 100)),
            |_, _| {
                moved.set(true);
                Ok(())
            },
            |_, _| moved.set(true),
            |_| {
                clicked += 1;
                Ok(())
            },
            |ms| waited += ms,
        )
        .unwrap_err();
        assert!(matches!(drag_err, WinError::Aborted(_)));
        assert_eq!(waited, MOUSE_BORROW_FREE_TIMEOUT_MS);
        assert!(!moved.get());
        assert_eq!(clicked, 0);

        // 2. User releases mouse after 30ms; hand drifts (+12, -7) during hover and (+3, +2)
        //    after click -> cursor returns to home + (+15, -5) and both clicks fire.
        let cursor = Cell::new((200, 300));
        let free_checks = Cell::new(0u32);
        let restored_to = Cell::new(None);
        let clicks_dispatched = RefCell::new(Vec::new());
        let mut sleep_log = Vec::new();
        let mut hover_nudge_done = false;
        let mut post_nudge_done = false;
        click_with_mouse_borrow_with(
            900,
            700,
            MouseButton::Left,
            2,
            &abort,
            || {
                let n = free_checks.get() + 1;
                free_checks.set(n);
                n <= 2
            },
            || Some(cursor.get()),
            |mx, my| {
                cursor.set((mx, my));
                Ok(())
            },
            |rx, ry| {
                cursor.set((rx, ry));
                restored_to.set(Some((rx, ry)));
            },
            |btn| {
                clicks_dispatched.borrow_mut().push(btn);
                Ok(())
            },
            |ms| {
                sleep_log.push(ms);
                let count = clicks_dispatched.borrow().len();
                if !hover_nudge_done && free_checks.get() > 2 && count == 0 {
                    // Simulate user hand nudging cursor during 15ms hover pause.
                    let (cx, cy) = cursor.get();
                    cursor.set((cx + 12, cy - 7));
                    hover_nudge_done = true;
                } else if !post_nudge_done && count == 2 {
                    // Simulate user hand nudging cursor during 25ms post-click pause.
                    let (cx, cy) = cursor.get();
                    cursor.set((cx + 3, cy + 2));
                    post_nudge_done = true;
                }
            },
        )
        .unwrap();
        assert_eq!(
            *clicks_dispatched.borrow(),
            vec![MouseButton::Left, MouseButton::Left]
        );
        assert_eq!(restored_to.get(), Some((215, 295)));

        // 3. Abort during 15ms hover pause -> never clicks, still restores cursor to home + delta.
        let abort_mid = AtomicBool::new(false);
        let cursor3 = Cell::new((50, 60));
        let restored3 = Cell::new(None);
        let mut clicked3 = 0u8;
        let err3 = click_with_mouse_borrow_with(
            600,
            500,
            MouseButton::Right,
            1,
            &abort_mid,
            || false,
            || Some(cursor3.get()),
            |mx, my| {
                cursor3.set((mx, my));
                Ok(())
            },
            |rx, ry| {
                restored3.set(Some((rx, ry)));
            },
            |_| {
                clicked3 += 1;
                Ok(())
            },
            |_| {
                cursor3.set((605, 496)); // +5, -4 hand drift before abort
                abort_mid.store(true, Ordering::Release);
            },
        )
        .unwrap_err();
        assert!(matches!(err3, WinError::Aborted(_)));
        assert_eq!(clicked3, 0);
        assert_eq!(restored3.get(), Some((55, 56)));
    }

    #[cfg(windows)]
    #[test]
    fn held_click_separates_down_and_up_and_always_releases_on_abort_or_retry() {
        use std::cell::{Cell, RefCell};
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            INPUT_MOUSE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN,
            MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP,
        };

        // 1. Happy path across all mouse buttons: down -> hold -> up, each in its own batch.
        for (button, expected_down, expected_up) in [
            (MouseButton::Left, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
            (
                MouseButton::Right,
                MOUSEEVENTF_RIGHTDOWN,
                MOUSEEVENTF_RIGHTUP,
            ),
            (
                MouseButton::Middle,
                MOUSEEVENTF_MIDDLEDOWN,
                MOUSEEVENTF_MIDDLEUP,
            ),
        ] {
            let log = RefCell::new(Vec::new());
            let receipt = AtomicU8::new(0);
            send_held_click_with(
                button,
                &receipt,
                |events| {
                    assert_eq!(events.len(), 1);
                    assert_eq!(events[0].r#type, INPUT_MOUSE);
                    let mi = unsafe { events[0].Anonymous.mi };
                    assert_eq!(mi.dwExtraInfo, SKYSTRIKE_EXTRA_INFO);
                    if mi.dwFlags == expected_down {
                        log.borrow_mut().push("down");
                    } else if mi.dwFlags == expected_up {
                        log.borrow_mut().push("up");
                    } else {
                        panic!("unexpected mouse flags: {:?}", mi.dwFlags);
                    }
                    1
                },
                || {
                    assert_eq!(receipt.load(Ordering::Acquire), 0);
                    log.borrow_mut().push("hold");
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(*log.borrow(), vec!["down", "hold", "up"]);
            assert_eq!(receipt.load(Ordering::Acquire), 1);
        }

        // 2. Blocked mouse-down never sleeps, never sends mouse-up, and never counts a click.
        let held_called = Cell::new(false);
        let send_calls = Cell::new(0);
        let receipt = AtomicU8::new(0);
        let err = send_held_click_with(
            MouseButton::Left,
            &receipt,
            |_| {
                send_calls.set(send_calls.get() + 1);
                0
            },
            || {
                held_called.set(true);
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.contains("mouse-down"));
        assert!(!held_called.get());
        assert_eq!(send_calls.get(), 1);
        assert_eq!(receipt.load(Ordering::Acquire), 0);

        // 3. Abort during hold STILL sends mouse-up immediately and records the completed pair.
        let log = RefCell::new(Vec::new());
        let receipt = AtomicU8::new(0);
        let err = send_held_click_with(
            MouseButton::Left,
            &receipt,
            |events| {
                let flags = unsafe { events[0].Anonymous.mi.dwFlags };
                log.borrow_mut().push(if flags == MOUSEEVENTF_LEFTDOWN {
                    "down"
                } else {
                    assert_eq!(flags, MOUSEEVENTF_LEFTUP);
                    "up"
                });
                1
            },
            || {
                log.borrow_mut().push("abort");
                Err("aborted during hold".into())
            },
        )
        .unwrap_err();
        assert_eq!(err, "aborted during hold");
        assert_eq!(*log.borrow(), vec!["down", "abort", "up"]);
        assert_eq!(receipt.load(Ordering::Acquire), 1);

        // 4. Transient mouse-up failure retries once and succeeds; double failure reports blocked cleanup.
        for (responses, expected_ok, expected_receipt, expect_blocked_msg) in
            [([1, 0, 1], true, 1, false), ([1, 0, 0], false, 0, true)]
        {
            let mut replies = responses.into_iter();
            let receipt = AtomicU8::new(0);
            let res = send_held_click_with(
                MouseButton::Right,
                &receipt,
                |_| replies.next().unwrap(),
                || Ok(()),
            );
            assert_eq!(res.is_ok(), expected_ok);
            assert_eq!(receipt.load(Ordering::Acquire), expected_receipt);
            if expect_blocked_msg {
                assert!(res.unwrap_err().contains("emergency release also blocked"));
            }
        }

        // 5. Panic inside hold still fires mouse-up via ReleaseOnDrop so the button is never stuck.
        let up_sent = AtomicBool::new(false);
        let receipt = AtomicU8::new(0);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = send_held_click_with(
                MouseButton::Left,
                &receipt,
                |events| {
                    if unsafe { events[0].Anonymous.mi.dwFlags } == MOUSEEVENTF_LEFTUP {
                        up_sent.store(true, Ordering::Release);
                    }
                    1
                },
                || -> Result<(), String> { panic!("simulated hold panic") },
            );
        }));
        assert!(panicked.is_err());
        assert!(up_sent.load(Ordering::Acquire));
        assert_eq!(receipt.load(Ordering::Acquire), 1);
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn lively_game_canvas_tolerates_hover_glow_while_keeping_static_and_redacted_strict() {
        use std::cell::Cell;
        use windows::Win32::UI::Accessibility::*;

        let rect = crate::capture::CaptureRect::centered_around(640, 360, 2, 2);
        let frame_a = PatchDigest::from_bgra(rect, vec![10; 16]).unwrap();
        let frame_b = PatchDigest::from_bgra(rect, vec![20; 16]).unwrap();
        let frame_c = PatchDigest::from_bgra(rect, vec![30; 16]).unwrap();
        let hover_glow = PatchDigest::from_bgra(rect, vec![240; 16]).unwrap();
        let mut masked = frame_a.clone();
        masked.redacted = true;

        // 1. Window class & interactive canvas sizing distinguish game/creative surfaces
        //    (including windowed Paint, Blender, games) from browsers, shell, and tiny popups.
        assert!(!is_non_game_window_class("POEWindowClass"));
        assert!(!is_non_game_window_class("UnrealWindow"));
        assert!(!is_non_game_window_class("MSPaintApp"));
        assert!(!is_non_game_window_class("GHOST_WindowClass"));
        assert!(is_non_game_window_class("Chrome_WidgetWin_1"));
        assert!(is_non_game_window_class("MozillaWindowClass"));
        assert!(is_non_game_window_class("ApplicationFrameWindow"));
        assert!(is_non_game_window_class("CabinetWClass"));
        assert!(is_non_game_window_class("#32770"));
        assert!(is_non_game_window_class("STATIC"));
        assert!(window_is_interactive_canvas(
            [0, 0, 2560, 1440],
            [0, 0, 2560, 1440]
        ));
        assert!(window_is_interactive_canvas(
            [100, 100, 1200, 800],
            [0, 0, 2560, 1440]
        ));
        assert!(!window_is_interactive_canvas(
            [100, 100, 300, 220],
            [0, 0, 2560, 1440]
        ));

        // 2. Continuously animating 3D game canvas (empty UIA hit OR plain top-level Window) is
        //    classified as LivelyGameCanvas even when pixels moved between approval and pre-move,
        //    and tolerates hover glow/tooltip pixel changes after move_pointer.
        let plain_game_window = point_control(UIA_WindowControlTypeId, 1, "Path of Exile 2");
        for hit in [vec![], vec![plain_game_window.clone()]] {
            let (bound, policy) = bind_surface_patch_with(
                &hit,
                None,
                Some(&frame_a),
                frame_b.clone(),
                false,
                |_| async { Ok(frame_c.clone()) },
            )
            .await
            .unwrap();
            assert_eq!(policy, SurfacePixelPolicy::LivelyGameCanvas);
            assert_eq!(bound, frame_c);

            let target = PointerTarget {
                approved: None,
                hit: hit.clone(),
                baseline: Some(bound),
                surface_policy: policy,
            };
            // Hover glow / tooltip / 3D animation changes pixels after move -> ALLOWED on live
            // unmasked capture with unchanged hit.
            assert!(verify_coordinate_hit(&target, &hit, |_| Ok(hover_glow.clone())).is_ok());
            // Masked/redacted frame after move (e.g. password manager popup) -> BLOCKED!
            assert!(verify_coordinate_hit(&target, &hit, |_| Ok(masked.clone())).is_err());
            // Capture failure -> BLOCKED!
            assert!(
                verify_coordinate_hit(&target, &hit, |_| Err("capture failed".into())).is_err()
            );
            // New UIA control appearing under cursor -> BLOCKED!
            let popup_btn = vec![point_control(UIA_ButtonControlTypeId, 9, "Confirm")];
            assert!(
                verify_coordinate_hit(&target, &popup_btn, |_| Ok(hover_glow.clone())).is_err()
            );
        }

        // 3. One-time pre-move screen change that stopped animating (popup) -> BLOCKED!
        assert!(
            bind_surface_patch_with(
                &[],
                None,
                Some(&frame_a),
                frame_b.clone(),
                true,
                |_| async { Ok(frame_b.clone()) },
            )
            .await
            .is_err()
        );

        // 4. Quiet fullscreen game window (zero pre-move change) -> LivelyGameCanvas so hover
        //    highlight + tooltip works; quiet non-fullscreen pane -> StrictExact so pixel drift blocks!
        let (fs_bound, fs_policy) = bind_surface_patch_with(
            std::slice::from_ref(&plain_game_window),
            None,
            Some(&frame_a),
            frame_a.clone(),
            true,
            |_| async { Ok(frame_a.clone()) },
        )
        .await
        .unwrap();
        assert_eq!(fs_policy, SurfacePixelPolicy::LivelyGameCanvas);
        let fs_target = PointerTarget {
            approved: None,
            hit: vec![plain_game_window.clone()],
            baseline: Some(fs_bound),
            surface_policy: fs_policy,
        };
        assert!(
            verify_coordinate_hit(&fs_target, &fs_target.hit, |_| Ok(hover_glow.clone())).is_ok()
        );

        let (static_bound, static_policy) = bind_surface_patch_with(
            std::slice::from_ref(&plain_game_window),
            None,
            Some(&frame_a),
            frame_a.clone(),
            false,
            |_| async { Ok(frame_a.clone()) },
        )
        .await
        .unwrap();
        assert_eq!(static_policy, SurfacePixelPolicy::StrictExact);
        let static_target = PointerTarget {
            approved: None,
            hit: vec![plain_game_window],
            baseline: Some(static_bound),
            surface_policy: static_policy,
        };
        assert!(
            verify_coordinate_hit(&static_target, &static_target.hit, |_| Ok(
                hover_glow.clone()
            ))
            .is_err()
        );

        // 5. Non-game containers (Document, List, Custom, scrollable Pane) NEVER enter
        //    LivelyGameCanvas, never run the lively probe, and fail closed even if policy were forced.
        let mut scrollable_pane = point_control(UIA_PaneControlTypeId, 2, "WebView");
        scrollable_pane.container_patterns = 1;
        for non_game in [
            scrollable_pane,
            point_control(UIA_DocumentControlTypeId, 3, "Browser"),
            point_control(UIA_ListControlTypeId, 4, "Items"),
            point_control(UIA_CustomControlTypeId, 5, "Canvas"),
        ] {
            let probe_called = Cell::new(false);
            let (bound, policy) = bind_surface_patch_with(
                std::slice::from_ref(&non_game),
                None,
                Some(&frame_a),
                frame_a.clone(),
                true,
                |_| {
                    probe_called.set(true);
                    async { Ok(frame_b.clone()) }
                },
            )
            .await
            .unwrap();
            assert!(!probe_called.get());
            assert_eq!(policy, SurfacePixelPolicy::StrictExact);
            let forced_target = PointerTarget {
                approved: None,
                hit: vec![non_game],
                baseline: Some(bound),
                surface_policy: SurfacePixelPolicy::LivelyGameCanvas,
            };
            assert!(
                verify_coordinate_hit(&forced_target, &forced_target.hit, |_| Ok(
                    hover_glow.clone()
                ))
                .is_err()
            );
        }

        // 6. Redacted probe before move always fails closed.
        assert!(
            bind_surface_patch_with(&[], None, None, frame_a, true, |_| async { Ok(masked) })
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn interactive_canvas_input_allows_non_password_foreground_input_and_rejects_passwords_or_default()
     {
        let make_el = |control_type: &str, is_password: bool, is_enabled: bool| UiElement {
            runtime_id: vec![42, 7],
            name: "Search".into(),
            control_type: control_type.into(),
            bounds: [10, 10, 200, 40],
            is_enabled,
            is_password,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        };
        let edit = make_el("Edit", false, true);
        let pane = make_el("Pane", false, true);
        let password = make_el("Edit", true, true);
        let disabled = make_el("Edit", false, false);

        // 1. Default (`interactive_canvas_input == false`): empty UIA / missing focus / Pane focus
        //    all fail closed, preserving all Wave 9/10 invariants.
        assert!(select_type_dispatch(None, &[], false).is_err());
        assert!(select_type_dispatch(Some(&pane), std::slice::from_ref(&pane), false).is_err());
        assert!(select_press_dispatch(None, &[], false).is_err());
        assert_eq!(
            select_type_dispatch(Some(&edit), std::slice::from_ref(&edit), false).unwrap(),
            TypeDispatch::AdaptiveUia(&edit)
        );
        assert_eq!(
            select_press_dispatch(Some(&edit), std::slice::from_ref(&edit), false).unwrap(),
            PressDispatch::VerifiedUia(&edit)
        );

        // 2. With `interactive_canvas_input == true`:
        //    - Valid UIA Edit still uses the strict AdaptiveUia / VerifiedUia path.
        assert_eq!(
            select_type_dispatch(Some(&edit), std::slice::from_ref(&edit), true).unwrap(),
            TypeDispatch::AdaptiveUia(&edit)
        );
        assert_eq!(
            select_press_dispatch(Some(&edit), std::slice::from_ref(&edit), true).unwrap(),
            PressDispatch::VerifiedUia(&edit)
        );
        //    - Missing UIA Edit (empty snapshot or Chrome webpage Pane) falls back to ForegroundCanvas.
        assert_eq!(
            select_type_dispatch(None, &[], true).unwrap(),
            TypeDispatch::ForegroundCanvas
        );
        assert_eq!(
            select_type_dispatch(Some(&pane), std::slice::from_ref(&pane), true).unwrap(),
            TypeDispatch::ForegroundCanvas
        );
        assert_eq!(
            select_press_dispatch(None, &[], true).unwrap(),
            PressDispatch::ForegroundCanvas
        );
        //    - Password or disabled fields ALWAYS fail closed even when interactive_canvas_input is true.
        assert!(select_type_dispatch(Some(&password), &[], true).is_err());
        assert!(
            select_type_dispatch(Some(&password), std::slice::from_ref(&password), true).is_err()
        );
        assert!(select_type_dispatch(Some(&disabled), &[], true).is_err());
        assert!(select_press_dispatch(Some(&password), &[], true).is_err());
        assert!(select_press_dispatch(Some(&disabled), &[], true).is_err());

        // 3. End-to-end injector gate on a real non-foreground Win32 fixture HWND:
        //    - Default injector rejects Type/Press/Scroll with empty ui_elements at the snapshot gate.
        //    - `with_interactive_canvas_input(true)` passes the empty snapshot gate and still enforces
        //      foreground HWND identity (`WinError::Aborted("Foreground target changed")`).
        //    - `background_mode == true` STILL fails closed even with `with_interactive_canvas_input(true)`.
        #[cfg(windows)]
        {
            use windows::Win32::UI::WindowsAndMessaging::{
                CreateWindowExW, DestroyWindow, WS_POPUP,
            };
            use windows::core::w;
            let fixture = unsafe {
                CreateWindowExW(
                    Default::default(),
                    w!("STATIC"),
                    w!("SkyStrike canvas input fixture"),
                    WS_POPUP,
                    0,
                    0,
                    100,
                    100,
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap()
            };
            let hwnd = fixture.0 as isize;
            let identity = crate::uia_worker::window_identity(hwnd).unwrap();
            let safety = SafetyHookState::new();
            let default_injector =
                WinInputInjector::new(safety.clone()).with_window(identity.identity());
            let canvas_injector = WinInputInjector::new(safety.clone())
                .with_window(identity.identity())
                .with_interactive_canvas_input(true);
            let private_canvas_injector = WinInputInjector::new(safety)
                .with_private_window(identity)
                .with_interactive_canvas_input(true);

            for cmd in [
                ActionCommand::Type {
                    text: "poe2".into(),
                },
                ActionCommand::Press {
                    combo: "Enter".into(),
                },
                ActionCommand::Scroll {
                    x: None,
                    y: None,
                    dx: 0,
                    dy: -120,
                },
            ] {
                let err_default = default_injector
                    .execute_checked(&cmd, &[], Some(hwnd), false)
                    .await
                    .unwrap_err();
                assert!(
                    matches!(&err_default, WinError::Os(msg) if msg.contains("live target snapshot")),
                    "expected snapshot gate error for default injector, got {err_default:?}"
                );
                let err_canvas = canvas_injector
                    .execute_checked(&cmd, &[], Some(hwnd), false)
                    .await
                    .unwrap_err();
                assert!(
                    matches!(&err_canvas, WinError::Aborted(msg) if msg.contains("Foreground target changed")),
                    "expected foreground check after passing snapshot gate, got {err_canvas:?}"
                );
                assert!(
                    private_canvas_injector
                        .execute_checked(&cmd, &[], Some(hwnd), true)
                        .await
                        .is_err()
                );
            }
            unsafe {
                DestroyWindow(fixture).unwrap();
            }

            // 4. Foreground canvas Unicode typing batches with 4ms pacing and per-batch foreground check.
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                INPUT_KEYBOARD, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE,
            };
            let payload = "a".repeat(TYPE_BATCH_UNITS + 5);
            let mut sent_batches = Vec::new();
            let mut delays = Vec::new();
            let mut fg_checks = 0usize;
            type_foreground_canvas_with(
                &payload,
                || {
                    fg_checks += 1;
                    Ok(())
                },
                |events| {
                    for ev in events {
                        assert_eq!(ev.r#type, INPUT_KEYBOARD);
                        let ki = unsafe { ev.Anonymous.ki };
                        assert_eq!(ki.dwExtraInfo, SKYSTRIKE_EXTRA_INFO);
                        assert!(ki.dwFlags.contains(KEYEVENTF_UNICODE));
                    }
                    assert!(unsafe { events[1].Anonymous.ki.dwFlags.contains(KEYEVENTF_KEYUP) });
                    sent_batches.push(events.len() / 2);
                    Ok(())
                },
                |ms| {
                    delays.push(ms);
                    async {}
                },
            )
            .await
            .unwrap();
            assert_eq!(sent_batches, vec![TYPE_BATCH_UNITS, 5]);
            assert_eq!(delays, vec![CANVAS_TYPE_BATCH_DELAY_MS]);
            assert_eq!(fg_checks, 4); // initial + before batch 1 + before batch 2 + final

            // 5. Foreground loss before batch 2 aborts before dispatching batch 2.
            let mut checks = 0usize;
            let mut batches_dispatched = 0usize;
            let err = type_foreground_canvas_with(
                &payload,
                || {
                    checks += 1;
                    if checks >= 3 {
                        Err("Foreground target changed".into())
                    } else {
                        Ok(())
                    }
                },
                |_| {
                    batches_dispatched += 1;
                    Ok(())
                },
                |_| async {},
            )
            .await
            .unwrap_err();
            assert_eq!(err, "Foreground target changed");
            assert_eq!(batches_dispatched, 1);
        }
    }

    #[cfg(windows)]
    #[test]
    fn unsupported_visibility_only_accepts_a_proven_focused_editor() {
        assert!(editor_visibility(None, true, || true));
        assert!(!editor_visibility(None, false, || true));
        assert!(!editor_visibility(None, true, || false));
        assert!(!editor_visibility(Some(true), true, || panic!()));
        assert!(editor_visibility(Some(false), true, || panic!()));
    }

    #[cfg(windows)]
    #[test]
    fn verified_reaim_sends_at_most_one_click() {
        use std::cell::Cell;
        for persistent in [true, false] {
            let moves = Cell::new(0);
            let sent = Cell::new(0);
            let cursor = Cell::new((10, 15));
            let result = click_with_mouse_borrow_with(
                50,
                40,
                MouseButton::Left,
                1,
                &AtomicBool::new(false),
                || false,
                || Some(cursor.get()),
                |x, y| {
                    moves.set(moves.get() + 1);
                    cursor.set((
                        if persistent || moves.get() == 1 {
                            x - 6
                        } else {
                            x
                        },
                        y,
                    ));
                    Ok(())
                },
                |_, _| {},
                |_| {
                    assert_eq!(cursor.get(), (50, 40));
                    sent.set(sent.get() + 1);
                    Ok(())
                },
                |_| {},
            );
            assert_eq!(moves.get(), 2);
            assert_eq!(result.is_ok(), !persistent);
            assert_eq!(sent.get(), if persistent { 0 } else { 1 });
        }
    }

    #[test]
    fn cursor_tolerance_absorbs_1px_quantization_and_rejects_drift() {
        assert!(cursor_within_tolerance((100, 200), (100, 200)));
        assert!(cursor_within_tolerance((101, 199), (100, 200)));
        assert!(cursor_within_tolerance((99, 201), (100, 200)));
        assert!(cursor_within_tolerance((-1280, 720), (-1279, 721)));
        assert!(!cursor_within_tolerance((102, 200), (100, 200)));
        assert!(!cursor_within_tolerance((100, 198), (100, 200)));
        assert!(!cursor_within_tolerance((i32::MIN, 0), (i32::MAX, 0)));

        // Trimmed click/probe timing keeps >= 16.7ms 60fps hold while cutting stacked latency.
        assert_eq!(CLICK_HOVER_SETTLE_MS, 12);
        assert_eq!(CLICK_HOLD_MS, 20);
        #[cfg(windows)]
        assert_eq!(LIVELY_SURFACE_PROBE_MS, 12);
    }

    #[cfg(windows)]
    #[test]
    fn click_hover_settle_and_hold_are_gated_strictly_to_lively_game_canvas() {
        assert_eq!(SurfacePixelPolicy::StrictExact.hover_settle_ms(), 0);
        assert_eq!(SurfacePixelPolicy::StrictExact.hold_ms(), 0);
        assert_eq!(
            SurfacePixelPolicy::LivelyGameCanvas.hover_settle_ms(),
            CLICK_HOVER_SETTLE_MS
        );
        assert_eq!(
            SurfacePixelPolicy::LivelyGameCanvas.hold_ms(),
            CLICK_HOLD_MS
        );

        // Standard desktop/Chrome/Electron/Win32 UIA (`StrictExact`): 0 ms synthetic hold,
        // single atomic [down, up] SendInput call, sleep_hold never invoked.
        let desktop_receipt = AtomicU8::new(0);
        let mut desktop_batches = Vec::new();
        let mut desktop_hold_called = false;
        dispatch_click_for_policy_with(
            SurfacePixelPolicy::StrictExact,
            MouseButton::Left,
            &desktop_receipt,
            |events| {
                desktop_batches.push(events.len());
                events.len()
            },
            |_| {
                desktop_hold_called = true;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(desktop_receipt.load(Ordering::Acquire), 1);
        assert_eq!(desktop_batches, vec![2]);
        assert!(!desktop_hold_called);

        // DirectX/Vulkan game (`LivelyGameCanvas`): separate down + 20 ms hold + up.
        let game_receipt = AtomicU8::new(0);
        let mut game_batches = Vec::new();
        let mut game_hold_ms = None;
        dispatch_click_for_policy_with(
            SurfacePixelPolicy::LivelyGameCanvas,
            MouseButton::Left,
            &game_receipt,
            |events| {
                game_batches.push(events.len());
                events.len()
            },
            |ms| {
                game_hold_ms = Some(ms);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(game_receipt.load(Ordering::Acquire), 1);
        assert_eq!(game_batches, vec![1, 1]);
        assert_eq!(game_hold_ms, Some(CLICK_HOLD_MS));
    }

    #[tokio::test]
    async fn freehand_canvas_drag_interpolates_10_smooth_steps_and_aborts_immediately() {
        use std::cell::RefCell;

        // 1. Happy path: 10 smooth steps of 4ms (40ms total), checking safety on every step.
        let moves = RefCell::new(Vec::new());
        let checks = RefCell::new(Vec::new());
        let sleeps = RefCell::new(Vec::new());
        run_freehand_drag_steps_with(
            100,
            200,
            300,
            400,
            FREEHAND_DRAG_STEPS,
            FREEHAND_DRAG_STEP_MS,
            |x, y| {
                checks.borrow_mut().push((x, y));
                Ok(())
            },
            |x, y| {
                moves.borrow_mut().push((x, y));
                Ok(())
            },
            |ms| {
                sleeps.borrow_mut().push(ms);
                async {}
            },
        )
        .await
        .unwrap();

        assert_eq!(moves.borrow().len(), FREEHAND_DRAG_STEPS);
        assert_eq!(moves.borrow().first().copied(), Some((116, 216)));
        assert_eq!(moves.borrow().last().copied(), Some((300, 400)));
        assert_eq!(checks.borrow().len(), FREEHAND_DRAG_STEPS + 1); // step checks + final endpoint check
        assert_eq!(
            sleeps.borrow().iter().sum::<u64>(),
            FREEHAND_DRAG_STEPS as u64 * FREEHAND_DRAG_STEP_MS
        );
        assert!(
            sleeps
                .borrow()
                .iter()
                .all(|&ms| ms == FREEHAND_DRAG_STEP_MS)
        );

        // 2. Mid-stroke physical takeover / Esc×2 aborts immediately before completing the stroke.
        let safety = SafetyHookState::new();
        safety.set_driving(true);
        let injector = WinInputInjector::new(safety.clone());
        let mut dispatched = 0usize;
        let err = run_freehand_drag_steps_with(
            100,
            200,
            300,
            400,
            FREEHAND_DRAG_STEPS,
            FREEHAND_DRAG_STEP_MS,
            |_, _| injector.ensure_safe(),
            |_, _| {
                dispatched += 1;
                if dispatched == 4 {
                    safety.record_physical_input();
                }
                Ok(())
            },
            |_| async {},
        )
        .await
        .unwrap_err();
        assert!(err.contains("takeover"), "unexpected error: {err}");
        assert_eq!(dispatched, 4);

        // 3. Password/masked rectangle hit detection with +4px padding.
        let masks = [[400, 300, 600, 500]];
        assert!(point_in_padded_rects(
            396,
            300,
            &masks,
            crate::capture::PASSWORD_REDACT_PADDING_PX
        ));
        assert!(!point_in_padded_rects(
            395,
            300,
            &masks,
            crate::capture::PASSWORD_REDACT_PADDING_PX
        ));

        // 4. Multi-point freehand polyline stroke traces every waypoint continuously and aborts on takeover.
        let poly_moves = RefCell::new(Vec::new());
        run_freehand_stroke_points_with(
            &[(100, 100), (200, 100), (200, 140), (100, 140)],
            2,
            |_, _| Ok(()),
            |x, y| {
                poly_moves.borrow_mut().push((x, y));
                Ok(())
            },
            |_| async {},
        )
        .await
        .unwrap();
        let traced = poly_moves.borrow();
        assert!(traced.contains(&(200, 100)));
        assert!(traced.contains(&(200, 140)));
        assert_eq!(traced.last().copied(), Some((100, 140)));

        // 5. Multi-monitor request resolver picks Monitor 2 when user names an app on Monitor 2
        //    or asks for "monitor 2" / "other monitor", even while active window is on Monitor 1.
        let monitors = vec![
            MonitorDescriptor {
                index: 1,
                rect: [0, 0, 2560, 1440],
                is_primary: true,
                summary: "2560x1440 (main)".into(),
            },
            MonitorDescriptor {
                index: 2,
                rect: [2560, 0, 5120, 1440],
                is_primary: false,
                summary: "2560x1440".into(),
            },
        ];
        let windows = vec![
            DesktopWindowEntry {
                hwnd: 101,
                title: "Antigravity".into(),
                process_name: "Antigravity.exe".into(),
                monitor_index: 1,
                monitor_rect: [0, 0, 2560, 1440],
                is_active: true,
            },
            DesktopWindowEntry {
                hwnd: 202,
                title: "Blender".into(),
                process_name: "blender.exe".into(),
                monitor_index: 2,
                monitor_rect: [2560, 0, 5120, 1440],
                is_active: false,
            },
        ];
        let explicit_mon1 = resolve_monitor_rect_for_request(
            "highlight monitor 1 ui on blender",
            &monitors,
            &windows,
            Some(202),
        )
        .unwrap();
        assert_eq!(explicit_mon1.0, 1);
        assert_eq!(explicit_mon1.1, [0, 0, 2560, 1440]);

        let app_on_mon2 = resolve_monitor_rect_for_request(
            "make a baseball bat in blender",
            &monitors,
            &windows,
            Some(101),
        )
        .unwrap();
        assert_eq!(app_on_mon2.0, 2);
        assert_eq!(app_on_mon2.1, [2560, 0, 5120, 1440]);

        let other_mon = resolve_monitor_rect_for_request(
            "click the button on the other monitor",
            &monitors,
            &windows,
            Some(101),
        )
        .unwrap();
        assert_eq!(other_mon.0, 2);
    }

    #[tokio::test]
    async fn desktop_hover_move_blocks_password_fields_and_background_mode() {
        let safety = SafetyHookState::new();
        let canvas_injector =
            WinInputInjector::new(safety.clone()).with_interactive_canvas_input(true);
        let pw = UiElement {
            runtime_id: vec![1, 2],
            name: "Password".into(),
            control_type: "Edit".into(),
            bounds: [100, 100, 260, 140],
            is_enabled: true,
            is_password: true,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        };
        let move_pw = ActionCommand::Move { x: 150, y: 120 };
        assert!(matches!(
            canvas_injector
                .execute_checked(&move_pw, std::slice::from_ref(&pw), None, false)
                .await,
            Err(WinError::PrivacyBlocked(_))
        ));
        // Background mode remains strictly blocked even with interactive_canvas_input(true).
        assert!(matches!(
            canvas_injector
                .execute_checked(&ActionCommand::Move { x: 10, y: 10 }, &[], None, true)
                .await,
            Err(WinError::PrivacyBlocked(_))
        ));
    }

    #[cfg(windows)]
    #[test]
    fn pick_focus_window_resolves_duplicate_paint_windows_cleanly() {
        use windows::Win32::Foundation::HWND;
        let a = HWND(101 as _);
        let b = HWND(202 as _);
        let c = HWND(303 as _);
        // Empty returns not-found error.
        assert!(pick_focus_window("Untitled - Paint", None, &[]).is_err());
        // Exact title match beats substring match.
        let candidates = vec![
            (a, "Untitled - Paint - Notes".to_string(), false),
            (b, "Untitled - Paint".to_string(), false),
        ];
        assert_eq!(
            pick_focus_window("Untitled - Paint", None, &candidates).unwrap(),
            b
        );
        // Multiple exact matches prefer foreground, else topmost non-minimized Z-order window.
        let dup_paint = vec![
            (a, "Untitled - Paint".to_string(), true),
            (b, "Untitled - Paint".to_string(), false),
            (c, "Untitled - Paint".to_string(), false),
        ];
        assert_eq!(
            pick_focus_window("Untitled - Paint", Some(c), &dup_paint).unwrap(),
            c
        );
        assert_eq!(
            pick_focus_window("Untitled - Paint", None, &dup_paint).unwrap(),
            b
        );
    }

    #[cfg(windows)]
    #[test]
    fn web_button_inside_document_surface_skips_css_hover_pixel_abort() {
        use windows::Win32::UI::Accessibility::*;
        let mut doc = point_control(UIA_DocumentControlTypeId, 1, "Antigravity");
        doc.action_patterns = 0;
        let button = point_control(UIA_ButtonControlTypeId, 2, "Next arrow");
        let hit = vec![doc, button];
        // A discrete web/Electron button inside a Document surface is already verified by
        // its stable `runtime_id` and must not fail clicks when CSS `:hover` brightens pixels.
        assert!(!needs_patch(&hit, None).unwrap());
    }

    #[test]
    fn blender_root_window_press_routes_to_foreground_canvas_and_screenshot_keys_parse() {
        let blender_root = UiElement {
            runtime_id: vec![42, 777],
            name: "Blender".into(),
            control_type: "Window".into(),
            bounds: [0, 0, 2560, 1440],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        };
        // With interactive_canvas_input enabled (live Drive mode), pressing hotkeys on a root
        // Window/Pane container (Blender OpenGL/Vulkan viewport) routes to ForegroundCanvas so
        // dynamic title updates ("Blender" -> "Blender*") never fail with stale-control errors.
        assert_eq!(
            select_press_dispatch(
                Some(&blender_root),
                std::slice::from_ref(&blender_root),
                true,
            )
            .unwrap(),
            PressDispatch::ForegroundCanvas
        );
        // With interactive_canvas_input disabled (strict default), it keeps VerifiedUia.
        assert_eq!(
            select_press_dispatch(
                Some(&blender_root),
                std::slice::from_ref(&blender_root),
                false,
            )
            .unwrap(),
            PressDispatch::VerifiedUia(&blender_root)
        );
        // Screenshot & Blender viewport keys parse to exact Win32 VK codes.
        assert_eq!(parse_key_combo("printscreen").unwrap(), vec![0x2C]);
        assert_eq!(
            parse_key_combo("win+shift+s").unwrap(),
            vec![0x5B, 0x10, b'S' as u16]
        );
        assert_eq!(parse_key_combo("numpad1").unwrap(), vec![0x61]);
        assert_eq!(parse_key_combo("numpad7").unwrap(), vec![0x67]);
        assert_eq!(parse_key_combo("/").unwrap(), vec![0xBF]);

        // "make a discord profile picture in paint" must pick Paint's monitor over Discord's!
        let monitors = vec![
            MonitorDescriptor {
                index: 1,
                rect: [0, 0, 2560, 1440],
                is_primary: true,
                summary: "Monitor 1 (2560x1440)".into(),
            },
            MonitorDescriptor {
                index: 2,
                rect: [2560, 0, 4480, 1080],
                is_primary: false,
                summary: "Monitor 2 (1920x1080)".into(),
            },
        ];
        let windows = vec![
            DesktopWindowEntry {
                hwnd: 10,
                title: "Discord".into(),
                process_name: "Discord.exe".into(),
                monitor_index: 1,
                monitor_rect: [0, 0, 2560, 1440],
                is_active: false,
            },
            DesktopWindowEntry {
                hwnd: 20,
                title: "Untitled - Paint".into(),
                process_name: "mspaint.exe".into(),
                monitor_index: 2,
                monitor_rect: [2560, 0, 4480, 1080],
                is_active: true,
            },
        ];
        let resolved = resolve_monitor_rect_for_request(
            "make a discord profile picture in paint",
            &monitors,
            &windows,
            Some(20),
        )
        .unwrap();
        assert_eq!(resolved.0, 2);
        assert_eq!(resolved.2.as_deref(), Some("Untitled - Paint"));
    }
}

#[cfg(all(test, windows))]
#[path = "canvas_test.rs"]
mod canvas_test;
