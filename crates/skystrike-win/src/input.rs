use std::sync::Arc;
use std::time::{Duration, Instant};

use skystrike_core::{ActionCommand, MediaAction, MouseButton, SnapDirection, UiElement, safety};

use crate::WinError;
use crate::hooks::{SKYSTRIKE_EXTRA_INFO, SafetyHookState};
use crate::uia_worker::{
    capture_uia_elements_for_hwnd, foreground_window_title, is_window_handle_valid,
    window_title_for_hwnd,
};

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
    if ui_elements.is_empty() {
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
    let denom_x = (vw - 1).max(1) as i64;
    let denom_y = (vh - 1).max(1) as i64;
    let nx = (((x - vx) as i64 * 65_535) / denom_x).clamp(0, 65_535) as i32;
    let ny = (((y - vy) as i64 * 65_535) / denom_y).clamp(0, 65_535) as i32;
    (nx, ny)
}

/// Parses a `+`-separated key combo into Windows Virtual-Key (`VK_*`) codes.
pub fn parse_key_combo(combo: &str) -> Result<Vec<u16>, String> {
    let trimmed = combo.trim().trim_matches(|c| matches!(c, '"' | '\'' | '`'));
    if trimmed.is_empty() {
        return Err("empty key combo".into());
    }
    let mut vks = Vec::new();
    for raw in trimmed.split('+') {
        let token = raw
            .trim()
            .trim_matches(|c| matches!(c, '"' | '\'' | '`' | '{' | '}'))
            .to_ascii_lowercase();
        if token.is_empty() {
            return Err(format!("empty token in combo: {combo}"));
        }
        let vk = match token.as_str() {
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
            let label = unsafe { &*(buf.as_ptr() as *const TOKEN_MANDATORY_LABEL) };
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

/// Adaptive Win32 input injector with 32-UTF16 batching, `ClipCursor` dual-pointer coexistence,
/// UIPI pre-check, and safety-hook integration.
pub struct WinInputInjector {
    safety: Arc<SafetyHookState>,
}

impl WinInputInjector {
    pub fn new(safety: Arc<SafetyHookState>) -> Self {
        Self { safety }
    }

    fn ensure_safe(&self) -> Result<(), String> {
        if self.safety.is_aborted() {
            return Err(self.safety.abort_message().into());
        }
        if self.safety.is_user_takeover() {
            return Err("paused due to physical user takeover".into());
        }
        Ok(())
    }

    /// Executes an `ActionCommand` safely on Windows.
    pub async fn execute(&self, cmd: &ActionCommand) -> Result<(), String> {
        self.ensure_safe()?;
        match cmd {
            ActionCommand::Wait { ms } => {
                tokio::time::sleep(Duration::from_millis(*ms)).await;
                Ok(())
            }
            ActionCommand::Type { text } => self.type_adaptive(text).await,
            ActionCommand::Click {
                x,
                y,
                button,
                count,
            } => self.borrow_and_click(*x, *y, *button, *count).await,
            ActionCommand::DoubleClick { x, y } => {
                self.borrow_and_click(*x, *y, MouseButton::Left, 2).await
            }
            ActionCommand::RightClick { x, y } => {
                self.borrow_and_click(*x, *y, MouseButton::Right, 1).await
            }
            ActionCommand::Press { combo } => {
                let vks = parse_key_combo(combo)?;
                self.send_vk_combo(&vks)
            }
            ActionCommand::Scroll { dx, dy, .. } => self.send_scroll(*dx, *dy),
            ActionCommand::MediaKey { action } => {
                let vk = match action {
                    MediaAction::PlayPause => 0xB3,
                    MediaAction::Stop => 0xB2,
                    MediaAction::Next => 0xB0,
                    MediaAction::Prev => 0xB1,
                };
                self.send_vk_combo(&[vk])
            }
            ActionCommand::WindowSnap { direction } => {
                let dir_vk = match direction {
                    SnapDirection::Left => 0x25,
                    SnapDirection::Right => 0x27,
                    SnapDirection::Maximize => 0x26,
                    SnapDirection::Minimize => 0x28,
                };
                self.send_vk_combo(&[0x5B, dir_vk])
            }
            ActionCommand::ToggleMute => self.send_vk_combo(&[0xAD]),
            ActionCommand::Move { x, y } => self.move_pointer(*x, *y),
            ActionCommand::Drag { x1, y1, x2, y2 } => self.drag_pointer(*x1, *y1, *x2, *y2).await,
            ActionCommand::OpenUrl { url } => open_safe_url(url),
            ActionCommand::LaunchApp { target } => launch_safe_app(target),
            ActionCommand::FocusWindow { title } => focus_window_by_title(title),
            ActionCommand::CloseWindow { title } => close_window_by_title(title),
            ActionCommand::Say { .. }
            | ActionCommand::Done { .. }
            | ActionCommand::AskUser { .. } => Ok(()),
            ActionCommand::Look { reason } => Err(WinError::Os(format!(
                "Look('{reason}') requires session vision/UIA capture orchestration and cannot be faked by WinInputInjector"
            ))
            .to_string()),
            ActionCommand::Zoom { x, y, w, h } => Err(WinError::Os(format!(
                "Zoom({x}, {y}, {w}x{h}) requires session ROI vision capture orchestration and cannot be faked by WinInputInjector"
            ))
            .to_string()),
            ActionCommand::ExpectWindow { title, timeout_ms } => self
                .verify_expect_window(title, *timeout_ms, None)
                .await
                .map_err(|e| e.to_string()),
            ActionCommand::ExpectText { text, timeout_ms } => self
                .verify_expect_text(text, *timeout_ms, &[], None)
                .await
                .map_err(|e| e.to_string()),
            ActionCommand::ExpectGone { text, timeout_ms } => self
                .verify_expect_gone(text, *timeout_ms, &[], None)
                .await
                .map_err(|e| e.to_string()),
            ActionCommand::ExpectChange { timeout_ms } => self
                .verify_expect_change(*timeout_ms, None)
                .await
                .map_err(|e| e.to_string()),
            _ => Err(format!(
                "Command requires UI element catalog or coordinator handling: {cmd:?}"
            )),
        }
    }

    /// Typed [`WinError`] entry point executing an [`ActionCommand`] with private-window
    /// fail-closed validation and honest `Look`/`Zoom`/`Expect*` verification.
    pub async fn execute_checked(
        &self,
        cmd: &ActionCommand,
        ui_elements: &[UiElement],
        target_hwnd: Option<isize>,
        background_mode: bool,
    ) -> Result<(), WinError> {
        if self.safety.is_aborted() {
            return Err(WinError::Aborted(self.safety.abort_message().into()));
        }
        if self.safety.is_user_takeover() {
            return Err(WinError::Aborted(
                "paused due to physical user takeover".into(),
            ));
        }

        match cmd {
            ActionCommand::Say { .. }
            | ActionCommand::Done { .. }
            | ActionCommand::AskUser { .. } => return Ok(()),
            ActionCommand::Wait { ms } => {
                tokio::time::sleep(Duration::from_millis(*ms)).await;
                return Ok(());
            }
            ActionCommand::Look { reason } => {
                return Err(WinError::Os(format!(
                    "Look('{reason}') requires session vision/UIA capture orchestration and cannot be faked by WinInputInjector"
                )));
            }
            ActionCommand::Zoom { x, y, w, h } => {
                return Err(WinError::Os(format!(
                    "Zoom({x}, {y}, {w}x{h}) requires session ROI vision capture orchestration and cannot be faked by WinInputInjector"
                )));
            }
            ActionCommand::ExpectWindow { title, timeout_ms } => {
                let checked_hwnd = if background_mode {
                    Some(validate_private_target_hwnd(target_hwnd)?)
                } else {
                    target_hwnd.filter(|&h| is_window_handle_valid(h))
                };
                return self
                    .verify_expect_window(title, *timeout_ms, checked_hwnd)
                    .await;
            }
            ActionCommand::ExpectText { text, timeout_ms } => {
                let checked_hwnd = if background_mode {
                    Some(validate_private_target_hwnd(target_hwnd)?)
                } else {
                    target_hwnd.filter(|&h| is_window_handle_valid(h))
                };
                return self
                    .verify_expect_text(text, *timeout_ms, ui_elements, checked_hwnd)
                    .await;
            }
            ActionCommand::ExpectGone { text, timeout_ms } => {
                let checked_hwnd = if background_mode {
                    Some(validate_private_target_hwnd(target_hwnd)?)
                } else {
                    target_hwnd.filter(|&h| is_window_handle_valid(h))
                };
                return self
                    .verify_expect_gone(text, *timeout_ms, ui_elements, checked_hwnd)
                    .await;
            }
            ActionCommand::ExpectChange { timeout_ms } => {
                let checked_hwnd = if background_mode {
                    Some(validate_private_target_hwnd(target_hwnd)?)
                } else {
                    target_hwnd.filter(|&h| is_window_handle_valid(h))
                };
                return self.verify_expect_change(*timeout_ms, checked_hwnd).await;
            }
            _ => {}
        }

        if background_mode {
            // FAIL CLOSED: private/background mode MUST have a live target HWND and MUST NEVER
            // fall through to foreground desktop SendInput.
            let hwnd = validate_private_target_hwnd(target_hwnd)?;
            return match cmd {
                ActionCommand::InvokeElement { name } => {
                    if invoke_uia_background(hwnd, name).is_ok() {
                        return Ok(());
                    }
                    let el = resolve_element_by_name(ui_elements, name).map_err(WinError::Os)?;
                    let (cx, cy) = el.center();
                    post_background_click(hwnd, cx, cy).map_err(WinError::Os)
                }
                ActionCommand::ClickElement { id } => {
                    let el = resolve_element_by_id(ui_elements, *id).map_err(WinError::Os)?;
                    if invoke_uia_background(hwnd, &el.name).is_ok() {
                        return Ok(());
                    }
                    let (cx, cy) = el.center();
                    post_background_click(hwnd, cx, cy).map_err(WinError::Os)
                }
                ActionCommand::Click { x, y, .. } => {
                    post_background_click(hwnd, *x, *y).map_err(WinError::Os)
                }
                ActionCommand::DoubleClick { x, y } => {
                    post_background_click(hwnd, *x, *y).map_err(WinError::Os)?;
                    post_background_click(hwnd, *x, *y).map_err(WinError::Os)
                }
                ActionCommand::Type { text } => {
                    post_background_text(hwnd, text).map_err(WinError::Os)
                }
                ActionCommand::TypeElement { id, text } => {
                    let el = resolve_element_by_id(ui_elements, *id).map_err(WinError::Os)?;
                    if set_uia_value_background(hwnd, &el.name, text).is_ok() {
                        return Ok(());
                    }
                    let (cx, cy) = el.center();
                    post_background_click(hwnd, cx, cy).map_err(WinError::Os)?;
                    post_background_text(hwnd, text).map_err(WinError::Os)
                }
                unsupported => Err(WinError::PrivacyBlocked(format!(
                    "command {unsupported:?} is not supported in private/background mode without foreground fallback"
                ))),
            };
        }

        match cmd {
            ActionCommand::ClickElement { id } => {
                let el = resolve_element_by_id(ui_elements, *id).map_err(WinError::Os)?;
                let (cx, cy) = el.center();
                self.borrow_and_click(cx, cy, MouseButton::Left, 1)
                    .await
                    .map_err(WinError::Os)
            }
            ActionCommand::TypeElement { id, text } => {
                let el = resolve_element_by_id(ui_elements, *id).map_err(WinError::Os)?;
                let (cx, cy) = el.center();
                self.borrow_and_click(cx, cy, MouseButton::Left, 1)
                    .await
                    .map_err(WinError::Os)?;
                self.type_adaptive(text).await.map_err(WinError::Os)
            }
            ActionCommand::InvokeElement { name } => {
                if let Some(hwnd) = target_hwnd.filter(|&h| is_window_handle_valid(h))
                    && invoke_uia_background(hwnd, name).is_ok()
                {
                    return Ok(());
                }
                let el = resolve_element_by_name(ui_elements, name).map_err(WinError::Os)?;
                let (cx, cy) = el.center();
                self.borrow_and_click(cx, cy, MouseButton::Left, 1)
                    .await
                    .map_err(WinError::Os)
            }
            other => self.execute(other).await.map_err(WinError::Os),
        }
    }

    /// Executes an [`ActionCommand`] with access to the active [`UiElement`] tree and optional
    /// `--private APP` target HWND for cursorless background UIA / `PostMessageW` delivery.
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

    async fn verify_expect_window(
        &self,
        expected_title: &str,
        timeout_ms: u64,
        target_hwnd: Option<isize>,
    ) -> Result<(), WinError> {
        let needle = expected_title.trim();
        if needle.is_empty() {
            return Err(WinError::Os(
                "ExpectWindow requires a non-empty window title".into(),
            ));
        }
        let deadline =
            Instant::now() + Duration::from_millis(timeout_ms.min(MAX_EXPECT_TIMEOUT_MS));
        let mut last_err = WinError::Os(format!(
            "ExpectWindow('{needle}') failed: could not read active window title"
        ));
        loop {
            if self.safety.is_aborted() {
                return Err(WinError::Aborted(self.safety.abort_message().into()));
            }
            let actual = target_hwnd
                .and_then(window_title_for_hwnd)
                .or_else(foreground_window_title);
            if let Some(title) = actual {
                match check_window_title_matches(&title, needle) {
                    Ok(()) => return Ok(()),
                    Err(e) => last_err = e,
                }
            }
            if Instant::now() >= deadline {
                return Err(last_err);
            }
            tokio::time::sleep(Duration::from_millis(EXPECT_POLL_INTERVAL_MS)).await;
        }
    }

    async fn verify_expect_text(
        &self,
        expected_text: &str,
        timeout_ms: u64,
        ui_elements: &[UiElement],
        target_hwnd: Option<isize>,
    ) -> Result<(), WinError> {
        if let Ok(()) = check_ui_text_present(ui_elements, expected_text) {
            return Ok(());
        }
        let deadline =
            Instant::now() + Duration::from_millis(timeout_ms.min(MAX_EXPECT_TIMEOUT_MS));
        let mut last_err = check_ui_text_present(ui_elements, expected_text).unwrap_err();
        let poll_hwnd = target_hwnd.or_else(current_foreground_hwnd);

        while Instant::now() < deadline {
            if self.safety.is_aborted() {
                return Err(WinError::Aborted(self.safety.abort_message().into()));
            }
            if let Some(hwnd) = poll_hwnd {
                match capture_uia_elements_for_hwnd(hwnd) {
                    Ok(fresh) => match check_ui_text_present(&fresh, expected_text) {
                        Ok(()) => return Ok(()),
                        Err(e) => last_err = e,
                    },
                    Err(e) => last_err = e,
                }
            }
            tokio::time::sleep(Duration::from_millis(EXPECT_POLL_INTERVAL_MS)).await;
        }
        Err(last_err)
    }

    async fn verify_expect_gone(
        &self,
        forbidden_text: &str,
        timeout_ms: u64,
        ui_elements: &[UiElement],
        target_hwnd: Option<isize>,
    ) -> Result<(), WinError> {
        if let Ok(()) = check_ui_text_gone(ui_elements, forbidden_text) {
            return Ok(());
        }
        let deadline =
            Instant::now() + Duration::from_millis(timeout_ms.min(MAX_EXPECT_TIMEOUT_MS));
        let mut last_err = check_ui_text_gone(ui_elements, forbidden_text).unwrap_err();
        let poll_hwnd = target_hwnd.or_else(current_foreground_hwnd);

        while Instant::now() < deadline {
            if self.safety.is_aborted() {
                return Err(WinError::Aborted(self.safety.abort_message().into()));
            }
            if let Some(hwnd) = poll_hwnd {
                match capture_uia_elements_for_hwnd(hwnd) {
                    Ok(fresh) => match check_ui_text_gone(&fresh, forbidden_text) {
                        Ok(()) => return Ok(()),
                        Err(e) => last_err = e,
                    },
                    Err(e) => last_err = e,
                }
            }
            tokio::time::sleep(Duration::from_millis(EXPECT_POLL_INTERVAL_MS)).await;
        }
        Err(last_err)
    }

    async fn verify_expect_change(
        &self,
        timeout_ms: u64,
        target_hwnd: Option<isize>,
    ) -> Result<(), WinError> {
        let rect = target_patch_rect_for_hwnd(target_hwnd)?;
        let baseline = crate::capture::capture_target_patch(rect)?;
        let deadline =
            Instant::now() + Duration::from_millis(timeout_ms.min(MAX_EXPECT_TIMEOUT_MS));
        loop {
            if self.safety.is_aborted() {
                return Err(WinError::Aborted(self.safety.abort_message().into()));
            }
            let current = crate::capture::capture_target_patch(rect)?;
            if !baseline.matches_patch(&current) {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(WinError::Os(format!(
                    "ExpectChange timed out after {} ms: no visual change detected",
                    timeout_ms.min(MAX_EXPECT_TIMEOUT_MS)
                )));
            }
            tokio::time::sleep(Duration::from_millis(EXPECT_POLL_INTERVAL_MS)).await;
        }
    }

    fn move_pointer(&self, x: i32, y: i32) -> Result<(), String> {
        self.ensure_safe()?;
        #[cfg(windows)]
        {
            use windows::Win32::UI::WindowsAndMessaging::SetCursorPos;
            unsafe { SetCursorPos(x, y) }
                .map_err(|e| format!("SetCursorPos({x}, {y}) failed: {e}"))?;
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = (x, y);
            Err("WinInputInjector requires Windows".into())
        }
    }

    async fn drag_pointer(&self, x1: i32, y1: i32, x2: i32, y2: i32) -> Result<(), String> {
        self.ensure_safe()?;
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_LEFTDOWN,
                MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_VIRTUALDESK, MOUSEINPUT,
                SendInput,
            };
            use windows::Win32::UI::WindowsAndMessaging::{
                GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
                SM_YVIRTUALSCREEN,
            };

            let (vx, vy, vw, vh) = unsafe {
                (
                    GetSystemMetrics(SM_XVIRTUALSCREEN),
                    GetSystemMetrics(SM_YVIRTUALSCREEN),
                    GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1),
                    GetSystemMetrics(SM_CYVIRTUALSCREEN).max(1),
                )
            };
            let send_abs = |px: i32, py: i32, flags| -> Result<(), String> {
                let (nx, ny) = normalize_virtual_coord(px, py, vx, vy, vw, vh);
                let input = INPUT {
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
                if unsafe { SendInput(&[input], std::mem::size_of::<INPUT>() as i32) } == 0 {
                    return Err("SendInput drag step failed (UIPI)".into());
                }
                Ok(())
            };

            send_abs(x1, y1, MOUSEEVENTF_MOVE)?;
            self.safety.record_drag_origin(1, x1, y1);
            send_abs(x1, y1, MOUSEEVENTF_LEFTDOWN)?;
            let steps = 8i32;
            for step in 1..=steps {
                self.ensure_safe()?;
                let ix = x1 + ((x2 - x1) * step) / steps;
                let iy = y1 + ((y2 - y1) * step) / steps;
                send_abs(ix, iy, MOUSEEVENTF_MOVE)?;
                tokio::time::sleep(Duration::from_millis(8)).await;
            }
            send_abs(x2, y2, MOUSEEVENTF_LEFTUP)?;
            self.safety.clear_drag_origin();
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = (x1, y1, x2, y2);
            Err("WinInputInjector requires Windows".into())
        }
    }

    /// Dual-pointer `ClipCursor` 1x1 px borrow/click/restore so user physical pointer movement
    /// never deflects the synthetic click.
    async fn borrow_and_click(
        &self,
        x: i32,
        y: i32,
        button: MouseButton,
        count: u8,
    ) -> Result<(), String> {
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::{POINT, RECT};
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_LEFTDOWN,
                MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE,
                MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK, MOUSEINPUT,
                SendInput,
            };
            use windows::Win32::UI::WindowsAndMessaging::{
                ClipCursor, GetCursorPos, GetForegroundWindow, GetSystemMetrics,
                SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
                SetCursorPos,
            };

            let fg = unsafe { GetForegroundWindow() };
            if !fg.is_invalid()
                && let Ok(uipi) = check_uipi_integrity(fg.0 as isize)
                && !uipi.allowed
            {
                return Err(format!(
                    "UIPI blocked: target integrity {} exceeds caller {}",
                    uipi.target_rid, uipi.caller_rid
                ));
            }

            let mut saved = POINT::default();
            let has_saved = unsafe { GetCursorPos(&mut saved) }.is_ok();
            let (vx, vy, vw, vh) = unsafe {
                (
                    GetSystemMetrics(SM_XVIRTUALSCREEN),
                    GetSystemMetrics(SM_YVIRTUALSCREEN),
                    GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1),
                    GetSystemMetrics(SM_CYVIRTUALSCREEN).max(1),
                )
            };
            let (nx, ny) = normalize_virtual_coord(x, y, vx, vy, vw, vh);

            let clip = RECT {
                left: x,
                top: y,
                right: x + 1,
                bottom: y + 1,
            };
            let _ = unsafe { SetCursorPos(x, y) };
            let _ = unsafe { ClipCursor(Some(&clip)) };
            self.safety.record_drag_origin(
                match button {
                    MouseButton::Left => 1,
                    MouseButton::Right => 2,
                    MouseButton::Middle => 4,
                },
                x,
                y,
            );

            let (down_flag, up_flag) = match button {
                MouseButton::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
                MouseButton::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
                MouseButton::Middle => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
            };
            let make = |flags| INPUT {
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

            let mut seq = vec![make(MOUSEEVENTF_MOVE)];
            for _ in 0..count.max(1) {
                seq.push(make(down_flag));
                seq.push(make(up_flag));
            }
            let sent = unsafe { SendInput(&seq, std::mem::size_of::<INPUT>() as i32) };
            self.safety.clear_drag_origin();
            let _ = unsafe { ClipCursor(None) };
            if has_saved {
                let _ = unsafe { SetCursorPos(saved.x, saved.y) };
            }
            if sent == 0 {
                return Err("SendInput click blocked (UIPI)".into());
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = (x, y, button, count);
            Err("WinInputInjector requires Windows".into())
        }
    }

    async fn type_adaptive(&self, text: &str) -> Result<(), String> {
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE,
                SendInput,
            };

            let class = foreground_focus_class_name();
            let slow_richedit = is_slow_packet_target_class(&class);
            let units: Vec<u16> = text.encode_utf16().collect();

            if slow_richedit {
                for &unit in &units {
                    self.ensure_safe()?;
                    let pair = [
                        INPUT {
                            r#type: INPUT_KEYBOARD,
                            Anonymous: INPUT_0 {
                                ki: KEYBDINPUT {
                                    wVk: Default::default(),
                                    wScan: unit,
                                    dwFlags: KEYEVENTF_UNICODE,
                                    time: 0,
                                    dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                                },
                            },
                        },
                        INPUT {
                            r#type: INPUT_KEYBOARD,
                            Anonymous: INPUT_0 {
                                ki: KEYBDINPUT {
                                    wVk: Default::default(),
                                    wScan: unit,
                                    dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                                    time: 0,
                                    dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                                },
                            },
                        },
                    ];
                    let sent = unsafe { SendInput(&pair, std::mem::size_of::<INPUT>() as i32) };
                    if sent == 0 {
                        self.safety.let_go_records();
                        return Err("SendInput failed on RichEdit control (UIPI)".into());
                    }
                    tokio::time::sleep(Duration::from_millis(RICHEDIT_CHAR_DELAY_MS)).await;
                }
            } else {
                let mut batch = Vec::with_capacity(TYPE_BATCH_UNITS * 2);
                for chunk in units.chunks(TYPE_BATCH_UNITS) {
                    self.ensure_safe()?;
                    batch.clear();
                    for &unit in chunk {
                        batch.push(INPUT {
                            r#type: INPUT_KEYBOARD,
                            Anonymous: INPUT_0 {
                                ki: KEYBDINPUT {
                                    wVk: Default::default(),
                                    wScan: unit,
                                    dwFlags: KEYEVENTF_UNICODE,
                                    time: 0,
                                    dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                                },
                            },
                        });
                        batch.push(INPUT {
                            r#type: INPUT_KEYBOARD,
                            Anonymous: INPUT_0 {
                                ki: KEYBDINPUT {
                                    wVk: Default::default(),
                                    wScan: unit,
                                    dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                                    time: 0,
                                    dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                                },
                            },
                        });
                    }
                    let sent = unsafe { SendInput(&batch, std::mem::size_of::<INPUT>() as i32) };
                    if sent == 0 {
                        self.safety.let_go_records();
                        return Err("SendInput batched typing failed (UIPI)".into());
                    }
                    if chunk.len() == TYPE_BATCH_UNITS {
                        tokio::time::sleep(Duration::from_millis(TYPE_BATCH_YIELD_MS)).await;
                    }
                }
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = text;
            Err("WinInputInjector requires Windows".into())
        }
    }

    fn send_vk_combo(&self, vks: &[u16]) -> Result<(), String> {
        self.ensure_safe()?;
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, SendInput, VIRTUAL_KEY,
            };
            let make = |vk: u16, up: bool| INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VIRTUAL_KEY(vk),
                        wScan: 0,
                        dwFlags: if up {
                            KEYEVENTF_KEYUP
                        } else {
                            Default::default()
                        },
                        time: 0,
                        dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                    },
                },
            };
            let mut seq = Vec::with_capacity(vks.len() * 2);
            for &vk in vks {
                self.safety.record_modifier_down(vk);
                seq.push(make(vk, false));
            }
            for &vk in vks.iter().rev() {
                seq.push(make(vk, true));
            }
            let sent = unsafe { SendInput(&seq, std::mem::size_of::<INPUT>() as i32) };
            for &vk in vks {
                self.safety.record_modifier_up(vk);
            }
            if sent == 0 {
                self.safety.let_go_records();
                return Err("SendInput key combo failed (UIPI)".into());
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = vks;
            Err("SendInput requires Windows".into())
        }
    }

    fn send_scroll(&self, dx: i32, dy: i32) -> Result<(), String> {
        self.ensure_safe()?;
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_HWHEEL, MOUSEEVENTF_WHEEL, MOUSEINPUT,
                SendInput,
            };
            let mut inputs = Vec::new();
            if dy != 0 {
                inputs.push(INPUT {
                    r#type: INPUT_MOUSE,
                    Anonymous: INPUT_0 {
                        mi: MOUSEINPUT {
                            dx: 0,
                            dy: 0,
                            mouseData: dy as u32,
                            dwFlags: MOUSEEVENTF_WHEEL,
                            time: 0,
                            dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                        },
                    },
                });
            }
            if dx != 0 {
                inputs.push(INPUT {
                    r#type: INPUT_MOUSE,
                    Anonymous: INPUT_0 {
                        mi: MOUSEINPUT {
                            dx: 0,
                            dy: 0,
                            mouseData: dx as u32,
                            dwFlags: MOUSEEVENTF_HWHEEL,
                            time: 0,
                            dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                        },
                    },
                });
            }
            if !inputs.is_empty() {
                let sent = unsafe { SendInput(&inputs, std::mem::size_of::<INPUT>() as i32) };
                if sent == 0 {
                    return Err("SendInput scroll failed (UIPI)".into());
                }
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = (dx, dy);
            Err("SendInput requires Windows".into())
        }
    }
}

/// Resolves a `1`-based UI element ID against an active [`UiElement`] slice.
pub fn resolve_element_by_id(ui_elements: &[UiElement], id: usize) -> Result<&UiElement, String> {
    if id == 0 {
        return Err("UI element id must be >= 1".to_string());
    }
    ui_elements
        .get(id - 1)
        .ok_or_else(|| format!("UI element #{id} out of range (have {})", ui_elements.len()))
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
    ui_elements
        .iter()
        .find(|el| el.is_enabled && !el.is_password && el.name.eq_ignore_ascii_case(needle))
        .or_else(|| {
            ui_elements.iter().find(|el| {
                el.is_enabled && !el.is_password && el.name.to_ascii_lowercase().contains(&lower)
            })
        })
        .ok_or_else(|| format!("UI element matching '{needle}' not found"))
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

fn launch_safe_app(target: &str) -> Result<(), String> {
    let clean = validate_launch_target(target)?;
    #[cfg(windows)]
    {
        use windows::Win32::UI::Shell::ShellExecuteW;
        use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
        use windows::core::{HSTRING, w};

        let htarget = HSTRING::from(&clean);
        let hinst = unsafe { ShellExecuteW(None, w!("open"), &htarget, None, None, SW_SHOWNORMAL) };
        if (hinst.0 as isize) <= 32 {
            return Err(format!(
                "ShellExecuteW launch '{clean}' failed ({:?})",
                hinst.0
            ));
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        Err(format!("LaunchApp('{clean}') requires Windows"))
    }
}

#[cfg(windows)]
fn find_visible_hwnd_by_title(title_needle: &str) -> Option<windows::Win32::Foundation::HWND> {
    use windows::Win32::Foundation::{HWND, LPARAM};
    use windows::Win32::UI::WindowsAndMessaging::{EnumWindows, GetWindowTextW, IsWindowVisible};
    use windows::core::BOOL;

    struct Search {
        needle_lower: String,
        found: Option<HWND>,
    }

    unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let st = unsafe { &mut *(lparam.0 as *mut Search) };
        unsafe {
            if !IsWindowVisible(hwnd).as_bool() {
                return BOOL(1);
            }
            let mut buf = [0u16; 256];
            let len = GetWindowTextW(hwnd, &mut buf);
            if len > 0 {
                let text = String::from_utf16_lossy(&buf[..len as usize]).to_ascii_lowercase();
                if text.contains(&st.needle_lower) {
                    st.found = Some(hwnd);
                    return BOOL(0);
                }
            }
        }
        BOOL(1)
    }

    let clean = title_needle.trim();
    if clean.is_empty() {
        return None;
    }
    let mut state = Search {
        needle_lower: clean.to_ascii_lowercase(),
        found: None,
    };
    unsafe {
        let _ = EnumWindows(Some(enum_proc), LPARAM(&mut state as *mut Search as isize));
    }
    state.found
}

fn focus_window_by_title(title: &str) -> Result<(), String> {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::{
            IsIconic, SW_RESTORE, SetForegroundWindow, ShowWindow,
        };
        let hwnd = find_visible_hwnd_by_title(title)
            .ok_or_else(|| format!("Window matching '{title}' not found"))?;
        unsafe {
            if IsIconic(hwnd).as_bool() {
                let _ = ShowWindow(hwnd, SW_RESTORE);
            }
            if !SetForegroundWindow(hwnd).as_bool() {
                return Err(format!("SetForegroundWindow denied for '{title}'"));
            }
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = title;
        Err("FocusWindow requires Windows".into())
    }
}

fn close_window_by_title(title: &str) -> Result<(), String> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::{LPARAM, WPARAM};
        use windows::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_CLOSE};
        let hwnd = find_visible_hwnd_by_title(title)
            .ok_or_else(|| format!("Window matching '{title}' not found"))?;
        unsafe { PostMessageW(Some(hwnd), WM_CLOSE, WPARAM(0), LPARAM(0)) }
            .map_err(|e| format!("PostMessageW(WM_CLOSE) failed: {e}"))?;
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = title;
        Err("CloseWindow requires Windows".into())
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

fn target_patch_rect_for_hwnd(
    target_hwnd: Option<isize>,
) -> Result<crate::capture::CaptureRect, WinError> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::{HWND, RECT};
        use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowRect};
        let hwnd = target_hwnd
            .filter(|&h| is_window_handle_valid(h))
            .map(|h| HWND(h as *mut std::ffi::c_void))
            .unwrap_or_else(|| unsafe { GetForegroundWindow() });
        if hwnd.is_invalid() {
            return Err(WinError::Os(
                "ExpectChange failed: no valid window available to monitor".into(),
            ));
        }
        let mut r = RECT::default();
        unsafe { GetWindowRect(hwnd, &mut r) }
            .map_err(|e| WinError::Os(format!("ExpectChange GetWindowRect failed: {e}")))?;
        let w = (r.right - r.left).max(0) as u32;
        let h = (r.bottom - r.top).max(0) as u32;
        if w == 0 || h == 0 {
            return Err(WinError::Os(
                "ExpectChange failed: target window has zero area".into(),
            ));
        }
        let cx = r.left + (w as i32) / 2;
        let cy = r.top + (h as i32) / 2;
        Ok(crate::capture::CaptureRect::centered_around(
            cx,
            cy,
            w.min(skystrike_core::patch::PATCH_WIDTH),
            h.min(skystrike_core::patch::PATCH_HEIGHT),
        ))
    }
    #[cfg(not(windows))]
    {
        let _ = target_hwnd;
        Err(WinError::Os("ExpectChange requires Windows".into()))
    }
}

fn invoke_uia_background(hwnd_raw: isize, name: &str) -> Result<(), String> {
    validate_private_target_hwnd(Some(hwnd_raw)).map_err(|e| e.to_string())?;
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::System::Com::{
            CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
        };
        use windows::Win32::System::Variant::VARIANT;
        use windows::Win32::UI::Accessibility::{
            CUIAutomation, IUIAutomation, IUIAutomationInvokePattern, TreeScope_Descendants,
            UIA_InvokePatternId, UIA_NamePropertyId,
        };
        use windows::core::BSTR;

        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            let uia: IUIAutomation = CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
                .map_err(|e| format!("CUIAutomation: {e}"))?;
            let hwnd = HWND(hwnd_raw as *mut std::ffi::c_void);
            let root = uia
                .ElementFromHandle(hwnd)
                .map_err(|e| format!("ElementFromHandle: {e}"))?;
            let val = VARIANT::from(BSTR::from(name));
            let cond = uia
                .CreatePropertyCondition(UIA_NamePropertyId, &val)
                .map_err(|e| format!("CreatePropertyCondition: {e}"))?;
            let el = root
                .FindFirst(TreeScope_Descendants, &cond)
                .map_err(|e| format!("UIA element '{name}' not found: {e}"))?;
            let pat: IUIAutomationInvokePattern = el
                .GetCurrentPatternAs(UIA_InvokePatternId)
                .map_err(|e| format!("UIA InvokePattern unsupported on '{name}': {e}"))?;
            pat.Invoke()
                .map_err(|e| format!("UIA Invoke failed on '{name}': {e}"))?;
            Ok(())
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd_raw, name);
        Err("Background UIA requires Windows".into())
    }
}

fn set_uia_value_background(hwnd_raw: isize, name: &str, text: &str) -> Result<(), String> {
    validate_private_target_hwnd(Some(hwnd_raw)).map_err(|e| e.to_string())?;
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::System::Com::{
            CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
        };
        use windows::Win32::System::Variant::VARIANT;
        use windows::Win32::UI::Accessibility::{
            CUIAutomation, IUIAutomation, IUIAutomationValuePattern, TreeScope_Descendants,
            UIA_NamePropertyId, UIA_PATTERN_ID,
        };
        use windows::core::BSTR;

        const UIA_VALUE_PATTERN_ID: UIA_PATTERN_ID = UIA_PATTERN_ID(10002i32);

        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            let uia: IUIAutomation = CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
                .map_err(|e| format!("CUIAutomation: {e}"))?;
            let hwnd = HWND(hwnd_raw as *mut std::ffi::c_void);
            let root = uia
                .ElementFromHandle(hwnd)
                .map_err(|e| format!("ElementFromHandle: {e}"))?;
            let val = VARIANT::from(BSTR::from(name));
            let cond = uia
                .CreatePropertyCondition(UIA_NamePropertyId, &val)
                .map_err(|e| format!("CreatePropertyCondition: {e}"))?;
            let el = root
                .FindFirst(TreeScope_Descendants, &cond)
                .map_err(|e| format!("UIA element '{name}' not found: {e}"))?;
            let pat: IUIAutomationValuePattern = el
                .GetCurrentPatternAs(UIA_VALUE_PATTERN_ID)
                .map_err(|e| format!("UIA ValuePattern unsupported on '{name}': {e}"))?;
            pat.SetValue(&BSTR::from(text))
                .map_err(|e| format!("UIA SetValue failed on '{name}': {e}"))?;
            Ok(())
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd_raw, name, text);
        Err("Background UIA requires Windows".into())
    }
}

fn post_background_click(hwnd_raw: isize, screen_x: i32, screen_y: i32) -> Result<(), String> {
    validate_private_target_hwnd(Some(hwnd_raw)).map_err(|e| e.to_string())?;
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::{HWND, LPARAM, POINT, WPARAM};
        use windows::Win32::Graphics::Gdi::ScreenToClient;
        use windows::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_LBUTTONDOWN, WM_LBUTTONUP};

        unsafe {
            let hwnd = HWND(hwnd_raw as *mut std::ffi::c_void);
            let mut pt = POINT {
                x: screen_x,
                y: screen_y,
            };
            let _ = ScreenToClient(hwnd, &mut pt);
            let packed = ((pt.y as u16 as usize) << 16) | (pt.x as u16 as usize);
            PostMessageW(
                Some(hwnd),
                WM_LBUTTONDOWN,
                WPARAM(1),
                LPARAM(packed as isize),
            )
            .map_err(|e| format!("PostMessageW(WM_LBUTTONDOWN) failed: {e}"))?;
            PostMessageW(Some(hwnd), WM_LBUTTONUP, WPARAM(0), LPARAM(packed as isize))
                .map_err(|e| format!("PostMessageW(WM_LBUTTONUP) failed: {e}"))?;
            Ok(())
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd_raw, screen_x, screen_y);
        Err("Background PostMessageW requires Windows".into())
    }
}

fn post_background_text(hwnd_raw: isize, text: &str) -> Result<(), String> {
    validate_private_target_hwnd(Some(hwnd_raw)).map_err(|e| e.to_string())?;
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
        use windows::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_CHAR};

        let hwnd = HWND(hwnd_raw as *mut std::ffi::c_void);
        for unit in text.encode_utf16() {
            unsafe { PostMessageW(Some(hwnd), WM_CHAR, WPARAM(unit as usize), LPARAM(0)) }
                .map_err(|e| format!("PostMessageW(WM_CHAR) failed: {e}"))?;
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd_raw, text);
        Err("Background WM_CHAR requires Windows".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

        let elems = vec![
            UiElement {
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

        // execute_checked verifies ExpectText / ExpectGone honestly against provided snapshot.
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
                .is_ok()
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
                .is_ok()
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
}
