use std::sync::Arc;
use std::time::Duration;

use skystrike_core::{ActionCommand, MediaAction, MouseButton, SnapDirection};

use crate::hooks::{SKYSTRIKE_EXTRA_INFO, SafetyHookState};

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
            _ => Err(format!(
                "Unsupported command for foreground injector: {cmd:?}"
            )),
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
    }
}
