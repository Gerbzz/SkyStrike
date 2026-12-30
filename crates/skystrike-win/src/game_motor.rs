//! High-speed pure-Rust native motor engine for real-time 3D viewports and games.
//!
//! Provides:
//! - Hardware DirectInput scancode synthesis (`MAPVK_VK_TO_VSC_EX` / `MAPVK_VK_TO_VSC` +
//!   `KEYEVENTF_SCANCODE` and `KEYEVENTF_EXTENDEDKEY`) tagged with [`SKYSTRIKE_EXTRA_INFO`].
//! - Relative RawInput mouse-delta bursts (`MOUSEEVENTF_MOVE` strictly without
//!   `MOUSEEVENTF_ABSOLUTE`) backed by [`SubpixelDeltaAccumulator`] for drift-free smooth turns.
//! - Non-blocking sustained key-hold (`WASD`/modifiers), camera burst, and rapid-click
//!   [`GameMotorScheduler`] integrated with Wave A's 4-phase [`InputLedger`],
//!   [`HoldLeaseSupervisor`], and `<100 ms` physical takeover relinquishment guard.

use std::collections::HashMap;
use std::num::NonZeroU16;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use skystrike_core::MouseButton;
use skystrike_core::hold::{
    CleanupReport, CleanupStatus, ControlTimeline, ControlTimelineEvent, HeldGroup, HeldInput,
    HoldLeaseSupervisor, HoldSpec, InputLedger, MAX_RENEWABLE_HOLD_MS, Modifier, PressOutcome,
    PressSettlement, ReleaseCause, ReleaseScope, SupervisorDirective, TAKEOVER_RELINQUISH_BUDGET,
    TakeoverAuditSummary,
};

use crate::WinError;
use crate::hooks::{SKYSTRIKE_EXTRA_INFO, SafetyHookState};

/// Default per-tick relative mouse delta clamp to avoid RawInput / anti-cheat spikes.
pub const DEFAULT_MAX_DELTA_PER_TICK: i32 = 256;

/// Hard minimum interval between consecutive rapid-click down edges (ms).
pub const MIN_RAPID_CLICK_INTERVAL_MS: u64 = 16;

/// Default button hold duration for each rapid-click pulse (ms, >= 1 frame @ 120 Hz).
pub const DEFAULT_RAPID_CLICK_HOLD_MS: u64 = 12;

/// Hardware PS/2 Set-1 XT scancode descriptor used for DirectInput / RawInput key synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HardwareKeyStroke {
    pub vk: u16,
    pub scancode: u16,
    pub extended: bool,
}

impl HardwareKeyStroke {
    pub const fn new(vk: u16, scancode: u16, extended: bool) -> Self {
        Self {
            vk,
            scancode,
            extended,
        }
    }
}

/// Returns `true` when `vk` or a `MAPVK_VK_TO_VSC_EX` raw scan code requires `KEYEVENTF_EXTENDEDKEY`.
pub const fn is_extended_scancode(vk: u16, raw_scan: u32) -> bool {
    let prefix = (raw_scan >> 8) & 0xFF;
    if prefix == 0xE0 || prefix == 0xE1 {
        return true;
    }
    matches!(
        vk,
        0x21..=0x28 // PageUp, PageDown, End, Home, Left, Up, Right, Down
            | 0x2D  // Insert
            | 0x2E  // Delete
            | 0x5B  // Left Win
            | 0x5C  // Right Win
            | 0x5D  // Apps
            | 0x6F  // Numpad Divide
            | 0xA3  // Right Control
            | 0xA5 // Right Alt
    )
}

/// Deterministic PS/2 Set-1 US-QWERTY scancode fallback table for standard gaming & 3D keys.
pub const fn fallback_xt_scancode(vk: u16) -> Option<(u16, bool)> {
    let pair = match vk {
        0x1B => (0x01, false),        // Esc
        0x31 => (0x02, false),        // 1
        0x32 => (0x03, false),        // 2
        0x33 => (0x04, false),        // 3
        0x34 => (0x05, false),        // 4
        0x35 => (0x06, false),        // 5
        0x36 => (0x07, false),        // 6
        0x37 => (0x08, false),        // 7
        0x38 => (0x09, false),        // 8
        0x39 => (0x0A, false),        // 9
        0x30 => (0x0B, false),        // 0
        0xBD => (0x0C, false),        // -
        0xBB => (0x0D, false),        // =
        0x08 => (0x0E, false),        // Backspace
        0x09 => (0x0F, false),        // Tab
        0x51 => (0x10, false),        // Q
        0x57 => (0x11, false),        // W
        0x45 => (0x12, false),        // E
        0x52 => (0x13, false),        // R
        0x54 => (0x14, false),        // T
        0x59 => (0x15, false),        // Y
        0x55 => (0x16, false),        // U
        0x49 => (0x17, false),        // I
        0x4F => (0x18, false),        // O
        0x50 => (0x19, false),        // P
        0xDB => (0x1A, false),        // [
        0xDD => (0x1B, false),        // ]
        0x0D => (0x1C, false),        // Enter
        0x11 | 0xA2 => (0x1D, false), // Ctrl / LCtrl
        0xA3 => (0x1D, true),         // RCtrl
        0x41 => (0x1E, false),        // A
        0x53 => (0x1F, false),        // S
        0x44 => (0x20, false),        // D
        0x46 => (0x21, false),        // F
        0x47 => (0x22, false),        // G
        0x48 => (0x23, false),        // H
        0x4A => (0x24, false),        // J
        0x4B => (0x25, false),        // K
        0x4C => (0x26, false),        // L
        0xBA => (0x27, false),        // ;
        0xDE => (0x28, false),        // '
        0xC0 => (0x29, false),        // `
        0x10 | 0xA0 => (0x2A, false), // Shift / LShift
        0xDC => (0x2B, false),        // \
        0x5A => (0x2C, false),        // Z
        0x58 => (0x2D, false),        // X
        0x43 => (0x2E, false),        // C
        0x56 => (0x2F, false),        // V
        0x42 => (0x30, false),        // B
        0x4E => (0x31, false),        // N
        0x4D => (0x32, false),        // M
        0xBC => (0x33, false),        // ,
        0xBE => (0x34, false),        // .
        0xBF => (0x35, false),        // /
        0xA1 => (0x36, false),        // RShift
        0x12 | 0xA4 => (0x38, false), // Alt / LAlt
        0xA5 => (0x38, true),         // RAlt
        0x20 => (0x39, false),        // Space
        0x70 => (0x3B, false),        // F1
        0x71 => (0x3C, false),        // F2
        0x72 => (0x3D, false),        // F3
        0x73 => (0x3E, false),        // F4
        0x74 => (0x3F, false),        // F5
        0x75 => (0x40, false),        // F6
        0x76 => (0x41, false),        // F7
        0x77 => (0x42, false),        // F8
        0x78 => (0x43, false),        // F9
        0x79 => (0x44, false),        // F10
        0x7A => (0x57, false),        // F11
        0x7B => (0x58, false),        // F12
        0x24 => (0x47, true),         // Home
        0x26 => (0x48, true),         // Up
        0x21 => (0x49, true),         // PageUp
        0x25 => (0x4B, true),         // Left
        0x27 => (0x4D, true),         // Right
        0x23 => (0x4F, true),         // End
        0x28 => (0x50, true),         // Down
        0x22 => (0x51, true),         // PageDown
        0x2D => (0x52, true),         // Insert
        0x2E => (0x53, true),         // Delete
        0x5B => (0x5B, true),         // LWin
        0x5C => (0x5C, true),         // RWin
        _ => return None,
    };
    Some(pair)
}

/// Resolves a Windows Virtual-Key code into a hardware [`HardwareKeyStroke`].
///
/// On Windows, queries `MapVirtualKeyW(vk, MAPVK_VK_TO_VSC_EX)` (falling back to
/// `MAPVK_VK_TO_VSC` and [`fallback_xt_scancode`]). On non-Windows hosts, uses the
/// deterministic PS/2 Set-1 XT scancode table.
pub fn resolve_vk_to_scancode(vk: u16) -> Result<HardwareKeyStroke, WinError> {
    #[cfg(windows)]
    {
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            MAPVK_VK_TO_VSC, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW,
        };
        let raw_ex = unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) };
        let raw = if raw_ex != 0 {
            raw_ex
        } else {
            unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC) }
        };
        if raw != 0 {
            let scancode = (raw & 0xFF) as u16;
            let extended = is_extended_scancode(vk, raw);
            return Ok(HardwareKeyStroke::new(vk, scancode, extended));
        }
    }

    fallback_xt_scancode(vk)
        .map(|(scan, ext)| HardwareKeyStroke::new(vk, scan, ext))
        .ok_or_else(|| WinError::Os(format!("no DirectInput scancode mapping for VK {vk:#04x}")))
}

/// Maps a canonical lowercase key name (e.g. `"w"`, `"space"`, `"lshift"`, `"up"`) to a
/// Windows Virtual-Key code.
pub fn key_name_to_vk(name: &str) -> Result<u16, WinError> {
    let lower = name.trim().to_ascii_lowercase();
    let vk = match lower.as_str() {
        "esc" | "escape" => 0x1B,
        "tab" => 0x09,
        "enter" | "return" => 0x0D,
        "space" => 0x20,
        "backspace" => 0x08,
        "shift" | "lshift" => 0xA0,
        "rshift" => 0xA1,
        "ctrl" | "control" | "lctrl" => 0xA2,
        "rctrl" => 0xA3,
        "alt" | "lalt" => 0xA4,
        "ralt" => 0xA5,
        "win" | "meta" | "lwin" => 0x5B,
        "rwin" => 0x5C,
        "up" | "arrowup" => 0x26,
        "down" | "arrowdown" => 0x28,
        "left" | "arrowleft" => 0x25,
        "right" | "arrowright" => 0x27,
        "home" => 0x24,
        "end" => 0x23,
        "pageup" | "pgup" => 0x21,
        "pagedown" | "pgdn" => 0x22,
        "insert" | "ins" => 0x2D,
        "delete" | "del" => 0x2E,
        "minus" | "-" => 0xBD,
        "equal" | "equals" | "=" => 0xBB,
        "grave" | "`" => 0xC0,
        s if s.len() == 1 => {
            let b = s.as_bytes()[0];
            if b.is_ascii_lowercase() {
                u16::from(b.to_ascii_uppercase())
            } else if b.is_ascii_digit() {
                u16::from(b)
            } else {
                return Err(WinError::Os(format!(
                    "unsupported game motor key: '{name}'"
                )));
            }
        }
        s if s.starts_with('f') => {
            let n: u16 = s[1..]
                .parse()
                .map_err(|_| WinError::Os(format!("unsupported function key: '{name}'")))?;
            if (1..=12).contains(&n) {
                0x70 + (n - 1)
            } else {
                return Err(WinError::Os(format!("function key out of range: '{name}'")));
            }
        }
        _ => {
            return Err(WinError::Os(format!(
                "unsupported game motor key: '{name}'"
            )));
        }
    };
    Ok(vk)
}

/// Resolves a key name directly into a [`HardwareKeyStroke`].
pub fn resolve_key_name(name: &str) -> Result<HardwareKeyStroke, WinError> {
    resolve_vk_to_scancode(key_name_to_vk(name)?)
}

/// Maps a Wave A [`Modifier`] to its left-side Windows Virtual-Key code.
pub const fn modifier_to_vk(modifier: Modifier) -> u16 {
    match modifier {
        Modifier::Shift => 0xA0,
        Modifier::Control => 0xA2,
        Modifier::Alt => 0xA4,
        Modifier::Meta => 0x5B,
    }
}

/// Integer remainder accumulator converting continuous fractional camera-turn deltas into
/// drift-free integer RawInput `SendInput` deltas.
///
/// Rounds accumulated deltas to the nearest integer at each step so instantaneous tracking error
/// stays strictly within `[-0.5, +0.5]` pixels and cumulative sum over any sequence of steps
/// equals `round(sum(dx), sum(dy))` with zero long-term drift.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SubpixelDeltaAccumulator {
    rem_x: f64,
    rem_y: f64,
}

impl SubpixelDeltaAccumulator {
    pub const fn new() -> Self {
        Self {
            rem_x: 0.0,
            rem_y: 0.0,
        }
    }

    /// Resets any residual fractional remainder to zero.
    pub fn reset(&mut self) {
        self.rem_x = 0.0;
        self.rem_y = 0.0;
    }

    /// Current sub-pixel fractional remainder `(rem_x, rem_y)` in `[-0.5, 0.5]`.
    pub const fn remainder(&self) -> (f64, f64) {
        (self.rem_x, self.rem_y)
    }

    /// Accumulates `(dx, dy)` and emits the integer delta to inject on this tick.
    /// Non-finite inputs are ignored cleanly without poisoning the accumulator.
    pub fn accumulate(&mut self, dx: f64, dy: f64) -> (i32, i32) {
        if !dx.is_finite() || !dy.is_finite() {
            return (0, 0);
        }
        let total_x = self.rem_x + dx;
        let total_y = self.rem_y + dy;
        let emit_x = total_x
            .round()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
        let emit_y = total_y
            .round()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
        self.rem_x = total_x - f64::from(emit_x);
        self.rem_y = total_y - f64::from(emit_y);
        (emit_x, emit_y)
    }
}

/// Velocity profile for a multi-tick 3D relative camera burst.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraEasing {
    #[default]
    Linear,
    /// Cubic S-curve `3t^2 - 2t^3` for smooth viewport/FPS camera sweeps.
    SmoothStep,
}

impl CameraEasing {
    /// Cumulative fraction in `[0.0, 1.0]` reached at normalized progress `t in [0.0, 1.0]`.
    pub fn progress(self, t: f64) -> f64 {
        let clamped = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => clamped,
            Self::SmoothStep => clamped * clamped * (3.0 - 2.0 * clamped),
        }
    }
}

/// Specification for a non-blocking relative RawInput mouse-delta camera burst.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RelativeBurstSpec {
    pub total_dx: f64,
    pub total_dy: f64,
    /// Number of discrete relative ticks (`>= 1`).
    pub steps: u32,
    pub tick_interval_ms: u64,
    pub easing: CameraEasing,
    pub max_delta_per_tick: i32,
}

impl RelativeBurstSpec {
    pub fn linear(total_dx: f64, total_dy: f64, steps: u32, tick_interval_ms: u64) -> Self {
        Self {
            total_dx,
            total_dy,
            steps,
            tick_interval_ms,
            easing: CameraEasing::Linear,
            max_delta_per_tick: DEFAULT_MAX_DELTA_PER_TICK,
        }
    }

    pub fn validate(&self) -> Result<(), WinError> {
        if !self.total_dx.is_finite() || !self.total_dy.is_finite() {
            return Err(WinError::Os(
                "camera burst deltas must be finite numbers".into(),
            ));
        }
        if self.steps == 0 {
            return Err(WinError::Os("camera burst requires steps >= 1".into()));
        }
        if self.max_delta_per_tick <= 0 {
            return Err(WinError::Os(
                "camera burst max_delta_per_tick must be positive".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct ActiveCameraBurst {
    id: u64,
    spec: RelativeBurstSpec,
    completed_steps: u32,
    prev_progress: f64,
    next_tick_at: Instant,
    accumulator: SubpixelDeltaAccumulator,
}

impl ActiveCameraBurst {
    fn new(id: u64, spec: RelativeBurstSpec, started_at: Instant) -> Self {
        Self {
            id,
            spec,
            completed_steps: 0,
            prev_progress: 0.0,
            next_tick_at: started_at,
            accumulator: SubpixelDeltaAccumulator::new(),
        }
    }

    fn is_done(&self) -> bool {
        self.completed_steps >= self.spec.steps
    }

    fn poll_delta(&mut self, now: Instant) -> Option<(i32, i32)> {
        if self.is_done() || now < self.next_tick_at {
            return None;
        }
        self.completed_steps += 1;
        let t = f64::from(self.completed_steps) / f64::from(self.spec.steps);
        let next_progress = self.spec.easing.progress(t);
        let frac = next_progress - self.prev_progress;
        self.prev_progress = next_progress;

        let (raw_dx, raw_dy) = self
            .accumulator
            .accumulate(self.spec.total_dx * frac, self.spec.total_dy * frac);
        let cap = self.spec.max_delta_per_tick;
        let clamped_dx = raw_dx.clamp(-cap, cap);
        let clamped_dy = raw_dy.clamp(-cap, cap);
        // Re-inject any clamped excess back into the remainder so the total turn stays conserved
        // across subsequent steps when possible.
        if clamped_dx != raw_dx || clamped_dy != raw_dy {
            let excess_x = f64::from(raw_dx - clamped_dx);
            let excess_y = f64::from(raw_dy - clamped_dy);
            self.accumulator.rem_x += excess_x;
            self.accumulator.rem_y += excess_y;
        }
        self.next_tick_at = now + Duration::from_millis(self.spec.tick_interval_ms);
        Some((clamped_dx, clamped_dy))
    }
}

/// Hardware I/O abstraction for DirectInput scancodes, relative RawInput mouse deltas, and
/// mouse buttons. Implemented natively via Win32 `SendInput` and mocked deterministically in tests.
pub trait MotorHardwareSink {
    fn send_scancode(&mut self, stroke: HardwareKeyStroke, down: bool) -> Result<(), WinError>;
    fn send_relative_mouse(&mut self, dx: i32, dy: i32) -> Result<(), WinError>;
    fn send_mouse_button(&mut self, button: MouseButton, down: bool) -> Result<(), WinError>;
}

/// Native Windows `SendInput` sink using pure hardware scancodes (`KEYEVENTF_SCANCODE`),
/// relative RawInput mouse motion (`MOUSEEVENTF_MOVE` without `MOUSEEVENTF_ABSOLUTE`),
/// and [`SKYSTRIKE_EXTRA_INFO`] self-origin tagging.
#[derive(Debug, Default, Clone, Copy)]
pub struct Win32GameMotorSink;

#[cfg(windows)]
fn build_scancode_input(
    stroke: HardwareKeyStroke,
    down: bool,
) -> windows::Win32::UI::Input::KeyboardAndMouse::INPUT {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP,
        KEYEVENTF_SCANCODE, VIRTUAL_KEY,
    };
    let mut flags = KEYEVENTF_SCANCODE;
    if stroke.extended {
        flags |= KEYEVENTF_EXTENDEDKEY;
    }
    if !down {
        flags |= KEYEVENTF_KEYUP;
    }
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                // DirectInput reads pure hardware scancodes when wVk == 0 + KEYEVENTF_SCANCODE.
                wVk: VIRTUAL_KEY(0),
                wScan: stroke.scancode,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
            },
        },
    }
}

#[cfg(windows)]
fn build_relative_mouse_input(
    dx: i32,
    dy: i32,
) -> windows::Win32::UI::Input::KeyboardAndMouse::INPUT {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_MOVE, MOUSEINPUT,
    };
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx,
                dy,
                mouseData: 0,
                // Strictly relative RawInput delta: NO MOUSEEVENTF_ABSOLUTE / VIRTUALDESK.
                dwFlags: MOUSEEVENTF_MOVE,
                time: 0,
                dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
            },
        },
    }
}

#[cfg(windows)]
fn build_mouse_button_input(
    button: MouseButton,
    down: bool,
) -> windows::Win32::UI::Input::KeyboardAndMouse::INPUT {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
        MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP,
        MOUSEINPUT,
    };
    let flags = match (button, down) {
        (MouseButton::Left, true) => MOUSEEVENTF_LEFTDOWN,
        (MouseButton::Left, false) => MOUSEEVENTF_LEFTUP,
        (MouseButton::Right, true) => MOUSEEVENTF_RIGHTDOWN,
        (MouseButton::Right, false) => MOUSEEVENTF_RIGHTUP,
        (MouseButton::Middle, true) => MOUSEEVENTF_MIDDLEDOWN,
        (MouseButton::Middle, false) => MOUSEEVENTF_MIDDLEUP,
    };
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx: 0,
                dy: 0,
                mouseData: 0,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
            },
        },
    }
}

impl MotorHardwareSink for Win32GameMotorSink {
    fn send_scancode(&mut self, stroke: HardwareKeyStroke, down: bool) -> Result<(), WinError> {
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::{INPUT, SendInput};
            let input = build_scancode_input(stroke, down);
            let sent = unsafe { SendInput(&[input], size_of::<INPUT>() as i32) };
            if sent != 1 {
                return Err(WinError::Os(format!(
                    "SendInput scancode {:#04x} (down={down}) inserted {sent}/1 events",
                    stroke.scancode
                )));
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = (stroke, down);
            Err(WinError::Os("Win32GameMotorSink requires Windows".into()))
        }
    }

    fn send_relative_mouse(&mut self, dx: i32, dy: i32) -> Result<(), WinError> {
        if dx == 0 && dy == 0 {
            return Ok(());
        }
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::{INPUT, SendInput};
            let input = build_relative_mouse_input(dx, dy);
            let sent = unsafe { SendInput(&[input], size_of::<INPUT>() as i32) };
            if sent != 1 {
                return Err(WinError::Os(format!(
                    "SendInput relative mouse ({dx}, {dy}) inserted {sent}/1 events"
                )));
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = (dx, dy);
            Err(WinError::Os("Win32GameMotorSink requires Windows".into()))
        }
    }

    fn send_mouse_button(&mut self, button: MouseButton, down: bool) -> Result<(), WinError> {
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::{INPUT, SendInput};
            let input = build_mouse_button_input(button, down);
            let sent = unsafe { SendInput(&[input], size_of::<INPUT>() as i32) };
            if sent != 1 {
                return Err(WinError::Os(format!(
                    "SendInput mouse button {button:?} (down={down}) inserted {sent}/1 events"
                )));
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = (button, down);
            Err(WinError::Os("Win32GameMotorSink requires Windows".into()))
        }
    }
}

#[derive(Debug)]
struct ActiveKeyHold {
    supervisor: HoldLeaseSupervisor,
    /// `(ledger_generation, stroke)` registered in press order.
    edges: Vec<(u64, HardwareKeyStroke)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RapidClickPhase {
    WaitingNextDown,
    ButtonHeld {
        generation: u64,
        release_at: Instant,
    },
}

#[derive(Debug, Clone)]
struct RapidClickSchedule {
    id: u64,
    button: MouseButton,
    remaining_clicks: u32,
    interval: Duration,
    hold_duration: Duration,
    next_down_at: Instant,
    phase: RapidClickPhase,
}

/// Summary returned by each non-blocking [`GameMotorScheduler::tick`] call.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GameMotorTickReport {
    pub takeover_triggered: bool,
    pub relinquished: Option<CleanupReport>,
    pub holds_renewed: usize,
    pub holds_completed: usize,
    pub camera_deltas_sent: Vec<(i32, i32)>,
    pub rapid_clicks_completed: usize,
    pub active_holds: usize,
    pub active_bursts: usize,
    pub active_rapid_clicks: usize,
}

/// Non-blocking sustained key-hold, relative camera burst, and rapid-click state machine.
///
/// Every held key, modifier, and mouse button is registered in Wave A's 4-phase [`InputLedger`]
/// and supervised by [`HoldLeaseSupervisor`]. Physical user takeover or `Esc×2` abort immediately
/// unwinds all held inputs in reverse (LIFO) order inside the `<100 ms` takeover SLA.
pub struct GameMotorScheduler<S: MotorHardwareSink> {
    safety: Arc<SafetyHookState>,
    turn_generation: u64,
    sink: S,
    ledger: InputLedger,
    stroke_by_gen: HashMap<u64, HardwareKeyStroke>,
    holds: Vec<ActiveKeyHold>,
    bursts: Vec<ActiveCameraBurst>,
    rapid_clicks: Vec<RapidClickSchedule>,
    next_schedule_id: u64,
    adapter_hold_cap_ms: u16,
    timeline: ControlTimeline,
    origin: Instant,
}

impl<S: MotorHardwareSink> GameMotorScheduler<S> {
    pub fn new(safety: Arc<SafetyHookState>, sink: S) -> Self {
        let turn_generation = safety.turn_cancel_gen();
        Self::for_turn(safety, turn_generation, sink)
    }

    pub fn for_turn(safety: Arc<SafetyHookState>, turn_generation: u64, sink: S) -> Self {
        Self {
            safety,
            turn_generation,
            sink,
            ledger: InputLedger::new(),
            stroke_by_gen: HashMap::new(),
            holds: Vec::new(),
            bursts: Vec::new(),
            rapid_clicks: Vec::new(),
            next_schedule_id: 1,
            adapter_hold_cap_ms: MAX_RENEWABLE_HOLD_MS,
            timeline: ControlTimeline::with_capacity(128),
            origin: Instant::now(),
        }
    }

    pub fn with_hold_cap_ms(mut self, cap_ms: u16) -> Self {
        self.adapter_hold_cap_ms = cap_ms.clamp(1, MAX_RENEWABLE_HOLD_MS);
        self
    }

    pub fn sink(&self) -> &S {
        &self.sink
    }

    pub fn sink_mut(&mut self) -> &mut S {
        &mut self.sink
    }

    pub fn ledger(&self) -> &InputLedger {
        &self.ledger
    }

    pub fn timeline(&self) -> &ControlTimeline {
        &self.timeline
    }

    pub fn takeover_audit_summary(&self) -> TakeoverAuditSummary {
        self.timeline.takeover_summary()
    }

    pub fn is_idle(&self) -> bool {
        self.holds.is_empty() && self.bursts.is_empty() && self.rapid_clicks.is_empty()
    }

    /// Re-synchronizes this scheduler's pinned turn generation with the current
    /// [`SafetyHookState::turn_cancel_gen`] at the start of a new authorized turn,
    /// and clears a settled interrupt flag on [`InputLedger`] when zero held keys
    /// remain and no fail-closed cleanup latch is active.
    pub fn sync_turn_generation(&mut self) {
        self.turn_generation = self.safety.turn_cancel_gen();
        let _ = self.ledger.clear_interrupt_if_clean();
    }

    /// Explicitly binds this scheduler to a caller-supplied turn cancellation generation
    /// and clears a settled interrupt flag on [`InputLedger`] when clean.
    pub fn begin_turn(&mut self, turn_generation: u64) {
        self.turn_generation = turn_generation;
        let _ = self.ledger.clear_interrupt_if_clean();
    }

    pub fn turn_generation(&self) -> u64 {
        self.turn_generation
    }

    fn is_takeover_or_aborted(&self) -> bool {
        self.safety.is_aborted()
            || self.safety.is_user_takeover()
            || self.turn_generation != self.safety.turn_cancel_gen()
    }

    fn ensure_admissible(&self) -> Result<(), WinError> {
        if self.is_takeover_or_aborted() {
            return Err(WinError::Aborted(
                "game motor aborted by physical user takeover or killswitch".into(),
            ));
        }
        if self.ledger.is_fail_closed() {
            return Err(WinError::Aborted(
                "game motor input ledger is latched fail-closed after incomplete cleanup".into(),
            ));
        }
        Ok(())
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_schedule_id;
        self.next_schedule_id = self.next_schedule_id.saturating_add(1);
        id
    }

    /// Starts a non-blocking sustained DirectInput key hold (e.g. `WASD` movement + optional
    /// modifier such as `Shift` sprint) bounded by `duration_ms` and supervised on a 25 ms/60 ms
    /// lease cadence.
    pub fn schedule_key_hold(
        &mut self,
        keys: Vec<String>,
        modifier: Option<Modifier>,
        duration_ms: u16,
        now: Instant,
    ) -> Result<u64, WinError> {
        self.ensure_admissible()?;
        let nz_duration = NonZeroU16::new(duration_ms)
            .ok_or_else(|| WinError::Os("key hold duration_ms must be > 0".into()))?;
        let spec = HoldSpec {
            inputs: HeldGroup::Keys {
                keys: keys.clone(),
                modifier,
            },
            duration_ms: nz_duration,
        };
        let lease_id = self.alloc_id();
        let deadline = now + Duration::from_millis(u64::from(duration_ms));
        let mut supervisor = HoldLeaseSupervisor::reserve(
            lease_id,
            spec.clone(),
            now,
            deadline,
            deadline,
            self.adapter_hold_cap_ms,
        )
        .map_err(|e| WinError::Os(e.to_string()))?;

        // Pre-resolve every scancode BEFORE injecting any OS key-down edge.
        let mut resolved: Vec<(HeldInput, HardwareKeyStroke)> = Vec::new();
        for edge in spec.inputs.press_order_edges() {
            let stroke = match &edge {
                HeldInput::Modifier(m) => resolve_vk_to_scancode(modifier_to_vk(*m))?,
                HeldInput::Key(name) => resolve_key_name(name)?,
                HeldInput::Button(_) => continue,
            };
            resolved.push((edge, stroke));
        }

        supervisor
            .begin_press(now)
            .map_err(|e| WinError::Os(e.to_string()))?;

        let mut registered: Vec<(u64, HardwareKeyStroke)> = Vec::with_capacity(resolved.len());
        for (held_input, stroke) in resolved {
            let gen_id = self
                .ledger
                .begin_press(held_input)
                .map_err(|e| WinError::Aborted(e.to_string()))?;
            self.stroke_by_gen.insert(gen_id, stroke);
            match self.sink.send_scancode(stroke, true) {
                Ok(()) => match self.ledger.finish_press(gen_id, PressOutcome::Succeeded) {
                    Ok(PressSettlement::Held { generation }) => {
                        registered.push((generation, stroke));
                    }
                    Ok(PressSettlement::NeedsCompensation {
                        compensation_generation,
                        ..
                    }) => {
                        self.stroke_by_gen.insert(compensation_generation, stroke);
                        let _ = self.release_single_generation(compensation_generation);
                        return Err(WinError::Aborted(
                            "key hold cancelled during press; compensated".into(),
                        ));
                    }
                    Ok(PressSettlement::Discarded) => {}
                    Err(e) => {
                        let _ = self.emergency_relinquish(now);
                        return Err(WinError::Aborted(e.to_string()));
                    }
                },
                Err(err) => {
                    let _ = self
                        .ledger
                        .finish_press(gen_id, PressOutcome::FailedBeforeSend);
                    self.stroke_by_gen.remove(&gen_id);
                    // Unwind any modifiers/keys already pressed for this chord.
                    for (prev_gen, _) in registered.into_iter().rev() {
                        let _ = self.release_single_generation(prev_gen);
                    }
                    return Err(err);
                }
            }
        }

        supervisor
            .mark_held(now)
            .map_err(|e| WinError::Os(e.to_string()))?;

        self.holds.push(ActiveKeyHold {
            supervisor,
            edges: registered,
        });
        Ok(lease_id)
    }

    /// Queues a non-blocking smooth relative RawInput camera-turn burst.
    pub fn schedule_camera_burst(
        &mut self,
        spec: RelativeBurstSpec,
        now: Instant,
    ) -> Result<u64, WinError> {
        self.ensure_admissible()?;
        spec.validate()?;
        let id = self.alloc_id();
        self.bursts.push(ActiveCameraBurst::new(id, spec, now));
        Ok(id)
    }

    /// Queues a bounded non-blocking rapid-click burst (`clicks >= 1`), tracking each button-down
    /// edge in [`InputLedger`] so takeover mid-click immediately releases the button.
    pub fn schedule_rapid_click(
        &mut self,
        button: MouseButton,
        clicks: u32,
        interval_ms: u64,
        hold_ms: u64,
        now: Instant,
    ) -> Result<u64, WinError> {
        self.ensure_admissible()?;
        if clicks == 0 {
            return Err(WinError::Os("rapid click requires clicks >= 1".into()));
        }
        let interval = Duration::from_millis(interval_ms.max(MIN_RAPID_CLICK_INTERVAL_MS));
        let hold_duration = Duration::from_millis(hold_ms.max(1)).min(interval);
        let id = self.alloc_id();
        self.rapid_clicks.push(RapidClickSchedule {
            id,
            button,
            remaining_clicks: clicks,
            interval,
            hold_duration,
            next_down_at: now,
            phase: RapidClickPhase::WaitingNextDown,
        });
        Ok(id)
    }

    /// Immediately cancels all active bursts/clicks and unwinds every held key/modifier/button
    /// in LIFO order through [`InputLedger`], recording a `<100 ms` takeover audit event.
    pub fn emergency_relinquish(&mut self, now: Instant) -> CleanupReport {
        let detect_ns = now.saturating_duration_since(self.origin).as_nanos() as u64;
        self.bursts.clear();
        self.rapid_clicks.clear();
        for hold in &mut self.holds {
            hold.supervisor.request_release(ReleaseCause::UserTakeover);
        }

        let plan = self.ledger.begin_release(ReleaseScope::Interrupt);
        let receipts = self.execute_release_plan(&plan);
        let report = self.ledger.commit_release(&plan, &receipts);

        for hold in &mut self.holds {
            hold.supervisor.record_release_attempt(now, report.status);
        }
        if report.status.is_clean() && report.remaining == 0 {
            self.holds.clear();
        }

        let released_ns = Instant::now()
            .saturating_duration_since(self.origin)
            .as_nanos() as u64;
        let held_after = self.ledger.held_snapshot().known_count();
        self.timeline.push(ControlTimelineEvent::TakeoverReleased {
            input_at_ns: detect_ns,
            released_at_ns: released_ns.max(detect_ns),
            held_after,
            cleanup: report.status,
        });
        report
    }

    /// Cleanly releases all active schedules without tripping an interrupt latch.
    pub fn relinquish_all(&mut self, now: Instant) -> CleanupReport {
        self.bursts.clear();
        self.rapid_clicks.clear();
        for hold in &mut self.holds {
            hold.supervisor.request_release(ReleaseCause::ExplicitStop);
        }
        let plan = self.ledger.begin_release(ReleaseScope::All);
        let receipts = self.execute_release_plan(&plan);
        let report = self.ledger.commit_release(&plan, &receipts);
        for hold in &mut self.holds {
            hold.supervisor.record_release_attempt(now, report.status);
        }
        if report.status.is_clean() && report.remaining == 0 {
            self.holds.clear();
        }
        report
    }

    /// Advances all non-blocking key holds, camera bursts, and rapid-click schedules at `now`.
    /// Never sleeps; returns immediately so the caller can drive at 60–1000 Hz or on a timer.
    pub fn tick(&mut self, now: Instant) -> GameMotorTickReport {
        let mut report = GameMotorTickReport::default();

        // Hard takeover / abort gate evaluated BEFORE dispatching any synthetic event.
        if self.is_takeover_or_aborted() {
            report.takeover_triggered = true;
            if !self.is_idle() || self.ledger.held_snapshot().known_count() != Some(0) {
                report.relinquished = Some(self.emergency_relinquish(now));
            }
            report.active_holds = self.holds.len();
            report.active_bursts = self.bursts.len();
            report.active_rapid_clicks = self.rapid_clicks.len();
            return report;
        }

        // 1. Poll sustained key-hold lease supervisors (25 ms renew / 60 ms TTL / release retries).
        let mut idx = 0;
        while idx < self.holds.len() {
            let directive = self.holds[idx].supervisor.poll_directive(now);
            match directive {
                SupervisorDirective::HoldActive { .. } | SupervisorDirective::AwaitRetry { .. } => {
                    idx += 1;
                }
                SupervisorDirective::RenewDue => {
                    let context_ok = !self.is_takeover_or_aborted();
                    if self.holds[idx].supervisor.renew(now, context_ok).is_ok() {
                        report.holds_renewed += 1;
                        idx += 1;
                    } else {
                        let status = self.release_hold_at(idx, now);
                        if status.is_clean() {
                            self.holds.remove(idx);
                            report.holds_completed += 1;
                        } else {
                            idx += 1;
                        }
                    }
                }
                SupervisorDirective::TriggerRelease(_) | SupervisorDirective::RetryReleaseDue => {
                    let status = self.release_hold_at(idx, now);
                    if status.is_clean() {
                        self.holds.remove(idx);
                        report.holds_completed += 1;
                    } else {
                        idx += 1;
                    }
                }
                SupervisorDirective::Settled => {
                    self.holds.remove(idx);
                    report.holds_completed += 1;
                }
                SupervisorDirective::FailClosed(_) => {
                    idx += 1;
                }
            }
        }

        // 2. Advance relative RawInput camera bursts.
        let mut b_idx = 0;
        while b_idx < self.bursts.len() {
            if self.is_takeover_or_aborted() {
                report.takeover_triggered = true;
                report.relinquished = Some(self.emergency_relinquish(now));
                break;
            }
            if let Some((dx, dy)) = self.bursts[b_idx].poll_delta(now)
                && (dx != 0 || dy != 0)
                && self.sink.send_relative_mouse(dx, dy).is_ok()
            {
                report.camera_deltas_sent.push((dx, dy));
            }
            if self.bursts[b_idx].is_done() {
                let _finished_id = self.bursts.remove(b_idx).id;
            } else {
                b_idx += 1;
            }
        }

        // 3. Advance rapid-click schedules.
        let mut r_idx = 0;
        while r_idx < self.rapid_clicks.len() {
            if self.is_takeover_or_aborted() {
                report.takeover_triggered = true;
                report.relinquished = Some(self.emergency_relinquish(now));
                break;
            }
            let button = self.rapid_clicks[r_idx].button;
            let phase = self.rapid_clicks[r_idx].phase;
            match phase {
                RapidClickPhase::WaitingNextDown => {
                    if self.rapid_clicks[r_idx].remaining_clicks == 0 {
                        let _done_id = self.rapid_clicks.remove(r_idx).id;
                        continue;
                    }
                    if now >= self.rapid_clicks[r_idx].next_down_at
                        && let Ok(gen_id) = self.ledger.begin_press(HeldInput::Button(button))
                    {
                        match self.sink.send_mouse_button(button, true) {
                            Ok(()) => {
                                if matches!(
                                    self.ledger.finish_press(gen_id, PressOutcome::Succeeded),
                                    Ok(PressSettlement::Held { .. })
                                ) {
                                    let release_at = now + self.rapid_clicks[r_idx].hold_duration;
                                    self.rapid_clicks[r_idx].phase = RapidClickPhase::ButtonHeld {
                                        generation: gen_id,
                                        release_at,
                                    };
                                }
                            }
                            Err(_) => {
                                let _ = self
                                    .ledger
                                    .finish_press(gen_id, PressOutcome::FailedBeforeSend);
                            }
                        }
                    }
                    r_idx += 1;
                }
                RapidClickPhase::ButtonHeld {
                    generation,
                    release_at,
                } => {
                    if now >= release_at {
                        let clean = self.release_single_generation(generation).is_clean();
                        if clean {
                            let sched = &mut self.rapid_clicks[r_idx];
                            sched.remaining_clicks = sched.remaining_clicks.saturating_sub(1);
                            sched.next_down_at = now + sched.interval;
                            sched.phase = RapidClickPhase::WaitingNextDown;
                            report.rapid_clicks_completed += 1;
                            if sched.remaining_clicks == 0 {
                                self.rapid_clicks.remove(r_idx);
                                continue;
                            }
                        }
                    }
                    r_idx += 1;
                }
            }
        }

        report.active_holds = self.holds.len();
        report.active_bursts = self.bursts.len();
        report.active_rapid_clicks = self.rapid_clicks.len();
        report
    }

    fn release_hold_at(&mut self, hold_idx: usize, now: Instant) -> CleanupStatus {
        let edges: Vec<u64> = self.holds[hold_idx]
            .edges
            .iter()
            .rev()
            .map(|(g, _)| *g)
            .collect();
        let mut worst = CleanupStatus::NotNeeded;
        for gen_id in edges {
            let status = self.release_single_generation(gen_id);
            if status.requires_fail_closed_latch() {
                worst = status;
            } else if worst == CleanupStatus::NotNeeded && status == CleanupStatus::Completed {
                worst = CleanupStatus::Completed;
            }
        }
        self.holds[hold_idx]
            .supervisor
            .record_release_attempt(now, worst)
    }

    fn release_single_generation(&mut self, gen_id: u64) -> CleanupStatus {
        let plan = self.ledger.begin_release(ReleaseScope::Compensate(gen_id));
        if plan.is_empty() {
            return CleanupStatus::NotNeeded;
        }
        let receipts = self.execute_release_plan(&plan);
        let report = self.ledger.commit_release(&plan, &receipts);
        if report.status.is_clean() {
            self.stroke_by_gen.remove(&gen_id);
        }
        report.status
    }

    fn execute_release_plan(
        &mut self,
        plan: &skystrike_core::hold::ReleasePlan,
    ) -> Vec<(u64, Result<(), String>)> {
        let mut receipts = Vec::with_capacity(plan.entries.len());
        for (gen_id, input) in &plan.entries {
            let result = match input {
                HeldInput::Button(button) => self
                    .sink
                    .send_mouse_button(*button, false)
                    .map_err(|e| e.to_string()),
                HeldInput::Key(_) | HeldInput::Modifier(_) => {
                    if let Some(&stroke) = self.stroke_by_gen.get(gen_id) {
                        self.sink
                            .send_scancode(stroke, false)
                            .map_err(|e| e.to_string())
                    } else {
                        Err(format!(
                            "missing hardware scancode record for generation {gen_id}"
                        ))
                    }
                }
            };
            if result.is_ok() {
                self.stroke_by_gen.remove(gen_id);
            }
            receipts.push((*gen_id, result));
        }
        receipts
    }
}

impl<S: MotorHardwareSink> Drop for GameMotorScheduler<S> {
    fn drop(&mut self) {
        if self.ledger.held_snapshot().known_count() != Some(0) {
            let _ = self.relinquish_all(Instant::now());
        }
    }
}

/// Returns `true` when an elapsed takeover release duration satisfies Wave A's `<100 ms` budget.
pub fn meets_takeover_budget(elapsed: Duration) -> bool {
    elapsed < TAKEOVER_RELINQUISH_BUDGET
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum MockEvent {
        Key {
            stroke: HardwareKeyStroke,
            down: bool,
        },
        MouseRel {
            dx: i32,
            dy: i32,
        },
        MouseBtn {
            button: MouseButton,
            down: bool,
        },
    }

    #[derive(Default)]
    struct MockMotorSink {
        events: Vec<MockEvent>,
        fail_next_key_up: bool,
    }

    impl MotorHardwareSink for MockMotorSink {
        fn send_scancode(&mut self, stroke: HardwareKeyStroke, down: bool) -> Result<(), WinError> {
            if !down && self.fail_next_key_up {
                self.fail_next_key_up = false;
                return Err(WinError::Os("simulated SendInput UP failure".into()));
            }
            self.events.push(MockEvent::Key { stroke, down });
            Ok(())
        }

        fn send_relative_mouse(&mut self, dx: i32, dy: i32) -> Result<(), WinError> {
            self.events.push(MockEvent::MouseRel { dx, dy });
            Ok(())
        }

        fn send_mouse_button(&mut self, button: MouseButton, down: bool) -> Result<(), WinError> {
            self.events.push(MockEvent::MouseBtn { button, down });
            Ok(())
        }
    }

    #[test]
    fn directinput_scancode_mapping_covers_wasd_and_extended_arrows() {
        let w = resolve_key_name("w").unwrap();
        assert_eq!(w.scancode, 0x11);
        assert!(!w.extended);

        let a = resolve_key_name("a").unwrap();
        assert_eq!(a.scancode, 0x1E);
        assert!(!a.extended);

        let s = resolve_key_name("s").unwrap();
        assert_eq!(s.scancode, 0x1F);
        assert!(!s.extended);

        let d = resolve_key_name("d").unwrap();
        assert_eq!(d.scancode, 0x20);
        assert!(!d.extended);

        let up = resolve_key_name("up").unwrap();
        assert_eq!(up.scancode, 0x48);
        assert!(up.extended);

        let rctrl = resolve_key_name("rctrl").unwrap();
        assert!(rctrl.extended);
        assert!(is_extended_scancode(0x26, 0xE048));
        assert!(!is_extended_scancode(0x57, 0x0011));
    }

    #[test]
    fn subpixel_delta_accumulator_has_zero_cumulative_drift() {
        let mut acc = SubpixelDeltaAccumulator::new();
        let mut sum_x = 0i32;
        let mut sum_y = 0i32;
        for _ in 0..100 {
            let (dx, dy) = acc.accumulate(0.37, -1.23);
            sum_x += dx;
            sum_y += dy;
            let (rx, ry) = acc.remainder();
            assert!(rx.abs() <= 0.500_001);
            assert!(ry.abs() <= 0.500_001);
        }
        assert_eq!(sum_x, 37);
        assert_eq!(sum_y, -123);

        // Non-finite samples must be ignored without corrupting the accumulator.
        assert_eq!(acc.accumulate(f64::NAN, 5.0), (0, 0));
        assert_eq!(acc.accumulate(1.0, f64::INFINITY), (0, 0));
    }

    #[test]
    fn camera_burst_smoothstep_conserves_exact_total_turn() {
        let safety = SafetyHookState::new();
        let mut sched = GameMotorScheduler::new(safety, MockMotorSink::default());
        let t0 = Instant::now();
        let spec = RelativeBurstSpec {
            total_dx: 125.0,
            total_dy: -43.0,
            steps: 20,
            tick_interval_ms: 5,
            easing: CameraEasing::SmoothStep,
            max_delta_per_tick: 64,
        };
        sched.schedule_camera_burst(spec, t0).unwrap();

        let mut total_dx = 0i32;
        let mut total_dy = 0i32;
        for i in 0..25 {
            let report = sched.tick(t0 + Duration::from_millis(i * 5));
            for (dx, dy) in report.camera_deltas_sent {
                total_dx += dx;
                total_dy += dy;
            }
        }
        assert!(sched.is_idle());
        assert_eq!((total_dx, total_dy), (125, -43));
    }

    #[test]
    fn sustained_wasd_sprint_renews_lease_and_unwinds_keys_before_modifier() {
        let safety = SafetyHookState::new();
        let mut sched = GameMotorScheduler::new(safety, MockMotorSink::default());
        let t0 = Instant::now();

        sched
            .schedule_key_hold(vec!["w".into()], Some(Modifier::Shift), 90, t0)
            .unwrap();
        assert_eq!(sched.ledger().held_snapshot().known_count(), Some(2));

        // Renew at 25 ms, 50 ms, 75 ms; complete and release at 95 ms.
        let r1 = sched.tick(t0 + Duration::from_millis(25));
        assert_eq!(r1.holds_renewed, 1);
        assert_eq!(r1.active_holds, 1);

        let r2 = sched.tick(t0 + Duration::from_millis(50));
        assert_eq!(r2.holds_renewed, 1);

        let r3 = sched.tick(t0 + Duration::from_millis(75));
        assert_eq!(r3.holds_renewed, 1);

        let r4 = sched.tick(t0 + Duration::from_millis(95));
        assert_eq!(r4.holds_completed, 1);
        assert!(sched.is_idle());
        assert!(sched.ledger().held_snapshot().is_clear());

        // Verify exact press/release ordering: Shift DOWN, W DOWN -> W UP, Shift UP (LIFO!).
        let shift = resolve_vk_to_scancode(modifier_to_vk(Modifier::Shift)).unwrap();
        let w = resolve_key_name("w").unwrap();
        assert_eq!(
            sched.sink().events,
            vec![
                MockEvent::Key {
                    stroke: shift,
                    down: true
                },
                MockEvent::Key {
                    stroke: w,
                    down: true
                },
                MockEvent::Key {
                    stroke: w,
                    down: false
                },
                MockEvent::Key {
                    stroke: shift,
                    down: false
                },
            ]
        );
    }

    #[test]
    fn physical_takeover_relinquishes_all_holds_and_cancels_bursts_under_100ms() {
        let safety = SafetyHookState::new();
        safety.set_driving(true);
        let mut sched = GameMotorScheduler::new(safety.clone(), MockMotorSink::default());
        let t0 = Instant::now();

        sched
            .schedule_key_hold(
                vec!["w".into(), "d".into()],
                Some(Modifier::Shift),
                2000,
                t0,
            )
            .unwrap();
        sched
            .schedule_camera_burst(RelativeBurstSpec::linear(500.0, 0.0, 50, 4), t0)
            .unwrap();
        sched
            .schedule_rapid_click(MouseButton::Left, 10, 20, 10, t0)
            .unwrap();
        // Press first rapid click down.
        let _ = sched.tick(t0);
        assert_eq!(sched.ledger().held_snapshot().known_count(), Some(4));

        // Simulate physical user takeover!
        assert!(safety.record_physical_input());
        let takeover_t = Instant::now();
        let report = sched.tick(takeover_t);

        assert!(report.takeover_triggered);
        let cleanup = report.relinquished.expect("cleanup report emitted");
        assert_eq!(cleanup.status, CleanupStatus::Completed);
        assert_eq!(cleanup.remaining, 0);
        assert!(sched.is_idle());
        assert!(sched.ledger().held_snapshot().is_clear());
        assert!(meets_takeover_budget(takeover_t.elapsed()));
        assert!(sched.takeover_audit_summary().all_within_sla());
        assert_eq!(sched.takeover_audit_summary().total_takeovers, 1);

        // Subsequent schedules must be rejected while takeover is active.
        assert!(
            sched
                .schedule_camera_burst(RelativeBurstSpec::linear(10.0, 0.0, 2, 5), takeover_t)
                .is_err()
        );
    }

    #[test]
    fn rapid_click_completes_exact_click_count_and_clears_ledger() {
        let safety = SafetyHookState::new();
        let mut sched = GameMotorScheduler::new(safety, MockMotorSink::default());
        let t0 = Instant::now();
        sched
            .schedule_rapid_click(MouseButton::Left, 3, 20, 8, t0)
            .unwrap();

        let mut completed = 0usize;
        let mut t = t0;
        for _ in 0..40 {
            let r = sched.tick(t);
            completed += r.rapid_clicks_completed;
            t += Duration::from_millis(5);
        }
        assert_eq!(completed, 3);
        assert!(sched.is_idle());
        assert!(sched.ledger().held_snapshot().is_clear());
        let downs = sched
            .sink()
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    MockEvent::MouseBtn {
                        button: MouseButton::Left,
                        down: true
                    }
                )
            })
            .count();
        let ups = sched
            .sink()
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    MockEvent::MouseBtn {
                        button: MouseButton::Left,
                        down: false
                    }
                )
            })
            .count();
        assert_eq!((downs, ups), (3, 3));
    }

    #[test]
    fn failed_key_release_latches_fail_closed_and_retries_cleanly() {
        let safety = SafetyHookState::new();
        let sink = MockMotorSink {
            fail_next_key_up: true,
            ..Default::default()
        };
        let mut sched = GameMotorScheduler::new(safety, sink);
        let t0 = Instant::now();

        sched
            .schedule_key_hold(vec!["w".into()], None, 30, t0)
            .unwrap();

        // Duration expires -> first release fails -> ledger latches fail-closed.
        let r1 = sched.tick(t0 + Duration::from_millis(35));
        assert_eq!(r1.holds_completed, 0);
        assert!(sched.ledger().is_fail_closed());

        // 25 ms retry window elapses -> retry succeeds -> latch clears!
        let r2 = sched.tick(t0 + Duration::from_millis(65));
        assert_eq!(r2.holds_completed, 1);
        assert!(!sched.ledger().is_fail_closed());
        assert!(sched.ledger().held_snapshot().is_clear());
    }

    #[test]
    fn game_motor_recovers_after_stop_or_takeover_once_turn_generation_synced() {
        let safety = SafetyHookState::new();
        let mut sched = GameMotorScheduler::new(Arc::clone(&safety), MockMotorSink::default());
        let t0 = Instant::now();

        // Turn 1: schedule a hold, then trigger emergency stop + relinquish (increments abort_gen).
        sched
            .schedule_key_hold(vec!["w".into()], Some(Modifier::Shift), 400, t0)
            .unwrap();
        safety.abort_with(crate::hooks::AbortReason::StopRequested);
        let unwind = sched.emergency_relinquish(t0 + Duration::from_millis(20));
        assert_eq!(unwind.remaining, 0);
        assert!(sched.ledger().held_snapshot().is_clear());

        // Turn 2 begins: SafetyHookState clears abort latch and advances turn_cancel_gen.
        safety.clear_emergency_stop_latch();
        let next_gen = safety.begin_input_turn(true);
        assert_ne!(next_gen, sched.turn_generation());

        // Before re-syncing, stale turn_generation refuses scheduling fail-closed.
        assert!(matches!(
            sched.schedule_key_hold(vec!["w".into()], None, 100, t0 + Duration::from_millis(40)),
            Err(WinError::Aborted(_))
        ));

        // After sync_turn_generation(), both holds and relative camera looks succeed again!
        sched.sync_turn_generation();
        assert_eq!(sched.turn_generation(), next_gen);
        assert!(
            sched
                .schedule_key_hold(vec!["w".into()], None, 100, t0 + Duration::from_millis(50))
                .is_ok()
        );
        assert!(
            sched
                .schedule_camera_burst(
                    RelativeBurstSpec {
                        total_dx: 90.0,
                        total_dy: -15.0,
                        steps: 3,
                        tick_interval_ms: 8,
                        easing: CameraEasing::Linear,
                        max_delta_per_tick: DEFAULT_MAX_DELTA_PER_TICK,
                    },
                    t0 + Duration::from_millis(50),
                )
                .is_ok()
        );

        // Turn 3: also verify emergency_relinquish while completely IDLE does not leave
        // InputLedger::interrupted stuck across sync_turn_generation().
        let _ = sched.relinquish_all(t0 + Duration::from_millis(60));
        assert!(sched.is_idle());
        let idle_unwind = sched.emergency_relinquish(t0 + Duration::from_millis(70));
        assert_eq!(idle_unwind.remaining, 0);
        safety.abort_with(crate::hooks::AbortReason::StopRequested);
        safety.clear_emergency_stop_latch();
        let turn3_gen = safety.begin_input_turn(true);
        sched.sync_turn_generation();
        assert_eq!(sched.turn_generation(), turn3_gen);
        assert!(
            sched
                .schedule_key_hold(vec!["a".into()], None, 100, t0 + Duration::from_millis(80))
                .is_ok()
        );
    }
}
