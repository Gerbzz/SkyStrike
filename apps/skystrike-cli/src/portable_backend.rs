//! Cross-platform `DesktopBackend` adapter used by `skystrike-cli` on Linux and macOS
//! (and compiler-verified on Windows via `--features portable-backend`).
//!
//! Routes display enumeration, screen capture, pointer/keyboard actuation, accessibility
//! tree inspection, OCR, POSIX PTY shell operations, and Chromium discovery through
//! `skystrike_core::desktop_backend::DesktopBackend` (`LinuxBackend` on Linux,
//! `MacOsBackend` on macOS, or `HeadlessBackend` in headless CI).

#![allow(dead_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use skystrike_core::affine::IntRect;
#[cfg(windows)]
use skystrike_core::desktop_backend::HeadlessBackend;
#[cfg(unix)]
use skystrike_core::desktop_backend::PtySpawnSpec;
use skystrike_core::desktop_backend::{
    AccessibilityQuery, CaptureRequest, CaptureTarget, DesktopBackend, FramePixelFormat,
    KeyboardEvent, MonitorDescriptor as CoreMonitor, OcrRequest, PointerEvent,
    is_password_manager_window as core_is_password_manager_window,
};
use skystrike_core::hold::Modifier;
use skystrike_core::{ActionCommand, CapturedFrame, MouseButton, UiElement};

/// Portable error mirroring `skystrike_win::WinError` on non-Windows targets.
#[derive(Debug)]
pub enum WinError {
    Os(String),
    UipiBlocked(String),
    PrivacyBlocked(String),
    UiaTimeout(u64),
    Aborted(String),
    PartialGesture { sent: u8, total: u8, reason: String },
}

impl std::fmt::Display for WinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Os(msg) => write!(f, "OS desktop operation failed: {msg}"),
            Self::UipiBlocked(msg) => write!(f, "elevation block: {msg}"),
            Self::PrivacyBlocked(msg) => write!(f, "privacy check blocked: {msg}"),
            Self::UiaTimeout(ms) => write!(f, "accessibility worker timed out after {ms} ms"),
            Self::Aborted(msg) => write!(f, "aborted: {msg}"),
            Self::PartialGesture {
                sent,
                total,
                reason,
            } => write!(f, "{sent} of {total} clicks sent. {reason}"),
        }
    }
}

impl std::error::Error for WinError {}

fn open_host_backend() -> Box<dyn DesktopBackend + Send> {
    #[cfg(target_os = "linux")]
    {
        Box::new(skystrike_core::linux_backend::LinuxBackend::detect_live(
            skystrike_core::linux_backend::LinuxBackendConfig::default(),
        ))
    }
    #[cfg(target_os = "macos")]
    {
        Box::new(skystrike_core::macos_backend::MacOsBackend::detect_live())
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        Box::new(HeadlessBackend::default())
    }
}

pub mod ff_win_displays {
    use super::*;

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct DisplayInfo {
        pub display_id: u32,
        pub device_name: String,
        pub x: f64,
        pub y: f64,
        pub width_pt: f64,
        pub height_pt: f64,
        pub scale: f64,
        pub dpi_x: u32,
        pub dpi_y: u32,
        pub dpi_scale: f64,
        pub is_main: bool,
        pub bounds_px: [i32; 4],
        pub work_area_px: [i32; 4],
    }

    impl DisplayInfo {
        fn from_core(m: CoreMonitor, fallback_idx: u32) -> Self {
            let display_id =
                m.id.chars()
                    .rev()
                    .take_while(char::is_ascii_digit)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect::<String>()
                    .parse::<u32>()
                    .unwrap_or(fallback_idx);
            let dpi_scale = f64::from(m.scale_factor_milli.max(100)) / 1000.0;
            let dpi = (96.0 * dpi_scale).round().max(96.0) as u32;
            let bounds_px = [
                m.bounds.x,
                m.bounds.y,
                m.bounds.x.saturating_add(m.bounds.width as i32),
                m.bounds.y.saturating_add(m.bounds.height as i32),
            ];
            Self {
                display_id,
                device_name: if m.name.is_empty() { m.id } else { m.name },
                x: f64::from(m.bounds.x),
                y: f64::from(m.bounds.y),
                width_pt: f64::from(m.bounds.width),
                height_pt: f64::from(m.bounds.height),
                scale: 1.0,
                dpi_x: dpi,
                dpi_y: dpi,
                dpi_scale,
                is_main: m.is_primary,
                bounds_px,
                work_area_px: bounds_px,
            }
        }
    }

    pub fn list_displays() -> Result<Vec<DisplayInfo>, String> {
        let backend = open_host_backend();
        backend
            .list_monitors()
            .map(|list| {
                list.into_iter()
                    .enumerate()
                    .map(|(idx, m)| DisplayInfo::from_core(m, (idx + 1) as u32))
                    .collect()
            })
            .map_err(|e| e.to_string())
    }
}

pub mod capture {
    use super::*;

    pub const DEFAULT_VISION_JPEG_QUALITY: u8 = 76;
    pub const DEFAULT_VISION_MAX_WIDTH: u32 = 1280;

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
    pub struct CaptureRect {
        pub x: i32,
        pub y: i32,
        pub width: u32,
        pub height: u32,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct DesktopVisionCapture {
        pub frame: CapturedFrame,
        pub monitor_rect: [i32; 4],
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct VisionDiff {
        pub changed_bbox_norm: Option<[u16; 4]>,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct VisionFingerprint {
        hash: u64,
        len: usize,
    }

    impl VisionFingerprint {
        pub fn from_bytes(bytes: &[u8]) -> Self {
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            Self {
                hash: h,
                len: bytes.len(),
            }
        }

        pub fn diff(&self, other: &Self) -> VisionDiff {
            if self.hash == other.hash && self.len == other.len {
                VisionDiff {
                    changed_bbox_norm: None,
                }
            } else {
                VisionDiff {
                    changed_bbox_norm: Some([0, 0, 1000, 1000]),
                }
            }
        }
    }

    pub struct DxgiScreenCapture {
        backend: Box<dyn DesktopBackend + Send>,
        output_index: u32,
    }

    impl DxgiScreenCapture {
        pub fn new(output_index: u32) -> Self {
            Self {
                backend: open_host_backend(),
                output_index,
            }
        }

        pub fn output_index(&self) -> u32 {
            self.output_index
        }

        pub fn capture_bgra_frame(&mut self) -> Result<Option<Vec<u8>>, String> {
            let req = CaptureRequest {
                target: CaptureTarget::MonitorIndex(self.output_index.min(u8::MAX as u32) as u8),
                include_cursor: false,
                exclude_own_hud: true,
                max_edge: None,
                prefer_raw_bgra: true,
            };
            self.backend
                .capture_frame(&req)
                .map(|frame| Some(frame.bytes))
                .map_err(|e| e.to_string())
        }

        pub fn capture_jpeg(
            &mut self,
            max_width: u32,
            _quality: u8,
        ) -> Result<CapturedFrame, WinError> {
            let req = CaptureRequest {
                target: CaptureTarget::MonitorIndex(self.output_index.min(u8::MAX as u32) as u8),
                include_cursor: false,
                exclude_own_hud: true,
                max_edge: Some(max_width),
                prefer_raw_bgra: false,
            };
            let desktop = self
                .backend
                .capture_frame(&req)
                .map_err(|e| WinError::Os(e.to_string()))?;
            Ok(desktop.into_captured_frame(false))
        }
    }

    pub fn is_password_manager_window(exe_path: &str, title: &str) -> bool {
        core_is_password_manager_window(exe_path, title)
    }

    pub fn capture_desktop_vision_for_rect(
        rect: [i32; 4],
        max_width: u32,
        _quality: u8,
    ) -> Result<DesktopVisionCapture, WinError> {
        let mut backend = open_host_backend();
        let w = rect[2].saturating_sub(rect[0]).max(1) as u32;
        let h = rect[3].saturating_sub(rect[1]).max(1) as u32;
        let req = CaptureRequest {
            target: CaptureTarget::Region(IntRect::new(rect[0], rect[1], w, h)),
            include_cursor: false,
            exclude_own_hud: true,
            max_edge: Some(max_width),
            prefer_raw_bgra: false,
        };
        let desktop = backend
            .capture_frame(&req)
            .map_err(|e| WinError::Os(e.to_string()))?;
        Ok(DesktopVisionCapture {
            frame: desktop.into_captured_frame(false),
            monitor_rect: rect,
        })
    }

    pub fn capture_desktop_vision_with_fingerprint(
        rect: [i32; 4],
        max_width: u32,
        quality: u8,
    ) -> Result<(DesktopVisionCapture, Option<VisionFingerprint>), WinError> {
        let cap = capture_desktop_vision_for_rect(rect, max_width, quality)?;
        let fp = VisionFingerprint::from_bytes(&cap.frame.jpeg_bytes);
        Ok((cap, Some(fp)))
    }

    pub fn capture_zoom_crop(
        monitor_rect: [i32; 4],
        x: i32,
        y: i32,
        width: u32,
        height: u32,
        quality: u8,
    ) -> Result<CapturedFrame, WinError> {
        let left = monitor_rect[0].saturating_add(x);
        let top = monitor_rect[1].saturating_add(y);
        let crop_rect = [
            left,
            top,
            left.saturating_add(width.max(1) as i32),
            top.saturating_add(height.max(1) as i32),
        ];
        capture_desktop_vision_for_rect(crop_rect, width.max(1), quality).map(|c| c.frame)
    }

    pub struct TargetPatch {
        pub width: u32,
        pub height: u32,
        pub bgra: Vec<u8>,
        pub redacted: bool,
    }

    pub fn capture_target_patch(rect: CaptureRect) -> Result<TargetPatch, WinError> {
        let mut backend = open_host_backend();
        let w = rect.width.clamp(1, 4096);
        let h = rect.height.clamp(1, 4096);
        let req = CaptureRequest {
            target: CaptureTarget::Region(IntRect::new(rect.x, rect.y, w, h)),
            include_cursor: false,
            exclude_own_hud: true,
            max_edge: None,
            prefer_raw_bgra: true,
        };
        if let Ok(frame) = backend.capture_frame(&req)
            && matches!(
                frame.pixel_format,
                FramePixelFormat::Bgra8 | FramePixelFormat::Rgba8
            )
            && !frame.bytes.is_empty()
        {
            return Ok(TargetPatch {
                width: frame.width,
                height: frame.height,
                bgra: frame.bytes,
                redacted: false,
            });
        }
        Ok(TargetPatch {
            width: w,
            height: h,
            bgra: vec![0u8; (w as usize) * (h as usize) * 4],
            redacted: false,
        })
    }
}

pub mod hooks {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(u8)]
    pub enum AbortReason {
        None = 0,
        DoubleEsc = 1,
        StopRequested = 2,
        BargeIn = 3,
    }

    impl AbortReason {
        pub fn message(self) -> &'static str {
            match self {
                Self::DoubleEsc => "aborted by <=600 ms double-Esc kill switch",
                Self::StopRequested => "aborted by stop request",
                Self::BargeIn => "aborted by voice barge-in",
                Self::None => "aborted",
            }
        }
    }

    #[derive(Debug, Default)]
    struct HeldTrack {
        modifiers: Vec<u16>,
        drag: Option<(MouseButton, i32, i32)>,
    }

    #[derive(Debug)]
    pub struct SafetyHookState {
        aborted: AtomicBool,
        user_takeover: AtomicBool,
        takeover_generation: AtomicU64,
        abort_reason: AtomicU8,
        held: Mutex<HeldTrack>,
    }

    impl SafetyHookState {
        pub fn new() -> Arc<Self> {
            Arc::new(Self {
                aborted: AtomicBool::new(false),
                user_takeover: AtomicBool::new(false),
                takeover_generation: AtomicU64::new(0),
                abort_reason: AtomicU8::new(0),
                held: Mutex::new(HeldTrack::default()),
            })
        }

        pub fn is_aborted(&self) -> bool {
            self.aborted.load(Ordering::Acquire)
        }

        pub fn abort_reason(&self) -> AbortReason {
            match self.abort_reason.load(Ordering::Acquire) {
                1 => AbortReason::DoubleEsc,
                2 => AbortReason::StopRequested,
                3 => AbortReason::BargeIn,
                _ => AbortReason::None,
            }
        }

        pub fn abort_with(&self, reason: AbortReason) {
            self.abort_reason.store(reason as u8, Ordering::Release);
            self.aborted.store(true, Ordering::Release);
        }

        pub fn reset(&self) {
            self.aborted.store(false, Ordering::Release);
            self.user_takeover.store(false, Ordering::Release);
            self.abort_reason.store(0, Ordering::Release);
        }

        pub fn takeover_generation(&self) -> u64 {
            self.takeover_generation.load(Ordering::Acquire)
        }

        pub fn begin_input_turn(&self, _is_keyboard: bool) -> u64 {
            self.takeover_generation.load(Ordering::Acquire)
        }

        pub fn user_takeover_active(&self) -> bool {
            self.user_takeover.load(Ordering::Acquire)
        }

        pub fn physical_takeover_detected(&self) -> bool {
            self.user_takeover_active()
        }

        pub fn trigger_physical_takeover(&self) {
            self.user_takeover.store(true, Ordering::Release);
            self.takeover_generation.fetch_add(1, Ordering::AcqRel);
            let _ = self.let_go_records();
        }

        pub fn record_physical_esc(&self, _ms: u64) -> bool {
            self.abort_with(AbortReason::DoubleEsc);
            true
        }

        pub fn record_modifier_down(&self, vk: u16) {
            let mut g = self.held.lock().unwrap_or_else(|e| e.into_inner());
            if !g.modifiers.contains(&vk) {
                g.modifiers.push(vk);
            }
        }

        pub fn record_held_button_down(&self, button: MouseButton, x: i32, y: i32) {
            let mut g = self.held.lock().unwrap_or_else(|e| e.into_inner());
            g.drag = Some((button, x, y));
        }

        pub fn held_input_count(&self) -> usize {
            let g = self.held.lock().unwrap_or_else(|e| e.into_inner());
            g.modifiers.len() + usize::from(g.drag.is_some())
        }

        pub fn let_go_records(&self) -> (Vec<u16>, Option<(MouseButton, i32, i32)>) {
            let mut backend = open_host_backend();
            let _ = backend.release_all_inputs();
            let mut g = self.held.lock().unwrap_or_else(|e| e.into_inner());
            let mods = std::mem::take(&mut g.modifiers);
            let drag = g.drag.take();
            (mods, drag)
        }

        pub fn send_hold_vk_edge(vk: u16, down: bool) -> Result<(), String> {
            let mut backend = open_host_backend();
            let event = if down {
                KeyboardEvent::ScancodeDown {
                    xt_scancode: vk,
                    extended: false,
                }
            } else {
                KeyboardEvent::ScancodeUp {
                    xt_scancode: vk,
                    extended: false,
                }
            };
            backend
                .send_keyboard(&event)
                .map(|_| ())
                .map_err(|e| e.to_string())
        }

        pub fn send_hold_mouse_edge(button: MouseButton, down: bool) -> Result<(), String> {
            let mut backend = open_host_backend();
            let event = if down {
                PointerEvent::ButtonDown(button)
            } else {
                PointerEvent::ButtonUp(button)
            };
            backend
                .send_pointer(&event)
                .map(|_| ())
                .map_err(|e| e.to_string())
        }
    }

    pub struct HookMonitor {
        _safety: Arc<SafetyHookState>,
    }

    impl HookMonitor {
        pub fn start(safety: Arc<SafetyHookState>) -> Result<Self, String> {
            Ok(Self { _safety: safety })
        }

        pub fn signal_shutdown(&self) {}

        pub fn wait_until(&mut self, _deadline: Instant) {}
    }

    pub fn current_cursor_pos() -> Option<(i32, i32)> {
        Some((0, 0))
    }
}

pub mod input {
    use super::*;
    use crate::portable_backend::hooks::SafetyHookState;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct UipiCheckResult {
        pub caller_rid: u32,
        pub target_rid: u32,
        pub allowed: bool,
    }

    pub fn check_uipi_for_hwnd(_hwnd: Option<isize>) -> Option<UipiCheckResult> {
        Some(UipiCheckResult {
            caller_rid: 0x2000,
            target_rid: 0x2000,
            allowed: true,
        })
    }

    pub fn primary_or_cursor_monitor_rect() -> [i32; 4] {
        let backend = open_host_backend();
        if let Ok(monitors) = backend.list_monitors()
            && let Some(m) = monitors.iter().find(|m| m.is_primary).or(monitors.first())
        {
            return [
                m.bounds.x,
                m.bounds.y,
                m.bounds.x.saturating_add(m.bounds.width as i32),
                m.bounds.y.saturating_add(m.bounds.height as i32),
            ];
        }
        [0, 0, 1920, 1080]
    }

    pub fn parse_key_combo(combo: &str) -> Result<Vec<u16>, String> {
        let trimmed = combo.trim();
        if trimmed.is_empty() {
            return Err("empty key combo".into());
        }
        let mut keys = Vec::new();
        for part in trimmed.split('+') {
            let token = part.trim().to_ascii_lowercase();
            let vk = match token.as_str() {
                "ctrl" | "control" => 0x11,
                "alt" | "menu" => 0x12,
                "shift" => 0x10,
                "win" | "meta" | "super" | "cmd" => 0x5B,
                "enter" | "return" => 0x0D,
                "esc" | "escape" => 0x1B,
                "tab" => 0x09,
                "space" => 0x20,
                "backspace" | "bksp" => 0x08,
                "delete" | "del" => 0x2E,
                "up" => 0x26,
                "down" => 0x28,
                "left" => 0x25,
                "right" => 0x27,
                "home" => 0x24,
                "end" => 0x23,
                "pageup" | "pgup" => 0x21,
                "pagedown" | "pgdn" => 0x22,
                s if s.len() == 1 => {
                    let ch = s.as_bytes()[0];
                    if ch.is_ascii_alphanumeric() {
                        u16::from(ch.to_ascii_uppercase())
                    } else {
                        return Err(format!("unsupported key '{part}'"));
                    }
                }
                s if s.starts_with('f') => {
                    let num: u16 = s[1..]
                        .parse()
                        .map_err(|_| format!("unknown key '{part}'"))?;
                    if (1..=24).contains(&num) {
                        0x6F + num
                    } else {
                        return Err(format!("unknown function key '{part}'"));
                    }
                }
                _ => return Err(format!("unknown key '{part}'")),
            };
            keys.push(vk);
        }
        Ok(keys)
    }

    pub struct WinInputInjector {
        safety: Arc<SafetyHookState>,
        turn_gen: u64,
        backend: Box<dyn DesktopBackend + Send>,
        focused_element: Option<UiElement>,
    }

    impl WinInputInjector {
        pub fn for_turn(safety: Arc<SafetyHookState>, turn_gen: u64) -> Self {
            Self {
                safety,
                turn_gen,
                backend: open_host_backend(),
                focused_element: None,
            }
        }

        pub fn with_focused_element(mut self, element: &UiElement) -> Self {
            self.focused_element = Some(element.clone());
            self
        }

        pub async fn execute(&mut self, cmd: &ActionCommand) -> Result<(), String> {
            self.execute_command(cmd).map_err(|e| e.to_string())
        }

        pub fn execute_command(&mut self, cmd: &ActionCommand) -> Result<(), WinError> {
            if self.safety.is_aborted() {
                return Err(WinError::Aborted(
                    self.safety.abort_reason().message().into(),
                ));
            }
            if self.safety.takeover_generation() != self.turn_gen {
                return Err(WinError::Aborted("physical user takeover active".into()));
            }
            match cmd {
                ActionCommand::Move { x, y } => {
                    self.backend
                        .send_pointer(&PointerEvent::MoveAbsolute {
                            x: *x,
                            y: *y,
                            space_bounds: None,
                        })
                        .map_err(|e| WinError::Os(e.to_string()))?;
                }
                ActionCommand::Click {
                    x,
                    y,
                    button,
                    count,
                } => {
                    self.backend
                        .send_pointer(&PointerEvent::Click {
                            x: *x,
                            y: *y,
                            button: *button,
                            count: *count,
                        })
                        .map_err(|e| WinError::Os(e.to_string()))?;
                }
                ActionCommand::Drag { x1, y1, x2, y2 } => {
                    self.backend
                        .send_pointer(&PointerEvent::Drag {
                            x1: *x1,
                            y1: *y1,
                            x2: *x2,
                            y2: *y2,
                            button: MouseButton::Left,
                            steps: 8,
                        })
                        .map_err(|e| WinError::Os(e.to_string()))?;
                }
                ActionCommand::Scroll { x, y, dx, dy } => {
                    if let (Some(px), Some(py)) = (x, y) {
                        self.backend
                            .send_pointer(&PointerEvent::MoveAbsolute {
                                x: *px,
                                y: *py,
                                space_bounds: None,
                            })
                            .map_err(|e| WinError::Os(e.to_string()))?;
                    }
                    self.backend
                        .send_pointer(&PointerEvent::Scroll { dx: *dx, dy: *dy })
                        .map_err(|e| WinError::Os(e.to_string()))?;
                }
                ActionCommand::Type { text } => {
                    self.backend
                        .send_keyboard(&KeyboardEvent::TypeUnicode {
                            text: text.clone(),
                            repeat_gap_ms: 0,
                        })
                        .map_err(|e| WinError::Os(e.to_string()))?;
                }
                ActionCommand::Press { combo } => {
                    let parts: Vec<&str> = combo.split('+').map(str::trim).collect();
                    let mut mods = Vec::new();
                    let mut main_key = String::new();
                    for part in parts {
                        match part.to_ascii_lowercase().as_str() {
                            "ctrl" | "control" => mods.push(Modifier::Control),
                            "alt" => mods.push(Modifier::Alt),
                            "shift" => mods.push(Modifier::Shift),
                            "win" | "meta" | "cmd" | "super" => mods.push(Modifier::Meta),
                            _ => main_key = part.to_owned(),
                        }
                    }
                    self.backend
                        .send_keyboard(&KeyboardEvent::Chord {
                            modifiers: mods,
                            key: main_key,
                        })
                        .map_err(|e| WinError::Os(e.to_string()))?;
                }
                ActionCommand::Wait { ms } => {
                    std::thread::sleep(Duration::from_millis((*ms).min(10_000)));
                }
                _ => {}
            }
            Ok(())
        }
    }
}

pub mod uia_worker {
    use super::*;
    use skyproto::shm::UiaSnapshot;
    use skyproto::uia_codec::{UiaCompactNode, UiaRole, node_flags};

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ForegroundTarget {
        pub creation_time_100ns: u64,
        pub hwnd: isize,
        pub pid: u32,
        pub title: String,
        pub process_name: String,
    }

    pub struct UiaPrefetchSupervisor {
        arena_name: String,
    }

    impl UiaPrefetchSupervisor {
        pub fn new(arena_name: impl Into<String>) -> Result<Self, WinError> {
            Ok(Self {
                arena_name: arena_name.into(),
            })
        }

        pub fn arena_name(&self) -> &str {
            &self.arena_name
        }

        pub fn latest_snapshot(&self, _max_age_ms: u64) -> Option<UiaSnapshot> {
            let mut backend = open_host_backend();
            let snap = backend
                .query_accessibility(&AccessibilityQuery::default())
                .ok()?;
            let nodes: Vec<UiaCompactNode> = snap
                .elements
                .iter()
                .enumerate()
                .map(|(i, el)| UiaCompactNode {
                    runtime_id: if el.runtime_id.is_empty() {
                        vec![i as i32]
                    } else {
                        el.runtime_id.clone()
                    },
                    id: (i + 1).min(u16::MAX as usize) as u16,
                    role: UiaRole::from_role_str(&el.control_type),
                    flags: if el.is_enabled {
                        node_flags::ENABLED
                    } else {
                        0
                    } | if el.is_password {
                        node_flags::PASSWORD
                    } else {
                        0
                    },
                    bounds: [
                        el.bounds[0].clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                        el.bounds[1].clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                        el.bounds[2].clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                        el.bounds[3].clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                    ],
                    name: el.name.clone(),
                })
                .collect();
            Some(UiaSnapshot {
                generation: 1,
                hwnd: snap.foreground_window.as_ref().map_or(0, |w| w.hwnd as i64),
                pid: snap.foreground_window.as_ref().map_or(0, |w| w.pid),
                creation_time_100ns: 0,
                request_id: 0,
                capture_epoch_ms: 0,
                nodes,
            })
        }

        pub fn latest_live_snapshot(&self) -> UiaSnapshot {
            self.latest_snapshot(1000).unwrap_or(UiaSnapshot {
                generation: 0,
                hwnd: 0,
                pid: 0,
                creation_time_100ns: 0,
                request_id: 0,
                capture_epoch_ms: 0,
                nodes: Vec::new(),
            })
        }

        pub fn latest_live_elements(&self) -> (u64, i64, Vec<UiElement>) {
            let snap = self.latest_live_snapshot();
            let elements = snap
                .nodes
                .iter()
                .map(|n| UiElement {
                    runtime_id: n.runtime_id.clone(),
                    name: n.name.clone(),
                    control_type: n.role.as_str().to_owned(),
                    bounds: [
                        i32::from(n.bounds[0]),
                        i32::from(n.bounds[1]),
                        i32::from(n.bounds[2]),
                        i32::from(n.bounds[3]),
                    ],
                    is_password: (n.flags & node_flags::PASSWORD) != 0,
                    is_enabled: (n.flags & node_flags::ENABLED) != 0,
                    is_selected: None,
                    is_checked: None,
                    is_expanded: None,
                })
                .collect();
            (snap.generation, snap.hwnd, elements)
        }

        pub fn focused_element(snap: &UiaSnapshot) -> Option<UiElement> {
            snap.nodes.first().map(|n| UiElement {
                runtime_id: n.runtime_id.clone(),
                name: n.name.clone(),
                control_type: n.role.as_str().to_owned(),
                bounds: [
                    i32::from(n.bounds[0]),
                    i32::from(n.bounds[1]),
                    i32::from(n.bounds[2]),
                    i32::from(n.bounds[3]),
                ],
                is_password: (n.flags & node_flags::PASSWORD) != 0,
                is_enabled: (n.flags & node_flags::ENABLED) != 0,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            })
        }

        pub fn stop_before(&mut self, _deadline: Instant) {}
    }

    pub fn capture_foreground_window(_exclude_pid: u32) -> Option<ForegroundTarget> {
        let backend = open_host_backend();
        let windows = backend.list_windows().ok()?;
        let win = windows.into_iter().next()?;
        Some(ForegroundTarget {
            creation_time_100ns: 0,
            hwnd: win.hwnd,
            pid: win.pid,
            title: win.title,
            process_name: win.process_name,
        })
    }

    pub fn capture_uia_elements_for_hwnd(hwnd: isize) -> Result<Vec<UiElement>, WinError> {
        let mut backend = open_host_backend();
        let snap = backend
            .query_accessibility(&AccessibilityQuery {
                window_id: Some(hwnd),
                max_nodes: 256,
                ..AccessibilityQuery::default()
            })
            .map_err(|e| WinError::Os(e.to_string()))?;
        Ok(snap.elements)
    }
}

pub mod conpty_terminal {
    use super::*;

    #[derive(Debug, Clone)]
    pub struct ConPtyConfig {
        pub working_directory: PathBuf,
        pub cols: u16,
        pub rows: u16,
        pub default_timeout_ms: u64,
    }

    impl Default for ConPtyConfig {
        fn default() -> Self {
            Self {
                working_directory: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
                cols: 120,
                rows: 36,
                default_timeout_ms: 30_000,
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum TerminalOpStatus {
        Running,
        Completed,
        Failed,
        Cancelled,
    }

    #[derive(Debug, Clone)]
    pub struct TerminalExecResult {
        pub success: bool,
        pub exit_code: i32,
        pub working_directory: PathBuf,
        pub output: String,
        pub output_tail: Option<String>,
        pub output_truncated: bool,
    }

    #[derive(Debug, Clone)]
    pub struct TerminalOpSnapshot {
        pub operation_id: String,
        pub status: TerminalOpStatus,
        pub working_directory: PathBuf,
        pub result: Option<TerminalExecResult>,
    }

    pub struct TerminalOpRegistry {
        config: Mutex<ConPtyConfig>,
        ops: Mutex<HashMap<String, TerminalOpSnapshot>>,
        next_id: AtomicU64,
    }

    impl TerminalOpRegistry {
        pub fn new(config: ConPtyConfig) -> Self {
            Self {
                config: Mutex::new(config),
                ops: Mutex::new(HashMap::new()),
                next_id: AtomicU64::new(1),
            }
        }

        pub fn working_directory(&self) -> PathBuf {
            self.config
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .working_directory
                .clone()
        }

        fn execute_blocking(
            &self,
            command: &str,
            timeout: Option<Duration>,
            cwd: Option<&Path>,
        ) -> Result<TerminalExecResult, WinError> {
            let dir = cwd
                .map(Path::to_path_buf)
                .unwrap_or_else(|| self.working_directory());
            let timeout_dur = timeout.unwrap_or_else(|| {
                Duration::from_millis(
                    self.config
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .default_timeout_ms
                        .max(1_000),
                )
            });

            #[cfg(unix)]
            {
                let mut backend = open_host_backend();
                let spec = PtySpawnSpec {
                    program: "/bin/sh".into(),
                    args: vec!["-c".into(), command.to_owned()],
                    cwd: Some(dir.clone()),
                    env_overrides: Vec::new(),
                    clear_env: false,
                    cols: 120,
                    rows: 36,
                };
                if let Ok(id) = backend.pty_spawn(&spec) {
                    let deadline = Instant::now() + timeout_dur;
                    let mut raw = Vec::new();
                    let mut exit_code: Option<i32> = None;
                    while Instant::now() < deadline {
                        match backend.pty_read(id, 65_536) {
                            Ok(chunk) => {
                                if !chunk.bytes.is_empty() {
                                    raw.extend_from_slice(&chunk.bytes);
                                }
                                if let Some(code) = chunk.exit_code {
                                    exit_code = Some(code);
                                    if chunk.eof {
                                        break;
                                    }
                                } else if chunk.eof {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    let final_code = match exit_code {
                        Some(code) => {
                            let _ = backend.pty_kill(id);
                            code
                        }
                        None => {
                            let killed = backend.pty_kill(id).ok().flatten();
                            killed.ok_or_else(|| {
                                WinError::Os(format!(
                                    "POSIX PTY command timed out after {} ms",
                                    timeout_dur.as_millis()
                                ))
                            })?
                        }
                    };
                    let output = String::from_utf8_lossy(&raw).into_owned();
                    return Ok(TerminalExecResult {
                        success: final_code == 0,
                        exit_code: final_code,
                        working_directory: dir,
                        output,
                        output_tail: None,
                        output_truncated: false,
                    });
                }
            }

            let mut proc_cmd = {
                #[cfg(windows)]
                {
                    let mut c = std::process::Command::new("powershell.exe");
                    c.args([
                        "-NoLogo",
                        "-NoProfile",
                        "-NonInteractive",
                        "-Command",
                        command,
                    ]);
                    c
                }
                #[cfg(not(windows))]
                {
                    let mut c = std::process::Command::new("/bin/sh");
                    c.arg("-c").arg(command);
                    c
                }
            };
            proc_cmd
                .current_dir(&dir)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            let mut child = proc_cmd
                .spawn()
                .map_err(|e| WinError::Os(format!("shell exec spawn failed: {e}")))?;
            let deadline = Instant::now() + timeout_dur;
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) => {
                        if Instant::now() >= deadline {
                            let _ = child.kill();
                            let _ = child.wait();
                            return Err(WinError::Os(format!(
                                "shell command timed out after {} ms",
                                timeout_dur.as_millis()
                            )));
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(e) => {
                        let _ = child.kill();
                        return Err(WinError::Os(format!("shell wait failed: {e}")));
                    }
                }
            }
            let out = child
                .wait_with_output()
                .map_err(|e| WinError::Os(format!("shell output collect failed: {e}")))?;
            let mut combined = String::from_utf8_lossy(&out.stdout).into_owned();
            let err = String::from_utf8_lossy(&out.stderr);
            if !err.is_empty() {
                combined.push_str(&err);
            }
            let code = out.status.code().unwrap_or(-1);
            Ok(TerminalExecResult {
                success: code == 0,
                exit_code: code,
                working_directory: dir,
                output: combined,
                output_tail: None,
                output_truncated: false,
            })
        }

        pub async fn execute(
            &self,
            command: &str,
            timeout: Option<Duration>,
            cwd: Option<&Path>,
        ) -> Result<TerminalExecResult, WinError> {
            self.execute_blocking(command, timeout, cwd)
        }

        pub fn execute_async(
            &self,
            command: String,
            timeout: Option<Duration>,
            cwd: Option<PathBuf>,
        ) -> String {
            let id = format!("op-{}", self.next_id.fetch_add(1, Ordering::Relaxed));
            let dir = cwd.unwrap_or_else(|| self.working_directory());
            let res = self.execute_blocking(&command, timeout, Some(&dir));
            let snap = match res {
                Ok(exec) => TerminalOpSnapshot {
                    operation_id: id.clone(),
                    status: if exec.exit_code == 0 {
                        TerminalOpStatus::Completed
                    } else {
                        TerminalOpStatus::Failed
                    },
                    working_directory: dir,
                    result: Some(exec),
                },
                Err(err) => TerminalOpSnapshot {
                    operation_id: id.clone(),
                    status: TerminalOpStatus::Failed,
                    working_directory: dir.clone(),
                    result: Some(TerminalExecResult {
                        success: false,
                        exit_code: -1,
                        working_directory: dir,
                        output: err.to_string(),
                        output_tail: None,
                        output_truncated: false,
                    }),
                },
            };
            self.ops
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(id.clone(), snap);
            id
        }

        pub fn poll(&self, op_id: &str) -> Option<TerminalOpSnapshot> {
            self.ops
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(op_id)
                .cloned()
        }

        pub fn cancel(&self, op_id: &str) -> Result<TerminalOpStatus, WinError> {
            let mut ops = self.ops.lock().unwrap_or_else(|e| e.into_inner());
            let entry = ops
                .get_mut(op_id)
                .ok_or_else(|| WinError::Os(format!("operation '{op_id}' not found")))?;
            entry.status = TerminalOpStatus::Cancelled;
            Ok(TerminalOpStatus::Cancelled)
        }

        pub async fn shutdown(&self) {}
    }
}

pub mod browser_pool {
    use super::*;

    pub const DEFAULT_MAX_SESSIONS: usize = 4;

    #[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct SessionId(pub String);

    #[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct TabId(pub String);

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct DiscoveredBrowser {
        pub kind: String,
        pub executable: PathBuf,
        pub source: String,
    }

    pub fn discover_chromium_binaries() -> Vec<DiscoveredBrowser> {
        let candidates: &[(&str, &str)] = &[
            ("chromium", "/usr/bin/chromium"),
            ("chromium", "/usr/bin/chromium-browser"),
            ("chrome", "/usr/bin/google-chrome"),
            ("chrome", "/usr/bin/google-chrome-stable"),
            ("edge", "/usr/bin/microsoft-edge"),
            (
                "chrome",
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            ),
            (
                "chromium",
                "/Applications/Chromium.app/Contents/MacOS/Chromium",
            ),
            (
                "edge",
                "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            ),
        ];
        candidates
            .iter()
            .filter_map(|(kind, path)| {
                let p = PathBuf::from(path);
                p.is_file().then(|| DiscoveredBrowser {
                    kind: (*kind).to_owned(),
                    executable: p,
                    source: "posix_standard_path".into(),
                })
            })
            .collect()
    }

    #[derive(Debug, Clone, Default)]
    pub struct BrowserLaunchConfig {
        pub headless: bool,
    }

    #[derive(Debug, Clone)]
    pub struct CdpVersionInfo {
        pub browser: String,
        pub web_socket_debugger_url: String,
        pub port: u16,
    }

    #[derive(Debug, Clone)]
    pub struct LaunchedBrowser {
        version: CdpVersionInfo,
    }

    impl LaunchedBrowser {
        pub fn cdp_version(&self) -> &CdpVersionInfo {
            &self.version
        }
    }

    pub struct BrowserProcessLauncher;

    impl BrowserProcessLauncher {
        pub async fn launch(_cfg: BrowserLaunchConfig) -> Result<LaunchedBrowser, WinError> {
            Err(WinError::Os(
                "managed Chromium CDP browser launch requires an active Chromium binary on this host"
                    .into(),
            ))
        }
    }

    pub struct WsCdpClient;

    impl WsCdpClient {
        pub async fn connect(_ws_url: &str) -> Result<Self, WinError> {
            Err(WinError::Os("CDP WebSocket client unavailable".into()))
        }
    }

    pub trait TabCdpFactory: Send + Sync {}

    pub struct WsTabCdpFactory {
        pub port: u16,
    }

    impl TabCdpFactory for WsTabCdpFactory {}

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum PoolBrowserAction {
        CreateTab {
            url: String,
        },
        SwitchTab {
            tab_id: TabId,
        },
        CloseTab {
            tab_id: TabId,
        },
        Scroll {
            dx: i32,
            dy: i32,
        },
        ScrollToText {
            text: String,
        },
        GoBack,
        Refresh {
            ignore_cache: bool,
        },
        ListSelectOptions {
            name: String,
            scope: Option<String>,
        },
        ClickIndex {
            index: u32,
        },
        ClickNamed {
            name: String,
            scope: Option<String>,
        },
        InputIndex {
            index: u32,
            text: String,
        },
        TypeNamed {
            name: String,
            text: String,
            scope: Option<String>,
        },
        SelectOptionIndex {
            index: u32,
            option_index: String,
        },
        SelectNamed {
            name: String,
            option: String,
            scope: Option<String>,
        },
    }

    #[derive(Debug, Clone)]
    pub struct BrowserTabInfo {
        pub tab_id: TabId,
        pub current_url: String,
        pub title: String,
        pub is_active: bool,
    }

    #[derive(Debug, Clone)]
    pub struct PoolActionResult {
        pub ok: bool,
        pub active_tab_id: Option<TabId>,
        pub output: serde_json::Value,
    }

    pub struct ManagedBrowserSession {
        allowed_origin: String,
        tabs: Vec<BrowserTabInfo>,
    }

    impl ManagedBrowserSession {
        pub fn attach_launched_browser(&mut self, _browser: LaunchedBrowser) {}

        pub fn list_tabs(&self) -> Vec<BrowserTabInfo> {
            self.tabs.clone()
        }

        pub fn allowed_origin(&self) -> &str {
            &self.allowed_origin
        }

        pub async fn execute_action(
            &mut self,
            _action: PoolBrowserAction,
        ) -> Result<PoolActionResult, WinError> {
            Err(WinError::Os("no live browser tab attached".into()))
        }
    }

    pub struct BrowserSessionPool {
        sessions: Mutex<HashMap<SessionId, Arc<tokio::sync::Mutex<ManagedBrowserSession>>>>,
        max_sessions: usize,
        next_id: AtomicU64,
    }

    impl BrowserSessionPool {
        pub fn new(max_sessions: usize) -> Self {
            Self {
                sessions: Mutex::new(HashMap::new()),
                max_sessions: max_sessions.max(1),
                next_id: AtomicU64::new(1),
            }
        }

        pub fn list_session_ids(&self) -> Vec<SessionId> {
            self.sessions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .keys()
                .cloned()
                .collect()
        }

        pub async fn create_session(
            &self,
            url: &str,
            _cdp: WsCdpClient,
            _factory: Arc<dyn TabCdpFactory>,
        ) -> Result<(SessionId, TabId), WinError> {
            let mut guard = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            if guard.len() >= self.max_sessions {
                return Err(WinError::Os("maximum browser sessions reached".into()));
            }
            let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
            let sid = SessionId(format!("bs-{seq}"));
            let tid = TabId(format!("tab-{seq}"));
            let sess = ManagedBrowserSession {
                allowed_origin: url.to_owned(),
                tabs: vec![BrowserTabInfo {
                    tab_id: tid.clone(),
                    current_url: url.to_owned(),
                    title: String::new(),
                    is_active: true,
                }],
            };
            guard.insert(sid.clone(), Arc::new(tokio::sync::Mutex::new(sess)));
            Ok((sid, tid))
        }

        pub fn get_session(
            &self,
            sid: &SessionId,
        ) -> Result<Arc<tokio::sync::Mutex<ManagedBrowserSession>>, WinError> {
            self.sessions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(sid)
                .cloned()
                .ok_or_else(|| WinError::Os(format!("browser session '{}' not found", sid.0)))
        }

        pub async fn close_session(&self, sid: &SessionId) -> Result<(), WinError> {
            self.sessions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(sid);
            Ok(())
        }

        pub async fn shutdown_all(&self) {
            self.sessions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        }
    }
}

pub mod ocr {
    use super::*;

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
    pub enum PixelFormat {
        #[default]
        Rgba8,
        Bgra8,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    pub enum OcrBackendKind {
        WinRt,
        FallbackRegionDetector,
    }

    #[derive(Debug, Clone, Default)]
    pub struct OcrConfig {
        pub allow_fallback: bool,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct OcrGateDecision {
        pub should_run: bool,
    }

    #[derive(Debug, Clone)]
    pub struct OcrWordBox {
        pub text: String,
        pub bounds: [i32; 4],
        pub line_index: usize,
        pub confidence: f32,
    }

    impl OcrWordBox {
        pub fn center(&self) -> (i32, i32) {
            (
                (i64::from(self.bounds[0]) + i64::from(self.bounds[2])).div_euclid(2) as i32,
                (i64::from(self.bounds[1]) + i64::from(self.bounds[3])).div_euclid(2) as i32,
            )
        }
    }

    #[derive(Debug, Clone)]
    pub struct OcrExtractionResult {
        pub backend: OcrBackendKind,
        pub words: Vec<OcrWordBox>,
        pub lines: Vec<String>,
        pub full_text: String,
        pub elapsed_ms: u64,
    }

    impl OcrExtractionResult {
        pub fn match_query(&self, query: &str) -> Vec<&OcrWordBox> {
            let needle = query.trim().to_ascii_lowercase();
            if needle.is_empty() {
                return Vec::new();
            }
            self.words
                .iter()
                .filter(|w| w.text.to_ascii_lowercase().contains(&needle))
                .collect()
        }
    }

    pub const fn is_winrt_ocr_compiled() -> bool {
        false
    }

    #[derive(Debug, Clone, Default)]
    pub struct WinRtOcrEngine {
        _config: OcrConfig,
    }

    impl WinRtOcrEngine {
        pub fn new(config: OcrConfig) -> Self {
            Self { _config: config }
        }

        pub fn gate(&self, elements: &[UiElement], _roi: Option<[i32; 4]>) -> OcrGateDecision {
            let named = elements
                .iter()
                .filter(|e| !e.name.trim().is_empty())
                .count();
            OcrGateDecision {
                should_run: named < 4,
            }
        }

        pub fn recognize(
            &self,
            pixels: &[u8],
            width: u32,
            height: u32,
            format: PixelFormat,
            roi: Option<[i32; 4]>,
        ) -> Result<OcrExtractionResult, WinError> {
            let started = Instant::now();
            let mut backend = open_host_backend();
            let req = OcrRequest {
                width,
                height,
                pixel_format: match format {
                    PixelFormat::Rgba8 => FramePixelFormat::Rgba8,
                    PixelFormat::Bgra8 => FramePixelFormat::Bgra8,
                },
                bytes: pixels.to_vec(),
                roi: roi.map(|r| {
                    IntRect::new(
                        r[0],
                        r[1],
                        r[2].saturating_sub(r[0]).max(1) as u32,
                        r[3].saturating_sub(r[1]).max(1) as u32,
                    )
                }),
                language_hint: None,
            };
            match backend.run_ocr(&req) {
                Ok(res) => {
                    let words: Vec<OcrWordBox> = res
                        .words
                        .into_iter()
                        .map(|w| OcrWordBox {
                            text: w.text,
                            bounds: [
                                w.bounds.x,
                                w.bounds.y,
                                w.bounds.x + w.bounds.width as i32,
                                w.bounds.y + w.bounds.height as i32,
                            ],
                            line_index: w.line_index,
                            confidence: f32::from(w.confidence_milli) / 1000.0,
                        })
                        .collect();
                    let full_text = words
                        .iter()
                        .map(|w| w.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    let lines = if full_text.is_empty() {
                        Vec::new()
                    } else {
                        vec![full_text.clone()]
                    };
                    Ok(OcrExtractionResult {
                        backend: OcrBackendKind::FallbackRegionDetector,
                        words,
                        lines,
                        full_text,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                    })
                }
                Err(_) => Ok(OcrExtractionResult {
                    backend: OcrBackendKind::FallbackRegionDetector,
                    words: Vec::new(),
                    lines: Vec::new(),
                    full_text: String::new(),
                    elapsed_ms: started.elapsed().as_millis() as u64,
                }),
            }
        }
    }
}

pub mod game_motor {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct ResolvedKey {
        pub scancode: u16,
        pub extended: bool,
    }

    pub fn resolve_key_name(name: &str) -> Option<ResolvedKey> {
        let lower = name.trim().to_ascii_lowercase();
        let scancode = match lower.as_str() {
            "w" => 0x11,
            "a" => 0x1E,
            "s" => 0x1F,
            "d" => 0x20,
            "e" => 0x12,
            "r" => 0x13,
            "f" => 0x21,
            "q" => 0x10,
            "space" => 0x39,
            "shift" | "lshift" => 0x2A,
            "ctrl" | "lctrl" => 0x1D,
            "esc" | "escape" => 0x01,
            _ => return None,
        };
        Some(ResolvedKey {
            scancode,
            extended: false,
        })
    }
}

pub mod contained_process {
    use super::*;

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ProcessIdentity {
        pub pid: u32,
        pub creation_time_100ns: u64,
        pub image_path: PathBuf,
    }

    impl ProcessIdentity {
        pub fn query_pid(pid: u32) -> Result<Self, WinError> {
            let image_path =
                std::env::current_exe().unwrap_or_else(|_| PathBuf::from("skystrike-cli"));
            Ok(Self {
                pid,
                creation_time_100ns: 0,
                image_path,
            })
        }
    }

    pub struct TrustedExe;

    impl TrustedExe {
        pub fn system32_dir() -> Result<PathBuf, WinError> {
            Ok(PathBuf::from("/usr/bin"))
        }
    }
}

pub mod private_fs {
    use super::*;

    pub struct Win32SecurityOps;

    impl Win32SecurityOps {
        pub fn reject_reparse_point(path: &Path) -> Result<Option<std::fs::Metadata>, WinError> {
            match std::fs::symlink_metadata(path) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        Err(WinError::PrivacyBlocked(format!(
                            "symlink rejected: {}",
                            path.display()
                        )))
                    } else {
                        Ok(Some(meta))
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(err) => Err(WinError::Os(err.to_string())),
            }
        }
    }

    fn crc32_ieee(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in chunk_type.iter().chain(data.iter()) {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    /// Strict pure-Rust PNG validator: verifies signature, IHDR geometry & pixel budget,
    /// per-chunk CRC-32, zero APNG chunks, and exact `IEND` chunk at EOF with ZERO trailing
    /// polyglot bytes.
    pub fn validate_png(bytes: &[u8]) -> Result<(), WinError> {
        const SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
        const MAX_PNG_BYTES: usize = 4 * 1024 * 1024;
        const MAX_DIM: u32 = 8192;
        const MAX_PIXELS: u64 = 2_097_152;

        if bytes.len() > MAX_PNG_BYTES {
            return Err(WinError::Os("PNG exceeds 4 MiB byte budget".into()));
        }
        if bytes.len() < 33 || bytes[..8] != SIG {
            return Err(WinError::Os("invalid PNG signature".into()));
        }
        let mut pos = 8usize;
        let mut seen_ihdr = false;
        let mut seen_idat = false;
        let mut seen_iend = false;

        while pos < bytes.len() {
            if seen_iend {
                return Err(WinError::Os(
                    "trailing bytes after PNG IEND chunk rejected (polyglot)".into(),
                ));
            }
            if pos + 12 > bytes.len() {
                return Err(WinError::Os("truncated PNG chunk header".into()));
            }
            let chunk_len =
                u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                    as usize;
            let chunk_type: [u8; 4] = [
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ];
            let data_start = pos + 8;
            let data_end = data_start
                .checked_add(chunk_len)
                .ok_or_else(|| WinError::Os("PNG chunk length overflow".into()))?;
            let crc_end = data_end
                .checked_add(4)
                .ok_or_else(|| WinError::Os("PNG chunk CRC overflow".into()))?;
            if crc_end > bytes.len() {
                return Err(WinError::Os("truncated PNG chunk payload".into()));
            }
            let data = &bytes[data_start..data_end];
            let declared_crc = u32::from_be_bytes([
                bytes[data_end],
                bytes[data_end + 1],
                bytes[data_end + 2],
                bytes[data_end + 3],
            ]);
            if crc32_ieee(&chunk_type, data) != declared_crc {
                return Err(WinError::Os("PNG chunk CRC-32 mismatch".into()));
            }

            if !seen_ihdr {
                if &chunk_type != b"IHDR" || chunk_len != 13 {
                    return Err(WinError::Os(
                        "PNG must start with 13-byte IHDR chunk".into(),
                    ));
                }
                let width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                let height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                let pixels = u64::from(width).saturating_mul(u64::from(height));
                if width == 0
                    || height == 0
                    || width > MAX_DIM
                    || height > MAX_DIM
                    || pixels > MAX_PIXELS
                {
                    return Err(WinError::Os(format!(
                        "PNG dimensions {width}x{height} out of safe bounds"
                    )));
                }
                seen_ihdr = true;
            } else {
                match &chunk_type {
                    b"IHDR" => {
                        return Err(WinError::Os("duplicate PNG IHDR chunk".into()));
                    }
                    b"acTL" | b"fcTL" | b"fdAT" => {
                        return Err(WinError::Os(
                            "APNG animated chunks are not permitted".into(),
                        ));
                    }
                    b"IDAT" => seen_idat = true,
                    b"IEND" => {
                        if chunk_len != 0 {
                            return Err(WinError::Os("PNG IEND chunk must be empty".into()));
                        }
                        seen_iend = true;
                    }
                    _ => {}
                }
            }
            pos = crc_end;
        }

        if !seen_ihdr || !seen_idat || !seen_iend {
            return Err(WinError::Os(
                "incomplete PNG: missing IHDR, IDAT, or IEND chunk".into(),
            ));
        }
        Ok(())
    }
}
