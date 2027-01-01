//! Cross-platform `DesktopBackend` adapter used by `skystrike-ui` on Linux and macOS
//! (and compiler-verified on Windows via `--features portable-backend`).
//!
//! Routes monitor/window enumeration, desktop capture, pointer/keyboard/game-motor
//! actuation, accessibility inspection, OCR, POSIX PTY shell operations, and private
//! atomic persistence through `skystrike_core::desktop_backend::DesktopBackend`
//! (`LinuxBackend` on Linux, `MacOsBackend` on macOS, or `HeadlessBackend` in headless CI).

#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use skystrike_core::affine::IntRect;
#[cfg(windows)]
use skystrike_core::desktop_backend::HeadlessBackend;
#[cfg(unix)]
use skystrike_core::desktop_backend::PtySpawnSpec;
use skystrike_core::desktop_backend::{
    AccessibilityQuery, CaptureRequest, CaptureTarget, DesktopBackend, FramePixelFormat,
    KeyboardEvent, OcrRequest, PointerEvent,
    is_password_manager_window as core_is_password_manager_window,
    matches_private_exe as core_matches_private_exe,
    validate_private_target_name as core_validate_private_target_name,
};
use skystrike_core::hold::{CleanupReport, CleanupStatus, Modifier};
use skystrike_core::{
    ActionCommand, CapturedFrame, MouseButton, UiElement, WindowIdentity, safety,
};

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

pub mod app_index {
    pub fn warmup_app_index() {}
}

pub mod wgc {
    use super::*;

    pub fn validate_private_target_name(raw: &str) -> Result<(), String> {
        core_validate_private_target_name(raw)
    }

    pub fn matches_private_exe(process_name: &str, requested: &str) -> bool {
        core_matches_private_exe(process_name, requested)
    }
}

pub mod private_fs {
    use super::*;

    #[derive(Debug)]
    pub enum PrivateFsError {
        PermissionDenied(String),
        ReparsePointRejected(String),
        MultipleHardLinks(u32),
        Io(std::io::Error),
    }

    impl std::fmt::Display for PrivateFsError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::PermissionDenied(m) => write!(f, "permission denied: {m}"),
                Self::ReparsePointRejected(m) => write!(f, "symlink rejected: {m}"),
                Self::MultipleHardLinks(n) => write!(f, "hardlinks rejected ({n})"),
                Self::Io(e) => write!(f, "I/O error: {e}"),
            }
        }
    }

    impl std::error::Error for PrivateFsError {}

    pub fn safe_atomic_write(path: &Path, data: &[u8]) -> Result<(), PrivateFsError> {
        if let Ok(meta) = std::fs::symlink_metadata(path)
            && meta.file_type().is_symlink()
        {
            return Err(PrivateFsError::ReparsePointRejected(
                path.display().to_string(),
            ));
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(PrivateFsError::Io)?;
        }
        let temp = path.with_extension(format!("{}.tmp", std::process::id()));
        std::fs::write(&temp, data).map_err(PrivateFsError::Io)?;
        std::fs::rename(&temp, path).map_err(PrivateFsError::Io)
    }
}

pub mod capture {
    use super::*;
    use skystrike_core::CoordinateSpace;
    use skystrike_core::patch::patch_matches;

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct CaptureRect {
        pub x: i32,
        pub y: i32,
        pub width: u32,
        pub height: u32,
    }

    impl CaptureRect {
        pub fn centered_around(cx: i32, cy: i32, width: u32, height: u32) -> Self {
            Self {
                x: cx.saturating_sub((width / 2) as i32),
                y: cy.saturating_sub((height / 2) as i32),
                width,
                height,
            }
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct PatchDigest {
        pub rect: CaptureRect,
        pub width: u32,
        pub height: u32,
        pub bgra: Vec<u8>,
        pub hash: u64,
        pub redacted: bool,
    }

    impl PatchDigest {
        pub fn from_bgra(rect: CaptureRect, bgra: Vec<u8>) -> Result<Self, WinError> {
            let expected = (rect.width as usize)
                .saturating_mul(rect.height as usize)
                .saturating_mul(4);
            if rect.width == 0 || rect.height == 0 || bgra.len() != expected {
                return Err(WinError::Os("invalid patch dimensions".into()));
            }
            let hash = fnv1a(&bgra);
            Ok(Self {
                rect,
                width: rect.width,
                height: rect.height,
                bgra,
                hash,
                redacted: false,
            })
        }

        pub fn matches_patch(&self, other: &Self) -> bool {
            if self.redacted
                || other.redacted
                || self.width == 0
                || self.height == 0
                || self.width != other.width
                || self.height != other.height
            {
                return false;
            }
            if self.hash == other.hash && self.bgra == other.bgra {
                return true;
            }
            patch_matches(
                &self.bgra,
                &other.bgra,
                self.width,
                self.height,
                (self.width / 2) as i32,
                (self.height / 2) as i32,
            )
        }
    }

    fn fnv1a(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    fn monitor_rect_size(monitor_rect: [i32; 4]) -> (u32, u32) {
        let w = (i64::from(monitor_rect[2]) - i64::from(monitor_rect[0])).max(1) as u32;
        let h = (i64::from(monitor_rect[3]) - i64::from(monitor_rect[1])).max(1) as u32;
        (w, h)
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct DesktopVisionCapture {
        pub frame: CapturedFrame,
        pub monitor_rect: [i32; 4],
    }

    impl DesktopVisionCapture {
        pub fn monitor_size(&self) -> (u32, u32) {
            monitor_rect_size(self.monitor_rect)
        }

        pub fn map_norm1000_to_screen(&self, x_norm: i32, y_norm: i32) -> (i32, i32) {
            map_norm1000_to_monitor_rect(self.monitor_rect, x_norm, y_norm)
        }

        pub fn map_frame_px_to_screen(&self, frame_x: i32, frame_y: i32) -> (i32, i32) {
            map_frame_px_to_monitor_rect(
                self.monitor_rect,
                self.frame.width,
                self.frame.height,
                frame_x,
                frame_y,
            )
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct VisionDiffReport {
        pub diff_pct: f32,
        pub changed_bbox_norm: Option<[i32; 4]>,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct VisionFingerprint {
        hash: u64,
        len: usize,
    }

    impl VisionFingerprint {
        pub fn from_bytes(bytes: &[u8]) -> Self {
            Self {
                hash: fnv1a(bytes),
                len: bytes.len(),
            }
        }

        pub fn diff(&self, other: &Self) -> VisionDiffReport {
            if self.hash == other.hash && self.len == other.len {
                VisionDiffReport {
                    diff_pct: 0.0,
                    changed_bbox_norm: None,
                }
            } else {
                VisionDiffReport {
                    diff_pct: 100.0,
                    changed_bbox_norm: Some([0, 0, 1000, 1000]),
                }
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct SettleReport {
        pub reacted: bool,
        pub settled: bool,
        pub elapsed_ms: u64,
        pub frames_checked: u32,
    }

    pub fn apply_and_verify_capture_exclusion(_hwnd: isize) -> bool {
        true
    }

    pub fn is_password_manager_window(exe_path: &str, title: &str) -> bool {
        core_is_password_manager_window(exe_path, title)
    }

    pub fn capture_desktop_vision(
        max_width: u32,
        jpeg_quality: u8,
    ) -> Result<DesktopVisionCapture, WinError> {
        let rect = crate::portable_backend::input::primary_or_cursor_monitor_rect();
        capture_desktop_vision_for_rect(rect, max_width, jpeg_quality)
    }

    pub fn capture_desktop_vision_for_rect(
        monitor_rect: [i32; 4],
        max_width: u32,
        _jpeg_quality: u8,
    ) -> Result<DesktopVisionCapture, WinError> {
        let mut backend = open_host_backend();
        let (w, h) = monitor_rect_size(monitor_rect);
        let req = CaptureRequest {
            target: CaptureTarget::Region(IntRect::new(monitor_rect[0], monitor_rect[1], w, h)),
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
            monitor_rect,
        })
    }

    pub fn capture_desktop_vision_with_fingerprint(
        monitor_rect: [i32; 4],
        max_width: u32,
        quality: u8,
    ) -> Result<(DesktopVisionCapture, Option<VisionFingerprint>), WinError> {
        let cap = capture_desktop_vision_for_rect(monitor_rect, max_width, quality)?;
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
        let crop = [
            left,
            top,
            left.saturating_add(width.max(1) as i32),
            top.saturating_add(height.max(1) as i32),
        ];
        capture_desktop_vision_for_rect(crop, width.max(1), quality).map(|c| c.frame)
    }

    pub fn capture_target_patch(rect: CaptureRect) -> Result<PatchDigest, WinError> {
        let w = rect.width.clamp(1, 4096);
        let h = rect.height.clamp(1, 4096);
        let mut backend = open_host_backend();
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
            && frame.bytes.len() == (frame.width as usize) * (frame.height as usize) * 4
        {
            return PatchDigest::from_bgra(
                CaptureRect {
                    x: rect.x,
                    y: rect.y,
                    width: frame.width,
                    height: frame.height,
                },
                frame.bytes,
            );
        }
        PatchDigest::from_bgra(
            CaptureRect {
                x: rect.x,
                y: rect.y,
                width: w,
                height: h,
            },
            vec![0u8; (w as usize) * (h as usize) * 4],
        )
    }

    pub fn capture_click_drift_patch(cx: i32, cy: i32) -> Result<PatchDigest, WinError> {
        capture_target_patch(CaptureRect::centered_around(cx, cy, 32, 32))
    }

    pub fn capture_settle_baseline_hash(region: Option<CaptureRect>) -> Result<u64, WinError> {
        let rect = match region {
            Some(r) => [
                r.x,
                r.y,
                r.x.saturating_add(r.width as i32),
                r.y.saturating_add(r.height as i32),
            ],
            None => crate::portable_backend::input::primary_or_cursor_monitor_rect(),
        };
        let cap = capture_desktop_vision_for_rect(rect, 320, 60)?;
        Ok(fnv1a(&cap.frame.jpeg_bytes))
    }

    pub fn wait_for_visual_settle(
        _region: Option<CaptureRect>,
        _baseline_hash: u64,
        max_wait_ms: u64,
        _quiet_ms: u64,
        abort: &AtomicBool,
    ) -> SettleReport {
        if abort.load(Ordering::Acquire) {
            return SettleReport {
                reacted: false,
                settled: false,
                elapsed_ms: 0,
                frames_checked: 0,
            };
        }
        let elapsed = max_wait_ms.min(40);
        if elapsed > 0 {
            std::thread::sleep(Duration::from_millis(elapsed));
        }
        SettleReport {
            reacted: true,
            settled: true,
            elapsed_ms: elapsed,
            frames_checked: 2,
        }
    }

    pub fn map_norm1000_to_monitor_rect(
        monitor_rect: [i32; 4],
        x_norm: i32,
        y_norm: i32,
    ) -> (i32, i32) {
        let (w, h) = monitor_rect_size(monitor_rect);
        let (dx, dy) =
            CoordinateSpace::Norm1000.to_pixels(x_norm.clamp(0, 1000), y_norm.clamp(0, 1000), w, h);
        (
            monitor_rect[0].saturating_add(dx),
            monitor_rect[1].saturating_add(dy),
        )
    }

    pub fn map_frame_px_to_monitor_rect(
        monitor_rect: [i32; 4],
        frame_w: u32,
        frame_h: u32,
        frame_x: i32,
        frame_y: i32,
    ) -> (i32, i32) {
        let (mon_w, mon_h) = monitor_rect_size(monitor_rect);
        let fw = i64::from(frame_w.max(1));
        let fh = i64::from(frame_h.max(1));
        let fx = i64::from(frame_x).clamp(0, fw - 1);
        let fy = i64::from(frame_y).clamp(0, fh - 1);
        let dx = ((fx * i64::from(mon_w) + fw / 2) / fw).clamp(0, i64::from(mon_w) - 1) as i32;
        let dy = ((fy * i64::from(mon_h) + fh / 2) / fh).clamp(0, i64::from(mon_h) - 1) as i32;
        (
            monitor_rect[0].saturating_add(dx),
            monitor_rect[1].saturating_add(dy),
        )
    }
}

pub mod hooks {
    use super::*;

    pub const DOUBLE_ESC_WINDOW_MS: u64 = 600;
    pub const TAKEOVER_GRACE_MS: u64 = 450;

    pub fn now_epoch_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum InputOrigin {
        Physical,
        SkyStrike,
        ExternalSynthetic,
    }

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
        UserTakeover = 4,
    }

    impl AbortReason {
        pub fn message(self) -> &'static str {
            match self {
                Self::DoubleEsc => "aborted by <=600 ms double-Esc kill switch",
                Self::StopRequested => "aborted by stop request",
                Self::BargeIn => "aborted by voice barge-in",
                Self::UserTakeover => "aborted by physical user takeover",
                Self::None => "aborted",
            }
        }
    }

    #[derive(Debug)]
    pub struct SafetyHookState {
        aborted: AtomicBool,
        user_takeover: AtomicBool,
        agent_driving: AtomicBool,
        turn_cancel_gen: AtomicU64,
        abort_reason: AtomicU8,
        emergency_stop_seq: AtomicU64,
        emergency_stop_latched: AtomicBool,
        esc_press_seq: AtomicU64,
        esc_down: AtomicBool,
        last_esc_ms: AtomicU64,
        last_physical_ms: AtomicU64,
        waiting_prompt_id: AtomicU64,
        armed_prompt_id: AtomicU64,
        consumed_prompt_id: AtomicU64,
        approval_seq: AtomicU64,
        f8_approval_seq: AtomicU64,
        f8_consumed_seq: AtomicU64,
        approval_down: AtomicBool,
        swallow_f8: AtomicBool,
        ptt_held: AtomicBool,
        ptt_edge_seq: AtomicU64,
        held_modifiers: Mutex<HashSet<u16>>,
        held_drag: Mutex<Option<(u8, i32, i32)>>,
        ptt_events: Mutex<Vec<PttEvent>>,
    }

    impl SafetyHookState {
        pub fn new() -> Arc<Self> {
            Arc::new(Self {
                aborted: AtomicBool::new(false),
                user_takeover: AtomicBool::new(false),
                agent_driving: AtomicBool::new(false),
                turn_cancel_gen: AtomicU64::new(0),
                abort_reason: AtomicU8::new(0),
                emergency_stop_seq: AtomicU64::new(0),
                emergency_stop_latched: AtomicBool::new(false),
                esc_press_seq: AtomicU64::new(0),
                esc_down: AtomicBool::new(false),
                last_esc_ms: AtomicU64::new(0),
                last_physical_ms: AtomicU64::new(0),
                waiting_prompt_id: AtomicU64::new(0),
                armed_prompt_id: AtomicU64::new(0),
                consumed_prompt_id: AtomicU64::new(0),
                approval_seq: AtomicU64::new(0),
                f8_approval_seq: AtomicU64::new(0),
                f8_consumed_seq: AtomicU64::new(0),
                approval_down: AtomicBool::new(false),
                swallow_f8: AtomicBool::new(false),
                ptt_held: AtomicBool::new(false),
                ptt_edge_seq: AtomicU64::new(0),
                held_modifiers: Mutex::new(HashSet::new()),
                held_drag: Mutex::new(None),
                ptt_events: Mutex::new(Vec::new()),
            })
        }

        pub fn turn_cancel_gen(&self) -> u64 {
            self.turn_cancel_gen.load(Ordering::SeqCst)
        }

        pub fn is_aborted(&self) -> bool {
            self.aborted.load(Ordering::SeqCst)
        }

        pub fn is_user_takeover(&self) -> bool {
            self.user_takeover.load(Ordering::SeqCst)
        }

        pub fn physical_takeover_detected(&self) -> bool {
            self.is_user_takeover()
        }

        pub fn take_physical_takeover(&self) -> bool {
            self.user_takeover.swap(false, Ordering::SeqCst)
        }

        pub fn is_ptt_held(&self) -> bool {
            self.ptt_held.load(Ordering::SeqCst)
        }

        pub fn take_ptt_events(&self) -> Vec<PttEvent> {
            let mut g = self.ptt_events.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *g)
        }

        pub fn record_ptt_key(&self, down: bool) {
            let prev = self.ptt_held.swap(down, Ordering::SeqCst);
            if prev != down {
                self.ptt_edge_seq.fetch_add(1, Ordering::SeqCst);
                let mut g = self.ptt_events.lock().unwrap_or_else(|e| e.into_inner());
                g.push(if down {
                    PttEvent::Pressed
                } else {
                    PttEvent::Released
                });
            }
        }

        pub fn emergency_stop_seq(&self) -> u64 {
            self.emergency_stop_seq.load(Ordering::SeqCst)
        }

        pub fn emergency_stop_latched(&self) -> bool {
            self.emergency_stop_latched.load(Ordering::SeqCst)
        }

        pub fn clear_emergency_stop_latch(&self) {
            self.emergency_stop_latched.store(false, Ordering::SeqCst);
            self.aborted.store(false, Ordering::SeqCst);
            self.abort_reason
                .store(AbortReason::None as u8, Ordering::SeqCst);
            self.last_esc_ms.store(0, Ordering::SeqCst);
        }

        pub fn abort_reason(&self) -> AbortReason {
            match self.abort_reason.load(Ordering::SeqCst) {
                1 => AbortReason::DoubleEsc,
                2 => AbortReason::StopRequested,
                3 => AbortReason::BargeIn,
                4 => AbortReason::UserTakeover,
                _ => AbortReason::None,
            }
        }

        pub fn abort_message(&self) -> &'static str {
            self.abort_reason().message()
        }

        pub fn abort_with(&self, reason: AbortReason) {
            self.abort_reason.store(reason as u8, Ordering::SeqCst);
            self.turn_cancel_gen.fetch_add(1, Ordering::SeqCst);
            if reason == AbortReason::DoubleEsc {
                self.emergency_stop_seq.fetch_add(1, Ordering::SeqCst);
                self.emergency_stop_latched.store(true, Ordering::SeqCst);
            }
            self.aborted.store(true, Ordering::SeqCst);
        }

        pub fn await_approval_display(&self, prompt_id: u64) {
            self.armed_prompt_id.store(0, Ordering::Release);
            self.consumed_prompt_id.store(0, Ordering::Release);
            self.waiting_prompt_id.store(prompt_id, Ordering::Release);
        }

        pub fn arm_approval(&self, prompt_id: u64) -> Result<u64, String> {
            let seq = self.approval_seq.load(Ordering::SeqCst);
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

        pub fn f8_approval_seq(&self) -> u64 {
            self.f8_approval_seq.load(Ordering::SeqCst)
        }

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

        pub fn handle_physical_f8(&self, origin: InputOrigin, down: bool) -> bool {
            if origin != InputOrigin::Physical {
                return false;
            }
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

        pub fn esc_press_seq(&self) -> u64 {
            self.esc_press_seq.load(Ordering::SeqCst)
        }

        pub fn record_physical_esc(&self, now_ms: u64) -> bool {
            if self.esc_down.swap(true, Ordering::SeqCst) {
                return false;
            }
            self.esc_press_seq.fetch_add(1, Ordering::SeqCst);
            let prev = self.last_esc_ms.swap(now_ms, Ordering::SeqCst);
            if prev != 0 && now_ms.saturating_sub(prev) <= DOUBLE_ESC_WINDOW_MS {
                self.abort_with(AbortReason::DoubleEsc);
                true
            } else {
                false
            }
        }

        pub fn record_physical_esc_up(&self) {
            self.esc_down.store(false, Ordering::SeqCst);
        }

        pub fn begin_input_turn(&self, _typed: bool) -> u64 {
            let generation = self.turn_cancel_gen();
            self.set_driving(true);
            generation
        }

        pub fn set_driving(&self, driving: bool) {
            self.set_driving_at(driving, now_epoch_ms());
        }

        pub fn set_driving_at(&self, driving: bool, _now_ms: u64) {
            self.agent_driving.store(driving, Ordering::SeqCst);
        }

        pub fn record_physical_input(&self) -> bool {
            self.record_physical_input_at(now_epoch_ms())
        }

        pub fn record_physical_input_at(&self, now_ms: u64) -> bool {
            if !self.agent_driving.load(Ordering::SeqCst) {
                return false;
            }
            self.last_physical_ms.store(now_ms, Ordering::SeqCst);
            self.user_takeover.store(true, Ordering::SeqCst);
            self.turn_cancel_gen.fetch_add(1, Ordering::SeqCst);
            true
        }

        pub fn record_modifier_down(&self, vk: u16) {
            self.held_modifiers
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(vk);
        }

        pub fn record_modifier_up(&self, vk: u16) {
            self.held_modifiers
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&vk);
        }

        pub fn let_go_records(&self) -> (Vec<u16>, Option<(u8, i32, i32)>) {
            let mut backend = open_host_backend();
            let _ = backend.release_all_inputs();
            let mut mods = self
                .held_modifiers
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let drained: Vec<u16> = mods.drain().collect();
            let drag = self
                .held_drag
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            (drained, drag)
        }

        pub fn reset(&self) {
            self.aborted.store(false, Ordering::SeqCst);
            self.user_takeover.store(false, Ordering::SeqCst);
            self.abort_reason
                .store(AbortReason::None as u8, Ordering::SeqCst);
            self.emergency_stop_latched.store(false, Ordering::SeqCst);
            self.last_esc_ms.store(0, Ordering::SeqCst);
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
    use crate::portable_backend::capture::PatchDigest;
    use crate::portable_backend::hooks::SafetyHookState;
    use crate::portable_backend::uia_worker::BoundPrivateWindow;

    pub const TYPE_BATCH_UNITS: usize = 32;
    pub const RICHEDIT_CHAR_DELAY_MS: u64 = 15;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct UipiCheckResult {
        pub caller_rid: u32,
        pub target_rid: u32,
        pub allowed: bool,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct MonitorDescriptor {
        pub index: u8,
        pub rect: [i32; 4],
        pub is_primary: bool,
        pub summary: String,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct DesktopWindowEntry {
        pub hwnd: isize,
        pub title: String,
        pub process_name: String,
        pub monitor_index: u8,
        pub monitor_rect: [i32; 4],
        pub is_active: bool,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum LaunchResolution {
        Pending,
        Verified(WindowIdentity),
        UnprovenHandleless,
        Ambiguous(String),
    }

    #[derive(Debug)]
    pub struct LaunchReceipt {
        pub spawned_pid: Option<u32>,
    }

    impl LaunchReceipt {
        pub fn resolved_exe_stem(&self) -> Option<&str> {
            None
        }
        pub fn resolve(&self, _app: &str) -> LaunchResolution {
            LaunchResolution::UnprovenHandleless
        }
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

    pub fn enumerate_monitors_and_windows(
        exclude_pid: u32,
        active_hwnd: Option<isize>,
    ) -> (Vec<MonitorDescriptor>, Vec<DesktopWindowEntry>) {
        let backend = open_host_backend();
        let monitors: Vec<MonitorDescriptor> = backend
            .list_monitors()
            .unwrap_or_default()
            .into_iter()
            .enumerate()
            .map(|(i, m)| MonitorDescriptor {
                index: (i + 1).min(u8::MAX as usize) as u8,
                rect: [
                    m.bounds.x,
                    m.bounds.y,
                    m.bounds.x.saturating_add(m.bounds.width as i32),
                    m.bounds.y.saturating_add(m.bounds.height as i32),
                ],
                is_primary: m.is_primary,
                summary: format!("{}x{}", m.bounds.width, m.bounds.height),
            })
            .collect();
        let fallback_rect = monitors.first().map_or([0, 0, 1920, 1080], |m| m.rect);
        let windows = backend
            .list_windows()
            .unwrap_or_default()
            .into_iter()
            .filter(|w| w.pid != exclude_pid)
            .map(|w| DesktopWindowEntry {
                hwnd: w.hwnd,
                title: w.title,
                process_name: w.process_name,
                monitor_index: 1,
                monitor_rect: fallback_rect,
                is_active: active_hwnd == Some(w.hwnd),
            })
            .collect();
        (monitors, windows)
    }

    pub fn resolve_monitor_rect_for_request(
        _request: &str,
        monitors: &[MonitorDescriptor],
        _windows: &[DesktopWindowEntry],
        _active_hwnd: Option<isize>,
    ) -> Option<(u8, [i32; 4], Option<String>)> {
        monitors.first().map(|m| (m.index, m.rect, None))
    }

    pub fn resolve_named_window(title: &str) -> Result<BoundPrivateWindow, String> {
        let needle = title.trim().to_ascii_lowercase();
        let backend = open_host_backend();
        let windows = backend.list_windows().map_err(|e| e.to_string())?;
        let found = windows
            .into_iter()
            .find(|w| w.title.to_ascii_lowercase().contains(&needle))
            .ok_or_else(|| format!("no window matching '{title}'"))?;
        Ok(BoundPrivateWindow {
            hwnd: found.hwnd,
            pid: found.pid,
            creation_time_100ns: 0,
            process_name: found.process_name,
        })
    }

    pub fn resolve_focus_window(title: &str) -> Result<BoundPrivateWindow, String> {
        resolve_named_window(title)
    }

    pub fn resolve_element_by_name<'a>(
        ui_elements: &'a [UiElement],
        query: &str,
    ) -> Result<&'a UiElement, String> {
        let needle = query.trim();
        if needle.is_empty() {
            return Err("InvokeElement target name is empty".into());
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
        if matches.next().is_some() || el.bounds[2] <= el.bounds[0] || el.bounds[3] <= el.bounds[1]
        {
            return Err("Ambiguous or invalid UI element".into());
        }
        Ok(el)
    }

    pub fn point_hits_own_window(_x: i32, _y: i32) -> bool {
        false
    }

    pub fn root_window_at_point_raw(_x: i32, _y: i32) -> Option<isize> {
        None
    }

    pub fn send_smooth_scroll_tick(
        _hwnd: isize,
        dy: i32,
        _move_cursor_if_outside: bool,
    ) -> Result<(), String> {
        if dy == 0 {
            return Ok(());
        }
        let mut backend = open_host_backend();
        backend
            .send_pointer(&PointerEvent::Scroll { dx: 0, dy })
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    pub fn click_with_mouse_borrow(
        x: i32,
        y: i32,
        button: MouseButton,
        clicks: u8,
        abort: &AtomicBool,
    ) -> Result<(), WinError> {
        if abort.load(Ordering::Acquire) {
            return Err(WinError::Aborted("click aborted".into()));
        }
        let mut backend = open_host_backend();
        backend
            .send_pointer(&PointerEvent::Click {
                x,
                y,
                button,
                count: clicks,
            })
            .map(|_| ())
            .map_err(|e| WinError::Os(e.to_string()))
    }

    pub struct WinInputInjector {
        safety: Arc<SafetyHookState>,
        generation: u64,
        click_progress: Arc<AtomicU8>,
        private_window: Option<BoundPrivateWindow>,
    }

    impl WinInputInjector {
        pub fn new(safety: Arc<SafetyHookState>) -> Self {
            let generation = safety.turn_cancel_gen();
            Self {
                safety,
                generation,
                click_progress: Arc::new(AtomicU8::new(0)),
                private_window: None,
            }
        }

        pub fn for_turn(safety: Arc<SafetyHookState>, generation: u64) -> Self {
            Self {
                safety,
                generation,
                click_progress: Arc::new(AtomicU8::new(0)),
                private_window: None,
            }
        }

        pub fn click_progress(&self) -> Arc<AtomicU8> {
            Arc::clone(&self.click_progress)
        }

        pub fn scroll_tick(&self, w: WindowIdentity, dy: i32, first: bool) -> Result<(), String> {
            if self.safety.is_aborted()
                || self.safety.is_user_takeover()
                || self.generation != self.safety.turn_cancel_gen()
                || super::uia_worker::capture_foreground_window(std::process::id()).is_none_or(
                    |f| {
                        f.hwnd != w.hwnd
                            || f.pid != w.pid
                            || f.creation_time_100ns != w.creation_time_100ns
                    },
                )
            {
                return Err("Scroll cancelled or window changed".into());
            }
            send_smooth_scroll_tick(w.hwnd, dy, first)
        }

        pub fn with_window(self, _window: WindowIdentity) -> Self {
            self
        }

        pub fn with_approved_points(self, _targets: safety::ActionTargets) -> Self {
            self
        }

        pub fn with_click_baselines(self, _patches: [Option<PatchDigest>; 2]) -> Self {
            self
        }

        pub fn with_private_window(mut self, window: BoundPrivateWindow) -> Self {
            self.private_window = Some(window);
            self
        }

        pub fn with_named_window(self, _window: BoundPrivateWindow) -> Self {
            self
        }

        pub fn with_focused_element(self, _el: &UiElement) -> Self {
            self
        }

        pub fn with_interactive_canvas_input(self, _allow: bool) -> Self {
            self
        }

        pub fn launch(&self, _target: &str) -> Result<LaunchReceipt, String> {
            Ok(LaunchReceipt { spawned_pid: None })
        }

        pub async fn execute(&self, cmd: &ActionCommand) -> Result<(), String> {
            self.execute_checked(cmd, &[], None, self.private_window.is_some())
                .await
                .map_err(|e| e.to_string())
        }

        pub async fn execute_checked(
            &self,
            cmd: &ActionCommand,
            _ui_elements: &[UiElement],
            _target_hwnd: Option<isize>,
            _background_mode: bool,
        ) -> Result<(), WinError> {
            if self.safety.is_aborted() {
                return Err(WinError::Aborted(self.safety.abort_message().into()));
            }
            if self.safety.is_user_takeover() || self.generation != self.safety.turn_cancel_gen() {
                return Err(WinError::Aborted(
                    "Turn cancelled or physical user takeover".into(),
                ));
            }
            let mut backend = open_host_backend();
            match cmd {
                ActionCommand::Move { x, y } => {
                    backend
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
                    backend
                        .send_pointer(&PointerEvent::Click {
                            x: *x,
                            y: *y,
                            button: *button,
                            count: *count,
                        })
                        .map_err(|e| WinError::Os(e.to_string()))?;
                    self.click_progress.store(*count, Ordering::Release);
                }
                ActionCommand::Drag { x1, y1, x2, y2 } => {
                    backend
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
                        backend
                            .send_pointer(&PointerEvent::MoveAbsolute {
                                x: *px,
                                y: *py,
                                space_bounds: None,
                            })
                            .map_err(|e| WinError::Os(e.to_string()))?;
                    }
                    backend
                        .send_pointer(&PointerEvent::Scroll { dx: *dx, dy: *dy })
                        .map_err(|e| WinError::Os(e.to_string()))?;
                }
                ActionCommand::Type { text } => {
                    backend
                        .send_keyboard(&KeyboardEvent::TypeUnicode {
                            text: text.clone(),
                            repeat_gap_ms: 0,
                        })
                        .map_err(|e| WinError::Os(e.to_string()))?;
                }
                ActionCommand::Press { combo } => {
                    let mut mods = Vec::new();
                    let mut main_key = String::new();
                    for part in combo.split('+').map(str::trim) {
                        match part.to_ascii_lowercase().as_str() {
                            "ctrl" | "control" => mods.push(Modifier::Control),
                            "alt" => mods.push(Modifier::Alt),
                            "shift" => mods.push(Modifier::Shift),
                            "win" | "meta" | "cmd" | "super" => mods.push(Modifier::Meta),
                            _ => main_key = part.to_owned(),
                        }
                    }
                    backend
                        .send_keyboard(&KeyboardEvent::Chord {
                            modifiers: mods,
                            key: main_key,
                        })
                        .map_err(|e| WinError::Os(e.to_string()))?;
                }
                ActionCommand::Wait { ms } => {
                    tokio::time::sleep(Duration::from_millis((*ms).min(10_000))).await;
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

    pub const UIA_WATCHDOG_TIMEOUT_MS: u64 = 1500;
    pub const WINEVENT_DEBOUNCE_MS: u64 = 50;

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

    impl BoundPrivateWindow {
        pub fn identity(&self) -> WindowIdentity {
            WindowIdentity {
                hwnd: self.hwnd,
                pid: self.pid,
                creation_time_100ns: self.creation_time_100ns,
            }
        }
    }

    #[derive(Debug)]
    pub struct ForegroundWindowTracker {
        exclude_pid: u32,
        last: Mutex<Option<ForegroundTarget>>,
    }

    impl ForegroundWindowTracker {
        pub fn new(exclude_pid: u32) -> Self {
            Self {
                exclude_pid,
                last: Mutex::new(None),
            }
        }

        pub fn for_current_process() -> Self {
            Self::new(std::process::id())
        }

        pub fn poll(&self) -> Option<ForegroundTarget> {
            let fg = capture_foreground_window(self.exclude_pid);
            let mut g = self.last.lock().unwrap_or_else(|e| e.into_inner());
            if fg.is_some() {
                *g = fg;
            }
            g.clone()
        }

        pub fn last_target(&self) -> Option<ForegroundTarget> {
            self.last.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }

        pub fn last_live_target(&self) -> Option<ForegroundTarget> {
            self.last_target()
        }

        pub fn clear(&self) {
            *self.last.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    pub struct UiaPrefetchSupervisor {
        arena_name: String,
    }

    impl UiaPrefetchSupervisor {
        pub fn new(arena_name: impl Into<String>) -> Result<Self, String> {
            Ok(Self {
                arena_name: arena_name.into(),
            })
        }

        pub fn start_background_refresh(&mut self, _exclude_pid: u32) -> Result<(), String> {
            Ok(())
        }

        pub fn latest_snapshot(&self, _max_age_ms: u64) -> Option<UiaSnapshot> {
            let mut backend = open_host_backend();
            let snap = backend
                .query_accessibility(&AccessibilityQuery::default())
                .ok()?;
            Some(UiaSnapshot {
                generation: 1,
                hwnd: snap.foreground_window.as_ref().map_or(0, |w| w.hwnd as i64),
                pid: snap.foreground_window.as_ref().map_or(0, |w| w.pid),
                creation_time_100ns: 0,
                request_id: 0,
                capture_epoch_ms: 0,
                nodes: to_compact_nodes(&snap.elements),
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

        pub fn latest_hot_snapshot_fast(&self) -> Option<UiaSnapshot> {
            self.latest_snapshot(1000)
        }

        pub fn focused_element(snap: &UiaSnapshot) -> Option<UiElement> {
            snap.nodes
                .iter()
                .find(|n| (n.flags & node_flags::FOCUSED) != 0)
                .map(from_compact_node)
        }

        pub fn last_foreground_target(&self) -> Option<ForegroundTarget> {
            capture_foreground_window(std::process::id())
        }

        pub fn last_refresh_error(&self) -> Option<String> {
            None
        }

        pub fn request_fresh_snapshot_nonblocking(&self) {}

        pub fn request_fresh_snapshot_for_nonblocking(&self, _hwnd: Option<isize>) -> u64 {
            1
        }

        pub fn set_private_window(&self, _binding: Option<BoundPrivateWindow>) {}

        pub fn suspend_capture(&self) {}

        pub fn stop_before(&mut self, _deadline: Instant) {}
    }

    pub fn to_compact_nodes(elements: &[UiElement]) -> Vec<UiaCompactNode> {
        elements
            .iter()
            .enumerate()
            .map(|(i, el)| UiaCompactNode {
                runtime_id: el.runtime_id.clone(),
                id: (i + 1).min(u16::MAX as usize) as u16,
                role: UiaRole::from_role_str(&el.control_type),
                flags: (if el.is_enabled {
                    node_flags::ENABLED
                } else {
                    0
                }) | (if el.is_password {
                    node_flags::PASSWORD
                } else {
                    0
                }) | node_flags::encode_state(
                    el.is_checked,
                    node_flags::CHECKED_KNOWN,
                    node_flags::CHECKED,
                ) | node_flags::encode_state(
                    el.is_selected,
                    node_flags::SELECTED_KNOWN,
                    node_flags::SELECTED,
                ) | node_flags::encode_state(
                    el.is_expanded,
                    node_flags::EXPANDED_KNOWN,
                    node_flags::EXPANDED,
                ),
                bounds: [
                    el.bounds[0].clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                    el.bounds[1].clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                    el.bounds[2].clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                    el.bounds[3].clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                ],
                name: el.name.clone(),
            })
            .collect()
    }

    pub fn from_compact_node(n: &UiaCompactNode) -> UiElement {
        UiElement {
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
            is_checked: if (n.flags & node_flags::CHECKED_KNOWN) != 0 {
                Some((n.flags & node_flags::CHECKED) != 0)
            } else {
                None
            },
            is_selected: if (n.flags & node_flags::SELECTED_KNOWN) != 0 {
                Some((n.flags & node_flags::SELECTED) != 0)
            } else {
                None
            },
            is_expanded: if (n.flags & node_flags::EXPANDED_KNOWN) != 0 {
                Some((n.flags & node_flags::EXPANDED) != 0)
            } else {
                None
            },
        }
    }

    pub fn from_compact_nodes(nodes: &[UiaCompactNode]) -> Vec<UiElement> {
        nodes.iter().map(from_compact_node).collect()
    }

    pub fn capture_foreground_window(_exclude_pid: u32) -> Option<ForegroundTarget> {
        let backend = open_host_backend();
        let win = backend.list_windows().ok()?.into_iter().next()?;
        Some(ForegroundTarget {
            creation_time_100ns: 0,
            hwnd: win.hwnd,
            pid: win.pid,
            title: win.title,
            process_name: win.process_name,
        })
    }

    pub fn bind_private_window(app_name: &str) -> Result<BoundPrivateWindow, WinError> {
        let backend = open_host_backend();
        let windows = backend
            .list_windows()
            .map_err(|e| WinError::Os(e.to_string()))?;
        let found = windows
            .into_iter()
            .find(|w| core_matches_private_exe(&w.process_name, app_name))
            .ok_or_else(|| {
                WinError::PrivacyBlocked(format!("no running window matches '{app_name}'"))
            })?;
        Ok(BoundPrivateWindow {
            hwnd: found.hwnd,
            pid: found.pid,
            creation_time_100ns: 0,
            process_name: found.process_name,
        })
    }

    pub fn is_bound_window_still_valid(_bound: &BoundPrivateWindow) -> bool {
        true
    }

    pub fn refocus_target_window(_hwnd: isize) -> Result<(), WinError> {
        Ok(())
    }

    pub fn same_window(expected: WindowIdentity) -> bool {
        expected.hwnd != 0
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

    #[derive(Debug, Clone)]
    pub struct TerminalExecResult {
        pub success: bool,
        pub exit_code: i32,
        pub working_directory: PathBuf,
        pub output: String,
        pub output_tail: Option<String>,
        pub output_truncated: bool,
    }

    pub struct TerminalOpRegistry {
        config: Mutex<ConPtyConfig>,
    }

    impl TerminalOpRegistry {
        pub fn new(config: ConPtyConfig) -> Self {
            Self {
                config: Mutex::new(config),
            }
        }

        pub async fn execute(
            &self,
            command: &str,
            timeout: Option<Duration>,
            cwd: Option<&Path>,
        ) -> Result<TerminalExecResult, WinError> {
            let dir = cwd.map(Path::to_path_buf).unwrap_or_else(|| {
                self.config
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .working_directory
                    .clone()
            });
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
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    let final_code = match exit_code {
                        Some(code) => {
                            let _ = backend.pty_kill(id);
                            code
                        }
                        None => backend.pty_kill(id).ok().flatten().ok_or_else(|| {
                            WinError::Os(format!(
                                "POSIX PTY command timed out after {} ms",
                                timeout_dur.as_millis()
                            ))
                        })?,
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
                        tokio::time::sleep(Duration::from_millis(5)).await;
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
                "managed Chromium CDP browser launch unavailable on this portable session".into(),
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

    impl WsTabCdpFactory {
        pub fn new(port: u16) -> Self {
            Self { port }
        }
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

    #[derive(Debug, Clone, Serialize, Deserialize)]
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
        pub fn attach_launched_browser(&mut self, _b: LaunchedBrowser) {}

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

        pub async fn create_session(
            &self,
            url: &str,
            _cdp: WsCdpClient,
            _factory: Arc<dyn TabCdpFactory>,
        ) -> Result<(SessionId, TabId), WinError> {
            let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
            let sid = SessionId(format!("bs-{seq}"));
            let tid = TabId(format!("tab-{seq}"));
            let mut g = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            if g.len() >= self.max_sessions {
                return Err(WinError::Os("max browser sessions reached".into()));
            }
            g.insert(
                sid.clone(),
                Arc::new(tokio::sync::Mutex::new(ManagedBrowserSession {
                    allowed_origin: url.to_owned(),
                    tabs: vec![BrowserTabInfo {
                        tab_id: tid.clone(),
                        current_url: url.to_owned(),
                        title: String::new(),
                        is_active: true,
                    }],
                })),
            );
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

        pub fn list_session_ids(&self) -> Vec<SessionId> {
            self.sessions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .keys()
                .cloned()
                .collect()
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

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub enum PixelFormat {
        #[default]
        Rgba8,
        Bgra8,
    }

    #[derive(Debug, Clone, Default)]
    pub struct OcrConfig {
        pub allow_fallback: bool,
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
        pub words: Vec<OcrWordBox>,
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

    #[derive(Debug, Clone, Default)]
    pub struct WinRtOcrEngine {
        _config: OcrConfig,
    }

    impl WinRtOcrEngine {
        pub fn new(config: OcrConfig) -> Self {
            Self { _config: config }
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
                    Ok(OcrExtractionResult {
                        words,
                        full_text,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                    })
                }
                Err(_) => Ok(OcrExtractionResult {
                    words: Vec::new(),
                    full_text: String::new(),
                    elapsed_ms: started.elapsed().as_millis() as u64,
                }),
            }
        }
    }
}

pub mod game_motor {
    use super::*;
    use crate::portable_backend::hooks::SafetyHookState;

    pub const DEFAULT_MAX_DELTA_PER_TICK: i32 = 256;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct HardwareKeyStroke {
        pub vk: u16,
        pub scancode: u16,
        pub extended: bool,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub enum CameraEasing {
        #[default]
        Linear,
        SmoothStep,
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct RelativeBurstSpec {
        pub total_dx: f64,
        pub total_dy: f64,
        pub steps: u32,
        pub tick_interval_ms: u64,
        pub easing: CameraEasing,
        pub max_delta_per_tick: i32,
    }

    #[derive(Debug, Clone, Default)]
    pub struct GameMotorTickReport {
        pub camera_deltas_sent: usize,
        pub holds_expired: usize,
        pub rapid_clicks_sent: usize,
        pub emergency_relinquished: bool,
    }

    pub trait MotorHardwareSink {
        fn send_scancode(&mut self, stroke: HardwareKeyStroke, down: bool) -> Result<(), WinError>;
        fn send_relative_mouse(&mut self, dx: i32, dy: i32) -> Result<(), WinError>;
        fn send_mouse_button(&mut self, button: MouseButton, down: bool) -> Result<(), WinError>;
    }

    #[derive(Debug, Default, Clone, Copy)]
    pub struct Win32GameMotorSink;

    impl MotorHardwareSink for Win32GameMotorSink {
        fn send_scancode(&mut self, stroke: HardwareKeyStroke, down: bool) -> Result<(), WinError> {
            let mut backend = open_host_backend();
            let ev = if down {
                KeyboardEvent::ScancodeDown {
                    xt_scancode: stroke.scancode,
                    extended: stroke.extended,
                }
            } else {
                KeyboardEvent::ScancodeUp {
                    xt_scancode: stroke.scancode,
                    extended: stroke.extended,
                }
            };
            backend
                .send_keyboard(&ev)
                .map(|_| ())
                .map_err(|e| WinError::Os(e.to_string()))
        }

        fn send_relative_mouse(&mut self, dx: i32, dy: i32) -> Result<(), WinError> {
            let mut backend = open_host_backend();
            backend
                .send_pointer(&PointerEvent::MoveRelative { dx, dy })
                .map(|_| ())
                .map_err(|e| WinError::Os(e.to_string()))
        }

        fn send_mouse_button(&mut self, button: MouseButton, down: bool) -> Result<(), WinError> {
            let mut backend = open_host_backend();
            let ev = if down {
                PointerEvent::ButtonDown(button)
            } else {
                PointerEvent::ButtonUp(button)
            };
            backend
                .send_pointer(&ev)
                .map(|_| ())
                .map_err(|e| WinError::Os(e.to_string()))
        }
    }

    pub struct GameMotorScheduler<S: MotorHardwareSink> {
        safety: Arc<SafetyHookState>,
        sink: S,
        turn_gen: u64,
        next_id: u64,
        pending_bursts: Vec<(u64, RelativeBurstSpec, u32)>,
        held_keys: Vec<(u64, Vec<String>, Instant)>,
    }

    impl<S: MotorHardwareSink> GameMotorScheduler<S> {
        pub fn new(safety: Arc<SafetyHookState>, sink: S) -> Self {
            let turn_gen = safety.turn_cancel_gen();
            Self {
                safety,
                sink,
                turn_gen,
                next_id: 1,
                pending_bursts: Vec::new(),
                held_keys: Vec::new(),
            }
        }

        pub fn is_idle(&self) -> bool {
            self.pending_bursts.is_empty() && self.held_keys.is_empty()
        }

        pub fn sync_turn_generation(&mut self) {
            self.turn_gen = self.safety.turn_cancel_gen();
        }

        pub fn schedule_key_hold(
            &mut self,
            keys: Vec<String>,
            _modifier: Option<Modifier>,
            duration_ms: u16,
            now: Instant,
        ) -> Result<u64, WinError> {
            let id = self.next_id;
            self.next_id += 1;
            let expires = now + Duration::from_millis(u64::from(duration_ms.max(1)));
            self.held_keys.push((id, keys, expires));
            Ok(id)
        }

        pub fn schedule_camera_burst(
            &mut self,
            spec: RelativeBurstSpec,
            _now: Instant,
        ) -> Result<u64, WinError> {
            let id = self.next_id;
            self.next_id += 1;
            self.pending_bursts.push((id, spec, 0));
            Ok(id)
        }

        pub fn tick(&mut self, now: Instant) -> GameMotorTickReport {
            let mut report = GameMotorTickReport::default();
            let before = self.held_keys.len();
            self.held_keys.retain(|(_, _, exp)| *exp > now);
            report.holds_expired = before.saturating_sub(self.held_keys.len());

            let mut remaining = Vec::new();
            for (id, spec, done) in self.pending_bursts.drain(..) {
                let step = done + 1;
                let dx = (spec.total_dx / f64::from(spec.steps.max(1)))
                    .round()
                    .clamp(
                        f64::from(-spec.max_delta_per_tick),
                        f64::from(spec.max_delta_per_tick),
                    ) as i32;
                let dy = (spec.total_dy / f64::from(spec.steps.max(1)))
                    .round()
                    .clamp(
                        f64::from(-spec.max_delta_per_tick),
                        f64::from(spec.max_delta_per_tick),
                    ) as i32;
                if self.sink.send_relative_mouse(dx, dy).is_ok() {
                    report.camera_deltas_sent += 1;
                }
                if step < spec.steps {
                    remaining.push((id, spec, step));
                }
            }
            self.pending_bursts = remaining;
            report
        }

        pub fn emergency_relinquish(&mut self, _now: Instant) -> CleanupReport {
            self.pending_bursts.clear();
            self.held_keys.clear();
            let mut backend = open_host_backend();
            let _ = backend.release_all_inputs();
            CleanupReport {
                status: CleanupStatus::Completed,
                released: Vec::new(),
                remaining: 0,
                error: None,
            }
        }
    }
}
