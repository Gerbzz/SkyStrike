//! Cross-platform `DesktopBackend` trait, zero-overhead static-dispatch
//! [`NativeBackend`], lockfile-first [`DisplayProbe`], and deterministic
//! [`HeadlessBackend`] for SkyStrike.
//!
//! Design invariants:
//! - Zero vtable / heap-boxing overhead on hot capture, UIA, and input paths:
//!   [`NativeBackend`] statically dispatches to the active OS implementation
//!   (`skystrike-win` DXGI/SHM UIA/SendInput on Windows, [`crate::linux_backend`]
//!   on Linux, [`crate::macos_backend`] on macOS, or [`HeadlessBackend`] in CI),
//!   preserving `< 2 ms` Windows DXGI capture and `< 5 ms` SHM UIA prefetch.
//! - [`DisplayProbe`] inspects X11 lockfiles (`/tmp/.X<n>-lock`) and sockets
//!   (`/tmp/.X11-unix/X<n>`), Wayland sockets (`$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY`),
//!   and AT-SPI2 bus availability *before* opening blocking connections.
//! - Wayland virtual input (`uinput`/`evdev`) stays strictly opt-in by default
//!   (`wayland_virtual_input_opt_in = false`) until hardware-verified.
//! - Password/protected focus detection fails closed (`focused_is_password = true`
//!   when unreadable).

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::affine::IntRect;
use crate::authority::EntrySource;
use crate::hold::Modifier;
use crate::types::{CapturedFrame, MouseButton, UiElement, WindowInfo};

// ============================================================================
// Errors & Platform Metadata
// ============================================================================

/// Typed errors returned across all [`DesktopBackend`] operations.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendError {
    #[error("capability '{capability}' is not supported on platform '{platform}'")]
    Unsupported {
        capability: String,
        platform: PlatformKind,
    },
    #[error("permission '{permission}' denied: {remediation}")]
    PermissionDenied {
        permission: String,
        remediation: String,
    },
    #[error("display server unavailable: {0}")]
    DisplayUnavailable(String),
    #[error("screen capture failed: {0}")]
    CaptureFailed(String),
    #[error("input synthesis failed: {0}")]
    InputFailed(String),
    #[error("accessibility query failed: {0}")]
    AccessibilityFailed(String),
    #[error("OCR extraction failed: {0}")]
    OcrFailed(String),
    #[error("PTY operation failed: {0}")]
    PtyFailed(String),
    #[error("system tray operation failed: {0}")]
    TrayFailed(String),
    #[error("screen recording operation failed: {0}")]
    RecordingFailed(String),
    #[error("credential vault operation failed: {0}")]
    VaultFailed(String),
    #[error("invalid backend argument: {0}")]
    InvalidArgument(String),
    #[error("operation '{operation}' timed out after {timeout_ms} ms")]
    Timeout { operation: String, timeout_ms: u64 },
    #[error("secure desktop / UAC prompt is active; capture and input blocked")]
    SecureDesktopActive,
    #[error("OS error (code={code:?}): {detail}")]
    Os { code: Option<i32>, detail: String },
}

impl BackendError {
    /// Returns `true` for transient errors where a bounded retry may succeed.
    pub const fn is_retryable(&self) -> bool {
        matches!(self, Self::Timeout { .. } | Self::DisplayUnavailable(_))
    }
}

/// Active desktop display/OS platform classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlatformKind {
    Windows,
    LinuxX11,
    LinuxWayland,
    MacOs,
    Headless,
}

impl PlatformKind {
    /// Returns the compile-time host OS default platform classification.
    pub const fn host_default() -> Self {
        #[cfg(target_os = "windows")]
        {
            Self::Windows
        }
        #[cfg(target_os = "linux")]
        {
            Self::LinuxX11
        }
        #[cfg(target_os = "macos")]
        {
            Self::MacOs
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
        {
            Self::Headless
        }
    }

    /// Canonical snake_case identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Windows => "windows",
            Self::LinuxX11 => "linux_x11",
            Self::LinuxWayland => "linux_wayland",
            Self::MacOs => "macos",
            Self::Headless => "headless",
        }
    }
}

impl fmt::Display for PlatformKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Concrete feature matrix advertised by a [`DesktopBackend`] implementation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub capture: bool,
    pub dirty_rects: bool,
    pub move_rects: bool,
    pub absolute_pointer: bool,
    pub relative_pointer: bool,
    pub keyboard_unicode: bool,
    pub hardware_scancode: bool,
    pub accessibility_tree: bool,
    pub protected_field_probe: bool,
    pub native_ocr: bool,
    pub pty: bool,
    pub system_tray: bool,
    pub screen_recording: bool,
    pub secure_vault: bool,
    /// Explicit opt-in gate for Linux Wayland virtual input (`uinput`/`evdev`).
    pub wayland_virtual_input_opt_in: bool,
}

impl BackendCapabilities {
    /// Full Windows 11 native capability profile (`skystrike-win`).
    pub const fn windows_native() -> Self {
        Self {
            capture: true,
            dirty_rects: true,
            move_rects: true,
            absolute_pointer: true,
            relative_pointer: true,
            keyboard_unicode: true,
            hardware_scancode: true,
            accessibility_tree: true,
            protected_field_probe: true,
            native_ocr: true,
            pty: true,
            system_tray: true,
            screen_recording: true,
            secure_vault: true,
            wayland_virtual_input_opt_in: false,
        }
    }

    /// Linux X11 capability profile (MIT-SHM + XTest + AT-SPI2 + POSIX PTY + SecretService/SNI).
    pub const fn linux_x11() -> Self {
        Self {
            capture: true,
            dirty_rects: true,
            move_rects: false,
            absolute_pointer: true,
            relative_pointer: true,
            keyboard_unicode: true,
            hardware_scancode: true,
            accessibility_tree: true,
            protected_field_probe: true,
            native_ocr: false,
            pty: true,
            system_tray: true,
            screen_recording: true,
            secure_vault: true,
            wayland_virtual_input_opt_in: false,
        }
    }

    /// Linux Wayland capability profile (Portal capture by default; virtual input opt-in only).
    pub const fn linux_wayland(virtual_input_opt_in: bool) -> Self {
        Self {
            capture: true,
            dirty_rects: false,
            move_rects: false,
            absolute_pointer: virtual_input_opt_in,
            relative_pointer: virtual_input_opt_in,
            keyboard_unicode: virtual_input_opt_in,
            hardware_scancode: virtual_input_opt_in,
            accessibility_tree: true,
            protected_field_probe: true,
            native_ocr: false,
            pty: true,
            system_tray: true,
            screen_recording: true,
            secure_vault: true,
            wayland_virtual_input_opt_in: virtual_input_opt_in,
        }
    }

    /// macOS capability profile (CoreGraphics/SCK + CGEvent + AXUIElement + POSIX PTY + Keychain).
    pub const fn macos_native(accessibility_trusted: bool, screen_capture_trusted: bool) -> Self {
        Self {
            capture: screen_capture_trusted,
            dirty_rects: false,
            move_rects: false,
            absolute_pointer: accessibility_trusted,
            relative_pointer: accessibility_trusted,
            keyboard_unicode: accessibility_trusted,
            hardware_scancode: accessibility_trusted,
            accessibility_tree: accessibility_trusted,
            protected_field_probe: accessibility_trusted,
            native_ocr: true,
            pty: true,
            system_tray: true,
            screen_recording: screen_capture_trusted,
            secure_vault: true,
            wayland_virtual_input_opt_in: false,
        }
    }
}

/// Physical monitor descriptor in desktop coordinates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MonitorDescriptor {
    pub id: String,
    pub index: u8,
    pub name: String,
    pub bounds: IntRect,
    /// Fixed-point DPI scale in thousandths (`1000` = 1.0x, `1500` = 1.5x, `2000` = 2.0x Retina).
    pub scale_factor_milli: u32,
    pub refresh_hz: u32,
    pub is_primary: bool,
    pub hdr_capable: bool,
}

impl MonitorDescriptor {
    /// Returns the floating-point scale factor (clamped to `>= 0.25`).
    pub fn scale_factor(&self) -> f32 {
        (self.scale_factor_milli.max(250) as f32) / 1000.0
    }
}

// ============================================================================
// Capture, Input, Accessibility, OCR, PTY, Tray, and Recording Domain Types
// ============================================================================

/// Pixel encoding carried inside a [`DesktopFrame`] or [`OcrRequest`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FramePixelFormat {
    #[default]
    Bgra8,
    Rgba8,
    Jpeg,
}

/// Target surface selector for [`DesktopBackend::capture_frame`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureTarget {
    #[default]
    PrimaryMonitor,
    MonitorIndex(u8),
    MonitorId(String),
    Region(IntRect),
    WindowId(isize),
}

/// Parameters controlling a single desktop capture request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureRequest {
    pub target: CaptureTarget,
    pub include_cursor: bool,
    pub exclude_own_hud: bool,
    pub max_edge: Option<u32>,
    pub prefer_raw_bgra: bool,
}

impl Default for CaptureRequest {
    fn default() -> Self {
        Self {
            target: CaptureTarget::PrimaryMonitor,
            include_cursor: false,
            exclude_own_hud: true,
            max_edge: None,
            prefer_raw_bgra: true,
        }
    }
}

/// Scroll / window-move rectangle emitted by DXGI `GetFrameMoveRects` or compositor damage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameMoveRect {
    pub source_x: i32,
    pub source_y: i32,
    pub dest: IntRect,
}

/// Normalized frame returned by [`DesktopBackend::capture_frame`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesktopFrame {
    pub width: u32,
    pub height: u32,
    pub pixel_format: FramePixelFormat,
    pub bytes: Vec<u8>,
    pub dirty_rects: Vec<IntRect>,
    pub move_rects: Vec<FrameMoveRect>,
    pub captured_mono_us: u64,
    pub monitor_index: u8,
    pub secure_desktop_active: bool,
    pub hud_excluded_verified: bool,
    /// `true` when the compositor reported zero pixel changes since the last frame (`< 0.02 ms` idle skip).
    pub unchanged: bool,
}

impl DesktopFrame {
    /// Projects into SkyStrike's legacy [`CapturedFrame`] envelope when JPEG bytes are present.
    pub fn into_captured_frame(self, is_private_mode: bool) -> CapturedFrame {
        CapturedFrame {
            width: self.width,
            height: self.height,
            jpeg_bytes: self.bytes,
            secure_desktop_active: self.secure_desktop_active,
            is_private_mode,
        }
    }
}

/// Cross-OS pointer synthesis command covering absolute GUI and relative 3D/game delta motion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointerEvent {
    MoveAbsolute {
        x: i32,
        y: i32,
        /// Optional virtual-desktop extent used for exact center-of-pixel scaling.
        space_bounds: Option<IntRect>,
    },
    /// Raw relative pointer delta (never scaled to absolute virtual desktop).
    MoveRelative {
        dx: i32,
        dy: i32,
    },
    ButtonDown(MouseButton),
    ButtonUp(MouseButton),
    Click {
        x: i32,
        y: i32,
        button: MouseButton,
        count: u8,
    },
    Scroll {
        dx: i32,
        dy: i32,
    },
    Drag {
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
        button: MouseButton,
        steps: u16,
    },
}

/// Cross-OS keyboard synthesis command covering Unicode text, chords, and hardware XT scancodes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyboardEvent {
    TypeUnicode {
        text: String,
        /// Selective same-key pacing gap in milliseconds (`0` = full-speed batched synthesis).
        repeat_gap_ms: u16,
    },
    KeyDown {
        key: String,
    },
    KeyUp {
        key: String,
    },
    Chord {
        modifiers: Vec<Modifier>,
        key: String,
    },
    /// Hardware PS/2 Set-1 XT scancode key-down for games and raw input targets.
    ScancodeDown {
        xt_scancode: u16,
        extended: bool,
    },
    /// Hardware PS/2 Set-1 XT scancode key-up.
    ScancodeUp {
        xt_scancode: u16,
        extended: bool,
    },
}

/// Receipt returned after dispatching a synthetic pointer or keyboard event.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputReceipt {
    pub events_sent: u32,
    pub elapsed_us: u64,
    pub input_marker_applied: bool,
    pub active_holds: usize,
}

/// Query parameters for [`DesktopBackend::query_accessibility`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessibilityQuery {
    pub window_id: Option<isize>,
    pub roi: Option<IntRect>,
    pub max_depth: u8,
    pub max_nodes: usize,
    pub include_offscreen: bool,
}

impl Default for AccessibilityQuery {
    fn default() -> Self {
        Self {
            window_id: None,
            roi: None,
            max_depth: 12,
            max_nodes: 256,
            include_offscreen: false,
        }
    }
}

/// Normalized accessibility snapshot across UIA (Windows), AT-SPI2 (Linux), and AXUIElement (macOS).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessibilitySnapshot {
    pub source: EntrySource,
    pub foreground_window: Option<WindowInfo>,
    pub elements: Vec<UiElement>,
    /// Fails closed (`true`) when focus cannot be verified or lies inside a password/secure control.
    pub focused_is_password: bool,
    pub truncated: bool,
    pub elapsed_us: u64,
}

/// Input frame and ROI for [`DesktopBackend::run_ocr`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrRequest {
    pub width: u32,
    pub height: u32,
    pub pixel_format: FramePixelFormat,
    pub bytes: Vec<u8>,
    pub roi: Option<IntRect>,
    pub language_hint: Option<String>,
}

/// Single word/region recognized by OCR.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrWord {
    pub text: String,
    pub bounds: IntRect,
    /// Confidence in thousandths (`0..=1000`).
    pub confidence_milli: u16,
    pub line_index: usize,
}

/// Structured OCR extraction result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrResult {
    pub engine: String,
    pub words: Vec<OcrWord>,
    pub elapsed_us: u64,
}

/// Spawn specification for a native pseudo-terminal session (ConPTY on Windows, POSIX PTY on Unix).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PtySpawnSpec {
    pub program: String,
    pub args: Vec<String>,
    pub cwd: Option<PathBuf>,
    pub env_overrides: Vec<(String, String)>,
    pub clear_env: bool,
    pub cols: u16,
    pub rows: u16,
}

impl PtySpawnSpec {
    /// Creates a standard 120×36 PTY spawn specification.
    pub fn new(program: impl Into<String>) -> Self {
        Self {
            program: program.into(),
            args: Vec::new(),
            cwd: None,
            env_overrides: Vec::new(),
            clear_env: false,
            cols: 120,
            rows: 36,
        }
    }
}

/// Opaque handle to an active PTY session managed by a [`DesktopBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PtySessionId(pub u64);

/// Non-blocking read chunk returned from [`DesktopBackend::pty_read`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PtyReadChunk {
    pub bytes: Vec<u8>,
    pub eof: bool,
    pub exit_code: Option<i32>,
}

/// System tray visual indicator state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrayIconState {
    #[default]
    Idle,
    Listening,
    Driving,
    Paused,
    NeedsAttention,
}

/// Single monotonic menu item inside a system tray popup menu.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrayMenuItem {
    pub id: u32,
    pub label: String,
    pub enabled: bool,
    pub separator: bool,
}

/// Desired system tray state update.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrayUpdate {
    pub tooltip: String,
    pub state: TrayIconState,
    pub menu: Vec<TrayMenuItem>,
}

/// Live tray availability allowing the HUD to auto-reveal if the desktop tray disappears.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrayAvailability {
    Available,
    Unavailable { reason: String },
    Headless,
}

/// Recording profile for operator session capture.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordingProfile {
    pub output_path: PathBuf,
    pub fps: u8,
    pub width: u32,
    pub height: u32,
    pub include_audio: bool,
    pub protected_blackout_enabled: bool,
}

/// Opaque handle to an active screen recording session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RecordingHandle(pub u64);

/// Current state of the backend screen recorder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordingState {
    #[default]
    Idle,
    Recording {
        session_id: u64,
        frames_written: u64,
        protected_frames: u64,
    },
    /// Active password/private focus blackout: pure-black keyframes & zeroed PCM emitted.
    ProtectedPaused {
        session_id: u64,
        frames_written: u64,
        protected_frames: u64,
    },
}

// ============================================================================
// DesktopBackend Trait & Zero-Overhead Static Dispatch (`NativeBackend`)
// ============================================================================

/// Unified synchronous cross-OS desktop automation backend trait.
///
/// Covers all 7 native desktop subsystems: capture, absolute/relative pointer &
/// keyboard/scancode input, accessibility tree inspection, OCR, PTY shells,
/// system tray, and privacy-aware screen recording.
pub trait DesktopBackend {
    fn platform(&self) -> PlatformKind;
    fn name(&self) -> &'static str;
    fn capabilities(&self) -> BackendCapabilities;

    // -- Display & Capture --
    fn list_monitors(&self) -> Result<Vec<MonitorDescriptor>, BackendError>;
    fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError>;
    fn capture_frame(&mut self, req: &CaptureRequest) -> Result<DesktopFrame, BackendError>;

    // -- Input (Absolute + Relative Pointer, Keyboard, Hardware Scancode) --
    fn send_pointer(&mut self, event: &PointerEvent) -> Result<InputReceipt, BackendError>;
    fn send_keyboard(&mut self, event: &KeyboardEvent) -> Result<InputReceipt, BackendError>;
    fn release_all_inputs(&mut self) -> Result<u32, BackendError>;

    // -- Accessibility & OCR --
    fn query_accessibility(
        &mut self,
        query: &AccessibilityQuery,
    ) -> Result<AccessibilitySnapshot, BackendError>;
    fn run_ocr(&mut self, req: &OcrRequest) -> Result<OcrResult, BackendError>;

    // -- Native PTY --
    fn pty_spawn(&mut self, spec: &PtySpawnSpec) -> Result<PtySessionId, BackendError>;
    fn pty_write(&mut self, id: PtySessionId, data: &[u8]) -> Result<usize, BackendError>;
    fn pty_read(
        &mut self,
        id: PtySessionId,
        max_bytes: usize,
    ) -> Result<PtyReadChunk, BackendError>;
    fn pty_resize(&mut self, id: PtySessionId, cols: u16, rows: u16) -> Result<(), BackendError>;
    fn pty_kill(&mut self, id: PtySessionId) -> Result<Option<i32>, BackendError>;

    // -- System Tray --
    fn tray_status(&self) -> TrayAvailability;
    fn tray_update(&mut self, update: &TrayUpdate) -> Result<TrayAvailability, BackendError>;

    // -- Privacy-Aware Recording --
    fn recording_start(
        &mut self,
        profile: &RecordingProfile,
    ) -> Result<RecordingHandle, BackendError>;
    fn recording_set_protected(
        &mut self,
        handle: RecordingHandle,
        protected: bool,
    ) -> Result<RecordingState, BackendError>;
    fn recording_stop(&mut self, handle: RecordingHandle) -> Result<RecordingState, BackendError>;
    fn recording_state(&self) -> RecordingState;
}

/// Zero-overhead static-dispatch wrapper around OS-specific [`DesktopBackend`] types.
///
/// Using an enum rather than `Box<dyn DesktopBackend>` guarantees monomorphized
/// direct calls (zero vtable indirection, zero heap allocation) so Windows DXGI
/// capture (`< 2 ms`) and SHM UIA (`< 5 ms`) incur zero abstraction penalty.
#[derive(Debug)]
pub enum NativeBackend<W = HeadlessBackend, L = HeadlessBackend, M = HeadlessBackend> {
    Windows(W),
    Linux(L),
    MacOs(M),
    Headless(Box<HeadlessBackend>),
}

impl<W, L, M> NativeBackend<W, L, M> {
    /// Wraps a Windows [`DesktopBackend`] implementation (e.g. `skystrike-win`).
    #[inline(always)]
    pub const fn from_windows(backend: W) -> Self {
        Self::Windows(backend)
    }

    /// Wraps a Linux [`DesktopBackend`] implementation.
    #[inline(always)]
    pub const fn from_linux(backend: L) -> Self {
        Self::Linux(backend)
    }

    /// Wraps a macOS [`DesktopBackend`] implementation.
    #[inline(always)]
    pub const fn from_macos(backend: M) -> Self {
        Self::MacOs(backend)
    }

    /// Wraps a deterministic in-memory [`HeadlessBackend`].
    #[inline(always)]
    pub fn headless(backend: HeadlessBackend) -> Self {
        Self::Headless(Box::new(backend))
    }
}

macro_rules! dispatch_native {
    ($self:expr, $method:ident ( $($arg:expr),* )) => {
        match $self {
            Self::Windows(b) => b.$method($($arg),*),
            Self::Linux(b) => b.$method($($arg),*),
            Self::MacOs(b) => b.$method($($arg),*),
            Self::Headless(b) => b.$method($($arg),*),
        }
    };
}

impl<W, L, M> DesktopBackend for NativeBackend<W, L, M>
where
    W: DesktopBackend,
    L: DesktopBackend,
    M: DesktopBackend,
{
    #[inline(always)]
    fn platform(&self) -> PlatformKind {
        dispatch_native!(self, platform())
    }

    #[inline(always)]
    fn name(&self) -> &'static str {
        dispatch_native!(self, name())
    }

    #[inline(always)]
    fn capabilities(&self) -> BackendCapabilities {
        dispatch_native!(self, capabilities())
    }

    #[inline(always)]
    fn list_monitors(&self) -> Result<Vec<MonitorDescriptor>, BackendError> {
        dispatch_native!(self, list_monitors())
    }

    #[inline(always)]
    fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError> {
        dispatch_native!(self, list_windows())
    }

    #[inline(always)]
    fn capture_frame(&mut self, req: &CaptureRequest) -> Result<DesktopFrame, BackendError> {
        dispatch_native!(self, capture_frame(req))
    }

    #[inline(always)]
    fn send_pointer(&mut self, event: &PointerEvent) -> Result<InputReceipt, BackendError> {
        dispatch_native!(self, send_pointer(event))
    }

    #[inline(always)]
    fn send_keyboard(&mut self, event: &KeyboardEvent) -> Result<InputReceipt, BackendError> {
        dispatch_native!(self, send_keyboard(event))
    }

    #[inline(always)]
    fn release_all_inputs(&mut self) -> Result<u32, BackendError> {
        dispatch_native!(self, release_all_inputs())
    }

    #[inline(always)]
    fn query_accessibility(
        &mut self,
        query: &AccessibilityQuery,
    ) -> Result<AccessibilitySnapshot, BackendError> {
        dispatch_native!(self, query_accessibility(query))
    }

    #[inline(always)]
    fn run_ocr(&mut self, req: &OcrRequest) -> Result<OcrResult, BackendError> {
        dispatch_native!(self, run_ocr(req))
    }

    #[inline(always)]
    fn pty_spawn(&mut self, spec: &PtySpawnSpec) -> Result<PtySessionId, BackendError> {
        dispatch_native!(self, pty_spawn(spec))
    }

    #[inline(always)]
    fn pty_write(&mut self, id: PtySessionId, data: &[u8]) -> Result<usize, BackendError> {
        dispatch_native!(self, pty_write(id, data))
    }

    #[inline(always)]
    fn pty_read(
        &mut self,
        id: PtySessionId,
        max_bytes: usize,
    ) -> Result<PtyReadChunk, BackendError> {
        dispatch_native!(self, pty_read(id, max_bytes))
    }

    #[inline(always)]
    fn pty_resize(&mut self, id: PtySessionId, cols: u16, rows: u16) -> Result<(), BackendError> {
        dispatch_native!(self, pty_resize(id, cols, rows))
    }

    #[inline(always)]
    fn pty_kill(&mut self, id: PtySessionId) -> Result<Option<i32>, BackendError> {
        dispatch_native!(self, pty_kill(id))
    }

    #[inline(always)]
    fn tray_status(&self) -> TrayAvailability {
        dispatch_native!(self, tray_status())
    }

    #[inline(always)]
    fn tray_update(&mut self, update: &TrayUpdate) -> Result<TrayAvailability, BackendError> {
        dispatch_native!(self, tray_update(update))
    }

    #[inline(always)]
    fn recording_start(
        &mut self,
        profile: &RecordingProfile,
    ) -> Result<RecordingHandle, BackendError> {
        dispatch_native!(self, recording_start(profile))
    }

    #[inline(always)]
    fn recording_set_protected(
        &mut self,
        handle: RecordingHandle,
        protected: bool,
    ) -> Result<RecordingState, BackendError> {
        dispatch_native!(self, recording_set_protected(handle, protected))
    }

    #[inline(always)]
    fn recording_stop(&mut self, handle: RecordingHandle) -> Result<RecordingState, BackendError> {
        dispatch_native!(self, recording_stop(handle))
    }

    #[inline(always)]
    fn recording_state(&self) -> RecordingState {
        dispatch_native!(self, recording_state())
    }
}

// ============================================================================
// DisplayProbe: Lockfile-First X11/Wayland Reachability & AT-SPI2 Readiness
// ============================================================================

/// Parsed X11 `DISPLAY` specifier (e.g. `:0`, `:10.0`, `unix:1`, `127.0.0.1:0.0`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedX11Display {
    pub raw: String,
    pub host: Option<String>,
    pub display_num: u16,
    pub screen_num: u16,
    pub is_local: bool,
}

/// Strictly parses an X11 `DISPLAY` string without invoking external tools.
pub fn parse_x11_display(raw: &str) -> Option<ParsedX11Display> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return None;
    }
    // Reject obvious path-traversal payloads in raw DISPLAY.
    if trimmed.contains("..") {
        return None;
    }
    let (host_part, rest) = trimmed.rsplit_once(':')?;
    let (disp_str, screen_str) = match rest.split_once('.') {
        Some((d, s)) => (d, Some(s)),
        None => (rest, None),
    };
    if disp_str.is_empty() || !disp_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let display_num: u16 = disp_str.parse().ok()?;
    let screen_num = match screen_str {
        Some(s) => {
            if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            s.parse().ok()?
        }
        None => 0,
    };
    let (host, is_local) = if host_part.is_empty() || host_part == "unix" {
        (None, true)
    } else if host_part == "localhost" || host_part == "127.0.0.1" || host_part == "::1" {
        (Some(host_part.to_owned()), false)
    } else if host_part.starts_with('/') {
        // macOS launchd socket path `/private/tmp/com.apple.launchd.../org.xquartz:0`.
        (Some(host_part.to_owned()), true)
    } else {
        (Some(host_part.to_owned()), false)
    };
    Some(ParsedX11Display {
        raw: trimmed.to_owned(),
        host,
        display_num,
        screen_num,
        is_local,
    })
}

/// Reachability status of an X11 display discovered via lockfile-first inspection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum X11Reachability {
    NotConfigured,
    MalformedDisplay(String),
    ReachableLocal {
        display: ParsedX11Display,
        lockfile_path: PathBuf,
        socket_path: PathBuf,
        lock_pid: Option<u32>,
    },
    StaleLockfile {
        display: ParsedX11Display,
        lockfile_path: PathBuf,
        socket_path: PathBuf,
        lock_pid: Option<u32>,
    },
    SocketMissing {
        display: ParsedX11Display,
        lockfile_path: PathBuf,
        socket_path: PathBuf,
    },
    RemoteTcp {
        display: ParsedX11Display,
    },
}

/// Reachability status of a Wayland compositor socket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaylandReachability {
    NotConfigured,
    InvalidDisplayName(String),
    MissingRuntimeDir,
    Reachable {
        display: String,
        socket_path: PathBuf,
        lockfile_present: bool,
    },
    SocketMissing {
        display: String,
        socket_path: PathBuf,
    },
}

/// Readiness of Linux AT-SPI2 desktop accessibility bus.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AtSpiReadiness {
    Ready { address: String },
    DisabledByEnv,
    BusUnavailable { reason: String },
    NotApplicable,
}

/// Injectable environment + filesystem root snapshot used by [`DisplayProbe`] for
/// deterministic cross-OS probing without mutating process environment variables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisplayEnvSnapshot {
    pub target_os: String,
    pub env: BTreeMap<String, String>,
    /// Root path substituting `/tmp` when inspecting X11 lockfiles and sockets in tests.
    pub x11_tmp_root: PathBuf,
    /// Optional pre-populated filesystem entries for purely in-memory unit tests.
    pub virtual_files: Option<BTreeMap<PathBuf, Vec<u8>>>,
    /// Opt-in flag mirroring `SKYSTRIKE_WAYLAND_UINPUT=1`.
    pub wayland_virtual_input_opt_in: bool,
}

impl DisplayEnvSnapshot {
    /// Captures the live host environment without modifying any global state.
    pub fn from_host() -> Self {
        let mut env = BTreeMap::new();
        for key in [
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "XDG_SESSION_TYPE",
            "XDG_RUNTIME_DIR",
            "XDG_CURRENT_DESKTOP",
            "XAUTHORITY",
            "DBUS_SESSION_BUS_ADDRESS",
            "AT_SPI_BUS_ADDRESS",
            "NO_AT_BRIDGE",
            "SSH_CONNECTION",
            "SKYSTRIKE_WAYLAND_UINPUT",
        ] {
            if let Ok(val) = std::env::var(key) {
                env.insert(key.to_owned(), val);
            }
        }
        let opt_in = env
            .get("SKYSTRIKE_WAYLAND_UINPUT")
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"));
        Self {
            target_os: std::env::consts::OS.to_owned(),
            env,
            x11_tmp_root: PathBuf::from("/tmp"),
            virtual_files: None,
            wayland_virtual_input_opt_in: opt_in,
        }
    }

    /// Creates an empty virtual snapshot targeting `target_os` (e.g. `"linux"`, `"macos"`, `"windows"`).
    pub fn virtual_for(target_os: impl Into<String>) -> Self {
        Self {
            target_os: target_os.into(),
            env: BTreeMap::new(),
            x11_tmp_root: PathBuf::from("/tmp"),
            virtual_files: Some(BTreeMap::new()),
            wayland_virtual_input_opt_in: false,
        }
    }

    pub fn with_env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(key.into(), value.into());
        self
    }

    pub fn with_virtual_file(
        mut self,
        path: impl Into<PathBuf>,
        contents: impl Into<Vec<u8>>,
    ) -> Self {
        self.virtual_files
            .get_or_insert_with(BTreeMap::new)
            .insert(path.into(), contents.into());
        self
    }

    pub fn get_env(&self, key: &str) -> Option<&str> {
        self.env
            .get(key)
            .map(String::as_str)
            .filter(|v| !v.is_empty())
    }

    fn path_exists(&self, path: &Path) -> bool {
        if let Some(vfs) = &self.virtual_files {
            vfs.contains_key(path)
        } else {
            fs::symlink_metadata(path).is_ok()
        }
    }

    fn read_small_file(&self, path: &Path) -> Option<Vec<u8>> {
        if let Some(vfs) = &self.virtual_files {
            vfs.get(path).cloned()
        } else {
            let meta = fs::symlink_metadata(path).ok()?;
            if meta.file_type().is_symlink() || meta.len() > 4096 {
                return None;
            }
            fs::read(path).ok()
        }
    }
}

/// Complete diagnostic report emitted by [`DisplayProbe`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisplayProbeReport {
    pub platform: PlatformKind,
    pub x11: X11Reachability,
    pub wayland: WaylandReachability,
    pub at_spi: AtSpiReadiness,
    pub can_capture: bool,
    pub can_inject_input: bool,
    pub wayland_virtual_input_opt_in: bool,
    pub desktop_environment: Option<String>,
    pub warnings: Vec<String>,
    pub remediation: Vec<String>,
}

/// Lockfile-first display server & accessibility readiness prober.
#[derive(Debug, Default, Clone, Copy)]
pub struct DisplayProbe;

impl DisplayProbe {
    /// Probes the current host OS session safely without spawning child processes.
    pub fn probe_current() -> DisplayProbeReport {
        Self::probe_snapshot(&DisplayEnvSnapshot::from_host())
    }

    /// Deterministically probes an explicit [`DisplayEnvSnapshot`].
    pub fn probe_snapshot(snap: &DisplayEnvSnapshot) -> DisplayProbeReport {
        let mut warnings = Vec::new();
        let mut remediation = Vec::new();
        let desktop_environment = snap.get_env("XDG_CURRENT_DESKTOP").map(str::to_owned);

        match snap.target_os.as_str() {
            "windows" => DisplayProbeReport {
                platform: PlatformKind::Windows,
                x11: X11Reachability::NotConfigured,
                wayland: WaylandReachability::NotConfigured,
                at_spi: AtSpiReadiness::NotApplicable,
                can_capture: true,
                can_inject_input: true,
                wayland_virtual_input_opt_in: false,
                desktop_environment: Some("Windows".into()),
                warnings,
                remediation,
            },
            "macos" => DisplayProbeReport {
                platform: PlatformKind::MacOs,
                x11: X11Reachability::NotConfigured,
                wayland: WaylandReachability::NotConfigured,
                at_spi: AtSpiReadiness::NotApplicable,
                can_capture: true,
                can_inject_input: true,
                wayland_virtual_input_opt_in: false,
                desktop_environment: Some("Aqua".into()),
                warnings,
                remediation,
            },
            "linux" => {
                let x11 = Self::probe_x11(snap);
                let wayland = Self::probe_wayland(snap);
                let at_spi = Self::probe_at_spi(snap);
                let session_type = snap
                    .get_env("XDG_SESSION_TYPE")
                    .map(str::to_ascii_lowercase)
                    .unwrap_or_default();

                let x11_ok = matches!(
                    x11,
                    X11Reachability::ReachableLocal { .. } | X11Reachability::RemoteTcp { .. }
                );
                let wayland_ok = matches!(wayland, WaylandReachability::Reachable { .. });

                let platform = if wayland_ok && (session_type == "wayland" || !x11_ok) {
                    PlatformKind::LinuxWayland
                } else if x11_ok {
                    PlatformKind::LinuxX11
                } else if session_type == "wayland" {
                    PlatformKind::LinuxWayland
                } else {
                    PlatformKind::Headless
                };

                let (can_capture, can_inject_input) = match platform {
                    PlatformKind::LinuxX11 => (x11_ok, x11_ok),
                    PlatformKind::LinuxWayland => {
                        if !snap.wayland_virtual_input_opt_in {
                            warnings.push(
                                "Wayland virtual input (uinput/evdev) is disabled by default; capture-only unless opt-in is enabled."
                                    .into(),
                            );
                            remediation.push(
                                "Use an X11 session for full XTest input or set SKYSTRIKE_WAYLAND_UINPUT=1 after granting /dev/uinput access."
                                    .into(),
                            );
                        }
                        (wayland_ok, wayland_ok && snap.wayland_virtual_input_opt_in)
                    }
                    PlatformKind::Headless => {
                        warnings.push("No reachable X11 or Wayland display socket found.".into());
                        remediation.push(
                            "Export DISPLAY (e.g. :0) with an active Xorg/Xvfb socket or WAYLAND_DISPLAY with XDG_RUNTIME_DIR."
                                .into(),
                        );
                        (false, false)
                    }
                    _ => (false, false),
                };

                if matches!(x11, X11Reachability::StaleLockfile { .. }) {
                    warnings.push(
                        "X11 lockfile exists without its corresponding Unix socket (stale X server crash)."
                            .into(),
                    );
                }

                match &at_spi {
                    AtSpiReadiness::DisabledByEnv => {
                        warnings.push(
                            "AT-SPI2 accessibility bridge is disabled via NO_AT_BRIDGE=1.".into(),
                        );
                        remediation.push(
                            "Unset NO_AT_BRIDGE and start at-spi-bus-launcher for semantic element grounding."
                                .into(),
                        );
                    }
                    AtSpiReadiness::BusUnavailable { reason } => {
                        warnings.push(format!("AT-SPI2 accessibility bus unavailable: {reason}"));
                    }
                    AtSpiReadiness::Ready { .. } | AtSpiReadiness::NotApplicable => {}
                }

                DisplayProbeReport {
                    platform,
                    x11,
                    wayland,
                    at_spi,
                    can_capture,
                    can_inject_input,
                    wayland_virtual_input_opt_in: snap.wayland_virtual_input_opt_in,
                    desktop_environment,
                    warnings,
                    remediation,
                }
            }
            _ => DisplayProbeReport {
                platform: PlatformKind::Headless,
                x11: X11Reachability::NotConfigured,
                wayland: WaylandReachability::NotConfigured,
                at_spi: AtSpiReadiness::NotApplicable,
                can_capture: false,
                can_inject_input: false,
                wayland_virtual_input_opt_in: false,
                desktop_environment,
                warnings,
                remediation,
            },
        }
    }

    /// Lockfile-first X11 display reachability check (`/tmp/.X<n>-lock` then `/tmp/.X11-unix/X<n>`).
    pub fn probe_x11(snap: &DisplayEnvSnapshot) -> X11Reachability {
        let Some(raw) = snap.get_env("DISPLAY") else {
            return X11Reachability::NotConfigured;
        };
        let Some(parsed) = parse_x11_display(raw) else {
            return X11Reachability::MalformedDisplay(raw.to_owned());
        };
        if !parsed.is_local {
            return X11Reachability::RemoteTcp { display: parsed };
        }
        let lockfile_path = snap
            .x11_tmp_root
            .join(format!(".X{}-lock", parsed.display_num));
        let socket_path = snap
            .x11_tmp_root
            .join(".X11-unix")
            .join(format!("X{}", parsed.display_num));

        let lock_pid = snap.read_small_file(&lockfile_path).and_then(|bytes| {
            std::str::from_utf8(&bytes)
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
        });
        let lock_exists = snap.path_exists(&lockfile_path);
        let socket_exists = snap.path_exists(&socket_path);

        match (lock_exists, socket_exists) {
            (_, true) => X11Reachability::ReachableLocal {
                display: parsed,
                lockfile_path,
                socket_path,
                lock_pid,
            },
            (true, false) => X11Reachability::StaleLockfile {
                display: parsed,
                lockfile_path,
                socket_path,
                lock_pid,
            },
            (false, false) => X11Reachability::SocketMissing {
                display: parsed,
                lockfile_path,
                socket_path,
            },
        }
    }

    /// Wayland socket & optional `.lock` reachability check under `XDG_RUNTIME_DIR`.
    pub fn probe_wayland(snap: &DisplayEnvSnapshot) -> WaylandReachability {
        let Some(display) = snap.get_env("WAYLAND_DISPLAY") else {
            return WaylandReachability::NotConfigured;
        };
        if display.contains('\0')
            || display.contains("..")
            || display.contains('\\')
            || display.starts_with('/')
        {
            return WaylandReachability::InvalidDisplayName(display.to_owned());
        }
        let Some(runtime_dir) = snap.get_env("XDG_RUNTIME_DIR") else {
            return WaylandReachability::MissingRuntimeDir;
        };
        let socket_path = PathBuf::from(runtime_dir).join(display);
        let lock_path = PathBuf::from(runtime_dir).join(format!("{display}.lock"));
        if snap.path_exists(&socket_path) {
            WaylandReachability::Reachable {
                display: display.to_owned(),
                socket_path,
                lockfile_present: snap.path_exists(&lock_path),
            }
        } else {
            WaylandReachability::SocketMissing {
                display: display.to_owned(),
                socket_path,
            }
        }
    }

    /// AT-SPI2 bus readiness probe using `NO_AT_BRIDGE`, `AT_SPI_BUS_ADDRESS`,
    /// `$XDG_RUNTIME_DIR/at-spi/bus`, and `DBUS_SESSION_BUS_ADDRESS`.
    pub fn probe_at_spi(snap: &DisplayEnvSnapshot) -> AtSpiReadiness {
        if snap
            .get_env("NO_AT_BRIDGE")
            .is_some_and(|v| v.trim() == "1")
        {
            return AtSpiReadiness::DisabledByEnv;
        }
        if let Some(addr) = snap.get_env("AT_SPI_BUS_ADDRESS") {
            if let Some(path) = extract_dbus_unix_path(addr) {
                if snap.path_exists(Path::new(path)) {
                    return AtSpiReadiness::Ready {
                        address: addr.to_owned(),
                    };
                }
                return AtSpiReadiness::BusUnavailable {
                    reason: format!("AT_SPI_BUS_ADDRESS socket '{path}' does not exist"),
                };
            }
            if addr.starts_with("unix:abstract=") {
                return AtSpiReadiness::Ready {
                    address: addr.to_owned(),
                };
            }
        }
        if let Some(runtime_dir) = snap.get_env("XDG_RUNTIME_DIR") {
            for candidate in ["at-spi/bus", "at-spi/bus_0"] {
                let p = PathBuf::from(runtime_dir).join(candidate);
                if snap.path_exists(&p) {
                    return AtSpiReadiness::Ready {
                        address: format!("unix:path={}", p.display()),
                    };
                }
            }
        }
        if let Some(dbus_addr) = snap.get_env("DBUS_SESSION_BUS_ADDRESS") {
            if let Some(path) = extract_dbus_unix_path(dbus_addr) {
                if snap.path_exists(Path::new(path)) {
                    return AtSpiReadiness::Ready {
                        address: dbus_addr.to_owned(),
                    };
                }
                return AtSpiReadiness::BusUnavailable {
                    reason: format!("DBUS_SESSION_BUS_ADDRESS socket '{path}' not found"),
                };
            }
            if dbus_addr.starts_with("unix:abstract=") {
                return AtSpiReadiness::Ready {
                    address: dbus_addr.to_owned(),
                };
            }
        }
        AtSpiReadiness::BusUnavailable {
            reason: "no AT_SPI_BUS_ADDRESS, at-spi/bus socket, or DBUS_SESSION_BUS_ADDRESS found"
                .into(),
        }
    }
}

/// Extracts `path` from a D-Bus transport address such as `unix:path=/run/user/1000/bus,guid=...`.
pub fn extract_dbus_unix_path(address: &str) -> Option<&str> {
    let rest = address.strip_prefix("unix:")?;
    for kv in rest.split(',') {
        if let Some(path) = kv.strip_prefix("path=")
            && !path.is_empty()
        {
            return Some(path);
        }
    }
    None
}

// ============================================================================
// Deterministic In-Memory HeadlessBackend (CI / Simulation / Fallback)
// ============================================================================

#[derive(Debug, Clone)]
struct HeadlessPtyState {
    spec: PtySpawnSpec,
    cols: u16,
    rows: u16,
    rx_queue: Vec<u8>,
    tx_log: Vec<u8>,
    exit_code: Option<i32>,
}

/// Fully functional in-memory deterministic [`DesktopBackend`] used for headless CI,
/// unit tests, and cross-platform control-plane verification.
#[derive(Debug)]
pub struct HeadlessBackend {
    monitors: Vec<MonitorDescriptor>,
    windows: Vec<WindowInfo>,
    elements: Vec<UiElement>,
    focused_is_password: bool,
    frame_width: u32,
    frame_height: u32,
    frame_bgra: Vec<u8>,
    frame_seq: u64,
    pointer_log: Vec<PointerEvent>,
    keyboard_log: Vec<KeyboardEvent>,
    active_holds: Vec<String>,
    next_pty_id: u64,
    ptys: BTreeMap<PtySessionId, HeadlessPtyState>,
    tray_availability: TrayAvailability,
    last_tray_update: Option<TrayUpdate>,
    next_rec_id: u64,
    recording_state: RecordingState,
}

impl Default for HeadlessBackend {
    fn default() -> Self {
        Self::new(1280, 720)
    }
}

impl HeadlessBackend {
    /// Creates a deterministic headless desktop backend with a `width × height` BGRA surface.
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let mut frame_bgra = vec![0u8; (w as usize) * (h as usize) * 4];
        // Fill with obsidian studio background (#121418, alpha 0xFF).
        for px in frame_bgra.as_chunks_mut::<4>().0 {
            px[0] = 0x18;
            px[1] = 0x14;
            px[2] = 0x12;
            px[3] = 0xFF;
        }
        Self {
            monitors: vec![MonitorDescriptor {
                id: "headless-0".into(),
                index: 1,
                name: "Headless Virtual Display".into(),
                bounds: IntRect::new(0, 0, w, h),
                scale_factor_milli: 1000,
                refresh_hz: 60,
                is_primary: true,
                hdr_capable: false,
            }],
            windows: Vec::new(),
            elements: Vec::new(),
            focused_is_password: false,
            frame_width: w,
            frame_height: h,
            frame_bgra,
            frame_seq: 0,
            pointer_log: Vec::new(),
            keyboard_log: Vec::new(),
            active_holds: Vec::new(),
            next_pty_id: 1,
            ptys: BTreeMap::new(),
            tray_availability: TrayAvailability::Headless,
            last_tray_update: None,
            next_rec_id: 1,
            recording_state: RecordingState::Idle,
        }
    }

    /// Replaces the synthetic window list and accessibility elements for deterministic testing.
    pub fn set_scene(
        &mut self,
        windows: Vec<WindowInfo>,
        elements: Vec<UiElement>,
        focused_is_password: bool,
    ) {
        self.windows = windows;
        self.elements = elements;
        self.focused_is_password = focused_is_password;
    }

    /// Returns all pointer events dispatched so far.
    pub fn pointer_log(&self) -> &[PointerEvent] {
        &self.pointer_log
    }

    /// Returns all keyboard events dispatched so far.
    pub fn keyboard_log(&self) -> &[KeyboardEvent] {
        &self.keyboard_log
    }

    /// Returns the last system tray update applied.
    pub fn last_tray_update(&self) -> Option<&TrayUpdate> {
        self.last_tray_update.as_ref()
    }
}

impl DesktopBackend for HeadlessBackend {
    fn platform(&self) -> PlatformKind {
        PlatformKind::Headless
    }

    fn name(&self) -> &'static str {
        "skystrike-headless"
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            capture: true,
            dirty_rects: true,
            move_rects: false,
            absolute_pointer: true,
            relative_pointer: true,
            keyboard_unicode: true,
            hardware_scancode: true,
            accessibility_tree: true,
            protected_field_probe: true,
            native_ocr: true,
            pty: true,
            system_tray: false,
            screen_recording: true,
            secure_vault: false,
            wayland_virtual_input_opt_in: false,
        }
    }

    fn list_monitors(&self) -> Result<Vec<MonitorDescriptor>, BackendError> {
        Ok(self.monitors.clone())
    }

    fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError> {
        Ok(self.windows.clone())
    }

    fn capture_frame(&mut self, req: &CaptureRequest) -> Result<DesktopFrame, BackendError> {
        self.frame_seq = self.frame_seq.saturating_add(1);
        let (out_w, out_h, bytes) = match req.target {
            CaptureTarget::Region(rect) => {
                if rect.x < 0
                    || rect.y < 0
                    || rect.width == 0
                    || rect.height == 0
                    || (rect.x as u32).saturating_add(rect.width) > self.frame_width
                    || (rect.y as u32).saturating_add(rect.height) > self.frame_height
                {
                    return Err(BackendError::InvalidArgument(format!(
                        "capture region {rect:?} exceeds {}x{}",
                        self.frame_width, self.frame_height
                    )));
                }
                let mut crop =
                    Vec::with_capacity((rect.width as usize) * (rect.height as usize) * 4);
                let stride = (self.frame_width as usize) * 4;
                for row in 0..rect.height {
                    let off = ((rect.y as u32 + row) as usize) * stride + (rect.x as usize) * 4;
                    let len = (rect.width as usize) * 4;
                    crop.extend_from_slice(&self.frame_bgra[off..off + len]);
                }
                (rect.width, rect.height, crop)
            }
            _ => (self.frame_width, self.frame_height, self.frame_bgra.clone()),
        };

        // Track recording frame counter when active.
        match &mut self.recording_state {
            RecordingState::Recording { frames_written, .. } => {
                *frames_written = frames_written.saturating_add(1);
            }
            RecordingState::ProtectedPaused {
                frames_written,
                protected_frames,
                ..
            } => {
                *frames_written = frames_written.saturating_add(1);
                *protected_frames = protected_frames.saturating_add(1);
            }
            RecordingState::Idle => {}
        }

        Ok(DesktopFrame {
            width: out_w,
            height: out_h,
            pixel_format: FramePixelFormat::Bgra8,
            bytes,
            dirty_rects: vec![IntRect::new(0, 0, out_w, out_h)],
            move_rects: Vec::new(),
            captured_mono_us: self.frame_seq.saturating_mul(16_667),
            monitor_index: 1,
            secure_desktop_active: false,
            hud_excluded_verified: req.exclude_own_hud,
            unchanged: false,
        })
    }

    fn send_pointer(&mut self, event: &PointerEvent) -> Result<InputReceipt, BackendError> {
        match event {
            PointerEvent::ButtonDown(btn) => {
                let tag = format!("btn:{btn:?}");
                if !self.active_holds.contains(&tag) {
                    self.active_holds.push(tag);
                }
            }
            PointerEvent::ButtonUp(btn) => {
                let tag = format!("btn:{btn:?}");
                self.active_holds.retain(|h| h != &tag);
            }
            _ => {}
        }
        self.pointer_log.push(event.clone());
        Ok(InputReceipt {
            events_sent: 1,
            elapsed_us: 10,
            input_marker_applied: true,
            active_holds: self.active_holds.len(),
        })
    }

    fn send_keyboard(&mut self, event: &KeyboardEvent) -> Result<InputReceipt, BackendError> {
        let events_sent = match event {
            KeyboardEvent::TypeUnicode { text, .. } => text.chars().count().max(1) as u32,
            KeyboardEvent::KeyDown { key } => {
                let tag = format!("key:{key}");
                if !self.active_holds.contains(&tag) {
                    self.active_holds.push(tag);
                }
                1
            }
            KeyboardEvent::KeyUp { key } => {
                let tag = format!("key:{key}");
                self.active_holds.retain(|h| h != &tag);
                1
            }
            KeyboardEvent::ScancodeDown {
                xt_scancode,
                extended,
            } => {
                let tag = format!("sc:{xt_scancode}:{extended}");
                if !self.active_holds.contains(&tag) {
                    self.active_holds.push(tag);
                }
                1
            }
            KeyboardEvent::ScancodeUp {
                xt_scancode,
                extended,
            } => {
                let tag = format!("sc:{xt_scancode}:{extended}");
                self.active_holds.retain(|h| h != &tag);
                1
            }
            KeyboardEvent::Chord { modifiers, .. } => (modifiers.len() as u32 * 2) + 2,
        };
        self.keyboard_log.push(event.clone());
        Ok(InputReceipt {
            events_sent,
            elapsed_us: 15,
            input_marker_applied: true,
            active_holds: self.active_holds.len(),
        })
    }

    fn release_all_inputs(&mut self) -> Result<u32, BackendError> {
        let released = self.active_holds.len() as u32;
        self.active_holds.clear();
        Ok(released)
    }

    fn query_accessibility(
        &mut self,
        query: &AccessibilityQuery,
    ) -> Result<AccessibilitySnapshot, BackendError> {
        let mut elements: Vec<UiElement> = self
            .elements
            .iter()
            .filter(|el| {
                if let Some(roi) = query.roi {
                    let right = roi.x.saturating_add(roi.width as i32);
                    let bottom = roi.y.saturating_add(roi.height as i32);
                    el.bounds[2] > roi.x
                        && el.bounds[0] < right
                        && el.bounds[3] > roi.y
                        && el.bounds[1] < bottom
                } else {
                    true
                }
            })
            .cloned()
            .collect();
        let truncated = elements.len() > query.max_nodes;
        if truncated {
            elements.truncate(query.max_nodes);
        }
        let any_password = self.focused_is_password || elements.iter().any(|e| e.is_password);
        Ok(AccessibilitySnapshot {
            source: EntrySource::Heuristic,
            foreground_window: self.windows.iter().find(|w| w.is_foreground).cloned(),
            elements,
            focused_is_password: any_password,
            truncated,
            elapsed_us: 25,
        })
    }

    fn run_ocr(&mut self, req: &OcrRequest) -> Result<OcrResult, BackendError> {
        let expected = (req.width as usize)
            .checked_mul(req.height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgument("OCR image dimensions overflow".into()))?;
        if req.pixel_format != FramePixelFormat::Jpeg && req.bytes.len() < expected {
            return Err(BackendError::InvalidArgument(format!(
                "OCR buffer too small: need {expected} bytes, got {}",
                req.bytes.len()
            )));
        }
        let words = detect_contrast_text_bands(
            &req.bytes,
            req.width,
            req.height,
            req.pixel_format,
            req.roi,
        );
        Ok(OcrResult {
            engine: "skystrike-contrast-band-ocr".into(),
            words,
            elapsed_us: 120,
        })
    }

    fn pty_spawn(&mut self, spec: &PtySpawnSpec) -> Result<PtySessionId, BackendError> {
        if spec.program.trim().is_empty() {
            return Err(BackendError::InvalidArgument(
                "PTY program must not be empty".into(),
            ));
        }
        let id = PtySessionId(self.next_pty_id);
        self.next_pty_id = self.next_pty_id.saturating_add(1);
        self.ptys.insert(
            id,
            HeadlessPtyState {
                spec: spec.clone(),
                cols: spec.cols.max(1),
                rows: spec.rows.max(1),
                rx_queue: Vec::new(),
                tx_log: Vec::new(),
                exit_code: None,
            },
        );
        Ok(id)
    }

    fn pty_write(&mut self, id: PtySessionId, data: &[u8]) -> Result<usize, BackendError> {
        let pty = self
            .ptys
            .get_mut(&id)
            .ok_or_else(|| BackendError::PtyFailed(format!("unknown PTY session {}", id.0)))?;
        if pty.exit_code.is_some() {
            return Err(BackendError::PtyFailed(format!(
                "PTY session {} already exited",
                id.0
            )));
        }
        pty.tx_log.extend_from_slice(data);
        // Echo written bytes in headless loopback mode so read/write tests are deterministic.
        pty.rx_queue.extend_from_slice(data);
        Ok(data.len())
    }

    fn pty_read(
        &mut self,
        id: PtySessionId,
        max_bytes: usize,
    ) -> Result<PtyReadChunk, BackendError> {
        let pty = self
            .ptys
            .get_mut(&id)
            .ok_or_else(|| BackendError::PtyFailed(format!("unknown PTY session {}", id.0)))?;
        let take = pty.rx_queue.len().min(max_bytes.max(1));
        let bytes: Vec<u8> = pty.rx_queue.drain(..take).collect();
        let eof = pty.exit_code.is_some() && pty.rx_queue.is_empty();
        Ok(PtyReadChunk {
            bytes,
            eof,
            exit_code: pty.exit_code,
        })
    }

    fn pty_resize(&mut self, id: PtySessionId, cols: u16, rows: u16) -> Result<(), BackendError> {
        if cols == 0 || rows == 0 {
            return Err(BackendError::InvalidArgument(
                "PTY cols and rows must be non-zero".into(),
            ));
        }
        let pty = self
            .ptys
            .get_mut(&id)
            .ok_or_else(|| BackendError::PtyFailed(format!("unknown PTY session {}", id.0)))?;
        pty.cols = cols;
        pty.rows = rows;
        let _ = &pty.spec;
        Ok(())
    }

    fn pty_kill(&mut self, id: PtySessionId) -> Result<Option<i32>, BackendError> {
        let pty = self
            .ptys
            .get_mut(&id)
            .ok_or_else(|| BackendError::PtyFailed(format!("unknown PTY session {}", id.0)))?;
        if pty.exit_code.is_none() {
            pty.exit_code = Some(0);
        }
        Ok(pty.exit_code)
    }

    fn tray_status(&self) -> TrayAvailability {
        self.tray_availability.clone()
    }

    fn tray_update(&mut self, update: &TrayUpdate) -> Result<TrayAvailability, BackendError> {
        self.last_tray_update = Some(update.clone());
        Ok(self.tray_availability.clone())
    }

    fn recording_start(
        &mut self,
        profile: &RecordingProfile,
    ) -> Result<RecordingHandle, BackendError> {
        if profile.fps == 0 || profile.width == 0 || profile.height == 0 {
            return Err(BackendError::InvalidArgument(
                "recording fps, width, and height must be non-zero".into(),
            ));
        }
        if !matches!(self.recording_state, RecordingState::Idle) {
            return Err(BackendError::RecordingFailed(
                "recording session already active".into(),
            ));
        }
        let id = self.next_rec_id;
        self.next_rec_id = self.next_rec_id.saturating_add(1);
        self.recording_state = RecordingState::Recording {
            session_id: id,
            frames_written: 0,
            protected_frames: 0,
        };
        Ok(RecordingHandle(id))
    }

    fn recording_set_protected(
        &mut self,
        handle: RecordingHandle,
        protected: bool,
    ) -> Result<RecordingState, BackendError> {
        self.recording_state = match self.recording_state {
            RecordingState::Recording {
                session_id,
                frames_written,
                protected_frames,
            }
            | RecordingState::ProtectedPaused {
                session_id,
                frames_written,
                protected_frames,
            } if session_id == handle.0 => {
                if protected {
                    RecordingState::ProtectedPaused {
                        session_id,
                        frames_written,
                        protected_frames,
                    }
                } else {
                    RecordingState::Recording {
                        session_id,
                        frames_written,
                        protected_frames,
                    }
                }
            }
            _ => {
                return Err(BackendError::RecordingFailed(format!(
                    "recording handle {} is not active",
                    handle.0
                )));
            }
        };
        Ok(self.recording_state)
    }

    fn recording_stop(&mut self, handle: RecordingHandle) -> Result<RecordingState, BackendError> {
        let final_state = match self.recording_state {
            RecordingState::Recording { session_id, .. }
            | RecordingState::ProtectedPaused { session_id, .. }
                if session_id == handle.0 =>
            {
                let prev = self.recording_state;
                self.recording_state = RecordingState::Idle;
                prev
            }
            _ => {
                return Err(BackendError::RecordingFailed(format!(
                    "recording handle {} is not active",
                    handle.0
                )));
            }
        };
        Ok(final_state)
    }

    fn recording_state(&self) -> RecordingState {
        self.recording_state
    }
}

/// Pure-Rust deterministic high-contrast horizontal text-band detector shared by
/// headless, Linux, and macOS OCR fallback paths (zero external binaries).
pub fn detect_contrast_text_bands(
    bytes: &[u8],
    width: u32,
    height: u32,
    format: FramePixelFormat,
    roi: Option<IntRect>,
) -> Vec<OcrWord> {
    if format == FramePixelFormat::Jpeg || width < 4 || height < 4 {
        return Vec::new();
    }
    let expected = match (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
    {
        Some(n) if bytes.len() >= n => n,
        _ => return Vec::new(),
    };
    let _ = expected;
    let (x0, y0, x1, y1) = match roi {
        Some(r) => {
            let rx0 = r.x.clamp(0, width as i32) as u32;
            let ry0 = r.y.clamp(0, height as i32) as u32;
            let rx1 =
                r.x.saturating_add(r.width as i32)
                    .clamp(rx0 as i32, width as i32) as u32;
            let ry1 =
                r.y.saturating_add(r.height as i32)
                    .clamp(ry0 as i32, height as i32) as u32;
            (rx0, ry0, rx1, ry1)
        }
        None => (0, 0, width, height),
    };
    if x1 <= x0 + 2 || y1 <= y0 + 2 {
        return Vec::new();
    }

    let luma = |x: u32, y: u32| -> i32 {
        let idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
        let (r, g, b) = match format {
            FramePixelFormat::Bgra8 => (bytes[idx + 2], bytes[idx + 1], bytes[idx]),
            FramePixelFormat::Rgba8 => (bytes[idx], bytes[idx + 1], bytes[idx + 2]),
            FramePixelFormat::Jpeg => (0, 0, 0),
        };
        (77 * i32::from(r) + 150 * i32::from(g) + 29 * i32::from(b)) >> 8
    };

    // Detect rows containing strong horizontal luminance transitions (stroke edges).
    let mut active_rows = Vec::new();
    for y in y0..y1 {
        let mut transitions = 0u32;
        let mut min_x = u32::MAX;
        let mut max_x = 0u32;
        let mut prev = luma(x0, y);
        for x in (x0 + 1)..x1 {
            let cur = luma(x, y);
            if (cur - prev).abs() >= 48 {
                transitions += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
            }
            prev = cur;
        }
        if transitions >= 2 {
            active_rows.push((y, min_x, max_x));
        }
    }

    // Group contiguous active rows into line bands.
    let mut words = Vec::new();
    let mut idx = 0usize;
    let mut line_index = 0usize;
    while idx < active_rows.len() {
        let start_y = active_rows[idx].0;
        let mut end_y = start_y;
        let mut band_min_x = active_rows[idx].1;
        let mut band_max_x = active_rows[idx].2;
        idx += 1;
        while idx < active_rows.len() && active_rows[idx].0 <= end_y + 2 {
            end_y = active_rows[idx].0;
            band_min_x = band_min_x.min(active_rows[idx].1);
            band_max_x = band_max_x.max(active_rows[idx].2);
            idx += 1;
        }
        let bh = end_y.saturating_sub(start_y) + 1;
        let bw = band_max_x.saturating_sub(band_min_x) + 1;
        if bh >= 4 && bw >= 4 {
            words.push(OcrWord {
                text: format!("<text_region_{line_index}>"),
                bounds: IntRect::new(band_min_x as i32, start_y as i32, bw, bh),
                confidence_milli: 750,
                line_index,
            });
            line_index += 1;
        }
    }
    words
}

/// Known cross-OS password-manager images redacted pre-JPEG and blocked from actuation.
pub const PASSWORD_MANAGER_IMAGES: &[&str] = &[
    "1password",
    "bitwarden",
    "keepassxc",
    "keepass",
    "dashlane",
    "lastpass",
    "protonpass",
    "proton pass",
    "credentialuibroker",
    "seahorse",
    "keychain access",
];

fn exe_stem(path: &str) -> &str {
    let file = path.rsplit(['\\', '/']).next().unwrap_or(path);
    match file.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case("exe") => stem,
        _ => file,
    }
}

/// Validates `--private APP` target names across all OSes, refusing multi-tenant terminal/frame hosts.
pub fn validate_private_target_name(name: &str) -> Result<(), String> {
    let stem = exe_stem(name.trim());
    if stem.is_empty() {
        return Err("Empty --private target application name".into());
    }
    if stem.eq_ignore_ascii_case("WindowsTerminal") {
        return Err(
            "Private mode cannot bind WindowsTerminal.exe (multi-tenant tabs); run the shell in conhost.exe and target the shell directly.".into(),
        );
    }
    if stem.eq_ignore_ascii_case("ApplicationFrameHost") {
        return Err(
            "Private mode cannot bind ApplicationFrameHost.exe; name the Store app itself (e.g. CalculatorApp).".into(),
        );
    }
    Ok(())
}

/// Matches a window executable path against a `--private APP` stem.
pub fn matches_private_exe(image_path: &str, target_name: &str) -> bool {
    let want = exe_stem(target_name.trim());
    !want.is_empty() && exe_stem(image_path).eq_ignore_ascii_case(want)
}

/// Returns `true` when `exe_path` or `title` identifies a password manager / credential UI.
pub fn is_password_manager_window(exe_path: &str, title: &str) -> bool {
    let file = exe_path
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(exe_path)
        .trim()
        .to_ascii_lowercase();
    let stem = file.strip_suffix(".exe").unwrap_or(&file);
    if PASSWORD_MANAGER_IMAGES
        .iter()
        .any(|p| stem == *p || stem.contains(p))
    {
        return true;
    }
    let lower_title = title.trim().to_ascii_lowercase();
    (stem == "explorer" && lower_title.contains("credential manager"))
        || lower_title.contains("keychain access")
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_x11_display_handles_local_remote_and_rejects_malformed() {
        let local = parse_x11_display(":0").unwrap();
        assert_eq!(local.display_num, 0);
        assert_eq!(local.screen_num, 0);
        assert!(local.is_local);

        let local_screen = parse_x11_display("unix:10.2").unwrap();
        assert_eq!(local_screen.display_num, 10);
        assert_eq!(local_screen.screen_num, 2);
        assert!(local_screen.is_local);

        let remote = parse_x11_display("192.168.1.50:1.0").unwrap();
        assert!(!remote.is_local);
        assert_eq!(remote.host.as_deref(), Some("192.168.1.50"));

        assert!(parse_x11_display("").is_none());
        assert!(parse_x11_display(":abc").is_none());
        assert!(parse_x11_display("../:0").is_none());
        assert!(parse_x11_display(":0.bad").is_none());
    }

    #[test]
    fn display_probe_linux_x11_lockfile_first_and_at_spi() {
        let snap = DisplayEnvSnapshot::virtual_for("linux")
            .with_env("DISPLAY", ":0")
            .with_env("XDG_SESSION_TYPE", "x11")
            .with_env("XDG_RUNTIME_DIR", "/run/user/1000")
            .with_env("XDG_CURRENT_DESKTOP", "GNOME")
            .with_virtual_file("/tmp/.X0-lock", b"      1234\n".to_vec())
            .with_virtual_file("/tmp/.X11-unix/X0", Vec::new())
            .with_virtual_file("/run/user/1000/at-spi/bus", Vec::new());

        let report = DisplayProbe::probe_snapshot(&snap);
        assert_eq!(report.platform, PlatformKind::LinuxX11);
        assert!(report.can_capture);
        assert!(report.can_inject_input);
        assert!(matches!(
            report.x11,
            X11Reachability::ReachableLocal {
                lock_pid: Some(1234),
                ..
            }
        ));
        assert!(matches!(report.at_spi, AtSpiReadiness::Ready { .. }));
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn display_probe_detects_stale_x11_lockfile_without_hanging() {
        let snap = DisplayEnvSnapshot::virtual_for("linux")
            .with_env("DISPLAY", ":3")
            .with_virtual_file("/tmp/.X3-lock", b"9999\n".to_vec());

        let report = DisplayProbe::probe_snapshot(&snap);
        assert_eq!(report.platform, PlatformKind::Headless);
        assert!(!report.can_capture);
        assert!(matches!(
            report.x11,
            X11Reachability::StaleLockfile {
                lock_pid: Some(9999),
                ..
            }
        ));
        assert!(!report.warnings.is_empty());
    }

    #[test]
    fn display_probe_wayland_defaults_to_capture_only_until_opt_in() {
        let mut snap = DisplayEnvSnapshot::virtual_for("linux")
            .with_env("WAYLAND_DISPLAY", "wayland-0")
            .with_env("XDG_SESSION_TYPE", "wayland")
            .with_env("XDG_RUNTIME_DIR", "/run/user/1000")
            .with_env("NO_AT_BRIDGE", "1")
            .with_virtual_file("/run/user/1000/wayland-0", Vec::new())
            .with_virtual_file("/run/user/1000/wayland-0.lock", Vec::new());

        let default_report = DisplayProbe::probe_snapshot(&snap);
        assert_eq!(default_report.platform, PlatformKind::LinuxWayland);
        assert!(default_report.can_capture);
        assert!(!default_report.can_inject_input);
        assert_eq!(default_report.at_spi, AtSpiReadiness::DisabledByEnv);

        snap.wayland_virtual_input_opt_in = true;
        let opt_in_report = DisplayProbe::probe_snapshot(&snap);
        assert!(opt_in_report.can_inject_input);
    }

    #[test]
    fn display_probe_rejects_wayland_path_traversal() {
        let snap = DisplayEnvSnapshot::virtual_for("linux")
            .with_env("WAYLAND_DISPLAY", "../../etc/passwd")
            .with_env("XDG_RUNTIME_DIR", "/run/user/1000");
        assert!(matches!(
            DisplayProbe::probe_wayland(&snap),
            WaylandReachability::InvalidDisplayName(_)
        ));
    }

    #[test]
    fn native_backend_static_dispatch_exercises_all_seven_subsystems() {
        let mut backend: NativeBackend = NativeBackend::headless(HeadlessBackend::new(320, 240));
        assert_eq!(backend.platform(), PlatformKind::Headless);
        assert_eq!(backend.list_monitors().unwrap().len(), 1);

        // Capture full frame & cropped ROI.
        let full = backend.capture_frame(&CaptureRequest::default()).unwrap();
        assert_eq!((full.width, full.height), (320, 240));
        assert!(full.hud_excluded_verified);

        let roi = backend
            .capture_frame(&CaptureRequest {
                target: CaptureTarget::Region(IntRect::new(10, 10, 64, 32)),
                ..CaptureRequest::default()
            })
            .unwrap();
        assert_eq!(roi.bytes.len(), 64 * 32 * 4);

        // Pointer + Keyboard + Scancode + Release All.
        let p_rec = backend
            .send_pointer(&PointerEvent::ButtonDown(MouseButton::Left))
            .unwrap();
        assert_eq!(p_rec.active_holds, 1);
        let k_rec = backend
            .send_keyboard(&KeyboardEvent::ScancodeDown {
                xt_scancode: 0x11, // W
                extended: false,
            })
            .unwrap();
        assert_eq!(k_rec.active_holds, 2);
        assert_eq!(backend.release_all_inputs().unwrap(), 2);

        // PTY spawn, write, read, resize, kill.
        let pty = backend.pty_spawn(&PtySpawnSpec::new("/bin/sh")).unwrap();
        assert_eq!(backend.pty_write(pty, b"echo hi\n").unwrap(), 8);
        let chunk = backend.pty_read(pty, 64).unwrap();
        assert_eq!(chunk.bytes, b"echo hi\n");
        backend.pty_resize(pty, 100, 40).unwrap();
        assert_eq!(backend.pty_kill(pty).unwrap(), Some(0));

        // Tray & Recording with ProtectedPaused blackout tracking.
        assert_eq!(backend.tray_status(), TrayAvailability::Headless);
        let rec = backend
            .recording_start(&RecordingProfile {
                output_path: PathBuf::from("session.mp4"),
                fps: 30,
                width: 320,
                height: 240,
                include_audio: true,
                protected_blackout_enabled: true,
            })
            .unwrap();
        let _ = backend.capture_frame(&CaptureRequest::default()).unwrap();
        let paused = backend.recording_set_protected(rec, true).unwrap();
        assert!(matches!(paused, RecordingState::ProtectedPaused { .. }));
        let _ = backend.capture_frame(&CaptureRequest::default()).unwrap();
        let final_state = backend.recording_stop(rec).unwrap();
        assert_eq!(
            final_state,
            RecordingState::ProtectedPaused {
                session_id: rec.0,
                frames_written: 2,
                protected_frames: 1,
            }
        );
        assert_eq!(backend.recording_state(), RecordingState::Idle);
    }

    #[test]
    fn contrast_band_ocr_detects_rendered_text_stripe() {
        let (w, h) = (120u32, 48u32);
        let mut bgra = vec![0x10u8; (w * h * 4) as usize];
        for px in bgra.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
        // Paint crisp bright vertical strokes simulating glyphs across rows 14..26.
        for y in 14..26u32 {
            for x in (20..90u32).step_by(4) {
                let idx = ((y * w + x) * 4) as usize;
                bgra[idx] = 0xF5;
                bgra[idx + 1] = 0xF5;
                bgra[idx + 2] = 0xF5;
            }
        }
        let words = detect_contrast_text_bands(&bgra, w, h, FramePixelFormat::Bgra8, None);
        assert_eq!(words.len(), 1);
        assert!(words[0].bounds.y >= 14 && words[0].bounds.height >= 10);
    }
}
